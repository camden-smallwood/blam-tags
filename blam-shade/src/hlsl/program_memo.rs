//! Parsed HLSL programs kept for the length of one level load (LOAD-PERF C).
//!
//! From Halo 3 on, a level load preprocesses and parses the kit's templated
//! sources once per material stage. That was about half the load (s3d_turf
//! 54 %, 30_settlement 59 %, z11_valhalla 48 %). The same program was parsed
//! again and again: once for the object preview's passes and once for the
//! wgpu passes (separate `Gen3Sources`), once per material that shares its
//! vertex defines, and Halo 4's `material_shader`s two or three times. A
//! [`with_load_memo`] scope keeps each parse by what it is a pure function
//! of (the kit, the dialect, the main text and the defines, or a Halo 4
//! shader's path), so every reader on the load's thread shares it. Outside
//! a scope nothing is kept and every caller parses as before.
//!
//! The memo holds at most [`PROGRAMS_KEPT`] programs, least recently used
//! out first, and goes when the scope ends: a kit edit between loads is
//! always read fresh.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::hlsl::emit::Translated;
use crate::hlsl::parse::Program;
use crate::hlsl::pre::Lines;

/// How many parsed programs a load keeps. A material's passes are asked for
/// together (the object resolve, then its wgpu passes), and a template's
/// vertex programs come round again material after material, so a window
/// this size catches the repeats without holding every program of a level.
pub const PROGRAMS_KEPT: usize = 96;

/// How many translated stages a load keeps: far smaller than a program
/// (the text and its reflection), and a prewarm (LOAD-PERF F) translates a
/// whole level's ahead of its builders.
pub const TRANSLATIONS_KEPT: usize = 2048;

/// What a load's memo did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoStats {
    /// Programs answered from the memo.
    pub hits: u64,
    /// Programs parsed.
    pub misses: u64,
    /// Stages answered from the memo, and translated.
    pub translation_hits: u64,
    pub translation_misses: u64,
    /// Halo 4 include files answered from the memo, and split.
    pub line_hits: u64,
    pub line_misses: u64,
}

type Translation = Result<Arc<Translated>, Arc<str>>;

/// One Gen3 prewarm batch's results. Keep successes and failures available
/// to all its workers, even if the load's bounded memo has evicted them.
#[derive(Default)]
pub(crate) struct PrewarmTranslations {
    stages: Mutex<HashMap<String, Arc<OnceLock<Translation>>>>,
}

impl PrewarmTranslations {
    pub(crate) fn translation(
        &self,
        key: Option<String>,
        make: impl FnOnce() -> Result<Translated, String>,
    ) -> Result<Translated, String> {
        let (Some(key), Some(memo)) = (key, current()) else {
            return make();
        };
        let stage = self.stages.lock().unwrap_or_else(PoisonError::into_inner)
            .entry(key.clone()).or_default().clone();
        // Neither the batch map nor the load memo is locked while this key
        // translates or a worker waits for it.
        let mut first = false;
        let result = stage.get_or_init(|| {
            first = true;
            load_translation(&memo, &key, make)
        });
        if !first {
            let mut held = memo.lock();
            held.stats.translation_hits += 1;
            held.keep_translation(&key, result);
        }
        copy_translation(result)
    }
}

#[derive(Default)]
struct Memo {
    programs: HashMap<String, Result<Arc<Program>, Arc<str>>>,
    /// Keys, least recently used first.
    order: VecDeque<String>,
    /// Translated stages by program key and options, the same window.
    translations: HashMap<String, Translation>,
    translation_order: VecDeque<String>,
    /// Whether materials bind untranslated ([`reflection_only`]).
    reflection_only: bool,
    /// Include files split into lines, by their text.
    lines: HashMap<Arc<str>, Arc<Lines>>,
    stats: MemoStats,
}

impl Memo {
    fn keep_translation(&mut self, key: &str, result: &Translation) {
        if self.translations.contains_key(key) {
            let at = self.translation_order.iter().position(|known| known == key).expect("memoized key is in the order");
            let key = self.translation_order.remove(at).expect("the position found");
            self.translation_order.push_back(key);
            return;
        }
        self.translations.insert(key.to_owned(), result.clone());
        self.translation_order.push_back(key.to_owned());
        if self.translation_order.len() > TRANSLATIONS_KEPT
            && let Some(oldest) = self.translation_order.pop_front()
        {
            self.translations.remove(&oldest);
        }
    }
}

/// A load's memo, shareable with the threads it hands work to
/// ([`install`]).
#[derive(Clone, Default)]
pub struct LoadMemo(Arc<Mutex<Memo>>);

impl LoadMemo {
    fn lock(&self) -> std::sync::MutexGuard<'_, Memo> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn stats(&self) -> MemoStats {
        self.lock().stats
    }
}

thread_local! {
    static CURRENT: RefCell<Option<LoadMemo>> = const { RefCell::new(None) };
}

/// The memo installed on this thread, if any.
pub fn current() -> Option<LoadMemo> {
    CURRENT.with(|current| current.borrow().clone())
}

/// Run `f` with `memo` installed on this thread (a worker the load hands
/// work to), the previous one put back after.
pub fn install<R>(memo: Option<LoadMemo>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<LoadMemo>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            CURRENT.with(|current| *current.borrow_mut() = previous);
        }
    }
    let previous = CURRENT.with(|current| std::mem::replace(&mut *current.borrow_mut(), memo));
    let _restore = Restore(previous);
    f()
}

/// Whether the installed memo's load wants reflection only (LOAD-PERF E):
/// a level load's materials bind every declared parameter, untranslated
/// (LOAD-PERF E3). False outside a level load.
pub fn reflection_only() -> bool {
    current().is_some_and(|memo| memo.lock().reflection_only)
}

/// [`with_load_memo`], its materials reflected from the wgpu translation
/// alone when `reflection_only` ([`reflection_only`]).
pub fn with_level_memo<R>(reflection_only: bool, f: impl FnOnce() -> R) -> (R, MemoStats) {
    if current().is_some() {
        return with_load_memo(f);
    }
    let memo = LoadMemo::default();
    memo.lock().reflection_only = reflection_only;
    let result = install(Some(memo.clone()), f);
    let stats = memo.stats();
    (result, stats)
}

/// Run `f` (a level load) with a fresh memo on this thread; a scope inside
/// another shares the outer one. Returns what the memo did.
pub fn with_load_memo<R>(f: impl FnOnce() -> R) -> (R, MemoStats) {
    if let Some(outer) = current() {
        let before = outer.stats();
        let result = f();
        let after = outer.stats();
        let stats = MemoStats {
            hits: after.hits - before.hits,
            misses: after.misses - before.misses,
            translation_hits: after.translation_hits - before.translation_hits,
            translation_misses: after.translation_misses - before.translation_misses,
            line_hits: after.line_hits - before.line_hits,
            line_misses: after.line_misses - before.line_misses,
        };
        return (result, stats);
    }
    let memo = LoadMemo::default();
    let result = install(Some(memo.clone()), f);
    let stats = memo.stats();
    (result, stats)
}

/// The program `key` names: the memo's, else `make`'s (kept, a failure
/// too). `key` `None`, or no memo installed: `make`'s, kept nowhere.
/// `make` runs without the memo locked.
pub fn memo_program(
    key: Option<String>,
    make: impl FnOnce() -> Result<Program, String>,
) -> Result<Arc<Program>, String> {
    let (Some(key), Some(memo)) = (key, current()) else {
        return make().map(Arc::new);
    };
    {
        let mut held = memo.lock();
        if let Some(found) = held.programs.get(&key).cloned() {
            held.stats.hits += 1;
            if let Some(at) = held.order.iter().position(|k| *k == key) {
                let k = held.order.remove(at).expect("the position found");
                held.order.push_back(k);
            }
            return found.map_err(|error| error.to_string());
        }
    }
    let made = make().map(Arc::new).map_err(Arc::<str>::from);
    let mut held = memo.lock();
    held.stats.misses += 1;
    if !held.programs.contains_key(&key) {
        held.order.push_back(key.clone());
        held.programs.insert(key, made.clone());
        while held.order.len() > PROGRAMS_KEPT {
            if let Some(oldest) = held.order.pop_front() {
                held.programs.remove(&oldest);
            }
        }
    }
    made.map_err(|error| error.to_string())
}

/// The stage `key` names (a program's key and the translation's options):
/// the memo's, else `make`'s, kept as [`memo_program`] keeps programs (up
/// to [`TRANSLATIONS_KEPT`]).
pub fn memo_translation(
    key: Option<String>,
    make: impl FnOnce() -> Result<Translated, String>,
) -> Result<Translated, String> {
    let (Some(key), Some(memo)) = (key, current()) else {
        return make();
    };
    copy_translation(&load_translation(&memo, &key, make))
}

fn copy_translation(result: &Translation) -> Result<Translated, String> {
    result.as_ref().map(|stage| (**stage).clone()).map_err(|error| error.to_string())
}

fn load_translation(
    memo: &LoadMemo,
    key: &str,
    make: impl FnOnce() -> Result<Translated, String>,
) -> Translation {
    {
        let mut held = memo.lock();
        if let Some(found) = held.translations.get(key).cloned() {
            held.stats.translation_hits += 1;
            held.keep_translation(key, &found);
            return found;
        }
    }
    let made = make().map(Arc::new).map_err(Arc::<str>::from);
    let mut held = memo.lock();
    held.stats.translation_misses += 1;
    if !held.translations.contains_key(key) {
        held.keep_translation(key, &made);
    }
    made
}

/// `text` (an include file) split into lines: the memo's, else split now
/// (kept while a memo is installed).
pub fn memo_lines(text: &Arc<str>) -> Arc<Lines> {
    let Some(memo) = current() else {
        return Arc::new(Lines::of(text));
    };
    // The lookup's guard ends before the hit is counted under a second one.
    let found = memo.lock().lines.get(text).cloned();
    if let Some(found) = found {
        memo.lock().stats.line_hits += 1;
        return found;
    }
    let lines = Arc::new(Lines::of(text));
    let mut held = memo.lock();
    held.stats.line_misses += 1;
    held.lines.entry(Arc::clone(text)).or_insert_with(|| Arc::clone(&lines));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Result<Program, String> {
        let mut include = |_: &str, _: &str| -> Option<(Arc<str>, Arc<Lines>)> { None };
        let tokens = crate::hlsl::pre::Preprocessor::new(&[], &mut include).run(text)?;
        crate::hlsl::parse::parse(&tokens)
    }

    /// In a load's scope a key is parsed once and every later ask gets the
    /// same program; control: outside a scope each ask parses its own.
    #[test]
    fn a_load_parses_each_program_once() {
        let source = "float4 main() : COLOR { return 1; }";
        let calls = std::cell::Cell::new(0);
        let make = || {
            calls.set(calls.get() + 1);
            parsed(source)
        };
        let ((a, b), stats) = with_load_memo(|| {
            (memo_program(Some("k".into()), make).unwrap(), memo_program(Some("k".into()), make).unwrap())
        });
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(calls.get(), 1);
        assert_eq!((stats.hits, stats.misses), (1, 1));
        // Control: no scope, no sharing.
        let c = memo_program(Some("k".into()), make).unwrap();
        let d = memo_program(Some("k".into()), make).unwrap();
        assert!(!Arc::ptr_eq(&c, &d));
        assert_eq!(calls.get(), 3);
        assert!(current().is_none(), "the scope removes its memo");
    }

    /// A failure is kept as the same message; a key-less ask is never kept;
    /// past the window the oldest key is parsed again.
    #[test]
    fn failures_and_the_window() {
        let ((), _) = with_load_memo(|| {
            let first = memo_program(Some("bad".into()), || Err("no".to_owned()));
            let again = memo_program(Some("bad".into()), || panic!("kept"));
            assert_eq!(first.unwrap_err(), "no");
            assert_eq!(again.unwrap_err(), "no");
            let calls = std::cell::Cell::new(0);
            for _ in 0..2 {
                let _ = memo_program(None, || {
                    calls.set(calls.get() + 1);
                    parsed("float f;")
                });
            }
            assert_eq!(calls.get(), 2, "a key-less ask is never kept");
            let oldest = memo_program(Some("0".into()), || parsed("float f;")).unwrap();
            for n in 1..=PROGRAMS_KEPT {
                let _ = memo_program(Some(n.to_string()), || parsed("float f;"));
            }
            let again = memo_program(Some("0".into()), || parsed("float f;")).unwrap();
            assert!(!Arc::ptr_eq(&oldest, &again), "the oldest left the window");
        });
    }

    #[test]
    fn prewarm_different_keys_can_translate_at_the_same_time() {
        use std::sync::mpsc::channel;
        use std::time::Duration;

        let memo = LoadMemo::default();
        let batch = PrewarmTranslations::default();
        let (started_a, wait_a) = channel();
        let (started_b, wait_b) = channel();
        std::thread::scope(|scope| {
            let (memo, batch) = (&memo, &batch);
            let a = scope.spawn(move || install(Some(memo.clone()), || {
                batch.translation(Some("a".into()), || {
                    started_a.send(()).unwrap();
                    wait_b.recv_timeout(Duration::from_secs(5)).expect("b can run while a is translating");
                    Err("a".into())
                })
            }));
            let b = scope.spawn(move || install(Some(memo.clone()), || {
                batch.translation(Some("b".into()), || {
                    started_b.send(()).unwrap();
                    wait_a.recv_timeout(Duration::from_secs(5)).expect("a can run while b is translating");
                    Err("b".into())
                })
            }));
            assert_eq!(a.join().unwrap().unwrap_err(), "a");
            assert_eq!(b.join().unwrap().unwrap_err(), "b");
        });
        assert_eq!(memo.stats().translation_misses, 2);
    }

    #[test]
    fn prewarm_keeps_failed_keys_through_eviction_only_for_the_batch() {
        let memo = LoadMemo::default();
        install(Some(memo.clone()), || {
            let batch = PrewarmTranslations::default();
            let key = || Some("missing".to_owned());
            assert_eq!(batch.translation(key(), || Err("original".into())).unwrap_err(), "original");
            let evict = |round| {
                for n in 0..TRANSLATIONS_KEPT {
                    let _ = memo_translation(Some(format!("other {round} {n}")), || Err("other".into()));
                }
                assert!(!memo.lock().translations.contains_key("missing"));
            };
            evict(1);
            let reused = batch.translation(key(), || panic!("the batch already tried this key"));
            assert_eq!(reused.unwrap_err(), "original");
            assert_eq!(memo_translation(key(), || panic!("the builder finds it again")).unwrap_err(), "original");

            drop(batch);
            evict(2);
            let next = PrewarmTranslations::default().translation(key(), || Err("new batch".into()));
            assert_eq!(next.unwrap_err(), "new batch");
        });
    }

    /// Include text split once per load, by its text; control: another text
    /// splits on its own.
    #[test]
    fn lines_are_split_once_per_text() {
        let ((a, b, c), stats) = with_load_memo(|| {
            let one: Arc<str> = Arc::from("#define A 1\nfloat f;\n");
            let same: Arc<str> = Arc::from("#define A 1\nfloat f;\n");
            let other: Arc<str> = Arc::from("float g;\n");
            (memo_lines(&one), memo_lines(&same), memo_lines(&other))
        });
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &c));
        assert_eq!((stats.line_hits, stats.line_misses), (1, 2));
    }
}
