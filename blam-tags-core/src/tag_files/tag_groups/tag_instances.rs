//! The tag instance table: each tag read once and handed to every reader of
//! it, while its file is unchanged.
//!
//! The games' tools load each tag once and hand every reference to it the one
//! instance: `tag_load_tracked` (reach-tool_faux, Reach tool `0x140A0BB60`; the
//! same in the Halo 3 and Halo 4 MCC tools) looks the name up
//! (`find_tag_instance_verbose`) before reading, `tag_loaded` (`0x140A0C170`)
//! answers whether one is loaded, and a changed file sets
//! `_tag_instance_needs_reloading_bit` (`tag_groups_internal.h:81`) so it is
//! read again before its next use. An instance is `s_tag_instance_datum`
//! (`tag_groups_internal.h:110`), named by group and name.
//!
//! This is the table's raw stage: the tool's `tag_load_into_instance` asks
//! its instance loader with `_load_tag_dont_postprocess_bit` set
//! (`tag_groups.cpp:2686`) and postprocesses afterwards (`:2709`); the
//! postprocess stage is the game view's (blam-sim's `tag_files`). An editor
//! reads what is kept here.
//!
//! Measured on a level load before the table existed: 60–85 % of its tags
//! opened again (a scenario 15 times, a BSP 2–4 times,
//! `shader.render_method_definition` 348 times), each a read and a parse.
//!
//! What is kept, and for how long:
//!
//! - Inside a [`LoadScope`] (a level or preview load), everything read is
//!   pinned until the scope ends: each tag is parsed once per load. A file is
//!   checked against its stamp once per scope.
//! - Outside scopes, tags whose file is under the policy's
//!   [`TagInstancesPolicy::kept_file_bytes`] stay, bounded by its
//!   [`TagInstancesPolicy::kept_bytes`] (parsed bytes, least recently used out
//!   first); larger ones stay only while something holds them. Each use checks
//!   the stamp.
//! - A read that failed is remembered until the scope ends (or, outside one,
//!   not at all).
//! - A store that cannot stamp its tags ([`TagFilesBackend::tag_file_stamp`]
//!   is `None`) has nothing kept: each load reads afresh.
//!
//! Before the table, the registered loaders are asked
//! ([`tag_group_loading_interceptor`](super::tag_group_loading_interceptor)):
//! an editor's open documents answer for their files there. Every load is
//! told to the observers ([`observers`](super::observers)).
//!
//! Instances are keyed by store, group and name, the name without letter case
//! (the kits' file systems ignore it, and references spell names in any).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use super::observers::TagGroupsObserver;
use super::tag_group_loading_interceptor::{LoadTagFlags, TagInstanceLoader};
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_files_sync::{TagFileCheck, TagFileStamp};
use crate::tag_files::{TagFileName, TagFilesBackend, TagFilesError};

/// How much the table keeps outside load scopes: a policy the host sets (it
/// knows the machine's memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagInstancesPolicy {
    /// Tags whose file is at least this large are not kept outside a scope
    /// (BSPs, lightmap data, large bitmaps): a parsed one runs to hundreds of
    /// megabytes.
    pub kept_file_bytes: u64,
    /// The parsed bytes kept outside scopes, least recently used out first.
    pub kept_bytes: u64,
}

impl Default for TagInstancesPolicy {
    /// Files under 8 MiB, a quarter of a gigabyte in all.
    fn default() -> Self {
        Self { kept_file_bytes: 8 << 20, kept_bytes: 256 << 20 }
    }
}

/// What the table has done (tests and measurements).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TagInstancesStats {
    /// Loads that parsed a file.
    pub parsed: u64,
    /// Loads answered with a kept tag.
    pub shared: u64,
    /// Kept tags found changed on disk and read again.
    pub stale: u64,
    /// Tags kept outside scopes now, and their parsed bytes.
    pub kept: usize,
    pub kept_bytes: u64,
}

/// A load under way, shared by the readers that asked at once. A failure is
/// kept as its kind and its whole message.
type Slot = Arc<OnceLock<Result<Arc<TagFile>, KeptFailure>>>;

/// A failed load, as it is kept and handed to the next reader.
#[derive(Clone, Debug)]
struct KeptFailure {
    not_found: bool,
    message: String,
}

impl KeptFailure {
    fn of(error: &TagFilesError) -> Self {
        Self { not_found: matches!(error, TagFilesError::NotFound(_)), message: error_chain_text(error) }
    }

    fn error(&self) -> TagFilesError {
        let error = self.message.clone().into();
        if self.not_found { TagFilesError::NotFound(error) } else { TagFilesError::Unreadable(error) }
    }
}

/// `error` and its causes, each after a `: `, as `anyhow`'s `{:#}` writes a
/// chain.
pub fn error_chain_text(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut cause = error.source();
    while let Some(next) = cause {
        text.push_str(": ");
        text.push_str(&next.to_string());
        cause = next.source();
    }
    text
}

/// An instance: `s_tag_instance_datum`'s part that a raw table needs.
struct Instance {
    /// The load under way, until it settles.
    loading: Option<Slot>,
    /// Why the last load failed, for the rest of its scope.
    failed: Option<KeptFailure>,
    /// The file as it was before it was read (`None` for a failure).
    stamp: Option<TagFileStamp>,
    /// The scope generation in which the stamp was last found current.
    checked: u64,
    /// The tag, while anything holds it.
    held: Weak<TagFile>,
    /// The tag kept outside scopes, with its parsed bytes.
    kept: Option<(Arc<TagFile>, u64)>,
    /// When it was last used ([`Table::clock`]).
    used: u64,
}

/// An instance's name: the store (by its root), the group, and the name
/// without letter case.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct InstanceKey {
    store: String,
    group_tag: u32,
    name: String,
}

impl InstanceKey {
    fn of(backend: &dyn TagFilesBackend, tag: &TagFileName) -> Self {
        Self {
            store: backend.root_directory_path().to_string_lossy().replace('\\', "/").to_lowercase(),
            group_tag: tag.group_tag,
            name: tag.normalized_name(),
        }
    }
}

#[derive(Default)]
struct Table {
    instances: HashMap<InstanceKey, Instance>,
    kept_bytes: u64,
    /// The kept instances by last use, oldest first.
    kept_order: BTreeMap<u64, InstanceKey>,
    clock: u64,
}

struct Shared {
    table: Mutex<Table>,
    policy: TagInstancesPolicy,
    /// Bumped as a scope starts: a stamp checked in this generation is not
    /// checked again.
    generation: AtomicU64,
    enabled: AtomicBool,
    parsed: AtomicU64,
    shared: AtomicU64,
    stale: AtomicU64,
    /// The registered loaders, highest priority first.
    loaders: RwLock<Vec<(i32, Arc<dyn TagInstanceLoader>)>>,
    observers: RwLock<Vec<Arc<dyn TagGroupsObserver>>>,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// After a scope: failures were for that load only, and instances nothing
    /// holds go.
    fn end_scope(&self) {
        self.lock()
            .instances
            .retain(|_, instance| instance.loading.is_some() || instance.kept.is_some() || instance.held.strong_count() > 0);
    }
}

/// The tag instance table. Cloning shares it.
#[derive(Clone)]
pub struct TagInstances(Arc<Shared>);

/// One load: every tag read in it is read and parsed once, pinned until the
/// scope's last clone drops, and checked against its file once. Clone it to
/// other threads working for the same load.
#[derive(Clone)]
pub struct LoadScope(Arc<ScopeState>);

struct ScopeState {
    instances: Arc<Shared>,
    generation: u64,
    pins: Mutex<Vec<Arc<TagFile>>>,
    /// The loads read in this scope that parsed, and that were answered with
    /// a kept tag ([`LoadScope::stats`]).
    parsed: AtomicU64,
    shared: AtomicU64,
}

impl Drop for ScopeState {
    fn drop(&mut self) {
        self.pins.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        self.instances.end_scope();
    }
}

impl LoadScope {
    fn pin(&self, tag: &Arc<TagFile>) {
        self.0.pins.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(Arc::clone(tag));
    }

    fn generation(&self) -> u64 {
        self.0.generation
    }

    /// The loads read in this scope so far: `(parsed, shared)`, as
    /// [`TagInstancesStats`] counts them for the whole table, but only this
    /// scope's (a measurement other readers of the table cannot move).
    pub fn stats(&self) -> (u64, u64) {
        (self.0.parsed.load(Ordering::Relaxed), self.0.shared.load(Ordering::Relaxed))
    }
}

/// What the table has for an instance now.
enum Found {
    Tag(Arc<TagFile>),
    Failed(KeptFailure),
    Waiting(Slot),
    /// This reader reads: its instance is made.
    Start(Slot),
    Nothing,
}

impl Default for TagInstances {
    fn default() -> Self {
        Self::new(TagInstancesPolicy::default())
    }
}

impl TagInstances {
    /// An empty table keeping what `policy` allows.
    pub fn new(policy: TagInstancesPolicy) -> Self {
        Self(Arc::new(Shared {
            table: Mutex::default(),
            policy,
            generation: AtomicU64::new(1),
            enabled: AtomicBool::new(true),
            parsed: AtomicU64::new(0),
            shared: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            loaders: RwLock::default(),
            observers: RwLock::default(),
        }))
    }

    /// The policy the table keeps by.
    pub fn policy(&self) -> TagInstancesPolicy {
        self.0.policy
    }

    /// A new load scope ([`LoadScope`]).
    pub fn load_scope(&self) -> LoadScope {
        let generation = self.0.generation.fetch_add(1, Ordering::Relaxed) + 1;
        LoadScope(Arc::new(ScopeState { instances: Arc::clone(&self.0), generation, pins: Mutex::default(), parsed: AtomicU64::new(0), shared: AtomicU64::new(0) }))
    }

    /// Install `loader` at `priority` (`tag_groups_register_instance_loader`,
    /// `0x140A091B0`): asked before every lower priority and before the
    /// table. Loaders of equal priority are asked in the order registered.
    pub fn register_instance_loader(&self, priority: i32, loader: Arc<dyn TagInstanceLoader>) {
        let mut loaders = self.0.loaders.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let at = loaders.partition_point(|(existing, _)| *existing >= priority);
        loaders.insert(at, (priority, loader));
    }

    /// Tell `observer` about every load from now on.
    pub fn register_observer(&self, observer: Arc<dyn TagGroupsObserver>) {
        self.0.observers.write().unwrap_or_else(std::sync::PoisonError::into_inner).push(observer);
    }

    /// Keep tags (on by default). Off, every load parses its file, and what
    /// is kept goes (tests compare the two).
    pub fn set_enabled(&self, enabled: bool) {
        self.0.enabled.store(enabled, Ordering::Relaxed);
        if !enabled {
            *self.0.lock() = Table::default();
        }
    }

    /// What the table has done so far.
    pub fn stats(&self) -> TagInstancesStats {
        let table = self.0.lock();
        TagInstancesStats {
            parsed: self.0.parsed.load(Ordering::Relaxed),
            shared: self.0.shared.load(Ordering::Relaxed),
            stale: self.0.stale.load(Ordering::Relaxed),
            kept: table.instances.values().filter(|instance| instance.kept.is_some()).count(),
            kept_bytes: table.kept_bytes,
        }
    }

    /// The tag `tag` of `backend` (`tag_load_tracked`): a registered loader's
    /// answer, else the kept instance while its file is unchanged, else read
    /// through the backend and kept as the module's rules say. `scope` is the
    /// load this is part of, if any. With [`LoadTagFlags::FOR_EDITOR`] the
    /// caller will take its own copy: a kept tag is handed over (cheaper to
    /// copy than to parse), but a fresh read is not kept.
    pub fn tag_load(
        &self,
        backend: &dyn TagFilesBackend,
        tag: &TagFileName,
        flags: LoadTagFlags,
        scope: Option<&LoadScope>,
    ) -> Result<Arc<TagFile>, TagFilesError> {
        let path = backend.tag_file_path(tag);
        let loaders: Vec<Arc<dyn TagInstanceLoader>> = self
            .0
            .loaders
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(_, loader)| Arc::clone(loader))
            .collect();
        let redirected = loaders
            .iter()
            .find_map(|loader| {
                loader
                    .load_tag_instance(backend, tag, path.as_deref(), flags)
                    .map(|answer| (loader.name(), answer.map(|loaded| loaded.tag)))
            });
        let (answered_by, result) = match redirected {
            Some((name, answer)) => (Some(name), answer),
            None => (None, self.load_kept(backend, tag, path.as_deref(), flags, scope)),
        };
        for observer in self.0.observers.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter() {
            observer.on_tag_get(backend, tag, path.as_deref(), answered_by);
        }
        result
    }

    /// Whether `tag` of `backend` is loaded and current (`tag_loaded`).
    pub fn tag_loaded(&self, backend: &dyn TagFilesBackend, tag: &TagFileName) -> bool {
        let key = InstanceKey::of(backend, tag);
        let table = self.0.lock();
        let Some(instance) = table.instances.get(&key) else {
            return false;
        };
        instance.held.strong_count() > 0 && !self.needs_reloading_instance(backend, tag, instance)
    }

    /// Drop the kept instance of `tag` (`tag_unload`); holders of it keep
    /// theirs, and the next load reads it again.
    pub fn tag_unload(&self, backend: &dyn TagFilesBackend, tag: &TagFileName) {
        let key = InstanceKey::of(backend, tag);
        let mut table = self.0.lock();
        if let Some(instance) = table.instances.remove(&key)
            && let Some((_, bytes)) = instance.kept
        {
            table.kept_bytes -= bytes;
            table.kept_order.remove(&instance.used);
        }
    }

    /// Whether `tag`'s file has changed since its kept instance was read
    /// (`_tag_instance_needs_reloading_bit`); `false` when nothing is kept.
    pub fn needs_reloading(&self, backend: &dyn TagFilesBackend, tag: &TagFileName) -> bool {
        let key = InstanceKey::of(backend, tag);
        let table = self.0.lock();
        table.instances.get(&key).is_some_and(|instance| self.needs_reloading_instance(backend, tag, instance))
    }

    fn needs_reloading_instance(&self, backend: &dyn TagFilesBackend, tag: &TagFileName, instance: &Instance) -> bool {
        match (&instance.stamp, backend.tag_file_path(tag)) {
            (Some(stamp), Some(path)) => stamp.check(&path) != TagFileCheck::Same,
            _ => true,
        }
    }

    /// Forget whatever is kept for the files at `paths` of `backend`: a host
    /// that watches the folder says what changed, so the next load reads them
    /// again without waiting for a stamp check (faux `sync_get_difference_iterator`).
    pub fn mark_changed(&self, backend: &dyn TagFilesBackend, paths: &[&Path]) {
        for path in paths {
            if let Some(tag) = backend.tag_file_name_from_path(path) {
                self.tag_unload(backend, &tag);
            }
        }
    }

    /// The table's own answer: kept, or read through the backend and kept.
    fn load_kept(
        &self,
        backend: &dyn TagFilesBackend,
        tag: &TagFileName,
        path: Option<&Path>,
        flags: LoadTagFlags,
        scope: Option<&LoadScope>,
    ) -> Result<Arc<TagFile>, TagFilesError> {
        let shared = &*self.0;
        let count_shared = || {
            shared.shared.fetch_add(1, Ordering::Relaxed);
            if let Some(scope) = scope {
                scope.0.shared.fetch_add(1, Ordering::Relaxed);
            }
        };
        let fresh = || -> Result<Arc<TagFile>, TagFilesError> {
            shared.parsed.fetch_add(1, Ordering::Relaxed);
            if let Some(scope) = scope {
                scope.0.parsed.fetch_add(1, Ordering::Relaxed);
            }
            backend.load_from_backend(tag)
        };
        // A store that cannot stamp its tags has nothing to keep them by.
        let Some(path) = path.filter(|_| shared.enabled.load(Ordering::Relaxed)) else {
            return fresh();
        };
        let own = flags.contains(LoadTagFlags::FOR_EDITOR);
        let generation = scope.map_or(0, LoadScope::generation);
        let key = InstanceKey::of(backend, tag);
        let found = {
            let mut table = shared.lock();
            table.clock += 1;
            let clock = table.clock;
            let Table { instances, kept_order, .. } = &mut *table;
            let found = match instances.get_mut(&key) {
                None => Found::Nothing,
                Some(instance) => {
                    let checked_now = generation != 0 && instance.checked == generation;
                    if let Some(slot) = &instance.loading {
                        Found::Waiting(Arc::clone(slot))
                    } else if let Some(why) = instance.failed.as_ref().filter(|_| checked_now) {
                        Found::Failed(why.clone())
                    } else if let Some(kept) = instance.held.upgrade() {
                        if checked_now || instance.stamp.as_ref().is_some_and(|stamp| stamp.check(path) == TagFileCheck::Same) {
                            instance.checked = instance.checked.max(generation);
                            let was = std::mem::replace(&mut instance.used, clock);
                            if instance.kept.is_some() {
                                kept_order.remove(&was);
                                kept_order.insert(clock, key.clone());
                            }
                            Found::Tag(kept)
                        } else {
                            shared.stale.fetch_add(1, Ordering::Relaxed);
                            Found::Nothing
                        }
                    } else {
                        Found::Nothing
                    }
                }
            };
            // A load to make is entered under the same lock as the lookup, so
            // two readers missing at once cannot both read (the second waits).
            match found {
                Found::Nothing if !own => {
                    let slot: Slot = Arc::default();
                    table.clock += 1;
                    let used = table.clock;
                    if let Some(gone) = table.instances.remove(&key)
                        && let Some((_, bytes)) = gone.kept
                    {
                        table.kept_bytes -= bytes;
                        table.kept_order.remove(&gone.used);
                    }
                    let instance = Instance {
                        loading: Some(Arc::clone(&slot)),
                        failed: None,
                        stamp: None,
                        checked: generation,
                        held: Weak::new(),
                        kept: None,
                        used,
                    };
                    table.instances.insert(key.clone(), instance);
                    Found::Start(slot)
                }
                found => found,
            }
        };
        let loaded = match found {
            Found::Tag(kept) => {
                count_shared();
                Ok(kept)
            }
            Found::Failed(why) => Err(why.error()),
            Found::Waiting(slot) => {
                // Blocks until the reader under way has set it. Not
                // `get_or_init`: a waiter that came between the instance and
                // the reader's own start would set it first (an "abandoned"
                // read that failed the reader too).
                let loaded = slot.wait().clone();
                if loaded.is_ok() {
                    count_shared();
                }
                loaded.map_err(|why| why.error())
            }
            Found::Nothing => {
                // A reader of its own copy outside a scope takes the parse as
                // it is: kept, it would have to be copied for the reader.
                return fresh();
            }
            Found::Start(slot) => {
                // Stamped before the read: a change while reading reads again
                // later.
                let stamp = backend.tag_file_stamp(tag);
                let file_bytes = std::fs::metadata(path).map_or(0, |m| m.len());
                // A panic in the parse sets the slot to a failure, so no
                // waiter is left waiting, then goes on up as before.
                let mut panicked = None;
                let mut first_error = None;
                let loaded = slot
                    .get_or_init(|| match std::panic::catch_unwind(std::panic::AssertUnwindSafe(fresh)) {
                        Ok(Ok(tag)) => Ok(tag),
                        Ok(Err(error)) => {
                            let kept = KeptFailure::of(&error);
                            first_error = Some(error);
                            Err(kept)
                        }
                        Err(payload) => {
                            panicked = Some(payload);
                            Err(KeptFailure { not_found: false, message: "the tag's parse panicked".to_owned() })
                        }
                    })
                    .clone();
                self.settle(&key, &slot, &loaded, stamp, file_bytes);
                if let Some(payload) = panicked {
                    std::panic::resume_unwind(payload);
                }
                if let Ok(kept) = &loaded {
                    for observer in shared.observers.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter() {
                        observer.on_tag_loaded(backend, tag, kept);
                    }
                }
                // The reader that read gets the error whole; later ones its text.
                loaded.map_err(|why| first_error.unwrap_or_else(|| why.error()))
            }
        };
        let kept = loaded?;
        if let Some(scope) = scope {
            scope.pin(&kept);
        }
        Ok(kept)
    }

    /// After a load: hold the tag weakly, keep a small one under the budget,
    /// and let the load's slot go.
    fn settle(
        &self,
        key: &InstanceKey,
        slot: &Slot,
        loaded: &Result<Arc<TagFile>, KeptFailure>,
        stamp: Option<TagFileStamp>,
        file_bytes: u64,
    ) {
        let policy = self.0.policy;
        let mut table = self.0.lock();
        let Some(instance) = table
            .instances
            .get_mut(key)
            .filter(|instance| instance.loading.as_ref().is_some_and(|own| Arc::ptr_eq(own, slot)))
        else {
            return;
        };
        instance.loading = None;
        let tag = match loaded {
            Ok(tag) => tag,
            Err(why) => {
                instance.failed = Some(why.clone());
                return;
            }
        };
        instance.stamp = stamp;
        instance.held = Arc::downgrade(tag);
        if file_bytes >= policy.kept_file_bytes {
            return;
        }
        // Estimated, not walked (a walk of every kept tag cost as much as a
        // copy): a parsed tag runs to about twice its file.
        let bytes = file_bytes.saturating_mul(2).max(4096);
        instance.kept = Some((Arc::clone(tag), bytes));
        let used = instance.used;
        table.kept_bytes += bytes;
        table.kept_order.insert(used, key.clone());
        while table.kept_bytes > policy.kept_bytes {
            let Some((_, oldest)) = table.kept_order.pop_first() else { break };
            if let Some((_, bytes)) = table.instances.get_mut(&oldest).and_then(|instance| instance.kept.take()) {
                table.kept_bytes -= bytes;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::GameId;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    /// A folder of files, each "parsed" as an empty sound mix, counting the
    /// parses; `stamps: false` is a store that cannot stamp its tags.
    struct Folder {
        root: crate::test_kits::TempDir,
        parses: AtomicUsize,
        stamps: bool,
    }

    impl Folder {
        fn new(name: &str, stamps: bool) -> Self {
            Self { root: crate::test_kits::TempDir::new(name), parses: AtomicUsize::new(0), stamps }
        }

        fn file(&self, tag: &TagFileName) -> PathBuf {
            crate::paths::resolve_tag_path(&self.root, &tag.name.to_ascii_lowercase(), &tag.group_name)
        }

        fn write(&self, name: &str, bytes: &[u8]) {
            let file = self.file(&mix(name));
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, bytes).unwrap();
        }
    }

    fn mix(name: &str) -> TagFileName {
        TagFileName::new(u32::from_be_bytes(*b"snmx"), "sound_mix", name)
    }

    impl TagFilesBackend for Folder {
        fn game(&self) -> Option<GameId> {
            Some(GameId::Halo3)
        }
        fn root_directory_path(&self) -> &Path {
            &self.root
        }
        fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
            self.parses.fetch_add(1, Ordering::Relaxed);
            std::fs::read(self.file(tag)).map_err(|error| TagFilesError::NotFound(error.into()))?;
            Ok(Arc::new(TagFile::new(crate::test_kits::definition("halo3_mcc/sound_mix.json")).unwrap()))
        }
        fn tag_file_exists(&self, tag: &TagFileName) -> bool {
            self.file(tag).is_file()
        }
        fn tag_file_read_only(&self, _: &TagFileName) -> bool {
            false
        }
        fn tag_file_stamp(&self, tag: &TagFileName) -> Option<TagFileStamp> {
            if self.stamps { TagFileStamp::of_file(&self.file(tag)).ok() } else { None }
        }
        fn tag_file_path(&self, tag: &TagFileName) -> Option<PathBuf> {
            self.stamps.then(|| self.file(tag))
        }
        fn tag_file_name_from_path(&self, path: &Path) -> Option<TagFileName> {
            let relative = path.strip_prefix(&*self.root).ok()?;
            Some(mix(&crate::paths::relative_tag_path(&relative.with_extension(""))))
        }
    }

    fn definitions_present() -> bool {
        crate::test_kits::definition("halo3_mcc/sound_mix.json").is_file()
    }

    /// One parse for a name asked in any letter case, inside a scope and
    /// out; four threads at once share one read; the control: with keeping
    /// off, each load parses.
    #[test]
    fn a_tag_is_parsed_once_whatever_its_names_case() {
        if !definitions_present() {
            return;
        }
        let folder = Folder::new("instances-case", true);
        folder.write("sound\\mixes\\a", b"one");
        let table = TagInstances::default();
        let scope = table.load_scope();
        let a = table.tag_load(&folder, &mix("sound\\mixes\\a"), LoadTagFlags::NONE, Some(&scope)).unwrap();
        let b = table.tag_load(&folder, &mix("Sound/Mixes/A"), LoadTagFlags::NONE, Some(&scope)).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        let threads: Vec<Arc<TagFile>> = std::thread::scope(|threads| {
            let handles: Vec<_> = (0..4)
                .map(|_| threads.spawn(|| table.tag_load(&folder, &mix("SOUND\\mixes\\a"), LoadTagFlags::NONE, Some(&scope)).unwrap()))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(threads.iter().all(|tag| Arc::ptr_eq(tag, &a)));
        assert_eq!(folder.parses.load(Ordering::Relaxed), 1);
        drop(scope);
        assert!(Arc::ptr_eq(&a, &table.tag_load(&folder, &mix("sound\\mixes\\a"), LoadTagFlags::NONE, None).unwrap()), "kept outside the scope");
        table.set_enabled(false);
        let c = table.tag_load(&folder, &mix("sound\\mixes\\a"), LoadTagFlags::NONE, None).unwrap();
        assert!(!Arc::ptr_eq(&a, &c), "control: off, each load parses");
        assert_eq!(folder.parses.load(Ordering::Relaxed), 2);
    }

    /// A store that cannot stamp its tags keeps nothing.
    #[test]
    fn a_store_without_stamps_reads_afresh() {
        if !definitions_present() {
            return;
        }
        let folder = Folder::new("instances-unstamped", false);
        folder.write("a", b"one");
        let table = TagInstances::default();
        let scope = table.load_scope();
        let a = table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, Some(&scope)).unwrap();
        let b = table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, Some(&scope)).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(folder.parses.load(Ordering::Relaxed), 2);
    }

    /// A changed file is read again; a failure stands for its scope only;
    /// `mark_changed` forgets a kept tag.
    #[test]
    fn a_changed_file_reloads_and_a_failure_lasts_one_scope() {
        if !definitions_present() {
            return;
        }
        let folder = Folder::new("instances-changed", true);
        folder.write("a", b"one");
        let table = TagInstances::default();
        let first = table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, None).unwrap();
        assert!(table.tag_loaded(&folder, &mix("a")));
        assert!(!table.needs_reloading(&folder, &mix("a")));
        folder.write("a", b"three");
        assert!(table.needs_reloading(&folder, &mix("a")));
        let changed = table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, None).unwrap();
        assert!(!Arc::ptr_eq(&first, &changed));
        assert_eq!(table.stats().stale, 1);
        table.mark_changed(&folder, &[&folder.file(&mix("a"))]);
        let again = table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, None).unwrap();
        assert!(!Arc::ptr_eq(&changed, &again), "marked changed: read again");

        let scope = table.load_scope();
        let missing = table.tag_load(&folder, &mix("b"), LoadTagFlags::NONE, Some(&scope));
        assert!(matches!(missing, Err(TagFilesError::NotFound(_))));
        folder.write("b", b"two");
        assert!(table.tag_load(&folder, &mix("b"), LoadTagFlags::NONE, Some(&scope)).is_err(), "the failure stands for its scope");
        drop(scope);
        assert!(table.tag_load(&folder, &mix("b"), LoadTagFlags::NONE, None).is_ok(), "the next load reads it");
    }

    /// A reader of its own copy outside a scope adds nothing to the table.
    #[test]
    fn an_own_copy_outside_a_scope_is_not_kept() {
        if !definitions_present() {
            return;
        }
        let folder = Folder::new("instances-own", true);
        folder.write("a", b"one");
        let table = TagInstances::default();
        table.tag_load(&folder, &mix("a"), LoadTagFlags::FOR_EDITOR, None).unwrap();
        assert!(!table.tag_loaded(&folder, &mix("a")));
        let shared = table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, None).unwrap();
        let own = table.tag_load(&folder, &mix("a"), LoadTagFlags::FOR_EDITOR, None).unwrap();
        assert!(Arc::ptr_eq(&shared, &own), "a kept tag is handed over for the caller to copy");
    }

    /// The highest-priority loader that answers wins, ahead of the table;
    /// observers hear every load and who answered it.
    #[test]
    fn loaders_answer_by_priority_and_observers_hear_who() {
        if !definitions_present() {
            return;
        }
        struct Fixed(&'static str, Arc<TagFile>, &'static str);
        impl TagInstanceLoader for Fixed {
            fn name(&self) -> &'static str {
                self.0
            }
            fn load_tag_instance(
                &self,
                _: &dyn TagFilesBackend,
                tag: &TagFileName,
                _: Option<&Path>,
                _: LoadTagFlags,
            ) -> Option<Result<super::super::tag_group_loading_interceptor::LoadedInstance, TagFilesError>> {
                (tag.name == self.2).then(|| {
                    Ok(super::super::tag_group_loading_interceptor::LoadedInstance { tag: Arc::clone(&self.1), read_only: false, stamp: None })
                })
            }
        }
        #[derive(Default)]
        struct Heard(Mutex<Vec<(String, Option<String>)>>);
        impl TagGroupsObserver for Heard {
            fn on_tag_get(&self, _: &dyn TagFilesBackend, tag: &TagFileName, _: Option<&Path>, answered_by: Option<&str>) {
                self.0.lock().unwrap().push((tag.name.clone(), answered_by.map(str::to_owned)));
            }
        }
        let folder = Folder::new("instances-loaders", true);
        folder.write("a", b"one");
        folder.write("b", b"two");
        let table = TagInstances::default();
        let low = Arc::new(TagFile::new(crate::test_kits::definition("halo3_mcc/sound_mix.json")).unwrap());
        let high = Arc::new(TagFile::new(crate::test_kits::definition("halo3_mcc/sound_mix.json")).unwrap());
        table.register_instance_loader(1, Arc::new(Fixed("low", Arc::clone(&low), "a")));
        table.register_instance_loader(9, Arc::new(Fixed("high", Arc::clone(&high), "a")));
        let heard = Arc::new(Heard::default());
        table.register_observer(heard.clone());
        assert!(Arc::ptr_eq(&table.tag_load(&folder, &mix("a"), LoadTagFlags::NONE, None).unwrap(), &high));
        table.tag_load(&folder, &mix("b"), LoadTagFlags::NONE, None).unwrap();
        assert_eq!(folder.parses.load(Ordering::Relaxed), 1, "only the unanswered tag is read");
        assert_eq!(
            *heard.0.lock().unwrap(),
            [("a".to_owned(), Some("high".to_owned())), ("b".to_owned(), None)]
        );
    }
}
