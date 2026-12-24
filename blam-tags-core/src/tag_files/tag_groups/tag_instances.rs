//! The raw tags of the process: one table of parsed tags, the documents open
//! in an editor, and what one job sees of both.
//!
//! The games' tools load each tag once and hand every reference to it the one
//! instance: `tag_load_tracked` (reach-tool_faux, Reach tool `0x140A0BB60`; the
//! same in the Halo 3 and Halo 4 MCC tools) looks the name up
//! (`find_tag_instance_verbose`) before reading, and a changed file sets
//! `_tag_instance_needs_reloading_bit` (`tag_groups_internal.h:81`) so it is
//! read again before its next use. An instance is `s_tag_instance_datum`
//! (`tag_groups_internal.h:110`), named by group and name.
//!
//! - [`TagInstances`]: the table. Everything somebody holds is found again
//!   through a weak entry; recently used tags are held strongly, up to a
//!   number of counted bytes.
//! - [`OpenTags`]: the open documents, edits and all.
//! - [`TagStore`]: one kit: a backend, the table and the open documents.
//! - [`TagView`]: one job on a store. It sees each tag at one version, from
//!   its first question to its end, and records what it read.
//! - [`TagReadList`]: that record, which says later whether a change concerns
//!   its holder.
//!
//! What is here is raw, as the files have it: the tools' load asks for an
//! instance with `_load_tag_dont_postprocess_bit` set (`tag_groups.cpp:2686`)
//! and postprocesses afterwards (`:2709`). The finished forms are blam-sim's.
//!
//! No lock is held while a disk is asked, a tag is parsed or counted, or a tag
//! is freed: every tag that leaves the table is dropped after the lock.

use std::collections::btree_map;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock, Weak};
use std::time::Duration;

use crate::game::GameId;
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_change::TagChange;
use crate::tag_files::tag_files_sync::TagFileStamp;
use crate::tag_files::tag_key::{StoreId, TagHandle, TagKey, TagVersion};
use crate::tag_files::tag_load_error::{TagLoadError, file_text};
use crate::tag_files::{TagFileName, TagFilesBackend, TagFilesError};

/// The bytes of files that may be parsed at the same time. A parsed tag is a
/// multiple of its file, and a level names several of a few hundred megabytes.
const PARSED_AT_ONCE: u64 = 256 << 20;

/// What the parse of a package's tag counts as: a package does not say how
/// large a tag is before it is read.
const PACKED_TAG: u64 = 16 << 20;

/// How often a waiting thread looks whether its job was cancelled.
const CANCEL_CHECK: Duration = Duration::from_millis(10);

/// How often a file that changes while it is read is read again.
const READS_OF_A_CHANGING_FILE: u32 = 3;

/// A debug build names a tag of more bytes than this that one job parsed more
/// than once.
const WORTH_KEEPING: u64 = 8 << 20;

/// What a mutex holds. Nothing here is left half changed by a panic, so a
/// poisoned lock is as good as any.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Waits on `condition`, in short steps when there is somebody to cancel.
fn wait<'a, T>(condition: &Condvar, guard: MutexGuard<'a, T>, cancelled: Option<&AtomicBool>) -> MutexGuard<'a, T> {
    match cancelled {
        Some(_) => condition.wait_timeout(guard, CANCEL_CHECK).unwrap_or_else(PoisonError::into_inner).0,
        None => condition.wait(guard).unwrap_or_else(PoisonError::into_inner),
    }
}

fn is_set(cancelled: Option<&AtomicBool>) -> bool {
    cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

//================================================================================
// The table
//================================================================================

/// How much the table keeps: a policy the host sets (it knows the machine's
/// memory).
#[derive(Clone, Copy, Debug)]
pub struct TagInstancesPolicy {
    /// Raw bytes kept after the last user let go, counted, not estimated. A
    /// tag larger than an eighth of it is never kept.
    pub kept_bytes: usize,
}

/// What the table has done and holds (tests and measurements).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TagInstancesStats {
    /// Loads that parsed a tag.
    pub parsed: u64,
    /// Loads answered with a tag that was there, or that another thread was
    /// parsing.
    pub shared: u64,
    /// Tags found changed and parsed again.
    pub stale: u64,
    /// The tags held strongly now, and their counted bytes.
    pub kept: usize,
    pub kept_bytes: usize,
}

/// The process's one table of raw tags: weak entries for everything somebody
/// holds, a budget of recently used ones held strongly.
///
/// Any number of threads; two that ask for one tag parse it once; a panic
/// inside a parse becomes a [`TagLoadError::Unreadable`]. At most 256 MB of
/// files are parsed at the same time: a parse that does not fit waits, in the
/// order of asking, and a file larger than that until it is alone. Only
/// running parses wait or are waited for, and a parse asks for no other tag.
#[derive(Clone)]
pub struct TagInstances(Arc<Instances>);

struct Instances {
    policy: TagInstancesPolicy,
    table: Mutex<Table>,
    gate: ParseGate,
}

#[derive(Default)]
struct Table {
    instances: HashMap<TagKey, Instance>,
    /// The tags held strongly by their last use, oldest first.
    kept: BTreeMap<u64, TagKey>,
    kept_bytes: usize,
    /// Counts uses.
    clock: u64,
    /// The number of instances at which the dead ones are cleared out.
    clear_at: usize,
    parsed: u64,
    shared: u64,
    stale: u64,
}

#[derive(Default)]
struct Instance {
    /// The parse under way.
    running: Option<Arc<Parse>>,
    /// Counts [`TagInstances::mark_changed`]: a parse during which it moved
    /// may have read the older file.
    marks: u64,
    held: Option<Held>,
}

struct Held {
    tag: Weak<TagFile>,
    version: TagVersion,
    /// The tag's counted bytes, once somebody counted.
    bytes: Option<usize>,
    /// The tag itself while the budget holds it, and its place in
    /// [`Table::kept`].
    kept: Option<(u64, Arc<TagFile>)>,
    /// The file was said to have changed, so its size and time are not to be
    /// trusted: a copy can keep both.
    doubted: bool,
}

/// One question to the table.
struct Ask<'a> {
    backend: &'a dyn TagFilesBackend,
    tag: &'a TagFileName,
    key: &'a TagKey,
    /// The one version that answers it.
    expected: Option<&'a TagVersion>,
    /// Whether the tag counts as used, and is kept.
    keep: bool,
    cancelled: Option<&'a AtomicBool>,
}

/// What a question got, and of which version it is.
struct Fetched {
    tag: Arc<TagFile>,
    version: TagVersion,
    /// Whether this question parsed the tag.
    parsed: bool,
}

/// Why there is no tag, and the version of which that is true: `None` when
/// the question was not settled at all.
#[derive(Clone)]
struct Missed {
    error: TagLoadError,
    version: Option<TagVersion>,
}

impl Missed {
    fn cancelled() -> Self {
        Self { error: TagLoadError::Cancelled, version: None }
    }

    fn changed(tag: &TagFileName) -> Self {
        Self { error: TagLoadError::changed(tag), version: None }
    }

    /// A file somebody writes again and again.
    fn being_written(tag: &TagFileName, version: TagVersion) -> Self {
        let error = TagLoadError::Unreadable { file: file_text(tag), why: "the file is being written".into() };
        Self { error, version: Some(version) }
    }
}

/// What the table says to a question.
enum Found {
    /// The tag. `unkept`: it was asked for to be kept, and is not held
    /// strongly.
    Here { tag: Arc<TagFile>, version: TagVersion, unkept: bool },
    /// Another thread is parsing it.
    Running(Arc<Parse>),
    /// The asker parses it.
    Asker(AskersTurn),
}

/// What the thread that parses a tag is told.
struct AskersTurn {
    parse: Arc<Parse>,
    marks: u64,
    /// Whether somebody held the tag in another state.
    was_held: bool,
    /// The tag as it was read of a loose file before.
    before: Option<(Arc<TagFile>, TagFileStamp)>,
}

impl TagInstances {
    pub fn new(policy: TagInstancesPolicy) -> Self {
        Self(Arc::new(Instances { policy, table: Mutex::default(), gate: ParseGate::default() }))
    }

    /// The tag as the backend has it now. Open documents are not looked at:
    /// that is [`TagView::load`].
    pub fn load(&self, backend: &dyn TagFilesBackend, tag: &TagFileName) -> Result<TagHandle, TagLoadError> {
        if tag.name.is_empty() {
            return Err(TagLoadError::NoReference);
        }
        let key = TagKey::of(backend.store_id(), tag);
        let ask = Ask { backend, tag, key: &key, expected: None, keep: true, cancelled: None };
        match self.0.fetch(&ask) {
            Ok(Fetched { tag, version, .. }) => Ok(TagHandle { tag, key, version }),
            Err(missed) => Err(missed.error),
        }
    }

    /// Puts an already parsed tag in (a document just opened, or just saved),
    /// so nobody parses it again. Only a tag that equals its file or package
    /// member: a document with unsaved changes belongs in [`OpenTags`].
    ///
    /// The document may go on holding the same `Arc`: whoever edits it writes
    /// through [`Arc::make_mut`], which leaves this one as it is.
    pub fn offer(&self, handle: &TagHandle) {
        let stored = match handle.version {
            TagVersion::File(_) | TagVersion::Packed(_) => handle.version.is_known(),
            TagVersion::Document { .. } | TagVersion::Missing => false,
        };
        if !stored {
            return;
        }
        let held = Held::new(&handle.tag, handle.version.clone(), Some(counted_bytes(&handle.tag)));
        let freed = lock(&self.0.table).hold(&handle.key, held, Some(&handle.tag), self.0.policy);
        drop(freed);
    }

    /// Files were written, renamed or deleted (a save, an import, the folder
    /// watch): the next question asks the disk again, and does not go by the
    /// file's size and time. Paths outside the backend's root are ignored.
    /// Never blocks on a parse.
    pub fn mark_changed(&self, backend: &dyn TagFilesBackend, paths: &[&Path]) {
        let store = backend.store_id();
        let keys: Vec<TagKey> = paths
            .iter()
            .filter_map(|path| backend.tag_file_name_from_path(path))
            .map(|tag| TagKey::of(store, &tag))
            .collect();
        let mut table = lock(&self.0.table);
        for key in &keys {
            if let Some(instance) = table.instances.get_mut(key) {
                instance.marks += 1;
                if let Some(held) = &mut instance.held {
                    held.doubted = true;
                }
            }
        }
    }

    /// Give kept bytes back until at most `bytes` are held (a failed
    /// allocation, a closed kit: 0).
    pub fn trim(&self, bytes: usize) {
        let freed = lock(&self.0.table).evict(bytes);
        drop(freed);
        lock(&self.0.table).prune_dead();
    }

    /// Detach only this store's strong cache references. A caller closing a
    /// kit can destroy its trees alongside the catalog on a worker. Retain
    /// weak identity and any in-flight parse for readers still using it.
    pub fn take_store(&self, store: StoreId) -> Vec<Arc<TagFile>> {
        let mut table = lock(&self.0.table);
        let Table { instances, kept, kept_bytes, .. } = &mut *table;
        let mut retired = Vec::new();
        kept.retain(|_, key| {
            if key.store != store {
                return true;
            }
            if let Some(held) = instances.get_mut(key).and_then(|instance| instance.held.as_mut())
                && let Some((_, tag)) = held.kept.take()
            {
                *kept_bytes = kept_bytes.saturating_sub(held.bytes.unwrap_or(0));
                retired.push(tag);
            }
            false
        });
        retired
    }

    pub fn stats(&self) -> TagInstancesStats {
        let table = lock(&self.0.table);
        TagInstancesStats {
            parsed: table.parsed,
            shared: table.shared,
            stale: table.stale,
            kept: table.kept.len(),
            kept_bytes: table.kept_bytes,
        }
    }
}

/// The bytes a kept tag costs: its own, not the layout that every tag of its
/// group shares.
fn counted_bytes(tag: &TagFile) -> usize {
    let size = tag.heap_size();
    size.data + size.native
}

/// The bytes of the file that a parse of `version` reads.
fn file_bytes(version: &TagVersion) -> u64 {
    match version {
        TagVersion::File(stamp) => stamp.size(),
        TagVersion::Packed(_) => PACKED_TAG,
        TagVersion::Document { .. } | TagVersion::Missing => 0,
    }
}

impl Instances {
    /// The tag as the backend has it now, which must be the version the
    /// question expects.
    fn fetch(&self, ask: &Ask<'_>) -> Result<Fetched, Missed> {
        let mut reads = 0;
        loop {
            let now = self.version_asked_for(ask)?;
            let found = lock(&self.table).look(ask, &now);
            match found {
                Found::Here { tag, version, unkept } => {
                    if unkept {
                        self.keep(ask.key, &tag);
                    }
                    return Ok(Fetched { tag, version, parsed: false });
                }
                Found::Running(parse) => match parse.outcome(ask.cancelled) {
                    None => return Err(Missed::cancelled()),
                    Some(Outcome::Loaded { tag, version }) if !now.is_known() || now.same(&version) => {
                        lock(&self.table).shared += 1;
                        if ask.keep {
                            self.keep(ask.key, &tag);
                        }
                        return Ok(Fetched { tag, version, parsed: false });
                    }
                    Some(Outcome::Failed(missed)) if missed.version.as_ref().is_some_and(|of| of.same(&now)) => {
                        return Err(missed);
                    }
                    // Of another state of the file, or not finished: again.
                    Some(Outcome::Loaded { .. } | Outcome::Failed(_) | Outcome::GivenUp) => {}
                },
                Found::Asker(turn) => {
                    if let Some(settled) = self.parse(ask, now, turn, &mut reads) {
                        return settled;
                    }
                }
            }
        }
    }

    /// The asker's turn: reads the tag at `now` and tells every waiting
    /// thread. `None`: the file changed meanwhile, so ask again.
    fn parse(
        &self,
        ask: &Ask<'_>,
        now: TagVersion,
        turn: AskersTurn,
        reads: &mut u32,
    ) -> Option<Result<Fetched, Missed>> {
        let AskersTurn { parse, marks, was_held, before } = turn;
        // Whatever happens below, dropping this answers the others.
        let owed = Owed { instances: self, key: ask.key, parse };

        // A file that was touched, or written with the bytes it had (the echo
        // of a save): what was read of it still stands.
        if let (Some((tag, stamp)), TagVersion::File(file), Some(path)) =
            (before, &now, ask.backend.tag_file_path(ask.tag))
            && stamp.holds_bytes_of(&path)
        {
            let version = TagVersion::File(stamp.at_time_of(file));
            let tag = owed.loaded(ask, tag, &version, marks, None);
            return Some(Ok(Fetched { tag, version, parsed: false }));
        }

        let Some(pass) = self.gate.enter(file_bytes(&now), ask.cancelled) else {
            return Some(Err(Missed::cancelled()));
        };
        let checked = read_checked(ask);
        drop(pass);
        let missed = match checked {
            Ok(Checked { read, after })
                if (now.is_known() && !now.same(&after))
                    || (after.is_known()
                        && read.as_ref().is_ok_and(|(_, stamp)| {
                            stamp.is_some_and(|stamp| !TagVersion::File(stamp).same(&after))
                        })) =>
            {
                *reads += 1;
                return (*reads >= READS_OF_A_CHANGING_FILE).then(|| Err(Missed::being_written(ask.tag, after)));
            }
            Ok(Checked { read: Ok((tag, stamp)), .. }) => {
                let version = stamp.map_or(now, TagVersion::File);
                let tag = owed.loaded(ask, tag, &version, marks, Some(was_held));
                return Some(Ok(Fetched { tag, version, parsed: true }));
            }
            Ok(Checked { read: Err(error), .. }) => {
                Missed { error: TagLoadError::of_store(ask.tag, &error), version: Some(now) }
            }
            Err(error) => Missed { error, version: Some(now) },
        };
        owed.failed(&missed);
        Some(Err(missed))
    }

    /// The version the store gives now, if it answers the question and there
    /// is a tag.
    fn version_asked_for(&self, ask: &Ask<'_>) -> Result<TagVersion, Missed> {
        if is_set(ask.cancelled) {
            return Err(Missed::cancelled());
        }
        let now = ask.backend.tag_version(ask.tag);
        if ask.expected.is_some_and(|expected| !expected.same(&now)) {
            return Err(Missed::changed(ask.tag));
        }
        match now {
            TagVersion::Missing => {
                let freed = lock(&self.table).forget(ask.key);
                drop(freed);
                Err(Missed { error: TagLoadError::not_found(ask.tag), version: Some(TagVersion::Missing) })
            }
            TagVersion::File(_) | TagVersion::Packed(_) | TagVersion::Document { .. } => Ok(now),
        }
    }

    /// Holds `tag` strongly, if it is still the instance of `key` and not too
    /// large. It is counted once, outside the lock.
    fn keep(&self, key: &TagKey, tag: &Arc<TagFile>) {
        let counted = match lock(&self.table).instance_of(key, tag) {
            Some(held) if held.kept.is_none() => held.bytes,
            Some(_) | None => return,
        };
        if counted.is_some_and(|bytes| !self.policy.keeps(bytes)) {
            return;
        }
        let bytes = counted.unwrap_or_else(|| counted_bytes(tag));
        let freed = lock(&self.table).keep(key, tag, bytes, self.policy);
        drop(freed);
    }

    /// The tag at `version`, if somebody holds it. Asks no disk, and is not a
    /// use.
    fn held_at(&self, key: &TagKey, version: &TagVersion) -> Option<TagHandle> {
        let table = lock(&self.table);
        let held = table.instances.get(key)?.held.as_ref()?;
        if held.doubted || !held.version.same(version) {
            return None;
        }
        Some(TagHandle { tag: held.tag.upgrade()?, key: key.clone(), version: held.version.clone() })
    }
}

/// What a store read, and the version it gave after it.
struct Checked {
    read: Result<(Arc<TagFile>, Option<TagFileStamp>), TagFilesError>,
    after: TagVersion,
}

/// How large a parsed tag is, for the debug build's note of tags parsed
/// again: its file, or what was counted for a package's tag.
fn parsed_bytes(tag: &TagFile, version: &TagVersion) -> u64 {
    match version {
        TagVersion::File(stamp) => stamp.size(),
        TagVersion::Packed(_) if cfg!(debug_assertions) => counted_bytes(tag) as u64,
        TagVersion::Packed(_) | TagVersion::Document { .. } | TagVersion::Missing => 0,
    }
}

/// Reads the tag and asks for its version after that. A panic is the tag's
/// failure, not the job's.
fn read_checked(ask: &Ask<'_>) -> Result<Checked, TagLoadError> {
    catch_unwind(AssertUnwindSafe(|| {
        let read = ask.backend.load_stamped_from_backend(ask.tag);
        Checked { read, after: ask.backend.tag_version(ask.tag) }
    }))
    .map_err(|panic| TagLoadError::of_panic(ask.tag, &*panic))
}

impl Held {
    fn new(tag: &Arc<TagFile>, version: TagVersion, bytes: Option<usize>) -> Self {
        Self { tag: Arc::downgrade(tag), version, bytes, kept: None, doubted: false }
    }
}

/// What leaves the table goes back to the caller, who drops it after the
/// lock: freeing a tag of a few hundred megabytes takes long.
impl Table {
    /// The answer to a question about the tag at `now`; the asker's turn when
    /// nobody has the tag and nobody is parsing it.
    fn look(&mut self, ask: &Ask<'_>, now: &TagVersion) -> Found {
        self.clear_dead();
        let Table { instances, kept, clock, shared, .. } = self;
        let instance = instances.entry(ask.key.clone()).or_default();
        if let Some(held) = &mut instance.held
            && !held.doubted
            && held.version.same(now)
            && let Some(tag) = held.tag.upgrade()
        {
            *shared += 1;
            if ask.keep
                && let Some((used, _)) = &mut held.kept
                && let Some(key) = kept.remove(&*used)
            {
                *clock += 1;
                *used = *clock;
                kept.insert(*clock, key);
            }
            return Found::Here { tag, version: held.version.clone(), unkept: ask.keep && held.kept.is_none() };
        }
        if let Some(running) = &instance.running {
            return Found::Running(Arc::clone(running));
        }
        let parse = Arc::new(Parse::default());
        instance.running = Some(Arc::clone(&parse));
        let held = instance.held.as_ref();
        Found::Asker(AskersTurn {
            parse,
            marks: instance.marks,
            was_held: held.is_some_and(|held| held.tag.strong_count() > 0),
            before: held.and_then(|held| match &held.version {
                TagVersion::File(stamp) => Some((held.tag.upgrade()?, *stamp)),
                TagVersion::Packed(_) | TagVersion::Document { .. } | TagVersion::Missing => None,
            }),
        })
    }

    /// `held` in place of what the table has of the tag; strongly, if `keep`
    /// names it and it is not too large.
    fn hold(
        &mut self,
        key: &TagKey,
        held: Held,
        keep: Option<&Arc<TagFile>>,
        policy: TagInstancesPolicy,
    ) -> Vec<Arc<TagFile>> {
        let mut freed: Vec<_> = self.forget(key).into_iter().collect();
        let bytes = held.bytes;
        self.instances.entry(key.clone()).or_default().held = Some(held);
        if let (Some(tag), Some(bytes)) = (keep, bytes) {
            freed.extend(self.keep(key, tag, bytes, policy));
        }
        freed
    }

    /// Holds `tag` strongly as the last used one, if it is the instance of
    /// `key` and not too large.
    fn keep(
        &mut self,
        key: &TagKey,
        tag: &Arc<TagFile>,
        bytes: usize,
        policy: TagInstancesPolicy,
    ) -> Vec<Arc<TagFile>> {
        let used = self.clock + 1;
        let Some(held) = self.instance_of(key, tag) else {
            return Vec::new();
        };
        if held.kept.is_some() {
            return Vec::new();
        }
        held.bytes = Some(bytes);
        if !policy.keeps(bytes) {
            return Vec::new();
        }
        held.kept = Some((used, Arc::clone(tag)));
        self.clock = used;
        self.kept.insert(self.clock, key.clone());
        self.kept_bytes += bytes;
        self.evict(policy.kept_bytes)
    }

    /// What the table has of `key`, if that is `tag`.
    fn instance_of(&mut self, key: &TagKey, tag: &Arc<TagFile>) -> Option<&mut Held> {
        let held = self.instances.get_mut(key)?.held.as_mut()?;
        std::ptr::eq(held.tag.as_ptr(), Arc::as_ptr(tag)).then_some(held)
    }

    /// Lets go of the tags used longest ago until at most `bytes` are held.
    fn evict(&mut self, bytes: usize) -> Vec<Arc<TagFile>> {
        let mut freed = Vec::new();
        while self.kept_bytes > bytes {
            let Some((_, key)) = self.kept.pop_first() else {
                self.kept_bytes = 0;
                break;
            };
            if let Some(held) = self.instances.get_mut(&key).and_then(|instance| instance.held.as_mut())
                && let Some((_, tag)) = held.kept.take()
            {
                self.kept_bytes = self.kept_bytes.saturating_sub(held.bytes.unwrap_or(0));
                freed.push(tag);
            }
        }
        freed
    }

    /// Takes a parse out that is over.
    fn end_parse(&mut self, key: &TagKey, parse: &Arc<Parse>) {
        if let Some(instance) = self.instances.get_mut(key)
            && instance.running.as_ref().is_some_and(|running| Arc::ptr_eq(running, parse))
        {
            instance.running = None;
            if instance.held.is_none() {
                self.instances.remove(key);
            }
        }
    }

    /// Takes out what the table has of the tag, and leaves a parse under way.
    fn forget(&mut self, key: &TagKey) -> Option<Arc<TagFile>> {
        let instance = self.instances.get_mut(key)?;
        let held = instance.held.take();
        if instance.running.is_none() {
            self.instances.remove(key);
        }
        let held = held?;
        let (used, tag) = held.kept?;
        self.kept.remove(&used);
        self.kept_bytes = self.kept_bytes.saturating_sub(held.bytes.unwrap_or(0));
        Some(tag)
    }

    /// Clears out the entries of tags nobody holds, now and then.
    fn clear_dead(&mut self) {
        if self.instances.len() < self.clear_at.max(1024) {
            return;
        }
        self.prune_dead();
    }

    fn prune_dead(&mut self) {
        self.instances.retain(|_, instance| {
            instance.running.is_some() || instance.held.as_ref().is_some_and(|held| held.tag.strong_count() > 0)
        });
        self.clear_at = self.instances.len() * 2;
    }
}

impl TagInstancesPolicy {
    /// Whether a tag of `bytes` is held after its last user let go.
    fn keeps(self, bytes: usize) -> bool {
        bytes <= self.kept_bytes / 8
    }
}

/// One parse under way, and what came of it. A thread that asks for the same
/// tag waits on the condition here, never in a thread pool's own waiting: a
/// job taken over there could ask for the same tag and wait for itself.
#[derive(Default)]
struct Parse {
    outcome: Mutex<Option<Outcome>>,
    settled: Condvar,
}

#[derive(Clone)]
enum Outcome {
    Loaded { tag: Arc<TagFile>, version: TagVersion },
    Failed(Missed),
    /// The parsing job was cancelled, or the file changed under it.
    GivenUp,
}

impl Parse {
    /// Waits for the outcome. `None`: cancelled.
    fn outcome(&self, cancelled: Option<&AtomicBool>) -> Option<Outcome> {
        let mut outcome = lock(&self.outcome);
        loop {
            if is_set(cancelled) {
                return None;
            }
            if let Some(outcome) = &*outcome {
                return Some(outcome.clone());
            }
            outcome = wait(&self.settled, outcome, cancelled);
        }
    }

    fn settle(&self, outcome: Outcome) {
        lock(&self.outcome).get_or_insert(outcome);
        self.settled.notify_all();
    }
}

/// The answer the parsing thread owes the waiting ones. Dropped without one
/// (cancelled, changed, a panic), it tells them to ask again.
struct Owed<'a> {
    instances: &'a Instances,
    key: &'a TagKey,
    parse: Arc<Parse>,
}

impl Owed<'_> {
    /// Puts the tag in the table and gives it to everybody who waits. `marks`:
    /// the instance's when the parse began. `parsed`: whether the tag was held
    /// in another state, or `None` when nothing was parsed. Returns the tag to
    /// use: the one a document offered meanwhile, if there is one.
    fn loaded(
        self,
        ask: &Ask<'_>,
        tag: Arc<TagFile>,
        version: &TagVersion,
        marks: u64,
        parsed: Option<bool>,
    ) -> Arc<TagFile> {
        let bytes = ask.keep.then(|| counted_bytes(&tag));
        let mut freed = Vec::new();
        let mut table = lock(&self.instances.table);
        let doubted = table.instances.get(self.key).is_none_or(|instance| instance.marks != marks);
        let mut offered = None;
        if let Some(was_held) = parsed {
            table.parsed += 1;
            table.stale += u64::from(was_held);
            offered = table
                .instances
                .get(self.key)
                .and_then(|instance| instance.held.as_ref())
                .filter(|held| !held.doubted && held.version.same(version))
                .and_then(|held| held.tag.upgrade());
        }
        if offered.is_none() && version.is_known() {
            let mut held = Held::new(&tag, version.clone(), bytes);
            held.doubted = doubted;
            freed = table.hold(self.key, held, ask.keep.then_some(&tag), self.instances.policy);
        }
        table.end_parse(self.key, &self.parse);
        drop(table);
        drop(freed);
        let tag = offered.unwrap_or(tag);
        self.parse.settle(Outcome::Loaded { tag: Arc::clone(&tag), version: version.clone() });
        tag
    }

    /// Tells everybody who waits why there is no tag. What the table had of it
    /// was another state of the file.
    fn failed(self, missed: &Missed) {
        let freed = {
            let mut table = lock(&self.instances.table);
            let freed = table.forget(self.key);
            table.end_parse(self.key, &self.parse);
            freed
        };
        drop(freed);
        self.parse.settle(Outcome::Failed(missed.clone()));
    }
}

impl Drop for Owed<'_> {
    fn drop(&mut self) {
        // Neither does anything when the answer was given.
        lock(&self.instances.table).end_parse(self.key, &self.parse);
        self.parse.settle(Outcome::GivenUp);
    }
}

/// Lets parses through while their files together stay under
/// [`PARSED_AT_ONCE`], in the order of asking, so that a large file gets its
/// turn; one that is larger by itself runs alone.
#[derive(Default)]
struct ParseGate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    running: usize,
    bytes: u64,
    waiting: VecDeque<u64>,
    next_ticket: u64,
}

impl ParseGate {
    /// Waits for a place for a file of `bytes`. `None`: cancelled.
    fn enter(&self, bytes: u64, cancelled: Option<&AtomicBool>) -> Option<GatePass<'_>> {
        let mut state = lock(&self.state);
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.waiting.push_back(ticket);
        loop {
            if is_set(cancelled) {
                state.waiting.retain(|waiting| *waiting != ticket);
                self.changed.notify_all();
                return None;
            }
            let fits = state.running == 0 || state.bytes.saturating_add(bytes) <= PARSED_AT_ONCE;
            if fits && state.waiting.front() == Some(&ticket) {
                state.waiting.pop_front();
                state.running += 1;
                state.bytes += bytes;
                // The next in the row may fit beside this one.
                self.changed.notify_all();
                return Some(GatePass { gate: self, bytes });
            }
            state = wait(&self.changed, state, cancelled);
        }
    }
}

/// A place in the [`ParseGate`], given back when dropped.
struct GatePass<'a> {
    gate: &'a ParseGate,
    bytes: u64,
}

impl Drop for GatePass<'_> {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.gate.state);
            state.running -= 1;
            state.bytes -= self.bytes;
        }
        self.gate.changed.notify_all();
    }
}

//================================================================================
// Open documents
//================================================================================

/// A tag that is open in an editor.
#[derive(Clone)]
pub struct OpenTag {
    pub tag: Arc<TagFile>,
    /// `Document` while it has unsaved changes, `File(stamp)` while it equals
    /// the file it was read from or saved to.
    pub version: TagVersion,
}

type OpenTagMap = HashMap<TagKey, OpenTag>;

/// The open documents. Their owner is the only writer: when one is opened,
/// edited, saved or closed. Reading it is one pointer copy; a job that took
/// its copy sees the documents as they were then.
#[derive(Clone, Default)]
pub struct OpenTags(Arc<RwLock<Arc<OpenTagMap>>>);

impl OpenTags {
    pub fn set(&self, key: TagKey, open: OpenTag) {
        // The map is copied only while a job still reads it.
        let before = {
            let mut map = self.0.write().unwrap_or_else(PoisonError::into_inner);
            Arc::make_mut(&mut map).insert(key, open)
        };
        drop(before);
    }

    pub fn remove(&self, key: &TagKey) {
        let before = {
            let mut map = self.0.write().unwrap_or_else(PoisonError::into_inner);
            if !map.contains_key(key) {
                return;
            }
            Arc::make_mut(&mut map).remove(key)
        };
        drop(before);
    }

    pub fn get(&self, key: &TagKey) -> Option<OpenTag> {
        self.0.read().unwrap_or_else(PoisonError::into_inner).get(key).cloned()
    }

    fn now(&self) -> Arc<OpenTagMap> {
        Arc::clone(&self.0.read().unwrap_or_else(PoisonError::into_inner))
    }
}

//================================================================================
// One kit
//================================================================================

/// Where one kit's raw tags come from: backend, shared table and open
/// documents.
#[derive(Clone)]
pub struct TagStore(Arc<StoreParts>);

#[derive(Clone)]
struct StoreParts {
    id: StoreId,
    backend: Arc<dyn TagFilesBackend>,
    instances: TagInstances,
    /// `None`: only what is saved.
    open: Option<OpenTags>,
    kit_folder: KitFolder,
}

#[derive(Clone)]
enum KitFolder {
    Inferred,
    Configured(Option<Arc<Path>>),
}

impl TagStore {
    pub fn new(backend: Arc<dyn TagFilesBackend>, instances: TagInstances, open: OpenTags) -> Self {
        Self(Arc::new(StoreParts {
            id: backend.store_id(),
            backend,
            instances,
            open: Some(open),
            kit_folder: KitFolder::Inferred,
        }))
    }

    /// The folder to check for dependencies that are kit files. A configured
    /// `None` means this source has no kit files.
    pub fn with_kit_folder(mut self, folder: Option<Arc<Path>>) -> Self {
        Arc::make_mut(&mut self.0).kit_folder = KitFolder::Configured(folder);
        self
    }

    /// The same store without open documents: for exporters and mod packing,
    /// and a view that does not show unsaved edits.
    pub fn saved_only(&self) -> Self {
        Self(Arc::new(StoreParts { open: None, ..(*self.0).clone() }))
    }

    pub fn id(&self) -> StoreId {
        self.0.id
    }

    pub fn game(&self) -> Option<GameId> {
        self.0.backend.game()
    }

    pub fn backend(&self) -> &Arc<dyn TagFilesBackend> {
        &self.0.backend
    }

    pub fn instances(&self) -> &TagInstances {
        &self.0.instances
    }

    /// A new job. Takes the open documents as they are now.
    pub fn view(&self) -> TagView {
        TagView::new(self, false)
    }

    /// The same for a pass over many tags (index, search, whole-kit scan,
    /// export): it takes what the table holds, and what it parses itself is
    /// not kept after its last holder, so a pass never pushes useful tags out.
    pub fn passing_view(&self) -> TagView {
        TagView::new(self, true)
    }

    /// The version now (open documents first, then the backend), without
    /// parsing.
    pub fn version(&self, tag: &TagFileName) -> TagVersion {
        match self.open_tag(&TagKey::of(self.id(), tag)) {
            Some(open) => open.version,
            None => self.0.backend.tag_version(tag),
        }
    }

    fn open_tag(&self, key: &TagKey) -> Option<OpenTag> {
        self.0.open.as_ref()?.get(key)
    }
}

//================================================================================
// One job
//================================================================================

/// What one job sees: each tag at one version, from its first question to the
/// end. Clones share everything.
///
/// It keeps the versions and the open documents of its start, but no tag of a
/// file: a raw tag lives as long as somebody holds the `Arc`, and after that as
/// long as the budget of [`TagInstances`] likes. Whoever makes several things
/// from one big tag (a BSP, a lightmap, a graph) therefore keeps its handle
/// until the last one is made.
#[derive(Clone)]
pub struct TagView(Arc<ViewParts>);

struct ViewParts {
    store: TagStore,
    passing: bool,
    cancelled: AtomicBool,
    /// The open documents as they were when the job began; `None` once it
    /// finished.
    open: Mutex<Option<Arc<OpenTagMap>>>,
    seen: Mutex<HashMap<TagKey, Seen>>,
}

/// What a job knows of a tag since its first question.
struct Seen {
    /// The name in the spelling of the first question.
    tag: TagFileName,
    version: TagVersion,
    /// Why there is no tag at that version: a second question gets the same
    /// answer without a second read.
    failed: Option<TagLoadError>,
    /// The tag of a file the disk gave no version for: nothing could tell
    /// later whether another read is the same state of it.
    unversioned: Option<Arc<TagFile>>,
    parses: u32,
    bytes: u64,
}

impl TagView {
    fn new(store: &TagStore, passing: bool) -> Self {
        let open = store.0.open.as_ref().map(OpenTags::now).unwrap_or_default();
        Self(Arc::new(ViewParts {
            store: store.clone(),
            passing,
            cancelled: AtomicBool::new(false),
            open: Mutex::new(Some(open)),
            seen: Mutex::default(),
        }))
    }

    pub fn store(&self) -> &TagStore {
        &self.0.store
    }

    /// The tag at the version this job sees. Asked again after the tag was
    /// let go, it is read again; if the file has changed on disk since the
    /// first question: `Err(Changed)`. The page is about to hear of that
    /// change and loads again, so nothing half old and half new is ever built.
    pub fn load(&self, tag: &TagFileName) -> Result<TagHandle, TagLoadError> {
        self.load_at(tag, None)
    }

    /// The version this job sees, without parsing. Recorded like a load:
    /// whoever asks depends on the answer. A cancelled job gets a version that
    /// is the same as nothing for a tag it had not asked for.
    pub fn version(&self, tag: &TagFileName) -> TagVersion {
        let key = TagKey::of(self.0.store.id(), tag);
        if let Some(seen) = lock(&self.0.seen).get(&key) {
            return seen.version.clone();
        }
        if self.is_cancelled() {
            return TagVersion::File(TagFileStamp::unknown());
        }
        let version = match self.open_tag(&key) {
            Some(open) => open.version,
            None => self.0.store.backend().tag_version(tag),
        };
        match self.pin(&key, tag, Pinned::version(&version)) {
            Ok(()) => version,
            Err(pinned) => pinned,
        }
    }

    /// The tag at exactly this version, for something read from it earlier
    /// (pixels of a bitmap whose header is a runtime form). `Err(Changed)` if
    /// it is another by now.
    pub fn load_as(&self, tag: &TagFileName, version: &TagVersion) -> Result<TagHandle, TagLoadError> {
        self.load_at(tag, Some(version))
    }

    /// What was read so far.
    pub fn read_list(&self) -> TagReadList {
        let seen = lock(&self.0.seen);
        TagReadList(Arc::new(
            seen.iter()
                .map(|(key, seen)| {
                    (key.clone(), ReadAt { version: seen.version.clone(), spelled: Some(seen.tag.clone()) })
                })
                .collect(),
        ))
    }

    /// What was read, and lets go of the open documents. A debug build names
    /// each tag over 8 MB that this job parsed more than once: somebody did not
    /// keep its handle. The view stays usable; the versions stay pinned.
    pub fn finish(&self) -> TagReadList {
        let open = lock(&self.0.open).take();
        drop(open);
        if cfg!(debug_assertions) {
            let mut again: Vec<String> = lock(&self.0.seen)
                .values()
                .filter(|seen| seen.parses > 1 && seen.bytes > WORTH_KEEPING)
                .map(|seen| format!("{} ({} MB) {} times", file_text(&seen.tag), seen.bytes >> 20, seen.parses))
                .collect();
            again.sort();
            for tag in again {
                eprintln!("one job parsed {tag}: keep its handle until the last thing is made of it");
            }
        }
        self.read_list()
    }

    /// Every later question of this view and its clones answers
    /// `Err(Cancelled)`, also one that is waiting. For a closed tab or a newer
    /// request.
    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Relaxed)
    }

    /// The tag at the version this job sees if somebody has it (an open
    /// document, another job, the table's budget), without reading it. Pinned
    /// and recorded like [`Self::version`].
    pub(in crate::tag_files) fn held(&self, tag: &TagFileName) -> Option<TagHandle> {
        let version = self.version(tag);
        let key = TagKey::of(self.0.store.id(), tag);
        let unversioned = lock(&self.0.seen).get(&key).and_then(|seen| seen.unversioned.clone());
        if let Some(tag) = unversioned {
            return Some(TagHandle { tag, key, version });
        }
        if let Some(open) = self.open_tag(&key)
            && open.version.same(&version)
        {
            return Some(TagHandle { tag: open.tag, key, version: open.version });
        }
        self.0.store.instances().0.held_at(&key, &version)
    }

    /// A parse failure of a skim or a whole read at the pinned version.
    pub(in crate::tag_files) fn read_failure(&self, key: &TagKey) -> Option<TagLoadError> {
        lock(&self.0.seen).get(key)?.failed.clone()
    }

    pub(in crate::tag_files) fn record_read_failure(
        &self,
        key: &TagKey,
        tag: &TagFileName,
        version: &TagVersion,
        error: TagLoadError,
    ) -> TagLoadError {
        let note = Pinned { failed: Some(&error), ..Pinned::version(version) };
        if self.pin(key, tag, note).is_err() {
            return TagLoadError::changed(tag);
        }
        self.read_failure(key).unwrap_or(error)
    }

    /// One question of the job: what it knows already, then the open
    /// documents, then the table and the store. `wanted`: the one version that
    /// will do.
    fn load_at(&self, tag: &TagFileName, wanted: Option<&TagVersion>) -> Result<TagHandle, TagLoadError> {
        if tag.name.is_empty() {
            return Err(TagLoadError::NoReference);
        }
        let key = TagKey::of(self.0.store.id(), tag);
        loop {
            if self.is_cancelled() {
                return Err(TagLoadError::Cancelled);
            }
            let mut pinned = None;
            if let Some(seen) = lock(&self.0.seen).get(&key) {
                if wanted.is_some_and(|wanted| !wanted.same(&seen.version)) {
                    return Err(TagLoadError::changed(tag));
                }
                if let Some(failed) = &seen.failed {
                    return Err(failed.clone());
                }
                if let Some(held) = &seen.unversioned {
                    return Ok(TagHandle { tag: Arc::clone(held), key, version: seen.version.clone() });
                }
                // A version the disk did not give answers no later question.
                pinned = seen.version.is_known().then(|| seen.version.clone());
            }
            let expected = pinned.as_ref().or(wanted);

            if let Some(open) = self.open_tag(&key) {
                if expected.is_none_or(|expected| expected.same(&open.version)) {
                    if self.pin(&key, tag, Pinned::version(&open.version)).is_err() {
                        continue;
                    }
                    return Ok(TagHandle { tag: open.tag, key, version: open.version });
                }
                // Not the state that was asked for. A job that saw the file
                // before a document was opened of it still gets the file.
                if pinned.is_none() {
                    return Err(TagLoadError::changed(tag));
                }
            }
            if matches!(expected, Some(TagVersion::Document { .. })) {
                return Err(TagLoadError::changed(tag));
            }

            let ask = Ask {
                backend: &**self.0.store.backend(),
                tag,
                key: &key,
                expected,
                keep: !self.0.passing,
                cancelled: Some(&self.0.cancelled),
            };
            let fetched = self.0.store.instances().0.fetch(&ask);
            if self.is_cancelled() {
                return Err(TagLoadError::Cancelled);
            }
            match fetched {
                Ok(Fetched { tag: loaded, version, parsed }) => {
                    let note = Pinned {
                        version: &version,
                        failed: None,
                        unversioned: (!version.is_known()).then_some(&loaded),
                        parsed: parsed.then(|| parsed_bytes(&loaded, &version)),
                    };
                    if self.pin(&key, tag, note).is_ok() {
                        if let Some(error) = self.read_failure(&key) {
                            return Err(error);
                        }
                        return Ok(TagHandle { tag: loaded, key, version });
                    }
                }
                Err(Missed { error, version: Some(version) }) => {
                    return Err(self.record_read_failure(&key, tag, &version, error));
                }
                Err(Missed { error, version: None }) => return Err(error),
            }
            // The answer is another version than the one the job sees. When
            // that was only noted meanwhile, by another thread of the job, the
            // question is asked again for it.
            if pinned.is_some() {
                return Err(TagLoadError::changed(tag));
            }
        }
    }

    /// The document as this job sees it: as it was at the start, and as it is
    /// now once the job finished.
    fn open_tag(&self, key: &TagKey) -> Option<OpenTag> {
        let at_start = lock(&self.0.open).clone();
        match at_start {
            Some(open) => open.get(key).cloned(),
            None => self.0.store.open_tag(key),
        }
    }

    /// Notes the version of the first question; the first thread wins. `Err`:
    /// the job sees another version of the tag.
    fn pin(&self, key: &TagKey, tag: &TagFileName, note: Pinned<'_>) -> Result<(), TagVersion> {
        let mut seen = lock(&self.0.seen);
        if let Some(known) = seen.get_mut(key) {
            // Unversioned, and nothing was read yet: the first read counts.
            let open_question = !known.version.is_known() && known.unversioned.is_none() && known.failed.is_none();
            if !open_question && !known.version.same(note.version) {
                return Err(known.version.clone());
            }
            if open_question {
                known.version = note.version.clone();
            }
            if known.failed.is_none() {
                known.failed = note.failed.cloned();
            }
            known.unversioned = known.unversioned.take().or(note.unversioned.cloned());
            if let Some(bytes) = note.parsed {
                known.parses += 1;
                known.bytes = bytes;
            }
            return Ok(());
        }
        let first = Seen {
            tag: tag.clone(),
            version: note.version.clone(),
            failed: note.failed.cloned(),
            unversioned: note.unversioned.cloned(),
            parses: u32::from(note.parsed.is_some()),
            bytes: note.parsed.unwrap_or(0),
        };
        seen.insert(key.clone(), first);
        Ok(())
    }
}

/// What a question found out, to be noted with the tag's first version.
#[derive(Clone, Copy)]
struct Pinned<'a> {
    version: &'a TagVersion,
    failed: Option<&'a TagLoadError>,
    unversioned: Option<&'a Arc<TagFile>>,
    /// The tag's bytes ([`parsed_bytes`]), if this question parsed it.
    parsed: Option<u64>,
}

impl<'a> Pinned<'a> {
    fn version(version: &'a TagVersion) -> Self {
        Self { version, failed: None, unversioned: None, parsed: None }
    }
}

//================================================================================
// What a job read
//================================================================================

/// Tags with the versions they were read at, missing ones too, sorted by key.
/// Whoever keeps something made from tags keeps this beside it, and asks it
/// whether a change concerns that. Cloning is one count.
#[derive(Clone, Default, Debug)]
pub struct TagReadList(Arc<BTreeMap<TagKey, ReadAt>>);

#[derive(Clone, Debug)]
struct ReadAt {
    version: TagVersion,
    /// The name in the spelling it was asked in, where the list knows it: a
    /// disk that tells letter cases apart is asked with it.
    spelled: Option<TagFileName>,
}

impl TagReadList {
    pub fn iter(&self) -> impl Iterator<Item = (&TagKey, &TagVersion)> {
        self.0.iter().map(|(key, read)| (key, &read.version))
    }

    pub fn get(&self, key: &TagKey) -> Option<&TagVersion> {
        self.0.get(key).map(|read| &read.version)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Adds what `other` read. Of a tag in both, at two versions, the one of
    /// `other` counts: it is the later read.
    pub fn merge(&mut self, other: &TagReadList) {
        if self.is_empty() {
            *self = other.clone();
            return;
        }
        if other.is_empty() || Arc::ptr_eq(&self.0, &other.0) {
            return;
        }
        let own = Arc::make_mut(&mut self.0);
        for (key, read) in other.0.iter() {
            match own.entry(key.clone()) {
                btree_map::Entry::Vacant(entry) => {
                    entry.insert(read.clone());
                }
                btree_map::Entry::Occupied(mut entry) => {
                    let known = entry.get_mut();
                    if !known.version.same(&read.version) {
                        known.version = read.version.clone();
                    }
                    if known.spelled.is_none() {
                        known.spelled.clone_from(&read.spelled);
                    }
                }
            }
        }
    }

    /// The change concerns a tag of the list, and the list does not already
    /// have `change.to`.
    pub fn affected_by(&self, change: &TagChange) -> bool {
        self.get(&change.tag).is_some_and(|version| !version.same(&change.to))
    }

    /// The tags of `store` that are another version now. Asks the disk for
    /// each: worker threads only (after the app regains focus, after a mount).
    /// A disk that does not answer says nothing, so such a tag is not named.
    pub fn stale(&self, store: &TagStore) -> Vec<TagKey> {
        self.0
            .iter()
            .filter(|(key, read)| {
                key.store == store.id() && {
                    let now = read.version_now(key, store);
                    now.is_known() && !read.version.same(&now)
                }
            })
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// The holder has taken this change in by itself (a live material edit),
    /// or the content did not change (a save): note the new version. A tag
    /// that is not in the list yet is added.
    pub fn set(&mut self, key: &TagKey, version: TagVersion) {
        let own = Arc::make_mut(&mut self.0);
        match own.get_mut(key) {
            Some(read) => read.version = version,
            None => {
                own.insert(key.clone(), ReadAt { version, spelled: None });
            }
        }
    }
}

impl ReadAt {
    /// The version `key` has in `store` now.
    fn version_now(&self, key: &TagKey, store: &TagStore) -> TagVersion {
        let root = store.backend().root_directory_path();
        if key.group == TagKey::KIT_FILE {
            let path = key.name.as_str();
            return match &store.0.kit_folder {
                KitFolder::Inferred => kit_file_version(root, path),
                KitFolder::Configured(Some(folder)) => file_version(folder, path),
                KitFolder::Configured(None) => TagVersion::Missing,
            };
        }
        if let Some(spelled) = &self.spelled {
            return store.version(spelled);
        }
        let group_name = crate::paths::group_tag_to_extension(key.group).unwrap_or_default();
        let folded = TagFileName::new(key.group, group_name, key.name.as_str());
        let now = store.version(&folded);
        // Lower case finds nothing on a disk that tells letter cases apart:
        // look for the file by its name without them.
        if matches!(now, TagVersion::Missing)
            && let Some(path) = store.backend().tag_file_path(&folded)
            && let Ok(below) = path.strip_prefix(root)
            && let Ok(Some(found)) = file_ignoring_case(root, below.iter().filter_map(|part| part.to_str()))
            && let Some(spelled) = store.backend().tag_file_name_from_path(&found)
        {
            return store.version(&spelled);
        }
        now
    }
}

/// The version of the kit's file at `path` now. The kit folder is taken to be
/// the one that holds the tags folder `tags`. Where the folder `path` begins
/// with is not in it, the kit's files are elsewhere (the user can choose
/// where), and nothing is known.
fn kit_file_version(tags: &Path, path: &str) -> TagVersion {
    let Some(kit) = tags.parent() else {
        return TagVersion::File(TagFileStamp::unknown());
    };
    if let Some((folder, _)) = path.split_once('\\')
        && !matches!(file_ignoring_case(kit, std::iter::once(folder)), Ok(Some(_)))
    {
        return TagVersion::File(TagFileStamp::unknown());
    }
    file_version(kit, path)
}

/// The version of the file at `path`, `\` between folders, under `folder`,
/// letter case aside.
fn file_version(folder: &Path, path: &str) -> TagVersion {
    let stamped = file_ignoring_case(folder, path.split('\\'))
        .and_then(|found| found.map(|path| TagFileStamp::of_file(&path)).transpose());
    match stamped {
        Ok(Some(stamp)) => TagVersion::File(stamp),
        Ok(None) => TagVersion::Missing,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => TagVersion::Missing,
        Err(_) => TagVersion::File(TagFileStamp::unknown()),
    }
}

/// The file `names` lead to under `folder`, a folder at a time, each matched
/// without letter case where no entry has the very name. `None` when one is
/// not there, or several differ from it only in case.
fn file_ignoring_case<'a>(folder: &Path, names: impl Iterator<Item = &'a str>) -> std::io::Result<Option<PathBuf>> {
    let mut found = folder.to_path_buf();
    for name in names {
        let exact = found.join(name);
        if exact.try_exists()? {
            found = exact;
            continue;
        }
        let mut alike = Vec::new();
        for entry in std::fs::read_dir(&found)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().eq_ignore_ascii_case(name) {
                alike.push(entry.path());
            }
        }
        match (alike.pop(), alike.is_empty()) {
            (Some(only), true) => found = only,
            (Some(_), false) | (None, _) => return Ok(None),
        }
    }
    Ok(Some(found))
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicU64;

    use super::*;
    use crate::tag_files::tag_change::{ChangeCause, ChangedParts};
    use crate::test_kits::TempDir;

    const SOUND_MIX: u32 = u32::from_be_bytes(*b"snmx");

    /// A folder of files that all read as the same small tag.
    struct Kit {
        root: TempDir,
        parses: AtomicU64,
        /// The next parse panics.
        breaks: AtomicBool,
        /// A parse waits while somebody holds this.
        held_up: Mutex<()>,
    }

    impl Kit {
        fn new(name: &str) -> Arc<Self> {
            Arc::new(Self {
                root: TempDir::new(name),
                parses: AtomicU64::new(0),
                breaks: AtomicBool::new(false),
                held_up: Mutex::new(()),
            })
        }

        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.root.join(format!("{name}.sound_mix"));
            std::fs::write(&path, bytes).unwrap();
            path
        }

        fn parses(&self) -> u64 {
            self.parses.load(Ordering::SeqCst)
        }
    }

    impl TagFilesBackend for Kit {
        fn store_id(&self) -> StoreId {
            StoreId::of(&self.root, Some(GameId::Halo3), None)
        }

        fn game(&self) -> Option<GameId> {
            Some(GameId::Halo3)
        }

        fn root_directory_path(&self) -> &Path {
            &self.root
        }

        fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
            self.parses.fetch_add(1, Ordering::SeqCst);
            drop(lock(&self.held_up));
            assert!(!self.breaks.swap(false, Ordering::SeqCst), "a broken parse");
            std::fs::read(self.root.join(format!("{}.{}", tag.name, tag.group_name)))
                .map_err(|error| TagFilesError::NotFound(error.into()))?;
            Ok(Arc::new(sound_mix()))
        }

        fn tag_version(&self, tag: &TagFileName) -> TagVersion {
            file_version(&self.root, &format!("{}.{}", tag.name, tag.group_name))
        }

        fn tag_file_read_only(&self, _: &TagFileName) -> bool {
            false
        }

        fn tag_file_path(&self, tag: &TagFileName) -> Option<PathBuf> {
            Some(self.root.join(format!("{}.{}", tag.name, tag.group_name)))
        }

        fn tag_file_name_from_path(&self, path: &Path) -> Option<TagFileName> {
            let name = path.strip_prefix(&*self.root).ok()?.file_stem()?.to_str()?;
            Some(named(name))
        }
    }

    fn sound_mix() -> TagFile {
        TagFile::new(crate::test_kits::definition("halo3_mcc/sound_mix.json")).unwrap()
    }

    fn named(name: &str) -> TagFileName {
        TagFileName::new(SOUND_MIX, "sound_mix", name)
    }

    fn instances(kept_bytes: usize) -> TagInstances {
        TagInstances::new(TagInstancesPolicy { kept_bytes })
    }

    fn store(kit: &Arc<Kit>, instances: TagInstances, open: &OpenTags) -> TagStore {
        TagStore::new(Arc::clone(kit) as Arc<dyn TagFilesBackend>, instances, open.clone())
    }

    #[test]
    fn retiring_one_store_preserves_other_kits_and_live_readers() {
        let first = Kit::new("retiring-kit");
        let second = Kit::new("surviving-kit");
        first.write("a", b"one");
        second.write("a", b"two");
        let table = instances(64 << 20);
        drop(table.load(&*second, &named("a")).unwrap());
        let bytes = table.stats().kept_bytes;
        let held = table.load(&*first, &named("a")).unwrap();
        let retired = table.take_store(first.store_id());
        assert_eq!(retired.len(), 1);
        drop(retired);
        assert_eq!((table.stats().kept, table.stats().kept_bytes), (1, bytes));
        assert!(table.take_store(first.store_id()).is_empty());
        drop(table.load(&*second, &named("a")).unwrap());
        assert!(Arc::ptr_eq(&held.tag, &table.load(&*first, &named("a")).unwrap().tag));
        assert_eq!((first.parses(), second.parses()), (1, 1));
    }

    #[test]
    fn threads_that_ask_for_one_tag_parse_it_once() {
        let kit = Kit::new("tag-table-once");
        kit.write("a", b"one");
        let table = instances(64 << 20);
        let together = Barrier::new(8);
        let tags: Vec<TagHandle> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        together.wait();
                        table.load(&*kit, &named("a")).unwrap()
                    })
                })
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        assert_eq!(kit.parses(), 1);
        assert!(tags.iter().all(|tag| Arc::ptr_eq(&tag.tag, &tags[0].tag)));
        let stats = table.stats();
        assert_eq!((stats.parsed, stats.shared, stats.kept), (1, 7, 1));
        assert!(stats.kept_bytes > 0);
        table.trim(0);
        assert_eq!((table.stats().kept, table.stats().kept_bytes), (0, 0));
        assert!(Arc::ptr_eq(&table.load(&*kit, &named("A")).unwrap().tag, &tags[0].tag), "found while it is held");
        drop(tags);
        table.trim(0);
        assert!(lock(&table.0.table).instances.is_empty());
    }

    #[test]
    fn a_panic_in_a_parse_is_that_tags_failure() {
        let kit = Kit::new("tag-table-panic");
        kit.write("a", b"one");
        kit.breaks.store(true, Ordering::SeqCst);
        let table = instances(64 << 20);
        let failed = table.load(&*kit, &named("a")).unwrap_err();
        assert!(matches!(&failed, TagLoadError::Unreadable { why, .. } if why.contains("a broken parse")), "{failed}");
        table.load(&*kit, &named("a")).unwrap();
        let missing = table.load(&*kit, &named("b")).unwrap_err();
        assert_eq!(missing, TagLoadError::NotFound { file: "b.sound_mix".to_owned() });
    }

    /// A file said to have changed is read again whatever its size and time
    /// say; one whose bytes are known to be the same is not.
    #[test]
    fn a_marked_file_is_not_trusted_by_its_time() {
        let kit = Kit::new("tag-table-marked");
        let path = kit.write("a", b"one");
        let table = instances(64 << 20);
        let first = table.load(&*kit, &named("a")).unwrap();
        table.mark_changed(&*kit, &[path.as_path()]);
        let second = table.load(&*kit, &named("a")).unwrap();
        assert!(!Arc::ptr_eq(&first.tag, &second.tag));
        assert_eq!((kit.parses(), table.stats().stale), (2, 1));

        let stamp = TagFileStamp::of(&std::fs::metadata(&path).unwrap(), b"one");
        let saved = TagHandle { tag: Arc::new(sound_mix()), key: first.key, version: TagVersion::File(stamp) };
        table.offer(&saved);
        table.mark_changed(&*kit, &[path.as_path()]);
        assert!(Arc::ptr_eq(&table.load(&*kit, &named("a")).unwrap().tag, &saved.tag));
        assert_eq!(kit.parses(), 2);
    }

    #[test]
    fn a_job_never_sees_two_states_of_a_file() {
        let kit = Kit::new("tag-view-changed");
        kit.write("a", b"one");
        // Nothing is kept after its last user.
        let store = store(&kit, instances(0), &OpenTags::default());
        let view = store.view();
        let before = view.load(&named("a")).unwrap();
        drop(before);
        view.load(&named("a")).unwrap();
        assert_eq!(kit.parses(), 2, "let go, so read again");
        assert!(matches!(view.load(&named("gone")), Err(TagLoadError::NotFound { .. })));

        kit.write("a", b"another");
        kit.write("gone", b"here");
        assert!(matches!(view.load(&named("a")), Err(TagLoadError::Changed { .. })));
        assert!(matches!(view.load(&named("gone")), Err(TagLoadError::NotFound { .. })), "missing for this whole job");
        let reads = view.finish();
        let (a, gone) = (TagKey::of(store.id(), &named("a")), TagKey::of(store.id(), &named("gone")));
        assert_eq!(reads.stale(&store), [a, gone]);
        let next = store.view();
        next.load(&named("a")).unwrap();
        next.load(&named("gone")).unwrap();
        assert!(next.finish().stale(&store).is_empty());
    }

    #[test]
    fn a_kits_other_files_are_looked_for_beside_its_tags() {
        let kit = TempDir::new("tag-kit-files");
        let tags = kit.join("tags");
        std::fs::create_dir_all(&tags).unwrap();
        assert!(!kit_file_version(&tags, "source\\a.hlsl").is_known(), "the kit's files are elsewhere");
        std::fs::create_dir_all(kit.join("Source")).unwrap();
        assert!(matches!(kit_file_version(&tags, "source\\a.hlsl"), TagVersion::Missing));
        std::fs::write(kit.join("Source").join("A.hlsl"), b"one").unwrap();
        assert!(matches!(kit_file_version(&tags, "source\\a.hlsl"), TagVersion::File(stamp) if stamp.size() == 3));
    }

    #[test]
    fn saved_only_checks_kit_dependencies_in_the_configured_folder() {
        let backend = Kit::new("tag-custom-kit-tags");
        let folder = TempDir::new("tag-custom-kit-files");
        std::fs::create_dir(folder.join("Source")).unwrap();
        let path = folder.join("Source").join("A.hlsl");
        std::fs::write(&path, b"one").unwrap();
        let store = store(&backend, instances(0), &OpenTags::default())
            .with_kit_folder(Some(Arc::from(&*folder)));
        let key = TagKey::kit_file(store.id(), "source\\a.hlsl");
        let mut reads = TagReadList::default();
        reads.set(&key, TagVersion::File(TagFileStamp::of_file(&path).unwrap()));
        let saved = store.saved_only();
        assert!(reads.stale(&saved).is_empty());
        std::fs::write(path, b"another").unwrap();
        assert_eq!(reads.stale(&saved), [key]);
    }

    #[test]
    fn a_job_sees_the_documents_of_its_start() {
        let kit = Kit::new("tag-view-documents");
        kit.write("a", b"one");
        let open = OpenTags::default();
        let store = store(&kit, instances(64 << 20), &open);
        let earlier = store.view();
        let key = TagKey::of(store.id(), &named("a"));
        let document = Arc::new(sound_mix());
        let version = TagVersion::Document { id: 1, revision: 1 };
        open.set(key.clone(), OpenTag { tag: Arc::clone(&document), version: version.clone() });

        let view = store.view();
        let seen = view.load(&named("A")).unwrap();
        assert!(Arc::ptr_eq(&seen.tag, &document) && seen.version.same(&version));
        assert!(!Arc::ptr_eq(&earlier.load(&named("a")).unwrap().tag, &document));
        assert!(!Arc::ptr_eq(&store.saved_only().view().load(&named("a")).unwrap().tag, &document));

        open.set(key.clone(), OpenTag { tag: document, version: TagVersion::Document { id: 1, revision: 2 } });
        view.load(&named("a")).unwrap();
        view.finish();
        assert!(matches!(view.load(&named("a")), Err(TagLoadError::Changed { .. })), "its state is gone");
        assert!(matches!(store.view().load_as(&named("a"), &version), Err(TagLoadError::Changed { .. })));
        open.remove(&key);
        assert!(matches!(store.version(&named("a")), TagVersion::File(_)));
    }

    #[test]
    fn a_cancelled_job_stops_waiting_for_another_threads_parse() {
        let kit = Kit::new("tag-view-cancel");
        kit.write("a", b"one");
        let store = store(&kit, instances(64 << 20), &OpenTags::default());
        let (parsing, waiting) = (store.view(), store.view());
        std::thread::scope(|scope| {
            let hold_up = lock(&kit.held_up);
            let parser = scope.spawn(|| parsing.load(&named("a")).map(drop));
            while kit.parses() == 0 {
                std::thread::yield_now();
            }
            let waiter = scope.spawn(|| waiting.load(&named("a")).map(drop));
            waiting.cancel();
            assert_eq!(waiter.join().unwrap(), Err(TagLoadError::Cancelled));
            drop(hold_up);
            assert_eq!(parser.join().unwrap(), Ok(()));
        });
        assert!(waiting.finish().is_empty());
    }

    #[test]
    fn a_cancellation_during_a_parse_leaves_the_tag_for_other_jobs() {
        let kit = Kit::new("tag-view-cancel-parser");
        kit.write("a", b"one");
        let store = store(&kit, instances(64 << 20), &OpenTags::default());
        let parsing = store.view();
        std::thread::scope(|scope| {
            let hold_up = lock(&kit.held_up);
            let parser = scope.spawn(|| parsing.load(&named("a")).map(drop));
            while kit.parses() == 0 {
                std::thread::yield_now();
            }
            parsing.cancel();
            drop(hold_up);
            assert_eq!(parser.join().unwrap(), Err(TagLoadError::Cancelled));
        });
        assert!(parsing.finish().is_empty());
        assert_eq!(store.view().load(&named("a")).unwrap().key, TagKey::of(store.id(), &named("a")));
        assert_eq!(kit.parses(), 1);
    }

    /// A file replaced while a read of it fails is not judged by that read:
    /// the store reads the replacement again, and the failure the job keeps
    /// is the replacement's, so the job's read list is up to date. The
    /// control: a later change of the file makes it stale.
    #[test]
    fn a_file_replaced_during_a_failed_load_still_invalidates_the_read() {
        struct Replacing {
            kit: Arc<Kit>,
            written: AtomicBool,
            reads: AtomicU64,
        }

        impl TagFilesBackend for Replacing {
            fn store_id(&self) -> StoreId {
                self.kit.store_id()
            }

            fn game(&self) -> Option<GameId> {
                self.kit.game()
            }

            fn root_directory_path(&self) -> &Path {
                self.kit.root_directory_path()
            }

            fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                if !self.written.swap(true, Ordering::SeqCst) {
                    self.kit.write(&tag.name, b"replacement bytes");
                }
                Err(TagFilesError::Unreadable("a short read".into()))
            }

            fn tag_version(&self, tag: &TagFileName) -> TagVersion {
                self.kit.tag_version(tag)
            }

            fn tag_file_read_only(&self, tag: &TagFileName) -> bool {
                self.kit.tag_file_read_only(tag)
            }

            fn tag_file_path(&self, tag: &TagFileName) -> Option<PathBuf> {
                self.kit.tag_file_path(tag)
            }

            fn tag_file_name_from_path(&self, path: &Path) -> Option<TagFileName> {
                self.kit.tag_file_name_from_path(path)
            }
        }

        let kit = Kit::new("tag-view-replaced-while-failing");
        kit.write("a", b"partial");
        let backend = Arc::new(Replacing { kit: Arc::clone(&kit), written: AtomicBool::new(false), reads: AtomicU64::new(0) });
        let store = TagStore::new(Arc::clone(&backend) as Arc<dyn TagFilesBackend>, instances(64 << 20), OpenTags::default());
        let view = store.view();
        assert!(matches!(view.load(&named("a")), Err(TagLoadError::Unreadable { .. })));
        assert_eq!(backend.reads.load(Ordering::SeqCst), 2, "the replaced file is read again");
        let reads = view.finish();
        assert!(reads.stale(&store).is_empty(), "the failure kept is the replacement's");

        kit.write("a", b"written once more, longer");
        assert_eq!(reads.stale(&store), [TagKey::of(store.id(), &named("a"))], "control: a later change counts");
    }

    #[test]
    fn a_read_list_says_whether_a_change_concerns_it() {
        let kit = Kit::new("tag-read-list");
        let store = StoreId::of(kit.root_directory_path(), None, None);
        let key = |name: &str| TagKey::of(store, &named(name));
        let version = |revision| TagVersion::Document { id: 1, revision };
        let change = |name: &str, to: TagVersion| TagChange {
            tag: key(name),
            from: version(0),
            to,
            parts: ChangedParts::Whole,
            cause: ChangeCause::Edit,
            settled: true,
        };
        let mut reads = TagReadList::default();
        reads.set(&key("b"), version(1));
        reads.set(&key("a"), TagVersion::Missing);
        assert!(reads.affected_by(&change("b", version(2))));
        assert!(!reads.affected_by(&change("b", version(1))), "it has that state");
        assert!(!reads.affected_by(&change("c", version(2))));
        assert!(reads.affected_by(&change("a", version(1))), "asked for and not there counts");

        let mut later = TagReadList::default();
        later.set(&key("b"), version(2));
        later.set(&key("c"), version(1));
        let before = reads.clone();
        reads.merge(&later);
        let names: Vec<&str> = reads.iter().map(|(key, _)| key.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert!(reads.get(&key("b")).unwrap().same(&version(2)));
        assert!(before.get(&key("b")).unwrap().same(&version(1)), "a clone stays as it was");
    }

    /// Small files run beside each other, one over the limit runs alone, in
    /// the order of asking.
    #[test]
    fn the_gate_lets_a_large_parse_run_alone() {
        let gate = ParseGate::default();
        let cancelled = AtomicBool::new(true);
        let small = gate.enter(1, None).unwrap();
        let other = gate.enter(PARSED_AT_ONCE - 1, None).unwrap();
        assert!(gate.enter(1, Some(&cancelled)).is_none(), "full");
        drop(other);
        assert!(gate.enter(PARSED_AT_ONCE + 1, Some(&cancelled)).is_none(), "not alone");
        drop(small);
        let large = gate.enter(PARSED_AT_ONCE + 1, None).unwrap();
        assert!(gate.enter(1, Some(&cancelled)).is_none(), "the large one is alone");
        drop(large);
        assert!(gate.enter(1, None).is_some());
    }
}
