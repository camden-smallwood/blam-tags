//! Runtime forms: what our code keeps of a tag after reading it, and the one
//! table that makes each form once and hands it to everybody.
//!
//! A form is made from more than its own tag (a material from its shader, the
//! shader's template and definition, a missing texture). The table therefore
//! keeps with each form its trace: every tag and kit file its `build` asked for,
//! in the order it asked, with the version each had. A job is given a kept form
//! only if the job sees those same versions. So an edited and a saved
//! state of one tag live side by side, a form is made again when any of its
//! inputs changes and only then, and a missing tag that appears is a change
//! like any other.
//!
//! The order matters: the trace is compared from the front and up to the first
//! difference, and all before that difference is what a new `build` asks for
//! again anyway. The list of what a job read ([`Tags::finish`]) so never holds
//! a tag that only an older state of the form needed.
//!
//! No lock is held while a disk is asked, a form is built, compared or freed.

use std::any::{Any, TypeId};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::thread::ThreadId;
use std::time::Duration;

use blam_tags::tag_files::TagFileName;
use blam_tags::{StoreId, TagHandle, TagKey, TagLoadError, TagSkim, TagVersion};

use super::{LoadReport, LoadedTag, Tags, file_text, lock};

/// What our code keeps of a tag after reading it: typed, small, immutable, any
/// thread. Owns its data; never an `Arc<TagFile>`, `TagHandle`, `LoadedTag`,
/// `Tags` or `TagView`. References to other tags stay `TagKey`s or `Arc`s of
/// forms of a lower layer.
pub trait RuntimeTag: Send + Sync + Sized + 'static {
    /// What else the result depends on (a variant, a template's vertex type).
    /// `()` for most. Another *tag* it depends on is read in `build`, not put
    /// here. Never the game: it is in the key's store.
    type Params: Clone + Eq + Hash + Send + Sync + std::fmt::Debug + 'static;
    /// See [`layer`]. `build` may ask `runtime::<U>` only for
    /// `U::LAYER < Self::LAYER`; debug builds assert it.
    const LAYER: u8;
    /// Whether the table keeps it after the last holder let go (inside its byte
    /// budget) or not at all.
    const KEEP: Keep = Keep::Budget;

    fn build(cx: &BuildContext<'_>, params: &Self::Params) -> Result<Self, TagLoadError>;
    /// Heap bytes, for the budget. Counting `capacity` of the big vectors is
    /// enough.
    fn heap_bytes(&self) -> usize;
    /// Whether a rebuilt value equals the old one. If true, everybody gets the
    /// old `Arc` again and nothing downstream runs. Default false: always counts
    /// as changed. Implement it (derive `PartialEq`) wherever something costly
    /// hangs on the form.
    fn same(&self, old: &Self) -> bool {
        let _ = old;
        false
    }
}

/// How long the table holds a form nobody else holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Not at all.
    WhileHeld,
    /// Until the byte budget needs the room, the longest unused first.
    Budget,
}

/// Who may ask for whom: a `build` asks only for forms of a smaller number, so
/// two threads can never wait for each other. Gaps are for later.
pub mod layer {
    /// Reads tags only: bitmap header, animation graph, collision, physics,
    /// options, template passes, sound, atmosphere.
    pub const LEAF: u8 = 10;
    /// A list of leaf forms of one type: an animation graph with its parents
    /// (a loop over keys with a `seen` set).
    pub const CHAIN: u8 = 15;
    /// Render geometry, structure BSP, lightmap parts, decorator models.
    pub const GEOMETRY: u8 = 20;
    /// Finished render method, material shader, DX9 shader.
    pub const MATERIAL: u8 = 30;
    /// Particle, trail, light volume, light, lens flare, decal.
    pub const EFFECT_PART: u8 = 40;
    /// Effect; one effect names another by `TagKey` only.
    pub const EFFECT: u8 = 50;
    /// Model with its render model, collision and material list.
    pub const MODEL: u8 = 60;
    /// Object definition; child objects by `TagKey` only.
    pub const OBJECT: u8 = 70;
    /// Scenario.
    pub const LEVEL: u8 = 80;
}

/// Inside `build`: everything of [`Tags`], plus the tag the form is made from.
/// All that is asked through it becomes an input of the form, also what is
/// missing; notes are kept with the form and given again to each later job that
/// gets it from the table.
///
/// Two ways lead past that and do not belong in a `build`: reading through
/// [`Tags::view`], which belongs to the whole job and cannot tell who asked,
/// and opening another job with `kit().tags()`.
pub struct BuildContext<'a> {
    tags: Tags,
    name: &'a TagFileName,
    key: &'a TagKey,
}

impl BuildContext<'_> {
    /// The key of the tag the form is made from. Another tag's key is
    /// `Tags::key(cx, tag)`.
    pub fn key(&self) -> &TagKey {
        self.key
    }

    /// The tag's file name with the spelling used to load it.
    pub fn file_name(&self) -> &TagFileName {
        self.name
    }

    /// This form's own tag, finished.
    pub fn own(&self) -> Result<LoadedTag, TagLoadError> {
        self.tags.finished(self.name)
    }

    /// This form's own tag as stored.
    pub fn own_raw(&self) -> Result<TagHandle, TagLoadError> {
        self.tags.raw_named(self.name)
    }

    /// This form's own tag without its big payloads.
    pub fn own_skim(&self) -> Result<TagSkim, TagLoadError> {
        self.tags.skim_named(self.name)
    }

    /// How many threads this `build` may use for its own loops: the machine's
    /// threads divided by the builds running now, 1 to 8. With 1 don't start
    /// any. Never wait in such a loop for another form: ask for all forms before
    /// it.
    pub fn threads(&self) -> usize {
        static MACHINE: OnceLock<usize> = OnceLock::new();
        let machine = *MACHINE.get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get));
        let running = self.tags.kit().forms().0.running.load(Ordering::Relaxed);
        (machine / running.max(1)).clamp(1, 8)
    }
}

impl std::ops::Deref for BuildContext<'_> {
    type Target = Tags;

    fn deref(&self) -> &Tags {
        &self.tags
    }
}

/// The process's one table of runtime forms. Key: type, tag, params. An entry
/// holds the versions of **every** tag it was made from (also through other
/// forms) and serves a job only if the job sees those same versions, so an
/// edited and a saved state live side by side. Two threads that ask for one form
/// build it once. A failure is kept with its inputs too.
#[derive(Clone)]
pub struct RuntimeTags(Arc<Shared>);

/// What the table has done so far, and what it keeps now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeTagsStats {
    /// Builds, failed ones too.
    pub built: u64,
    /// Questions answered from the table.
    pub served: u64,
    /// Builds whose result equaled the old form, which everybody got again.
    pub rebuilt_same: u64,
    /// Forms held by the budget, and their bytes.
    pub kept: usize,
    pub kept_bytes: usize,
}

/// A form as the table handles it, whatever its type.
type Form = Arc<dyn Any + Send + Sync>;

/// How long a thread sleeps at most while another one builds the form it wants,
/// before it asks whether its own job was cancelled: a cancel has no way to wake
/// it.
const WAIT: Duration = Duration::from_millis(20);

/// States of one form the table remembers at most: the edited one, the saved
/// one and a few steps of undo. An editing session would otherwise add one per
/// keystroke, all of them alive because they are the same `Arc`.
const STATES: usize = 8;

/// The table is not searched for dead entries before it has this many.
const SWEEP_FROM: usize = 1024;

impl RuntimeTags {
    pub fn new(kept_bytes: usize) -> Self {
        Self(Arc::new(Shared {
            kept_bytes,
            table: Mutex::default(),
            finished: Condvar::new(),
            running: AtomicUsize::new(0),
            built: AtomicU64::new(0),
            served: AtomicU64::new(0),
            rebuilt_same: AtomicU64::new(0),
        }))
    }

    /// Drop kept forms down to this many bytes. Held ones stay.
    pub fn trim(&self, bytes: usize) {
        let mut gone = Vec::new();
        self.0.lock().shrink(bytes, &mut gone);
        drop(gone);
        // Dropping forms above can retire other forms in their dependency
        // trees. Discard dead traces now, even if this kit never doubles
        // the table again. Outstanding readers and builds keep their slots.
        self.0.lock().prune_dead();
    }

    /// Forget what was made for a store (the kit was closed).
    pub fn forget(&self, store: StoreId) {
        let mut gone = Vec::new();
        self.0.lock().forget(store, &mut gone);
        drop(gone);
    }

    pub fn stats(&self) -> RuntimeTagsStats {
        let (kept, kept_bytes) = {
            let table = self.0.lock();
            (table.order.len(), table.kept_bytes)
        };
        RuntimeTagsStats {
            built: self.0.built.load(Ordering::Relaxed),
            served: self.0.served.load(Ordering::Relaxed),
            rebuilt_same: self.0.rebuilt_same.load(Ordering::Relaxed),
            kept,
            kept_bytes,
        }
    }

    /// The form `T` of the tag `name` as the job of `tags` sees it: from the
    /// table, or built now by this thread, or by another one that is at it.
    pub(super) fn ask<T: RuntimeTag>(&self, tags: &Tags, name: &TagFileName, params: &T::Params) -> Result<Arc<T>, TagLoadError> {
        let key = FormKey { form: TypeId::of::<T>(), tag: TagKey::of(tags.kit().store().id(), name), params: Arc::new(params.clone()) };
        if let Some(outer) = &tags.build {
            if outer.is_making(&key) {
                outer.spoil();
                return Err(TagLoadError::Cyclic { file: file_text(name) });
            }
            debug_assert!(
                T::LAYER < outer.layer,
                "{} (layer {}) asks for {} (layer {}): a build may only ask for a lower layer",
                outer.form,
                outer.layer,
                std::any::type_name::<T>(),
                T::LAYER,
            );
        }
        let thread = std::thread::current().id();
        let mut seen_own: Option<TagVersion> = None;
        let (own, running) = loop {
            if tags.is_cancelled() {
                return Err(TagLoadError::Cancelled);
            }
            let (answers, changes) = self.0.answers(&key);
            if answers.latest.is_some() && answers.older.is_empty()
                && let Some(counters) = &tags.job.counters
            {
                counters.single_state_reads.fetch_add(1, Ordering::Relaxed);
            }
            let served = answers.newest_first().find_map(|answer| {
                let form = answer.form::<T>()?;
                answer.trace.holds(tags).then_some((answer, form))
            });
            if let Some((answer, form)) = served {
                return self.serve(tags, &key, answer, form);
            }
            let own = seen_own.get_or_insert_with(|| tags.view().version(name)).clone();
            let mut table = self.0.lock();
            let slot = table.slots.entry(key.clone()).or_default();
            if slot.changes != changes {
                continue;
            }
            // Who builds another state of the tag is of no use here. Nor is this
            // very thread, further up its own stack: it cannot finish while it
            // waits.
            if slot.builds.iter().any(|other| other.thread != thread && other.own.same(&own)) {
                drop(self.0.finished.wait_timeout(table, WAIT));
                continue;
            }
            let id = next_id();
            slot.builds.push(BuildNow { id, own: own.clone(), thread });
            break (own, Running::start(&self.0, &key, id, tags.build.is_none()));
        };

        let build = Arc::new(Build {
            key: key.clone(),
            form: std::any::type_name::<T>(),
            layer: T::LAYER,
            outer: tags.build.clone(),
            reads: Mutex::default(),
            spoiled: AtomicBool::new(false),
        });
        build.read_tag(name, own);
        let report = LoadReport::default();
        let made = {
            let tags = Tags { job: Arc::clone(&tags.job), report: report.clone(), build: Some(Arc::clone(&build)), shared_skim: tags.shared_skim.clone() };
            build_form::<T>(&BuildContext { tags, name, key: &key.tag }, params)
        };
        self.0.built.fetch_add(1, Ordering::Relaxed);

        let lasting = !build.is_spoiled() && !tags.is_cancelled() && !made.as_ref().is_err_and(concerns_job);
        let trace = build.trace();
        lock(&tags.job.checked).insert(trace.id, true);
        let notes: Arc<[Arc<str>]> = report.notes().into();
        for note in notes.iter() {
            tags.report.note(Arc::clone(note));
        }
        if let Some(outer) = &tags.build {
            if lasting {
                outer.read_form(&trace);
            } else {
                outer.spoil();
            }
        }

        let (result, made, bytes) = match made {
            Ok(form) => {
                let bytes = size_of::<T>() + form.heap_bytes();
                let form = if lasting { self.old_if_same(&key, form) } else { Arc::new(form) };
                let any = Arc::clone(&form) as Form;
                (Ok(form), Made::Form(Arc::downgrade(&any)), bytes)
            }
            Err(error) => (Err(error.clone()), Made::Failed(error), 0),
        };
        if let Some(counters) = &tags.job.counters {
            counters.forms_built.fetch_add(1, Ordering::Relaxed);
            counters.form_bytes_estimated.fetch_add(bytes as u64, Ordering::Relaxed);
        }
        if lasting {
            let keep = match (&result, T::KEEP) {
                (Ok(form), Keep::Budget) => Some(Arc::clone(form) as Form),
                (Ok(_), Keep::WhileHeld) | (Err(_), _) => None,
            };
            let mut gone = Vec::new();
            self.0.lock().insert(&key, State { answer: Answer { trace, made, notes }, bytes, kept: None }, keep, self.0.kept_bytes, &mut gone);
            drop(gone);
        }
        drop(running);
        result
    }

    /// Hands out what the table has: its notes go to this job too, and what it
    /// was made from becomes an input of the form that asks.
    fn serve<T: RuntimeTag>(&self, tags: &Tags, key: &FormKey, answer: &Answer, form: Result<Arc<T>, TagLoadError>) -> Result<Arc<T>, TagLoadError> {
        self.0.served.fetch_add(1, Ordering::Relaxed);
        if let Some(counters) = &tags.job.counters {
            counters.forms_served.fetch_add(1, Ordering::Relaxed);
        }
        for note in answer.notes.iter() {
            tags.report.note(Arc::clone(note));
        }
        if let Some(outer) = &tags.build {
            outer.read_form(&answer.trace);
        }
        if let Ok(form) = &form
            && T::KEEP == Keep::Budget
        {
            let mut gone = Vec::new();
            self.0.lock().keep(key, answer.trace.id, Arc::clone(form) as Form, self.0.kept_bytes, &mut gone);
            drop(gone);
        }
        form
    }

    /// The `Arc` of an older state that `form` equals, the newest first, or one
    /// around `form`.
    fn old_if_same<T: RuntimeTag>(&self, key: &FormKey, form: T) -> Arc<T> {
        let (answers, _) = self.0.answers(key);
        let old = answers.newest_first().filter_map(|answer| answer.form::<T>()?.ok()).find(|old| form.same(old));
        match old {
            Some(old) => {
                self.0.rebuilt_same.fetch_add(1, Ordering::Relaxed);
                old
            }
            None => Arc::new(form),
        }
    }
}

/// Runs `T::build`. A panic in it is a failure of this one form, as one in a
/// parse is of its tag; in a debug build it goes on up, so that a mistake in a
/// reader, or a form asked for against the order of layers, stops the run that
/// finds it.
fn build_form<T: RuntimeTag>(cx: &BuildContext<'_>, params: &T::Params) -> Result<T, TagLoadError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| T::build(cx, params))).unwrap_or_else(|panic| {
        if cfg!(debug_assertions) {
            std::panic::resume_unwind(panic);
        }
        let said = panic.downcast_ref::<&str>().map(|text| (*text).to_owned()).or_else(|| panic.downcast_ref::<String>().cloned());
        let why = format!("reading it panicked: {}", said.unwrap_or_default());
        Err(TagLoadError::NotUsable { file: file_text(cx.name), why: why.into() })
    })
}

/// Errors that say something about the job and not about its tags. What was made
/// after one of them may have a hole that no version explains, so it is not kept.
pub(super) fn concerns_job(error: &TagLoadError) -> bool {
    match error {
        TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. } | TagLoadError::Cancelled => true,
        TagLoadError::NoReference
        | TagLoadError::UnknownGroup(_)
        | TagLoadError::NotFound { .. }
        | TagLoadError::Unreadable { .. }
        | TagLoadError::NotUsable { .. } => false,
    }
}

/// A number no trace and no build had before.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

// ------------------------------------------------ what a form was made from

/// Everything one `build` asked for, in the order it asked, each once.
struct Trace {
    /// Never used twice, so a job can remember which traces hold for it.
    id: u64,
    reads: Box<[Read]>,
}

/// One input of a form.
enum Read {
    /// In the reference's own spelling, which a disk wants.
    Tag { name: TagFileName, version: TagVersion },
    /// By its path below the kit folder.
    KitFile { path: String, version: TagVersion },
    /// Another form: all that one was made from.
    Form(Arc<Trace>),
}

impl Trace {
    /// Whether the job of `tags` sees every input at the version it had. Asks
    /// the disk for what the job has not looked at yet, and so puts it on the
    /// job's read list. Worked out once per job: within one, versions don't
    /// change.
    fn holds(&self, tags: &Tags) -> bool {
        let known = lock(&tags.job.checked).get(&self.id).copied();
        if let Some(holds) = known {
            return holds;
        }
        let holds = self.reads.iter().all(|read| match read {
            Read::Tag { name, version } => tags.view().version(name).same(version),
            Read::KitFile { path, version } => tags.kit_file_version(path).same(version),
            Read::Form(trace) => trace.holds(tags),
        });
        lock(&tags.job.checked).insert(self.id, holds);
        holds
    }
}

/// A form under construction, as the [`Tags`] of its `build` know it.
pub(super) struct Build {
    key: FormKey,
    /// The name of its type, for the message about layers.
    form: &'static str,
    layer: u8,
    /// The build that asked for this one.
    outer: Option<Arc<Build>>,
    reads: Mutex<Vec<Read>>,
    /// Something was asked for that says nothing lasting ([`concerns_job`]).
    spoiled: AtomicBool,
}

impl Build {
    pub(super) fn read_tag(&self, name: &TagFileName, version: TagVersion) {
        lock(&self.reads).push(Read::Tag { name: name.clone(), version });
    }

    pub(super) fn read_kit_file(&self, path: String, version: TagVersion) {
        lock(&self.reads).push(Read::KitFile { path, version });
    }

    fn read_form(&self, trace: &Arc<Trace>) {
        lock(&self.reads).push(Read::Form(Arc::clone(trace)));
    }

    /// The result is given to who asked and then forgotten.
    pub(super) fn spoil(&self) {
        self.spoiled.store(true, Ordering::Relaxed);
    }

    fn is_spoiled(&self) -> bool {
        self.spoiled.load(Ordering::Relaxed)
    }

    /// Whether this build, or one that waits for it, makes `key`.
    fn is_making(&self, key: &FormKey) -> bool {
        self.key == *key || self.outer.as_ref().is_some_and(|outer| outer.is_making(key))
    }

    /// What was asked for, each at its first place. A job sees one version of a
    /// tag, but a stamp taken while reading it says more than the one before.
    fn trace(&self) -> Arc<Trace> {
        let store = self.key.tag.store;
        let (mut places, mut forms) = (HashMap::new(), HashSet::new());
        let mut reads: Vec<Read> = Vec::new();
        for read in std::mem::take(&mut *lock(&self.reads)) {
            let key = match &read {
                Read::Tag { name, .. } => TagKey::of(store, name),
                Read::KitFile { path, .. } => TagKey::kit_file(store, path),
                Read::Form(trace) => {
                    if forms.insert(trace.id) {
                        reads.push(read);
                    }
                    continue;
                }
            };
            match places.entry(key) {
                Entry::Occupied(place) => reads[*place.get()] = read,
                Entry::Vacant(place) => {
                    place.insert(reads.len());
                    reads.push(read);
                }
            }
        }
        Arc::new(Trace { id: next_id(), reads: reads.into_boxed_slice() })
    }
}

// ------------------------------------------------ the table

/// The parameters of a form, whatever their type.
trait FormParams: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn equals(&self, other: &dyn FormParams) -> bool;
    fn hash_into(&self, state: &mut dyn Hasher);
}

impl<P: Eq + Hash + Send + Sync + 'static> FormParams for P {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn equals(&self, other: &dyn FormParams) -> bool {
        other.as_any().downcast_ref::<P>() == Some(self)
    }

    fn hash_into(&self, mut state: &mut dyn Hasher) {
        self.hash(&mut state);
    }
}

#[derive(Clone)]
struct FormKey {
    form: TypeId,
    tag: TagKey,
    params: Arc<dyn FormParams>,
}

impl PartialEq for FormKey {
    fn eq(&self, other: &Self) -> bool {
        self.form == other.form && self.tag == other.tag && (*self.params).equals(&*other.params)
    }
}

impl Eq for FormKey {}

impl Hash for FormKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.form.hash(state);
        self.tag.hash(state);
        (*self.params).hash_into(state);
    }
}

struct Shared {
    /// The budget.
    kept_bytes: usize,
    table: Mutex<Table>,
    /// A build ended.
    finished: Condvar,
    /// Builds that no other build waits for: as many threads are at work.
    running: AtomicUsize,
    built: AtomicU64,
    served: AtomicU64,
    rebuilt_same: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Table> {
        lock(&self.table)
    }

    /// Clone the answers before validating their traces outside the lock.
    /// The common single saved state needs no heap-allocated list.
    fn answers(&self, key: &FormKey) -> (Answers, u64) {
        match self.lock().slots.get(key) {
            Some(slot) => {
                let mut states = slot.states.iter().rev().map(|state| state.answer.clone());
                (Answers { latest: states.next(), older: states.collect() }, slot.changes)
            }
            None => (Answers::default(), 0),
        }
    }
}

#[derive(Default)]
struct Answers {
    latest: Option<Answer>,
    older: Vec<Answer>,
}

impl Answers {
    fn newest_first(&self) -> impl Iterator<Item = &Answer> {
        self.latest.iter().chain(&self.older)
    }
}

#[derive(Default)]
struct Table {
    slots: HashMap<FormKey, Slot>,
    kept_bytes: usize,
    /// The kept states by last use, the oldest first.
    order: BTreeMap<u64, (FormKey, u64)>,
    clock: u64,
    /// Slots at which dead ones are looked for again.
    sweep_at: usize,
}

/// One form of one tag, in each state somebody has seen it.
#[derive(Default)]
struct Slot {
    /// The oldest first.
    states: Vec<State>,
    builds: Vec<BuildNow>,
    /// Goes up with every new state, so that who looked without the lock knows
    /// whether to look again.
    changes: u64,
}

struct State {
    answer: Answer,
    bytes: usize,
    kept: Option<Kept>,
}

/// What a build came to.
#[derive(Clone)]
struct Answer {
    trace: Arc<Trace>,
    made: Made,
    notes: Arc<[Arc<str>]>,
}

#[derive(Clone)]
enum Made {
    /// As long as somebody holds it.
    Form(Weak<dyn Any + Send + Sync>),
    Failed(TagLoadError),
}

/// A form held by the budget, and when it was last used.
struct Kept {
    form: Form,
    used: u64,
}

/// A build on its way.
struct BuildNow {
    id: u64,
    /// The version of the form's own tag it works from.
    own: TagVersion,
    thread: ThreadId,
}

impl Answer {
    /// `None`: nobody holds the form any more.
    fn form<T: RuntimeTag>(&self) -> Option<Result<Arc<T>, TagLoadError>> {
        match &self.made {
            Made::Form(form) => form.upgrade()?.downcast::<T>().ok().map(Ok),
            Made::Failed(error) => Some(Err(error.clone())),
        }
    }
}

impl State {
    fn is_alive(&self) -> bool {
        match &self.answer.made {
            Made::Form(form) => form.strong_count() > 0,
            Made::Failed(_) => true,
        }
    }
}

impl Table {
    /// Adds a state, and keeps its form if `keep` gives it.
    fn insert(&mut self, key: &FormKey, state: State, keep: Option<Form>, budget: usize, gone: &mut Vec<Form>) {
        self.sweep();
        let id = state.answer.trace.id;
        let slot = self.slots.entry(key.clone()).or_default();
        slot.changes += 1;
        slot.states.retain(State::is_alive);
        slot.states.push(state);
        if slot.states.len() > STATES {
            let oldest = slot.states.remove(0);
            if let Some(kept) = oldest.kept {
                self.kept_bytes -= oldest.bytes;
                self.order.remove(&kept.used);
                gone.push(kept.form);
            }
        }
        if let Some(form) = keep {
            self.keep(key, id, form, budget, gone);
        }
    }

    /// Holds `form` for the state `id`, which has just been used, and lets
    /// others go for it. One value can stand for several states; it counts once,
    /// at the state used last. One larger than the whole budget is not held: it
    /// would push out all the others and then itself.
    fn keep(&mut self, key: &FormKey, id: u64, form: Form, budget: usize, gone: &mut Vec<Form>) {
        let Some(slot) = self.slots.get_mut(key) else {
            return;
        };
        // On a hit the budget already holds this exact value. Move its
        // existing order entry; no temporary eviction, key clone or charge.
        if let Some(state) = slot.states.iter_mut().find(|state| state.answer.trace.id == id)
            && let Some(kept) = &mut state.kept
            && Arc::ptr_eq(&kept.form, &form)
        {
            if kept.used != self.clock && let Some(entry) = self.order.remove(&kept.used) {
                self.clock += 1;
                kept.used = self.clock;
                self.order.insert(kept.used, entry);
            }
            return;
        }
        for state in &mut slot.states {
            if let Some(kept) = state.kept.take_if(|kept| Arc::ptr_eq(&kept.form, &form)) {
                self.kept_bytes -= state.bytes;
                self.order.remove(&kept.used);
                gone.push(kept.form);
            }
        }
        match slot.states.iter_mut().find(|state| state.answer.trace.id == id) {
            Some(state) if state.bytes <= budget => {
                self.clock += 1;
                state.kept = Some(Kept { form, used: self.clock });
                self.kept_bytes += state.bytes;
                self.order.insert(self.clock, (key.clone(), id));
                self.shrink(budget, gone);
            }
            Some(_) | None => gone.push(form),
        }
    }

    /// Lets the longest unused forms go until at most `budget` bytes are kept.
    /// They are freed by the caller, after the lock.
    fn shrink(&mut self, budget: usize, gone: &mut Vec<Form>) {
        while self.kept_bytes > budget {
            let Some((_, (key, id))) = self.order.pop_first() else {
                return;
            };
            let state = self.slots.get_mut(&key).and_then(|slot| slot.states.iter_mut().find(|state| state.answer.trace.id == id));
            if let Some(state) = state
                && let Some(kept) = state.kept.take()
            {
                self.kept_bytes -= state.bytes;
                gone.push(kept.form);
            }
        }
    }

    fn forget(&mut self, store: StoreId, gone: &mut Vec<Form>) {
        let Self { slots, kept_bytes, order, .. } = self;
        slots.retain(|key, slot| {
            if key.tag.store != store {
                return true;
            }
            for state in slot.states.drain(..) {
                if let Some(kept) = state.kept {
                    *kept_bytes -= state.bytes;
                    order.remove(&kept.used);
                    gone.push(kept.form);
                }
            }
            slot.changes += 1;
            !slot.builds.is_empty()
        });
    }

    /// Takes out the forms nobody holds any more, each time the table has
    /// doubled.
    fn sweep(&mut self) {
        if self.slots.len() < self.sweep_at.max(SWEEP_FROM) {
            return;
        }
        self.prune_dead();
    }

    fn prune_dead(&mut self) {
        self.slots.retain(|_, slot| {
            slot.states.retain(State::is_alive);
            !slot.states.is_empty() || !slot.builds.is_empty()
        });
        self.sweep_at = self.slots.len() * 2;
    }
}

/// Takes a build off the table when it ends, by a panic too, and wakes whoever
/// waits for it.
struct Running<'a> {
    shared: &'a Shared,
    key: &'a FormKey,
    id: u64,
    /// No other build waits for this one ([`Shared::running`]).
    outermost: bool,
}

impl<'a> Running<'a> {
    fn start(shared: &'a Shared, key: &'a FormKey, id: u64, outermost: bool) -> Self {
        if outermost {
            shared.running.fetch_add(1, Ordering::Relaxed);
        }
        Self { shared, key, id, outermost }
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if self.outermost {
            self.shared.running.fetch_sub(1, Ordering::Relaxed);
        }
        {
            let mut table = self.shared.lock();
            let unused = table.slots.get_mut(self.key).is_some_and(|slot| {
                slot.builds.retain(|build| build.id != self.id);
                slot.builds.is_empty() && slot.states.is_empty()
            });
            if unused {
                table.slots.remove(self.key);
            }
        }
        self.shared.finished.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::load_steps::LoadStepContext;
    use crate::tag_files::test_kits::{definitions_root, documents_in, open_document};
    use blam_tags::game::GameId;
    use blam_tags::{OpenTags, TagFile};

    const OWN: (&[u8; 4], &str) = (b"bitm", r"a\own");
    const OTHER: &str = r"a\other";

    fn bitmap() -> TagFile {
        TagFile::new(definitions_root().join("halo3_mcc").join("bitmap.json")).expect("the bitmap definition loads")
    }

    /// Whether another bitmap is there: a form of two inputs, one of which may
    /// be missing.
    #[derive(Debug, PartialEq)]
    struct Beside {
        found: bool,
    }

    impl RuntimeTag for Beside {
        type Params = &'static str;
        const LAYER: u8 = layer::LEAF;

        fn build(cx: &BuildContext<'_>, other: &&'static str) -> Result<Self, TagLoadError> {
            cx.own_raw()?;
            let step = LoadStepContext::new(GameId::Halo3, cx);
            step.note(format!("looked for {other}"));
            let found = match step.raw((b"bitm", *other)) {
                Ok(_) => true,
                Err(TagLoadError::NotFound { .. }) => false,
                Err(error) => return Err(error),
            };
            Ok(Self { found })
        }

        fn heap_bytes(&self) -> usize {
            0
        }

        fn same(&self, old: &Self) -> bool {
            self == old
        }
    }

    /// A form of a [`Beside`]: it reads the other tag only through that one.
    struct Over(Arc<Beside>);

    impl RuntimeTag for Over {
        type Params = ();
        const LAYER: u8 = layer::GEOMETRY;

        fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
            Ok(Self(cx.runtime::<Beside>(cx.key(), &OTHER)?))
        }

        fn heap_bytes(&self) -> usize {
            0
        }
    }

    /// Asks for itself.
    #[derive(Debug)]
    struct Around;

    impl RuntimeTag for Around {
        type Params = ();
        const LAYER: u8 = layer::LEAF;

        fn build(cx: &BuildContext<'_>, params: &()) -> Result<Self, TagLoadError> {
            cx.runtime::<Self>(cx.key(), params).map(|_| Self)
        }

        fn heap_bytes(&self) -> usize {
            0
        }
    }

    #[test]
    fn load_stats_are_shared_by_clones_and_nested_builds() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        let tags = kit.tags_with_load_stats();
        let worker = tags.clone();
        let skim = worker.skim(OWN).unwrap();
        let form = worker.runtime::<Over>(OWN, &()).unwrap();
        assert!(!form.0.found);
        assert!(Arc::ptr_eq(&form, &tags.runtime::<Over>(OWN, &()).unwrap()));
        assert!(tags.finish().get(skim.key()).is_some_and(|version| version.same(skim.version())));

        let stats = tags.load_stats().unwrap();
        assert_eq!(stats.raw_requests, 2, "the form's own document and its missing dependency");
        assert_eq!(stats.skim_requests, 1);
        assert_eq!(stats.forms_built, 2);
        assert_eq!(stats.forms_served, 1);
        assert_eq!(stats.single_state_reads, 1);
        assert_eq!(stats.form_bytes_estimated, (size_of::<Over>() + size_of::<Beside>()) as u64);
        assert!(kit.tags().load_stats().is_none());
        assert_eq!(kit.tags_with_load_stats().load_stats().unwrap(), Default::default());
    }

    #[test]
    fn a_form_is_made_again_when_a_load_steps_missing_input_appears_or_changes() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        let before = kit.tags().runtime::<Beside>(OWN, &OTHER).unwrap();
        let over = kit.tags().runtime::<Over>(OWN, &()).unwrap();
        assert!(!before.found);
        assert!(Arc::ptr_eq(&before, &over.0));
        assert!(Arc::ptr_eq(&over, &kit.tags().runtime::<Over>(OWN, &()).unwrap()), "nothing changed");

        open_document(&kit, &open, *OWN.0, OTHER, bitmap());
        assert!(kit.tags().runtime::<Beside>(OWN, &OTHER).unwrap().found);
        assert!(kit.tags().runtime::<Over>(OWN, &()).unwrap().0.found, "an input of an input");
        assert_eq!(kit.forms().stats().built, 4);

        open_document(&kit, &open, *OWN.0, OTHER, bitmap());
        let changed = kit.tags();
        assert!(changed.runtime::<Over>(OWN, &()).unwrap().0.found);
        assert_eq!(changed.finish().len(), 2);
        assert_eq!(kit.forms().stats().built, 6, "the input's new version invalidates both forms");
    }

    /// The tag was edited and the form came out the same: holders keep theirs.
    /// The notes of a form go to every job that gets it.
    #[test]
    fn a_rebuilt_form_that_is_the_same_is_the_old_one() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        let before = kit.tags().runtime::<Beside>(OWN, &OTHER).unwrap();
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        for _ in 0..2 {
            let tags = kit.tags();
            assert!(Arc::ptr_eq(&before, &tags.runtime::<Beside>(OWN, &OTHER).unwrap()));
            assert_eq!(tags.report().notes(), [Arc::<str>::from(r"looked for a\other")]);
            assert_eq!(tags.finish().len(), 2, "the job depends on both tags, also when it was served");
        }
        let stats = kit.forms().stats();
        assert_eq!((stats.built, stats.rebuilt_same, stats.served), (2, 1, 1));
    }

    #[test]
    fn a_form_that_asks_for_itself_is_an_error() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        assert!(matches!(kit.tags().runtime::<Around>(OWN, &()), Err(TagLoadError::Cyclic { .. })));
    }

    #[test]
    fn threads_that_ask_for_one_form_build_it_once() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        let together = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let tags = kit.tags();
                    together.wait();
                    assert!(!tags.runtime::<Beside>(OWN, &OTHER).unwrap().found);
                });
            }
        });
        assert_eq!(kit.forms().stats().built, 1);
    }

    #[test]
    fn the_budget_lets_go_only_of_what_nobody_holds() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *OWN.0, OWN.1, bitmap());
        let held = kit.tags().runtime::<Beside>(OWN, &OTHER).unwrap();
        assert_eq!(kit.forms().stats().kept, 1);
        kit.forms().trim(0);
        assert_eq!((kit.forms().stats().kept, kit.forms().stats().kept_bytes), (0, 0));
        assert!(Arc::ptr_eq(&held, &kit.tags().runtime::<Beside>(OWN, &OTHER).unwrap()));
        kit.forms().trim(0);
        drop(held);
        kit.forms().trim(0);
        assert!(kit.forms().0.lock().slots.is_empty());
        kit.tags().runtime::<Beside>(OWN, &OTHER).unwrap();
        assert_eq!(kit.forms().stats().built, 2);
        kit.forms().forget(kit.store().id());
        assert_eq!(kit.forms().stats().kept, 0);
    }
}
