//! The process's media library: its decode threads, the FMOD banks and Wwise
//! packages that are open, and the decoded clips, under one budget for
//! everything that plays. A scene's session (through
//! [`MediaService`](super::MediaService)), a clip player and an extractor
//! share one library, so nothing is opened or decoded twice.
//!
//! - **A clip is named by its content**: the same recording of two tags, two
//!   scenes or two sessions is decoded once. A tag edit gives a recording
//!   another name and never reaches the library.
//! - **Threads start with the first request** and wait without a timeout while
//!   there is nothing to do. They never hold a lock while they read or decode.
//! - **Clips go least recently used first** when their bytes pass the budget,
//!   never while someone holds the clip or its samples.
//! - **Bank and package files are opened once** and stay open until
//!   [`MediaLibrary::files_changed`] names them. What was being read across
//!   that change is read again, so a delayed result of the old file never
//!   lands (readiness-reach.md #8, language-switch.md).
//! - **Wwise banks**: each bank's records are read once per folder and
//!   language and live as long as a graph somebody plays from holds them.

use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use blam_sim::sound::sound_banks::{BankRequest, BankScope, StreamingPack};
use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::{MediaId, StableHasher};
use blam_sim::sound::sound_media::{InlineCodec, MediaSource, PlannedMedia, WemLocation};
use blam_tags::audio::banks::{SoundBanks, bank_files};
use blam_tags::audio::{DecodedPcm, fmod_bank_dir};

use super::cache::{ClipCache, Origin, is_retryable};
use super::decode::{DecodeError, clip_from_pcm, decode_measured};
use super::{Clip, MediaStats};
use crate::wwise::graph::{BankRecords, H4_BANK_VERSION};
use crate::wwise::{WwiseGraph, WwisePackages};

/// Called once, on a thread of the library, when what was pending is done.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// A recording only the caller can read: Campaign Evolved's, out of its paks
/// (this crate has no `iostore`). Runs on a worker of the library.
pub type ForeignRead = Box<dyn FnOnce() -> Result<DecodedPcm, String> + Send>;

/// How long a failure that was already told stands for whoever asks again,
/// when a change on disk may have cured it. A caller that asks every frame
/// gets one attempt a second.
const CLIP_FAILURE_STANDS: Duration = Duration::from_secs(1);

/// The same for banks. A session asks again after 100 ms of its own time at
/// the earliest, which may run a little ahead of the clock.
const BANKS_FAILURE_STANDS: Duration = Duration::from_millis(50);

/// The library's threads and memory.
#[derive(Debug, Clone)]
pub struct LibraryConfig {
    /// Decode threads. 0: decode in the request itself (tests, tools).
    pub workers: usize,
    /// Bytes of decoded clips to keep, for player and scene together.
    pub budget: usize,
}

impl Default for LibraryConfig {
    fn default() -> Self {
        LibraryConfig { workers: 2, budget: 256 << 20 }
    }
}

/// Where a clip stands.
#[derive(Debug, Clone)]
pub enum ClipState {
    Pending,
    Ready(Arc<Clip>),
    /// With the reason [`is_retryable`] judges.
    Failed(SilenceReason, Arc<str>),
}

/// The banks of a scene, read.
#[derive(Clone)]
pub struct WwiseLibrary {
    pub packages: Arc<WwisePackages>,
    pub graph: Arc<WwiseGraph>,
}

/// Where the banks of a scene stand.
#[derive(Clone)]
pub enum BanksState {
    /// With the graph of the banks read so far.
    Loading(Option<Arc<WwiseGraph>>),
    Ready(WwiseLibrary),
    Failed(SilenceReason, Arc<str>),
}

/// The process's decoders, open banks and decoded clips. Clone it freely; any
/// thread. See the module documentation.
#[derive(Clone)]
pub struct MediaLibrary {
    shared: Arc<Shared>,
    /// `None` for the library's own threads: they are no reason to stay.
    _owner: Option<Arc<Owner>>,
}

/// The library as its users hold it: the threads end with the last of them.
struct Owner(Arc<Shared>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.state().closed = true;
        self.0.work.notify_all();
    }
}

struct Shared {
    config: LibraryConfig,
    state: Mutex<State>,
    /// Something came into line, or the library closes.
    work: Condvar,
    /// Answers given so far ([`MediaLibrary::answered`]).
    answered: AtomicU64,
    /// [`State::changes`], to look at without the lock.
    changes: AtomicU64,
    fmod: Opened<FmodKey, Arc<SoundBanks>>,
    packages: Opened<PackagesKey, Arc<OpenPackages>>,
}

struct State {
    clips: ClipCache,
    /// Clips asked for and not decoded yet.
    jobs: HashMap<u64, Job>,
    /// Clips that could not be decoded.
    failures: HashMap<u64, Failure>,
    loads: Vec<BankLoad>,
    /// What to do next. A clip whose job is gone or running is passed over.
    line: VecDeque<Task>,
    /// Clips nobody waits for, behind everything in `line`.
    behind: VecDeque<u64>,
    threads: usize,
    closed: bool,
    decodes: u64,
    /// Times files were said to have changed.
    changes: u64,
}

enum Task {
    Clip(u64),
    Banks(Arc<BankRequest>),
}

/// A clip to be decoded.
struct Job {
    /// Taken by the thread that does it.
    work: Option<Work>,
    /// Askers that take their question back when they no longer want the clip.
    waiting: u32,
    /// Somebody asked who does not.
    asked: bool,
    wakes: Vec<Wake>,
}

/// Who asks for a clip.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Asker {
    /// A session: it looks for the answer itself and says when it no longer
    /// waits ([`MediaLibrary::withdraw`]).
    Session,
    /// Anybody else.
    Caller,
    /// Nobody waits.
    Prefetch,
}

impl Job {
    fn new(work: Work) -> Self {
        Job { work: Some(work), waiting: 0, asked: false, wakes: Vec::new() }
    }

    fn join(&mut self, asker: Asker, wake: Option<&Wake>) {
        match asker {
            Asker::Session => self.waiting += 1,
            Asker::Caller => self.asked = true,
            Asker::Prefetch => {}
        }
        add_wake(&mut self.wakes, wake);
    }

    fn is_wanted(&self) -> bool {
        self.asked || self.waiting > 0
    }
}

/// Remember `wake`, once however often its owner asks.
fn add_wake(wakes: &mut Vec<Wake>, wake: Option<&Wake>) {
    if let Some(wake) = wake
        && !wakes.iter().any(|known| Arc::ptr_eq(known, wake))
    {
        wakes.push(Arc::clone(wake));
    }
}

/// What a clip is made from.
enum Work {
    Decode(PlannedMedia),
    Read { key: u64, read: Option<ForeignRead> },
    /// A read of a bank a test drives.
    #[cfg(test)]
    Bank(Box<dyn FnMut() -> Decoded + Send>),
}

/// A clip, and `(decoded, declared)` frames when it is short of its declared
/// length.
type Decoded = Result<(Clip, Option<(u64, u64)>), DecodeError>;

impl Work {
    fn origin(&self) -> Origin {
        match self {
            Work::Decode(planned) => match &planned.media.source {
                MediaSource::InTag { .. } | MediaSource::Synthetic { .. } | MediaSource::WwiseEvent { .. } => Origin::Content,
                MediaSource::Fmod { .. } => Origin::Bank,
                MediaSource::Wem { packages, .. } => Origin::Packages(Arc::clone(packages)),
            },
            Work::Read { .. } => Origin::Foreign,
            #[cfg(test)]
            Work::Bank(_) => Origin::Bank,
        }
    }

    fn run(&mut self, library: &MediaLibrary) -> Decoded {
        match self {
            Work::Decode(planned) => {
                let planned = &*planned;
                guarded(|| planned.media.label(None), || decode_measured(planned, library))
            }
            Work::Read { key, read } => {
                let Some(read) = read.take() else { return Err((SilenceReason::MissingMedia, "read once already".to_owned())) };
                guarded(
                    || format!("recording {key:016x}"),
                    || {
                        let pcm = read().map_err(|detail| (SilenceReason::MissingMedia, detail))?;
                        clip_from_pcm(MediaId(*key), pcm, Vec::new()).map(|clip| (clip, None))
                    },
                )
            }
            #[cfg(test)]
            Work::Bank(read) => read(),
        }
    }

    /// Whether a change of bank or package files makes its result another one,
    /// and it can be done again.
    fn follows_files(&self) -> bool {
        matches!(self.origin(), Origin::Bank | Origin::Packages(_))
    }
}

/// `read`, with a panic of a decoder or a bank reader reported as corrupt data
/// so that no asker goes unanswered.
fn guarded<T>(what: impl FnOnce() -> String, read: impl FnOnce() -> Result<T, DecodeError>) -> Result<T, DecodeError> {
    catch_unwind(AssertUnwindSafe(read)).unwrap_or_else(|_| Err((SilenceReason::CorruptData, format!("{}: the decoder panicked", what()))))
}

/// Something that could not be read.
struct Failure {
    reason: SilenceReason,
    detail: Arc<str>,
    /// An asker has heard of it.
    told: bool,
    at: Instant,
    origin: Origin,
    /// A failed tag read says nothing about another tag with the same samples.
    tag_read: Option<MediaId>,
}

impl Failure {
    fn new((reason, detail): DecodeError, told: bool, origin: Origin) -> Self {
        Failure { reason, detail: Arc::from(detail), told, at: Instant::now(), origin, tag_read: None }
    }

    /// Whether it is still the answer. Everyone who waited hears of it before
    /// a new attempt; one no change on disk can cure stands until the files
    /// change.
    fn stands(&self, how_long: Duration) -> bool {
        !self.told || !is_retryable(self.reason) || self.at.elapsed() < how_long
    }
}

/// The answer to a session or a caller.
#[derive(Debug)]
pub(super) enum Answer {
    Pending,
    /// `short`: `(decoded, declared)` frames of a clip that came back short of
    /// its declared length. It is this asker's; the next one reads again.
    Ready { clip: Arc<Clip>, short: Option<(u64, u64)> },
    Failed(SilenceReason, Arc<str>),
}

impl MediaLibrary {
    /// A library with nothing open and no thread running.
    pub fn new(config: LibraryConfig) -> Self {
        let state = State {
            clips: ClipCache::new(config.budget),
            jobs: HashMap::new(),
            failures: HashMap::new(),
            loads: Vec::new(),
            line: VecDeque::new(),
            behind: VecDeque::new(),
            threads: 0,
            closed: false,
            decodes: 0,
            changes: 0,
        };
        let shared = Arc::new(Shared {
            config,
            state: Mutex::new(state),
            work: Condvar::new(),
            answered: AtomicU64::new(0),
            changes: AtomicU64::new(0),
            fmod: Opened::default(),
            packages: Opened::default(),
        });
        MediaLibrary { _owner: Some(Arc::new(Owner(Arc::clone(&shared)))), shared }
    }

    /// Never blocks. The same content ([`MediaRef::content`], codec) of two
    /// tags is one clip. `wake` is called once when a pending one is done. A
    /// clip whose `Arc` someone holds is not dropped.
    ///
    /// [`MediaRef::content`]: blam_sim::sound::sound_media::MediaRef::content
    pub fn clip(&self, media: &PlannedMedia, wake: Option<&Wake>) -> ClipState {
        self.ask_recording(clip_key(media), media, Asker::Caller, wake, false).into()
    }

    /// Same budget, same workers, for what `read` gives. `key` names the
    /// content; `read` is dropped unrun if that clip is there or on its way.
    pub fn clip_from(&self, key: u64, read: ForeignRead, wake: Option<&Wake>) -> ClipState {
        self.ask(foreign_key(key), None, || Work::Read { key, read: Some(read) }, Asker::Caller, wake, false).into()
    }

    /// Like [`Self::clip`], but nobody waits: behind all others.
    pub fn prefetch(&self, media: &PlannedMedia) {
        let _ = self.ask_recording(clip_key(media), media, Asker::Prefetch, None, false);
    }

    /// The recording `key` names ([`clip_key`]) for a session, which looks for
    /// the answer itself ([`Self::answered`]) and takes the question back when
    /// it no longer waits ([`Self::withdraw`]). `anew`: its own retry schedule
    /// says that a failure it has heard of is to be tried again now.
    pub(super) fn ask_for_session(&self, key: u64, media: &PlannedMedia, anew: bool) -> Answer {
        self.ask_recording(key, media, Asker::Session, None, anew)
    }

    fn ask_recording(&self, key: u64, media: &PlannedMedia, asker: Asker, wake: Option<&Wake>, anew: bool) -> Answer {
        self.ask(key, tag_recording(media), || Work::Decode(media.clone()), asker, wake, anew)
    }

    fn ask(&self, key: u64, tag_read: Option<MediaId>, work: impl FnOnce() -> Work, asker: Asker, wake: Option<&Wake>, anew: bool) -> Answer {
        let mut state = self.shared.state();
        if asker == Asker::Prefetch && state.clips.contains(key) {
            return Answer::Pending;
        }
        if let Some((clip, short)) = state.clips.get(key) {
            return Answer::Ready { clip, short };
        }
        let State { jobs, line, .. } = &mut *state;
        if let Some(job) = jobs.get_mut(&key) {
            // From behind the others into line; its old place is passed over.
            let comes_forward = !job.is_wanted() && asker != Asker::Prefetch && job.work.is_some();
            job.join(asker, wake);
            if comes_forward {
                line.push_back(Task::Clip(key));
                self.shared.work.notify_one();
            }
            return Answer::Pending;
        }
        if let Some(failure) = state.failures.get_mut(&key) {
            if failure.tag_read.is_none_or(|id| tag_read == Some(id))
                && failure.stands(if anew { Duration::ZERO } else { CLIP_FAILURE_STANDS })
            {
                failure.told |= asker != Asker::Prefetch;
                return Answer::Failed(failure.reason, Arc::clone(&failure.detail));
            }
            state.failures.remove(&key);
        }
        if !self.has_threads(&mut state) {
            drop(state);
            return self.decode_clip(key, work(), true);
        }
        let mut job = Job::new(work());
        job.join(asker, wake);
        state.jobs.insert(key, job);
        match asker {
            Asker::Session | Asker::Caller => state.line.push_back(Task::Clip(key)),
            Asker::Prefetch => state.behind.push_back(key),
        }
        drop(state);
        self.shared.work.notify_one();
        Answer::Pending
    }

    /// The clip `key` names if it is there, marking it used.
    pub(super) fn ready(&self, key: u64) -> Option<Arc<Clip>> {
        let mut state = self.shared.state();
        state.clips.peek(key)?;
        state.clips.get(key).map(|(clip, _)| clip)
    }

    /// The same without marking it used.
    pub(super) fn peek(&self, key: u64) -> Option<Arc<Clip>> {
        self.shared.state().clips.peek(key).map(Arc::clone)
    }

    /// Whether a session's question is still to be answered.
    pub(super) fn is_pending(&self, key: u64) -> bool {
        self.shared.state().jobs.contains_key(&key)
    }

    /// A session no longer waits for `key`. What nobody else asked for and no
    /// thread has begun is not decoded.
    pub(super) fn withdraw(&self, key: u64) {
        let mut state = self.shared.state();
        let Some(job) = state.jobs.get_mut(&key) else { return };
        job.waiting = job.waiting.saturating_sub(1);
        if !job.is_wanted() && job.work.is_some() {
            state.jobs.remove(&key);
        }
    }

    /// Answers given so far: a session looks for its own only when there are
    /// new ones.
    pub(super) fn answered(&self) -> u64 {
        self.shared.answered.load(Ordering::Acquire)
    }

    /// Times files changed ([`Self::files_changed`]): what failed before the
    /// last one may be asked for again.
    pub(super) fn changes(&self) -> u64 {
        self.shared.changes.load(Ordering::Acquire)
    }

    /// Whether everything is done in the request itself.
    pub(super) fn is_synchronous(&self) -> bool {
        self.shared.config.workers == 0
    }

    /// A clip that was held was let go: the budget counts again.
    pub(super) fn trim(&self) {
        self.shared.state().clips.trim();
    }

    /// How many of the clips `keys` names are there, and their bytes.
    pub(super) fn count(&self, keys: &HashSet<u64>) -> (usize, usize) {
        let state = self.shared.state();
        keys.iter().filter_map(|&key| state.clips.peek(key)).fold((0, 0), |(clips, bytes), clip| (clips + 1, bytes + clip.bytes()))
    }

    /// Do `work` on this thread and keep its result. `here`: the asker itself
    /// does it and gets the answer; else it is there for whoever waits.
    fn decode_clip(&self, key: u64, mut work: Work, here: bool) -> Answer {
        let origin = work.origin();
        loop {
            let changes = self.shared.state().changes;
            let result = work.run(self);
            let mut state = self.shared.state();
            state.decodes += 1;
            if work.follows_files() && state.changes != changes {
                // Read while the files changed.
                continue;
            }
            let job = state.jobs.remove(&key);
            // Nobody waits for a prefetched clip: a short one would lie there
            // unasked for, and its failure is no news to anybody.
            let wanted = job.as_ref().is_some_and(Job::is_wanted);
            let answer = match result {
                Ok((clip, short)) => {
                    let clip = Arc::new(clip);
                    if short.is_none() || (wanted && !here) {
                        state.clips.insert(key, Arc::clone(&clip), origin, short);
                    }
                    Answer::Ready { clip, short }
                }
                Err(error) => {
                    let mut failure = Failure::new(error, here || !wanted, origin);
                    if matches!(failure.reason, SilenceReason::Stale | SilenceReason::MissingMedia)
                        && let Work::Decode(media) = &work
                    {
                        failure.tag_read = tag_recording(media);
                    }
                    let answer = Answer::Failed(failure.reason, Arc::clone(&failure.detail));
                    // Whoever decodes in the request says itself when to ask
                    // again.
                    if !here || !is_retryable(failure.reason) {
                        state.failures.insert(key, failure);
                    }
                    answer
                }
            };
            self.shared.answered.fetch_add(1, Ordering::Release);
            drop(state);
            for wake in job.into_iter().flat_map(|job| job.wakes) {
                wake();
            }
            return answer;
        }
    }

    /// The graph of these banks. Each bank's records are read once per folder
    /// and language, whatever scene asks.
    pub fn banks(&self, request: &Arc<BankRequest>, wake: Option<&Wake>) -> BanksState {
        let mut state = self.shared.state();
        if let Some(at) = state.loads.iter().position(|load| load.is_of(request)) {
            if let Some(answer) = state.loads[at].tell(request, wake) {
                return answer;
            }
            state.loads.swap_remove(at);
        }
        // A graph nobody plays from any more is gone; so is its row.
        state.loads.retain(BankLoad::is_alive);
        if !self.has_threads(&mut state) {
            drop(state);
            return self.load_banks(request, true);
        }
        state.loads.push(BankLoad {
            request: Arc::clone(request),
            equivalents: Vec::new(),
            stage: BankStage::Loading(None),
            wakes: wake.into_iter().map(Arc::clone).collect(),
        });
        // Everything else of the scene waits for its banks.
        state.line.push_front(Task::Banks(Arc::clone(request)));
        drop(state);
        self.shared.work.notify_one();
        BanksState::Loading(None)
    }

    /// Read the banks of `request` on this thread and keep the result, as
    /// [`Self::decode_clip`] does.
    fn load_banks(&self, request: &Arc<BankRequest>, here: bool) -> BanksState {
        loop {
            let changes = self.shared.state().changes;
            let result = guarded(|| format!("the banks of {}", request.packages.display()), || self.read_banks(request, (!here).then_some(changes)));
            let mut state = self.shared.state();
            if state.changes != changes {
                continue;
            }
            let known = state.loads.iter().position(|load| load.is_of(request)).map(|at| state.loads.swap_remove(at));
            let (stage, answer) = match result {
                Ok(library) => {
                    let WwiseLibrary { packages, graph } = library.clone();
                    // Its row and the thread's task have the request; a third
                    // is an asker's. With none left the graph would lie there
                    // unasked for.
                    let awaited = !here && known.as_ref().is_some_and(BankLoad::is_awaited);
                    let stage = BankStage::Ready { packages, graph: Arc::downgrade(&graph), untold: awaited.then_some(graph) };
                    (Some(stage), BanksState::Ready(library))
                }
                Err(error) => {
                    let failure = Failure::new(error, here, Origin::Packages(Arc::clone(&request.packages)));
                    let answer = BanksState::Failed(failure.reason, Arc::clone(&failure.detail));
                    let kept = !here || !is_retryable(failure.reason);
                    (kept.then_some(BankStage::Failed(failure)), answer)
                }
            };
            if let Some(stage) = stage {
                state.loads.push(BankLoad { request: Arc::clone(request), equivalents: Vec::new(), stage, wakes: Vec::new() });
            }
            self.shared.answered.fetch_add(1, Ordering::Release);
            drop(state);
            for wake in known.into_iter().flat_map(|load| load.wakes) {
                wake();
            }
            return answer;
        }
    }

    /// Hand out the graph of the banks read so far.
    fn publish(&self, request: &Arc<BankRequest>, graph: WwiseGraph, changes: u64) {
        let graph = Arc::new(graph);
        let mut state = self.shared.state();
        if state.changes == changes
            && let Some(load) = state.loads.iter_mut().find(|load| load.is_of(request))
            && let BankStage::Loading(partial) = &mut load.stage
        {
            *partial = Some(graph);
            self.shared.answered.fetch_add(1, Ordering::Release);
        }
    }

    /// Read the banks of `request` in the order asked for, or all in lookup
    /// order ([`WwisePackages::requested`]).
    ///
    /// When `changes` is given, after each demanded bank with records, while more remain,
    /// the graph of those read so far is handed out (readiness per bank:
    /// h2amp-ready.md #1, h2amp-registration.md #1; a post waits only for the
    /// banks its event needs), with the rest in [`WwiseGraph::pending`].
    ///
    /// When no bank has records the load fails: `UnsupportedVersion` if some
    /// were refused for it, else with the first bank's own reason, else
    /// `BankUnavailable`.
    fn read_banks(&self, request: &Arc<BankRequest>, changes: Option<u64>) -> Result<WwiseLibrary, DecodeError> {
        let open = self.open_packages(request)?;
        let packages = &open.packages;
        let (ids, missing) = packages.requested(&request.scope);
        let demanded = match &request.scope {
            BankScope::All => None,
            BankScope::Demand { banks, .. } => Some(banks.iter().map(|name| name.to_string()).collect::<Vec<_>>()),
        };
        let mut read: Vec<Arc<BankRecords>> = Vec::with_capacity(ids.len());
        let mut failed = Vec::new();
        let mut first_failure = None;
        for (index, &id) in ids.iter().enumerate() {
            match open.records(id) {
                Ok(records) => read.push(records),
                Err((reason, detail)) => {
                    first_failure.get_or_insert(reason);
                    failed.push(detail);
                    continue;
                }
            }
            let rest = ids.get(index + 1..).unwrap_or_default();
            if let Some(changes) = changes
                && demanded.is_some()
                && !rest.is_empty()
            {
                let mut partial = WwiseGraph::of(read.clone());
                if !partial.is_empty() {
                    partial.demanded.clone_from(&demanded);
                    partial.missing.clone_from(&missing);
                    partial.pending = rest.to_vec();
                    self.publish(request, partial, changes);
                }
            }
        }
        let mut graph = WwiseGraph::of(read);
        if graph.is_empty() {
            let folder = request.packages.display();
            let (reason, detail) = match graph.refused.first() {
                Some((bank, version)) => (
                    SilenceReason::UnsupportedVersion,
                    format!("{folder}: bank {bank} is version {version}; Halo 4 and H2AMP accept only version {H4_BANK_VERSION} (`0x1413B19F0` / `0x1413AF0A0`, result 64); no bank was read"),
                ),
                None => (first_failure.unwrap_or(SilenceReason::BankUnavailable), format!("{folder}: no bank with records ({})", packages.describe_opened())),
            };
            return Err((reason, if missing.is_empty() { detail } else { format!("{detail}; {}", missing.join("; ")) }));
        }
        let unmet = graph.missing_dependencies();
        graph.diagnostics.extend(failed.into_iter().chain(unmet).chain(missing.iter().cloned()));
        graph.demanded = demanded;
        graph.missing = missing;
        Ok(WwiseLibrary { packages: Arc::clone(packages), graph: Arc::new(graph) })
    }

    /// Open FMOD banks of a kit and language; workers only (it may read the
    /// bank's index).
    pub fn fmod(&self, tags_root: &Path, language: Option<&str>) -> Result<Arc<SoundBanks>, String> {
        let key = FmodKey { tags_root: Arc::from(tags_root), language: language.map(Arc::from) };
        self.shared.fmod.open(&key, || {
            // Another language's set has the shared `sfx.fsb` open already.
            let open = self.shared.fmod.values();
            let mut shared = |path: &Path| open.iter().flat_map(|set| set.opened()).find(|(known, _, _)| *known == path).map(|(_, bank, _)| Arc::clone(bank));
            SoundBanks::open_pc_language_reusing(tags_root, language, &mut shared).map(Arc::new)
        })
    }

    /// The packages of `folder` for `language`, as the last bank request for
    /// them had them opened: a recording names no package list.
    pub(super) fn packages(&self, folder: &Path, language: Option<&str>) -> Result<Arc<WwisePackages>, DecodeError> {
        let named = |key: &PackagesKey| *key.folder == *folder && key.language.as_deref() == language;
        let key = self
            .shared
            .packages
            .last_key(|key| named(key) && key.packs.is_some())
            .or_else(|| self.shared.packages.last_key(named))
            .unwrap_or_else(|| PackagesKey { folder: Arc::from(folder), language: language.map(Arc::from), packs: None });
        let request = BankRequest { packages: key.folder, language: key.language, scope: BankScope::All, packs: key.packs };
        self.open_packages(&request).map(|open| Arc::clone(&open.packages))
    }

    fn open_packages(&self, request: &BankRequest) -> Result<Arc<OpenPackages>, DecodeError> {
        self.shared.packages.open(&PackagesKey::of(request), || {
            let packages = WwisePackages::open(request)?;
            Ok(Arc::new(OpenPackages { packages: Arc::new(packages), records: Mutex::default() }))
        })
    }

    /// These bank or package files changed on disk; empty: anything may have.
    /// Closes them and forgets the clips made from them. Tag files are no
    /// business of the library.
    pub fn files_changed(&self, files: &[PathBuf]) {
        let changed = Changed::of(files);
        // Paths are compared as the disk spells them, so without the lock:
        // clips that come in meanwhile are not known to be untouched.
        let (banks, folders): (HashSet<Arc<Path>>, HashSet<Arc<Path>>) = {
            let state = self.shared.state();
            let banks = state.clips.sources().filter(|(origin, _)| **origin == Origin::Bank).filter_map(|(_, clip)| clip.bank.clone()).collect();
            let folders = state
                .clips
                .sources()
                .filter_map(|(origin, _)| match origin {
                    Origin::Packages(folder) => Some(Arc::clone(folder)),
                    Origin::Content | Origin::Bank | Origin::Foreign => None,
                })
                .collect();
            (banks, folders)
        };
        let untouched_banks: HashSet<Arc<Path>> = banks.into_iter().filter(|bank| !changed.names(bank)).collect();
        let untouched_folders: HashSet<Arc<Path>> = folders.into_iter().filter(|folder| !changed.touches(folder)).collect();
        self.shared.fmod.close(|key| {
            let folder = fmod_bank_dir(&key.tags_root);
            bank_files(key.language.as_deref()).iter().any(|(name, _)| changed.names(&folder.join(name)))
        });
        // Every package of a folder: which one a file comes from depends on
        // all of them.
        self.shared.packages.close(|key| changed.touches(&key.folder));

        let mut state = self.shared.state();
        // From here on, what was begun before is read again.
        state.changes += 1;
        self.shared.changes.store(state.changes, Ordering::Release);
        state.clips.forget(|origin, clip| match origin {
            Origin::Content => false,
            Origin::Bank => clip.bank.as_ref().is_none_or(|bank| !untouched_banks.contains(bank)),
            Origin::Packages(folder) => !untouched_folders.contains(folder),
            Origin::Foreign => changed.all,
        });
        state.failures.retain(|_, failure| failure.origin == Origin::Content);
        // Unrelated graphs still answer as before. An affected load restarts
        // on its worker and stops offering the old prefix immediately.
        state.loads.retain_mut(|load| {
            if !changed.touches(&load.request.packages) {
                return true;
            }
            if let BankStage::Loading(partial) = &mut load.stage {
                *partial = None;
                return true;
            }
            false
        });
    }

    /// Counts of the whole process; [`super::MediaService::stats`] has one
    /// session's.
    pub fn stats(&self) -> MediaStats {
        let state = self.shared.state();
        MediaStats {
            registered: state.clips.len() + state.jobs.len() + state.failures.len(),
            ready: state.clips.len(),
            pending: state.jobs.len(),
            failed: state.failures.len(),
            cached_bytes: state.clips.bytes(),
            pinned: state.clips.held(),
            evictions: state.clips.evictions(),
            decodes: state.decodes,
        }
    }

    /// Whether a thread will take what is put in line; the first request
    /// starts them.
    fn has_threads(&self, state: &mut State) -> bool {
        if state.threads == 0 {
            for index in 0..self.shared.config.workers {
                let library = MediaLibrary { shared: Arc::clone(&self.shared), _owner: None };
                let started = std::thread::Builder::new().name(format!("blam-audio media {index}")).spawn(move || library.work());
                if started.is_err() {
                    break;
                }
                state.threads += 1;
            }
        }
        state.threads > 0
    }

    /// One thread of the library.
    fn work(&self) {
        while let Some(task) = self.shared.next_task() {
            match task {
                Task::Clip(key) => {
                    let work = self.shared.state().jobs.get_mut(&key).and_then(|job| job.work.take());
                    if let Some(work) = work {
                        self.decode_clip(key, work, false);
                    }
                }
                Task::Banks(request) => {
                    self.load_banks(&request, false);
                }
            }
        }
    }
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Wait for the next thing to do; `None` when the library closes.
    fn next_task(&self) -> Option<Task> {
        let mut state = self.state();
        loop {
            if state.closed {
                return None;
            }
            if let Some(task) = state.line.pop_front() {
                return Some(task);
            }
            if let Some(key) = state.behind.pop_front() {
                return Some(Task::Clip(key));
            }
            state = self.work.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl From<Answer> for ClipState {
    fn from(answer: Answer) -> Self {
        match answer {
            Answer::Pending => ClipState::Pending,
            Answer::Ready { clip, .. } => ClipState::Ready(clip),
            Answer::Failed(reason, detail) => ClipState::Failed(reason, detail),
        }
    }
}

/// One [`BankRequest`] somebody asked for.
struct BankLoad {
    request: Arc<BankRequest>,
    /// Equal requests from other callers may outlive the original caller.
    equivalents: Vec<Weak<BankRequest>>,
    stage: BankStage,
    wakes: Vec<Wake>,
}

enum BankStage {
    /// With the graph of the banks read so far.
    Loading(Option<Arc<WwiseGraph>>),
    Ready {
        packages: Arc<WwisePackages>,
        /// Whoever plays from it holds it.
        graph: Weak<WwiseGraph>,
        /// The same until the first asker has it.
        untold: Option<Arc<WwiseGraph>>,
    },
    Failed(Failure),
}

impl BankLoad {
    fn is_of(&self, request: &Arc<BankRequest>) -> bool {
        Arc::ptr_eq(&self.request, request) || self.request == *request
    }

    /// Whether there is something to tell.
    fn is_alive(&self) -> bool {
        match &self.stage {
            BankStage::Loading(_) | BankStage::Failed(_) => true,
            BankStage::Ready { graph, .. } => graph.strong_count() > 0,
        }
    }

    /// The row and the worker hold the original request while it loads.
    fn is_awaited(&self) -> bool {
        Arc::strong_count(&self.request) > 2 || self.equivalents.iter().any(|request| request.strong_count() > 0)
    }

    /// The answer to an asker; `None` when the banks have to be read again.
    fn tell(&mut self, request: &Arc<BankRequest>, wake: Option<&Wake>) -> Option<BanksState> {
        match &mut self.stage {
            BankStage::Loading(partial) => {
                if !Arc::ptr_eq(&self.request, request) {
                    self.equivalents.retain(|known| known.strong_count() > 0);
                    let weak = Arc::downgrade(request);
                    if !self.equivalents.iter().any(|known| known.ptr_eq(&weak)) {
                        self.equivalents.push(weak);
                    }
                }
                let partial = partial.clone();
                add_wake(&mut self.wakes, wake);
                Some(BanksState::Loading(partial))
            }
            BankStage::Ready { packages, graph, untold } => {
                let graph = untold.take().or_else(|| graph.upgrade())?;
                Some(BanksState::Ready(WwiseLibrary { packages: Arc::clone(packages), graph }))
            }
            BankStage::Failed(failure) => {
                if !failure.stands(BANKS_FAILURE_STANDS) {
                    return None;
                }
                failure.told = true;
                Some(BanksState::Failed(failure.reason, Arc::clone(&failure.detail)))
            }
        }
    }
}

/// The FMOD banks of a kit for a language.
#[derive(Clone, PartialEq)]
struct FmodKey {
    tags_root: Arc<Path>,
    language: Option<Arc<str>>,
}

/// The Wwise packages of a folder for a language, and which of them.
#[derive(Clone, PartialEq)]
struct PackagesKey {
    folder: Arc<Path>,
    language: Option<Arc<str>>,
    packs: Option<Arc<[StreamingPack]>>,
}

impl PackagesKey {
    fn of(request: &BankRequest) -> Self {
        PackagesKey { folder: Arc::clone(&request.packages), language: request.language.clone(), packs: request.packs.clone() }
    }
}

/// Open packages, and the records of their banks somebody uses.
struct OpenPackages {
    packages: Arc<WwisePackages>,
    records: Mutex<HashMap<u32, Weak<BankRecords>>>,
}

impl OpenPackages {
    /// The records of bank `id`. Two threads that want the same bank read it
    /// once.
    fn records(&self, id: u32) -> Result<Arc<BankRecords>, DecodeError> {
        let mut known = lock(&self.records);
        if let Some(records) = known.get(&id).and_then(Weak::upgrade) {
            return Ok(records);
        }
        let records = BankRecords::read_id(&self.packages, id)?;
        known.insert(id, Arc::downgrade(&records));
        Ok(records)
    }
}

/// Things opened from disk, each once and by one thread at a time, kept until
/// their files change. What could not be opened is tried again by the next who
/// asks, in case its files were put back.
struct Opened<K, V> {
    kept: Mutex<Kept<K, V>>,
    opening: Mutex<()>,
}

struct Kept<K, V> {
    /// Keys in the order first asked for; `None`: closed since.
    items: Vec<(K, Option<V>)>,
    /// Times something was closed.
    closed: u64,
}

impl<K, V> Default for Opened<K, V> {
    fn default() -> Self {
        Opened { kept: Mutex::new(Kept { items: Vec::new(), closed: 0 }), opening: Mutex::new(()) }
    }
}

impl<K: Clone + PartialEq, V: Clone> Opened<K, V> {
    fn get(&self, key: &K) -> Option<V> {
        lock(&self.kept).items.iter().find(|(known, _)| known == key).and_then(|(_, value)| value.clone())
    }

    fn open<E>(&self, key: &K, open: impl FnOnce() -> Result<V, E>) -> Result<V, E> {
        if let Some(value) = self.get(key) {
            return Ok(value);
        }
        let _one_at_a_time = lock(&self.opening);
        if let Some(value) = self.get(key) {
            return Ok(value);
        }
        let closed = lock(&self.kept).closed;
        let value = open()?;
        let mut kept = lock(&self.kept);
        // What was opened while files were closed may be the old one.
        if kept.closed == closed {
            match kept.items.iter_mut().find(|(known, _)| known == key) {
                Some((_, slot)) => *slot = Some(value.clone()),
                None => kept.items.push((key.clone(), Some(value.clone()))),
            }
        }
        Ok(value)
    }

    /// Everything open.
    fn values(&self) -> Vec<V> {
        lock(&self.kept).items.iter().filter_map(|(_, value)| value.clone()).collect()
    }

    /// The last key first asked for that `named` accepts, open or not.
    fn last_key(&self, named: impl Fn(&K) -> bool) -> Option<K> {
        lock(&self.kept).items.iter().rev().map(|(key, _)| key).find(|key| named(key)).cloned()
    }

    fn close(&self, changed: impl Fn(&K) -> bool) {
        let mut kept = lock(&self.kept);
        kept.closed += 1;
        for (key, value) in &mut kept.items {
            if value.is_some() && changed(key) {
                *value = None;
            }
        }
    }
}

/// The files one [`MediaLibrary::files_changed`] names.
struct Changed {
    /// None was named: any may have changed.
    all: bool,
    files: Vec<PathBuf>,
}

impl Changed {
    fn of(files: &[PathBuf]) -> Self {
        let bank = |file: &Path| {
            let file = as_on_disk(file);
            // A bank's `.fsb.info` says how much of each recording plays: it
            // is part of the bank.
            if file.to_string_lossy().ends_with(".fsb.info") { file.with_extension("") } else { file }
        };
        Changed { all: files.is_empty(), files: files.iter().map(|file| bank(file)).collect() }
    }

    /// Whether `file` is one of them, or in a folder that is.
    fn names(&self, file: &Path) -> bool {
        if self.all {
            return true;
        }
        let file = as_on_disk(file);
        self.files.iter().any(|changed| file.starts_with(changed))
    }

    /// Whether one of them lies in `folder`, or is a folder it lies in.
    fn touches(&self, folder: &Path) -> bool {
        if self.all {
            return true;
        }
        let folder = as_on_disk(folder);
        self.files.iter().any(|changed| changed.starts_with(&folder) || folder.starts_with(changed))
    }
}

/// `path` in one spelling: as the disk has it, links followed, in lower case
/// (the kits live on file systems that ignore case). A file that is gone is
/// named through its folder.
fn as_on_disk(path: &Path) -> PathBuf {
    let through_folder = || Some(path.parent()?.canonicalize().ok()?.join(path.file_name()?));
    let path = path.canonicalize().ok().or_else(through_folder).unwrap_or_else(|| path.to_path_buf());
    PathBuf::from(path.into_os_string().to_ascii_lowercase())
}

/// The name of a clip in the library: what the recording is, not which tag it
/// is of.
pub(super) fn clip_key(planned: &PlannedMedia) -> u64 {
    let PlannedMedia { media, localized } = planned;
    let mut key = StableHasher::default();
    let name = |key: &mut StableHasher, name: Option<&str>| {
        key.u64(u64::from(name.is_some())).str(name.unwrap_or(""));
    };
    key.u64(media.content);
    // Reach's chunks are part of its clips.
    key.u64(media.reach_chunks.len() as u64);
    for chunk in &media.reach_chunks {
        key.u64(u64::from(chunk.end.to_bits())).u64(u64::from(chunk.can_transition));
    }
    match &media.source {
        MediaSource::InTag { codec, channels, sample_rate, stored_frames, samples } => {
            let codec = match codec {
                InlineCodec::OggVorbis => 0,
                InlineCodec::Opus => 1,
                InlineCodec::XboxAdpcm => 2,
                InlineCodec::Pcm { big_endian: false } => 3,
                InlineCodec::Pcm { big_endian: true } => 4,
            };
            // The game too: it says what the pieces are to each other.
            name(key.str("in tag"), samples.store.game().map(|game| game.as_str()));
            key.u64(codec).u64(u64::from(*channels)).u64(u64::from(*sample_rate)).u64(u64::from(stored_frames.is_some())).u64(stored_frames.unwrap_or(0));
        }
        MediaSource::Fmod { tags_root, subsound_id, key: leaf, language, allow_name_fallback, audition } => {
            key.str("fmod").str(&tags_root.to_string_lossy()).u64(subsound_id.map_or(u64::MAX, u64::from)).str(leaf);
            name(&mut key, language.as_deref());
            key.u64(u64::from(*allow_name_fallback)).u64(u64::from(*audition)).u64(localized.map_or(2, u64::from));
        }
        MediaSource::WwiseEvent { packages, event_id, language, .. } => {
            key.str("wwise event").str(&packages.to_string_lossy()).u64(u64::from(*event_id));
            name(&mut key, language.as_deref());
        }
        MediaSource::Wem { packages, language, file_id, bank_id, location, looping } => {
            let location = match location {
                WemLocation::Embedded => 0,
                // Both are the whole file of the stream package.
                WemLocation::Streamed | WemLocation::Prefetch => 1,
                WemLocation::External => 2,
            };
            key.str("wem").str(&packages.to_string_lossy()).u64(u64::from(*file_id)).u64(bank_id.map_or(u64::MAX, u64::from)).u64(location).u64(u64::from(*looping));
            name(&mut key, language.as_deref());
        }
        MediaSource::Synthetic { frames, channels, sample_rate, hertz, amplitude } => {
            key.str("synthetic").u64(*frames).u64(u64::from(*channels)).u64(u64::from(*sample_rate)).u64(u64::from(hertz.to_bits())).u64(u64::from(amplitude.to_bits()));
        }
    }
    key.finish()
}

/// The name of a caller's own recording, apart from all of [`clip_key`].
fn foreign_key(key: u64) -> u64 {
    let mut hasher = StableHasher::default();
    hasher.str("foreign").u64(key);
    hasher.finish()
}

fn tag_recording(planned: &PlannedMedia) -> Option<MediaId> {
    matches!(planned.media.source, MediaSource::InTag { .. }).then_some(planned.media.id)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use blam_sim::sound::sound_media::{MediaRef, wwise_package_dir};
    use blam_tags::audio::wwise::hash_name;
    use blam_tags::test_kits::{kit_tags, skip_missing};

    use super::*;

    fn library(workers: usize) -> MediaLibrary {
        MediaLibrary::new(LibraryConfig { workers, ..LibraryConfig::default() })
    }

    fn tone(tag: &str) -> PlannedMedia {
        PlannedMedia { media: Arc::new(MediaRef::synthetic(tag, 480, 1, 48_000, 440.0)), localized: None }
    }

    fn pcm(frames: usize) -> DecodedPcm {
        DecodedPcm { samples: vec![1; frames], channels: 1, sample_rate: 48_000 }
    }

    /// A wake that says so on the channel, and the channel.
    fn wake() -> (Wake, mpsc::Receiver<()>) {
        let (woken, wakes) = mpsc::channel();
        (Arc::new(move || woken.send(()).expect("the test listens")), wakes)
    }

    fn frames(state: ClipState) -> u64 {
        let ClipState::Ready(clip) = state else { panic!("{state:?}") };
        clip.frames
    }

    /// The recording is the name, not the tag it is of.
    #[test]
    fn two_tags_with_one_recording_share_its_clip() {
        let library = library(0);
        let (a, b) = (tone("a"), tone("b"));
        assert_ne!(a.media.id, b.media.id);
        let (ClipState::Ready(a), ClipState::Ready(b)) = (library.clip(&a, None), library.clip(&b, None)) else { panic!("not ready") };
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(library.stats().decodes, 1);
    }

    #[test]
    fn a_stale_tag_read_does_not_poison_the_same_recording_in_another_tag() {
        let library = library(0);
        let (old, intact) = (tone("old"), tone("intact"));
        let key = clip_key(&old);
        assert_eq!(key, clip_key(&intact));
        let mut failure = Failure::new((SilenceReason::Stale, "tag changed".to_owned()), false, Origin::Content);
        failure.tag_read = Some(old.media.id);
        library.shared.state().failures.insert(key, failure);
        assert!(matches!(library.ask(key, Some(old.media.id), || panic!("the same read is stale"), Asker::Caller, None, false),
            Answer::Failed(SilenceReason::Stale, _)));
        assert!(matches!(library.ask(key, Some(intact.media.id), || Work::Decode(intact.clone()), Asker::Caller, None, false),
            Answer::Ready { .. }));
    }

    #[test]
    fn threads_start_with_the_first_request_and_wake_once() {
        let library = library(1);
        assert_eq!(library.shared.state().threads, 0);
        let (wake, wakes) = wake();
        assert!(matches!(library.clip(&tone("a"), Some(&wake)), ClipState::Pending));
        assert_eq!(library.shared.state().threads, 1);
        wakes.recv().expect("woken");
        assert_eq!(frames(library.clip(&tone("a"), Some(&wake))), 480);
        // One question, one wake, though it was asked twice.
        drop((library, wake));
        assert!(wakes.recv().is_err());
    }

    #[test]
    fn a_foreign_recording_that_is_there_is_not_read_again() {
        let library = library(1);
        let (wake, wakes) = wake();
        assert!(matches!(library.clip_from(7, Box::new(|| Ok(pcm(100))), Some(&wake)), ClipState::Pending));
        wakes.recv().expect("woken");
        let again = library.clip_from(7, Box::new(|| panic!("read again")), None);
        assert_eq!(frames(again), 100);
        // Its own names are apart from those of the plan's recordings.
        assert!(library.ready(7).is_none());
    }

    /// A question everyone took back is not worked on; one somebody else
    /// still asks is.
    #[test]
    fn a_withdrawn_question_is_dropped_before_a_thread_takes_it() {
        let library = library(1);
        let (hold, held) = mpsc::channel::<()>();
        let (wake, wakes) = wake();
        let _ = library.clip_from(1, Box::new(move || held.recv().map(|()| pcm(1)).map_err(|error| error.to_string())), Some(&wake));
        let (dropped, kept) = (tone("dropped"), PlannedMedia { media: Arc::new(MediaRef::synthetic("kept", 960, 1, 48_000, 440.0)), localized: None });
        let (dropped_key, kept_key) = (clip_key(&dropped), clip_key(&kept));
        for (key, planned) in [(dropped_key, &dropped), (kept_key, &kept), (kept_key, &kept)] {
            assert!(matches!(library.ask_for_session(key, planned, false), Answer::Pending));
        }
        library.withdraw(dropped_key);
        library.withdraw(kept_key);
        assert!(!library.is_pending(dropped_key));
        assert!(library.is_pending(kept_key));
        let _ = library.clip(&kept, Some(&wake));
        hold.send(()).expect("the reader waits");
        wakes.recv().expect("the first is done");
        wakes.recv().expect("the kept one is done");
        assert!(library.ready(kept_key).is_some());
        assert_eq!(library.stats().decodes, 2);
    }

    /// readiness-reach.md #8 / language-switch.md step 5: a read of the old
    /// bank in flight across a handover is done again; its delayed result
    /// never lands (`[0, 1, 3]` accepted, the old packet 2 rejected; the
    /// native control without the guard took `[0, 1, 3, 2]`).
    #[test]
    fn a_read_across_a_change_of_its_bank_is_done_again() {
        let library = library(1);
        let (begun, begins) = mpsc::channel();
        let (hold, held) = mpsc::channel::<()>();
        let mut packet = 1;
        let read = Work::Bank(Box::new(move || {
            packet += 1;
            begun.send(packet).expect("the test listens");
            held.recv().expect("the test lets it go");
            clip_from_pcm(MediaId(1), pcm(packet), Vec::new()).map(|clip| (clip, None))
        }));
        let (wake, wakes) = wake();
        assert!(matches!(library.ask(5, None, || read, Asker::Caller, Some(&wake), false), Answer::Pending));
        assert_eq!(begins.recv(), Ok(2));
        library.files_changed(&[PathBuf::from("/nonexistent/blam-audio-test/fmod/pc/german.fsb")]);
        hold.send(()).expect("the old read waits");
        assert_eq!(begins.recv(), Ok(3));
        hold.send(()).expect("the new read waits");
        wakes.recv().expect("woken");
        assert_eq!(library.ready(5).map(|clip| clip.frames), Some(3));
    }

    /// A failure is told to whoever waited before anything is tried again; one
    /// the disk cannot cure stands until files change.
    #[test]
    fn a_failure_is_told_before_it_is_tried_again() {
        let library = library(1);
        let (wake, wakes) = wake();
        let ask = |anew, reason| {
            let read = move || Work::Bank(Box::new(move || Err((reason, "no".to_owned()))));
            library.ask(5, None, read, Asker::Caller, Some(&wake), anew)
        };
        assert!(matches!(ask(false, SilenceReason::BankUnavailable), Answer::Pending));
        wakes.recv().expect("woken");
        assert!(matches!(ask(true, SilenceReason::BankUnavailable), Answer::Failed(SilenceReason::BankUnavailable, _)), "not told yet");
        assert!(matches!(ask(true, SilenceReason::CorruptData), Answer::Pending));
        wakes.recv().expect("woken");
        for _ in 0..2 {
            assert!(matches!(ask(true, SilenceReason::CorruptData), Answer::Failed(SilenceReason::CorruptData, _)));
        }
        library.files_changed(&[]);
        assert!(matches!(ask(false, SilenceReason::CorruptData), Answer::Pending));
        wakes.recv().expect("woken");
        assert_eq!(library.stats().decodes, 3);
    }

    /// Bank files say nothing about recordings that are named by content.
    #[test]
    fn a_change_of_files_leaves_what_came_from_none() {
        let library = library(0);
        let _ = library.clip(&tone("a"), None);
        let _ = library.clip_from(7, Box::new(|| Ok(pcm(100))), None);
        library.files_changed(&[PathBuf::from("/nonexistent/blam-audio-test/fmod/pc/sfx.fsb")]);
        assert_eq!(library.stats().ready, 2);
        library.files_changed(&[]);
        assert_eq!(library.stats().ready, 1, "a foreign recording may come from anywhere");
    }

    /// A bank's list belongs to the bank, letter case says nothing, and a
    /// package stands for its whole folder.
    #[test]
    fn changed_files_are_found_by_any_spelling() {
        let changed = Changed::of(&[PathBuf::from("/none/fmod/pc/SFX.fsb.info"), PathBuf::from("/none/sound/pc/english(us)/soundbank.pck")]);
        assert!(changed.names(Path::new("/none/fmod/pc/sfx.fsb")));
        assert!(!changed.names(Path::new("/none/fmod/pc/english.fsb")));
        assert!(!changed.names(Path::new("/other/fmod/pc/sfx.fsb")));
        assert!(changed.touches(Path::new("/none/Sound/pc")));
        assert!(!changed.touches(Path::new("/other/sound/pc")));
        assert!(Changed::of(&[]).touches(Path::new("/other/sound/pc")));
        // A folder that went took its files along.
        assert!(Changed::of(&[PathBuf::from("/none/fmod")]).names(Path::new("/none/fmod/pc/sfx.fsb")));
    }

    /// h2amp-ready.md #1 against the Halo 4 kit: a demand of one level bank
    /// hands out the graph of Init, with the level bank still to come, and then
    /// the whole one.
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn a_demand_hands_out_each_registered_bank() {
        let Some(tags) = kit_tags("BLAM_TEST_H4EK") else { return };
        let packages = wwise_package_dir(&tags);
        if !packages.is_dir() {
            skip_missing("BLAM_TEST_H4EK", &packages);
            return;
        }
        let level = "m10_cinematic_dialogue";
        let scope = BankScope::Demand { banks: vec![Arc::from(level)], unresolved: Vec::new() };
        let request = Arc::new(BankRequest { packages: Arc::from(packages), language: None, scope, packs: None });
        let library = library(0);
        // As a thread finds it.
        library.shared.state().loads.push(BankLoad { request: Arc::clone(&request), equivalents: Vec::new(), stage: BankStage::Loading(None), wakes: Vec::new() });
        let whole = library.read_banks(&request, Some(0)).expect("load").graph;
        let BanksState::Loading(Some(partial)) = library.banks(&request, None) else { panic!("no partial graph") };
        let (init, m10) = (hash_name("init"), hash_name(level));
        assert_eq!(partial.pending, vec![m10]);
        assert!(partial.banks().contains(&init) && !partial.banks().contains(&m10));
        assert!(whole.pending.is_empty());
        assert!(whole.banks().contains(&init) && whole.banks().contains(&m10));
    }

    #[test]
    fn an_equivalent_banks_request_keeps_the_answer_after_the_first_caller_leaves() {
        let task = Arc::new(BankRequest { packages: Arc::from(Path::new("/sound/pc")), language: None, scope: BankScope::All, packs: None });
        let caller = Arc::new((*task).clone());
        let mut load = BankLoad { request: task, equivalents: Vec::new(), stage: BankStage::Loading(None), wakes: Vec::new() };
        let _worker = load.request.clone();
        assert!(!load.is_awaited());
        assert!(load.is_of(&caller));
        assert!(matches!(load.tell(&caller, None), Some(BanksState::Loading(None))));
        assert!(load.is_awaited());
        drop(caller);
        assert!(!load.is_awaited());
    }

    #[test]
    fn a_changed_package_clears_its_prefix_and_rejects_an_old_publication() {
        let library = library(0);
        let first = Arc::new(BankRequest { packages: Arc::from(Path::new("/a/sound/pc")), language: None, scope: BankScope::All, packs: None });
        let second = Arc::new(BankRequest { packages: Arc::from(Path::new("/b/sound/pc")), ..(*first).clone() });
        let prefix = || WwiseGraph::of(Vec::new());
        for request in [&first, &second] {
            library.shared.state().loads.push(BankLoad { request: Arc::clone(request), equivalents: Vec::new(), stage: BankStage::Loading(None), wakes: Vec::new() });
            library.publish(request, prefix(), 0);
        }
        library.files_changed(&[PathBuf::from("/a/sound/pc/sfxbank.pck")]);
        library.publish(&first, prefix(), 0);
        assert!(matches!(library.banks(&first, None), BanksState::Loading(None)));
        assert!(matches!(library.banks(&second, None), BanksState::Loading(Some(_))));
    }

    /// What is opened while files are closed may be the old file.
    #[test]
    fn what_was_opened_across_a_change_is_not_kept() {
        let opened: Opened<u32, u32> = Opened::default();
        let value = opened.open(&1, || {
            opened.close(|_| true);
            Ok::<_, ()>(10)
        });
        assert_eq!(value, Ok(10));
        assert_eq!(opened.open(&1, || Ok::<_, ()>(11)), Ok(11));
        assert_eq!(opened.open(&1, || Ok::<_, ()>(12)), Ok(11));
        opened.close(|&key| key == 1);
        assert_eq!(opened.last_key(|_| true), Some(1), "the key outlives what it opened");
        assert_eq!(opened.open(&1, || Err::<u32, _>("gone")), Err("gone"));
    }
}
