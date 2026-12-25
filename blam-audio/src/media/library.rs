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
//! - **Bank and package files are shared** until idle cleanup or
//!   [`MediaLibrary::files_changed`] names them. What was being read across
//!   that change is read again, so a delayed result of the old file never
//!   lands (readiness-reach.md #8, language-switch.md).
//! - **Wwise banks**: each bank's records are read once per folder and
//!   language and live as long as a graph somebody plays from holds them.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use blam_sim::sound::sound_banks::{BankRequest, BankScope, StreamingPack};
use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::{MediaId, StableHasher};
use blam_sim::sound::sound_media::{InlineCodec, MediaSource, PlannedMedia, WemLocation};
use blam_tags::audio::banks::{SoundBanks, bank_files};
use blam_tags::audio::{DecodedPcm, fmod_bank_dir};

use super::cache::{ClipCache, Origin, is_retryable};
use super::decode::{DecodeError, clip_from_pcm, decode_cancellable};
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

/// Best-effort calls to `prefetch` never occupy more than this many jobs,
/// including work in progress. Actual clip and session requests bypass it.
const MAX_PREFETCH: usize = 8;

#[derive(Clone, Copy, Debug, Default)]
pub struct MediaPressure {
    /// Cumulative encoded recording bytes entering decoders. Excludes
    /// metadata, tag identity reads, synthetic media and foreign decoders.
    pub encoded_bytes: u64,
    pub fmod_sets: usize,
    pub package_sets: usize,
    pub pinned_bytes: usize,
    pub queued: usize,
    pub running: usize,
    pub peak_jobs: usize,
    pub peak_bytes: usize,
    pub cancelled: u64,
    pub discarded: u64,
    pub deferred: u64,
}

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
        // Hold the state lock across the update so a worker cannot miss
        // shutdown between checking and waiting on `work`.
        let _state = self.0.state();
        self.0.closed.store(true, Ordering::Relaxed);
        self.0.work.notify_all();
    }
}

struct Shared {
    config: LibraryConfig,
    encoded_bytes: AtomicU64,
    state: Mutex<State>,
    /// Something came into line, or the library closes.
    work: Condvar,
    /// Answers given so far ([`MediaLibrary::answered`]).
    answered: AtomicU64,
    /// [`State::changes`], to look at without the lock.
    changes: AtomicU64,
    closed: AtomicBool,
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
    decodes: u64,
    pressure: MediaPressure,
    /// Times files were said to have changed.
    changes: u64,
}

enum Task {
    Clip(u64),
    Banks(Arc<BankRequest>),
}

enum Dispatch {
    Clip(u64, Work, Arc<AtomicBool>),
    Banks(Arc<BankRequest>),
}

/// A clip to be decoded.
struct Job {
    /// Shared with the worker so decoder checkpoints need no state lock.
    abandoned: Arc<AtomicBool>,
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
    /// Re-checking a completed session request; consumes one delivery.
    Collect,
    /// Anybody else.
    Caller,
    /// Nobody waits.
    Prefetch,
}

impl Job {
    fn new(work: Work) -> Self {
        Job { work: Some(work), waiting: 0, asked: false, abandoned: Arc::new(AtomicBool::new(false)), wakes: Vec::new() }
    }

    fn join(&mut self, asker: Asker, wake: Option<&Wake>) {
        match asker {
            Asker::Session | Asker::Collect => self.waiting += 1,
            Asker::Caller => self.asked = true,
            Asker::Prefetch => {}
        }
        if self.is_wanted() {
            self.abandoned.store(false, Ordering::Relaxed);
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
    Bank(Box<TestBankRead>),
}

#[cfg(test)]
type TestBankRead = dyn FnMut(&dyn Fn() -> bool) -> Decoded + Send;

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

    fn run(&mut self, library: &MediaLibrary, cancelled: &dyn Fn() -> bool) -> Decoded {
        match self {
            Work::Decode(planned) => {
                let planned = &*planned;
                guarded(|| planned.media.label(None), || decode_cancellable(planned, library, cancelled))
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
            Work::Bank(read) => read(cancelled),
        }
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
            decodes: 0,
            pressure: MediaPressure::default(),
            changes: 0,
        };
        let shared = Arc::new(Shared {
            config,
            encoded_bytes: AtomicU64::new(0),
            state: Mutex::new(state),
            work: Condvar::new(),
            answered: AtomicU64::new(0),
            changes: AtomicU64::new(0),
            closed: AtomicBool::new(false),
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

    /// Wait on a non-realtime worker. `wait` must return true only for a
    /// signal from this request's wake, or false to withdraw. A withdrawal
    /// releases only this delivery; other voices and previews still own theirs.
    pub fn wait_for_recording(&self, media: &PlannedMedia, wake: &Wake, mut wait: impl FnMut() -> bool) -> Option<ClipState> {
        let key = clip_key(media);
        let mut asker = Asker::Session;
        loop {
            let answer = self.ask_recording(key, media, asker, Some(wake), false);
            if !matches!(answer, Answer::Pending) {
                return Some(answer.into());
            }
            if !wait() {
                self.withdraw(key);
                return None;
            }
            asker = Asker::Collect;
        }
    }

    /// Same budget, same workers, for what `read` gives. `key` names the
    /// content; `read` is dropped unrun if that clip is there or on its way.
    pub fn clip_from(&self, key: u64, read: ForeignRead, wake: Option<&Wake>) -> ClipState {
        self.ask(foreign_key(key), None, || Work::Read { key, read: Some(read) }, Asker::Caller, wake, false).into()
    }

    /// Best effort, behind all other requests. Skip a known oversized
    /// recording before decoding and check actual PCM at publication.
    pub fn prefetch(&self, media: &PlannedMedia) {
        let format = match &media.media.source {
            MediaSource::Synthetic { frames, channels, .. } => Some((*frames, *channels)),
            MediaSource::InTag { stored_frames: Some(frames), channels, .. } => Some((*frames, *channels)),
            _ => None,
        };
        if format.is_some_and(|(frames, channels)| {
            frames.saturating_mul(u64::from(channels)).saturating_mul(2) > self.shared.config.budget as u64
        }) {
            self.shared.state().pressure.deferred += 1;
            return;
        }
        let _ = self.ask_recording(clip_key(media), media, Asker::Prefetch, None, false);
    }

    /// The recording `key` names ([`clip_key`]) for a session, which looks for
    /// the answer itself ([`Self::answered`]) and takes the question back when
    /// it no longer waits ([`Self::withdraw`]). `anew`: its own retry schedule
    /// says that a failure it has heard of is to be tried again now.
    pub(super) fn ask_for_session(&self, key: u64, media: &PlannedMedia, anew: bool) -> Answer {
        self.ask_recording(key, media, Asker::Session, None, anew)
    }

    pub(super) fn collect(&self, key: u64, media: &PlannedMedia) -> Answer {
        self.ask_recording(key, media, Asker::Collect, None, false)
    }

    fn ask_recording(&self, key: u64, media: &PlannedMedia, asker: Asker, wake: Option<&Wake>, anew: bool) -> Answer {
        self.ask(key, tag_recording(media), || Work::Decode(media.clone()), asker, wake, anew)
    }

    fn ask(&self, key: u64, tag_read: Option<MediaId>, work: impl FnOnce() -> Work, asker: Asker, wake: Option<&Wake>, anew: bool) -> Answer {
        let mut state = self.shared.state();
        if asker == Asker::Prefetch && state.clips.contains(key) {
            return Answer::Pending;
        }
        if asker == Asker::Collect {
            state.clips.acknowledge(key);
        }
        if let Some((clip, short)) = state.clips.get(key) {
            return Answer::Ready { clip, short };
        }
        let State { jobs, line, behind, .. } = &mut *state;
        if let Some(job) = jobs.get_mut(&key) {
            // Promote a speculative request in place, retaining one job.
            let comes_forward = !job.is_wanted() && asker != Asker::Prefetch && job.work.is_some();
            job.join(asker, wake);
            if comes_forward {
                behind.retain(|&queued| queued != key);
                line.push_back(Task::Clip(key));
                self.shared.work.notify_one();
            }
            return Answer::Pending;
        }
        if asker == Asker::Prefetch && state.jobs.values().filter(|job| !job.is_wanted()).nth(MAX_PREFETCH - 1).is_some() {
            state.pressure.deferred += 1;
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
            return self.decode_clip(key, work(), Some(asker), None);
        }
        let mut job = Job::new(work());
        job.join(asker, wake);
        state.jobs.insert(key, job);
        state.pressure.peak_jobs = state.pressure.peak_jobs.max(state.jobs.len());
        match asker {
            Asker::Session | Asker::Collect | Asker::Caller => state.line.push_back(Task::Clip(key)),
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

    /// A session no longer waits for `key`. If nobody else asked, drop queued
    /// work or let an in-flight decoder stop at its next checkpoint.
    pub(super) fn withdraw(&self, key: u64) {
        let mut state = self.shared.state();
        let Some(job) = state.jobs.get_mut(&key) else {
            state.clips.acknowledge(key);
            state.clips.trim();
            return;
        };
        if job.waiting == 0 {
            return;
        }
        job.waiting -= 1;
        if !job.is_wanted() {
            if job.work.is_some() {
                state.jobs.remove(&key);
                state.line.retain(|task| !matches!(task, Task::Clip(queued) if *queued == key));
                state.behind.retain(|&queued| queued != key);
            } else {
                job.abandoned.store(true, Ordering::Relaxed);
            }
            state.pressure.cancelled += 1;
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

    /// Call on an owner thread after the last scene has stopped, never on
    /// the output callback. Borrowed PCM and uncollected answers survive.
    pub fn release_inactive(&self) -> usize {
        let mut state = self.shared.state();
        let clips = state.clips.take_idle();
        let now = Instant::now();
        state.loads.retain_mut(|load| load.is_alive(now));
        drop(state);
        // Keep the lookup keys (notably the selected package manifest).
        // A concurrent reader uses an Arc and cannot lose its file handles.
        self.shared.fmod.release_idle(|banks| Arc::strong_count(banks) == 1);
        self.shared.packages.release_idle(|open| Arc::strong_count(open) == 1 && Arc::strong_count(&open.packages) == 1);
        clips.iter().map(|clip| clip.bytes()).sum()
    }

    pub(super) fn note_encoded(&self, bytes: u64) {
        self.shared.encoded_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Process-wide counters; sampling walks the jobs and cached clips.
    pub fn pressure(&self) -> MediaPressure {
        let fmod_sets = self.shared.fmod.open_count();
        let package_sets = self.shared.packages.open_count();
        let state = self.shared.state();
        let queued = state.jobs.values().filter(|job| job.work.is_some()).count();
        MediaPressure {
            fmod_sets, package_sets, encoded_bytes: self.shared.encoded_bytes.load(Ordering::Relaxed),
            queued, running: state.jobs.len() - queued, pinned_bytes: state.clips.pinned_bytes(),
            ..state.pressure
        }
    }

    /// How many of the clips `keys` names are there, and their bytes.
    pub(super) fn count(&self, keys: &HashSet<u64>) -> (usize, usize) {
        let state = self.shared.state();
        keys.iter().filter_map(|&key| state.clips.peek(key)).fold((0, 0), |(clips, bytes), clip| (clips + 1, bytes + clip.bytes()))
    }

    /// A synchronous asker receives the answer itself; a worker hands
    /// the result to the remaining waiters at publication.
    fn decode_clip(&self, key: u64, mut work: Work, synchronous: Option<Asker>, abandoned: Option<&AtomicBool>) -> Answer {
        let here = synchronous.is_some();
        let origin = work.origin();
        let follows_files = matches!(origin, Origin::Bank | Origin::Packages(_));
        let stopped = || {
            self.shared.closed.load(Ordering::Relaxed)
                || abandoned.is_some_and(|abandoned| abandoned.load(Ordering::Relaxed))
        };
        loop {
            let changes = self.changes();
            // A returning asker can clear `abandoned` while this attempt is
            // unwinding. Once the decoder saw cancellation, its result
            // cannot answer anyone, even if the job is wanted again.
            let observed = Cell::new(false);
            let result = work.run(self, &|| {
                let cancelled = observed.get() || stopped() || (follows_files && self.changes() != changes);
                observed.set(cancelled);
                cancelled
            });
            let mut state = self.shared.state();
            state.decodes += 1;
            if stopped() {
                state.jobs.remove(&key);
                state.pressure.discarded += 1;
                drop(state);
                return Answer::Pending;
            }
            if observed.get() || (follows_files && state.changes != changes) {
                state.pressure.discarded += 1;
                drop(state);
                continue;
            }
            let job = state.jobs.remove(&key);
            // Nobody waits for a prefetched clip: a short one would lie there
            // unasked for, and its failure is no news to anybody.
            let wanted = synchronous.map_or_else(|| job.as_ref().is_some_and(Job::is_wanted), |asker| asker != Asker::Prefetch);
            let answer = match result {
                Ok((clip, short)) => {
                    let clip = Arc::new(clip);
                    if !wanted && clip.bytes() > self.shared.config.budget.saturating_sub(state.clips.bytes()) {
                        state.pressure.deferred += 1;
                        drop(state);
                        return Answer::Pending;
                    }
                    if short.is_none() || (wanted && !here) {
                        state.clips.insert(key, Arc::clone(&clip), origin, short);
                        if let Some(job) = &job {
                            state.clips.published(key, job.waiting, job.asked);
                        }
                        state.pressure.peak_bytes = state.pressure.peak_bytes.max(state.clips.bytes());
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
            // A worker has no asker to answer. It lets go of the clip before it
            // wakes anyone, or their `release_inactive` finds the clip in use.
            let answer = here.then_some(answer);
            for wake in job.into_iter().flat_map(|job| job.wakes) {
                wake();
            }
            return answer.unwrap_or(Answer::Pending);
        }
    }

    /// The graph of these banks. Each bank's records are read once per folder
    /// and language, whatever scene asks.
    pub fn banks(&self, request: &Arc<BankRequest>, wake: Option<&Wake>) -> BanksState {
        let mut state = self.shared.state();
        // Let the matching caller take a warm answer before sweeping. A
        // polling caller may build a fresh Arc each time it asks.
        let answer = state.loads.iter().position(|load| load.is_of(request)).and_then(|at| {
            let answer = state.loads[at].tell(request, wake);
            if answer.is_none() {
                state.loads.swap_remove(at);
            }
            answer
        });
        let now = Instant::now();
        state.loads.retain_mut(|load| load.is_alive(now));
        if let Some(answer) = answer {
            return answer;
        }
        if !self.has_threads(&mut state) {
            drop(state);
            return self.load_banks(request, true);
        }
        let load = BankLoad::new(request, wake);
        // Everything else of the scene waits for its banks.
        state.line.push_front(Task::Banks(Arc::clone(&load.request)));
        state.loads.push(load);
        drop(state);
        self.shared.work.notify_one();
        BanksState::Loading(None)
    }

    /// Read the banks of `request` on this thread and keep the result, as
    /// [`Self::decode_clip`] does.
    fn load_banks(&self, request: &Arc<BankRequest>, here: bool) -> BanksState {
        if !here {
            let mut state = self.shared.state();
            let Some(at) = state.loads.iter().position(|load| Arc::ptr_eq(&load.request, request)) else {
                return BanksState::Loading(None);
            };
            if !state.loads[at].is_demanded(Instant::now()) {
                state.loads.swap_remove(at);
                return BanksState::Loading(None);
            }
        }
        loop {
            let changes = self.shared.state().changes;
            let result = guarded(|| format!("the banks of {}", request.packages.display()), || self.read_banks(request, (!here).then_some(changes)));
            let mut state = self.shared.state();
            if state.changes != changes {
                continue;
            }
            let known = state.loads.iter().position(|load| Arc::ptr_eq(&load.request, request)).map(|at| state.loads.swap_remove(at));
            let now = Instant::now();
            state.loads.retain_mut(|load| load.is_alive(now));
            let (stage, answer) = match result {
                Ok(library) => {
                    let WwiseLibrary { packages, graph } = library.clone();
                    let poll_until = (!here && !known.as_ref().is_some_and(BankLoad::is_awaited)).then(|| now + BankLoad::POLL_GRACE);
                    let stage = BankStage::Ready { packages, graph: Arc::downgrade(&graph), untold: (!here).then_some(graph), poll_until };
                    (Some(stage), BanksState::Ready(library))
                }
                Err(error) => {
                    let failure = Failure::new(error, here, Origin::Packages(Arc::clone(&request.packages)));
                    let answer = BanksState::Failed(failure.reason, Arc::clone(&failure.detail));
                    let kept = !here || !is_retryable(failure.reason);
                    (kept.then_some(BankStage::Failed(failure)), answer)
                }
            };
            let mut wakes = Vec::new();
            if let Some(stage) = stage
                && (known.is_some() || !state.loads.iter().any(|load| load.is_of(request)))
            {
                let mut load = known.unwrap_or_else(|| BankLoad::new(request, None));
                wakes = std::mem::take(&mut load.wakes);
                load.stage = stage;
                state.loads.push(load);
            }
            self.shared.answered.fetch_add(1, Ordering::Release);
            drop(state);
            for wake in wakes {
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
                Dispatch::Clip(key, work, abandoned) => {
                    self.decode_clip(key, work, None, Some(&abandoned));
                }
                Dispatch::Banks(request) => {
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
    fn next_task(&self) -> Option<Dispatch> {
        let mut state = self.state();
        loop {
            if self.closed.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(task) = state.line.pop_front().or_else(|| state.behind.pop_front().map(Task::Clip)) {
                match task {
                    Task::Banks(request) => return Some(Dispatch::Banks(request)),
                    Task::Clip(key) => {
                        // Dequeue and claim in the same critical section:
                        // a cancelled entry cannot take a replacement's work.
                        if let Some(job) = state.jobs.get_mut(&key)
                            && let Some(work) = job.work.take()
                        {
                            return Some(Dispatch::Clip(key, work, Arc::clone(&job.abandoned)));
                        }
                        continue;
                    }
                }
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
    /// The load's own copy, shared with the worker, never with an asker.
    request: Arc<BankRequest>,
    waiters: Vec<Weak<BankRequest>>,
    last_polled: Instant,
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
        /// A caller may poll with temporary requests rather than hold one.
        /// Give such callers a short handoff window across unrelated loads.
        poll_until: Option<Instant>,
    },
    Failed(Failure),
}

impl BankLoad {
    const POLL_GRACE: Duration = Duration::from_secs(1);

    fn new(request: &Arc<BankRequest>, wake: Option<&Wake>) -> Self {
        BankLoad {
            request: Arc::new((**request).clone()),
            waiters: vec![Arc::downgrade(request)],
            last_polled: Instant::now(),
            stage: BankStage::Loading(None),
            wakes: wake.into_iter().cloned().collect(),
        }
    }

    fn is_of(&self, request: &Arc<BankRequest>) -> bool {
        Arc::ptr_eq(&self.request, request) || self.request == *request
    }

    fn is_awaited(&self) -> bool {
        self.waiters.iter().any(|request| request.strong_count() > 0)
    }

    /// A queued load may also be wanted by a callback or by a caller that
    /// polls without keeping its request Arc alive between calls.
    fn is_demanded(&self, now: Instant) -> bool {
        self.is_awaited() || !self.wakes.is_empty() || now.saturating_duration_since(self.last_polled) < Self::POLL_GRACE
    }

    /// Release an unclaimed graph after its last waiter leaves. A graph
    /// already taken by a caller can still answer through its weak reference.
    fn is_alive(&mut self, now: Instant) -> bool {
        self.waiters.retain(|request| request.strong_count() > 0);
        match &mut self.stage {
            BankStage::Loading(_) | BankStage::Failed(_) => true,
            BankStage::Ready { graph, untold, poll_until, .. } => {
                if self.waiters.is_empty() && poll_until.is_none_or(|until| now >= until) {
                    *untold = None;
                }
                graph.strong_count() > 0
            }
        }
    }

    /// The answer to an asker; `None` when the banks have to be read again.
    fn tell(&mut self, request: &Arc<BankRequest>, wake: Option<&Wake>) -> Option<BanksState> {
        match &mut self.stage {
            BankStage::Loading(partial) => {
                self.last_polled = Instant::now();
                let weak = Arc::downgrade(request);
                if !self.waiters.iter().any(|known| known.ptr_eq(&weak)) {
                    self.waiters.push(weak);
                }
                let partial = partial.clone();
                add_wake(&mut self.wakes, wake);
                Some(BanksState::Loading(partial))
            }
            BankStage::Ready { packages, graph, untold, .. } => {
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
    fn open_count(&self) -> usize {
        lock(&self.kept).items.iter().filter(|(_, value)| value.is_some()).count()
    }

    fn release_idle(&self, idle: impl Fn(&V) -> bool) {
        let mut gone = Vec::new();
        let mut kept = lock(&self.kept);
        for (_, slot) in &mut kept.items {
            if let Some(value) = slot.take_if(|value| idle(value)) {
                gone.push(value);
            }
        }
        drop(kept);
        drop(gone);
    }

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

    #[test]
    fn a_withdrawn_audition_releases_only_its_own_delivery() {
        let library = library(1);
        let (hold, held) = mpsc::channel::<()>();
        let (wake, wakes) = wake();
        let _ = library.clip_from(1, Box::new(move || held.recv().map(|()| pcm(1)).map_err(|error| error.to_string())), Some(&wake));
        let media = tone("shared audition");
        let key = clip_key(&media);
        assert!(library.wait_for_recording(&media, &wake, || false).is_none());
        assert!(!library.is_pending(key));
        assert!(matches!(library.ask_for_session(key, &media, false), Answer::Pending));
        assert!(library.wait_for_recording(&media, &wake, || false).is_none());
        assert!(library.is_pending(key));
        hold.send(()).unwrap();
        for _ in 0..2 {
            wakes.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert!(matches!(library.collect(key, &media), Answer::Ready { .. }));
        // Claim the unrelated one-frame reply that held the worker.
        assert_eq!(frames(library.clip_from(1, Box::new(|| panic!("read again")), None)), 1);
        library.release_inactive();
        assert_eq!(library.stats().cached_bytes, 0);
    }

    /// The waker runs on the worker, so it sees what the worker still holds.
    #[test]
    fn a_worker_holds_no_clip_when_it_wakes_a_waiter() {
        let library = library(1);
        let media = tone("held by the worker");
        let key = clip_key(&media);
        let (seen, holders) = mpsc::channel();
        let shared = Arc::downgrade(&library.shared);
        let wake: Wake = Arc::new(move || {
            let shared = shared.upgrade().expect("the library is open");
            let held = shared.state().clips.peek(key).map(Arc::strong_count);
            let _ = seen.send(held);
        });
        let _ = library.clip(&media, Some(&wake));
        let held = holders.recv_timeout(Duration::from_secs(5)).expect("the clip is done");
        assert_eq!(held, Some(1), "the cache alone holds the clip");
    }

    #[test]
    fn an_abandoned_running_job_cannot_publish_or_evict_another_clip() {
        let library = library(1);
        let (begun, started) = mpsc::channel();
        let (finish, gate) = mpsc::channel();
        let read = Work::Bank(Box::new(move |_| {
            begun.send(()).unwrap();
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
            clip_from_pcm(MediaId(77), pcm(1024), Vec::new()).map(|clip| (clip, None))
        }));
        assert!(matches!(library.ask(77, None, || read, Asker::Session, None, false), Answer::Pending));
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        library.withdraw(77);
        let (notify, done) = wake();
        let _ = library.clip(&tone("after"), Some(&notify));
        finish.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(library.peek(77).is_none());
        assert_eq!(library.pressure().discarded, 1);
        assert_eq!(library.stats().ready, 1);
    }

    #[test]
    fn a_rejoined_decode_retries_only_if_it_observed_the_withdrawal() {
        let timeout = Duration::from_secs(5);
        for observe_withdrawal in [false, true] {
            let library = library(1);
            let (begun, started) = mpsc::channel();
            let (resume, gate) = mpsc::channel();
            let (checked, checkpoint) = mpsc::channel();
            let mut attempts = 0;
            let read = Work::Bank(Box::new(move |cancelled| {
                attempts += 1;
                if attempts == 1 {
                    begun.send(()).unwrap();
                    gate.recv_timeout(timeout).unwrap();
                    let observed = cancelled();
                    checked.send(observed).unwrap();
                    gate.recv_timeout(timeout).unwrap();
                    assert_eq!(cancelled(), observed, "cancellation is sticky within an attempt");
                    if observed {
                        return Err((SilenceReason::CorruptData, "cancelled".to_owned()));
                    }
                } else {
                    assert!(!cancelled(), "the new attempt starts uncancelled");
                }
                clip_from_pcm(MediaId(77), pcm(attempts), Vec::new()).map(|clip| (clip, None))
            }));
            assert!(matches!(library.ask(77, None, || read, Asker::Session, None, false), Answer::Pending));
            started.recv_timeout(timeout).unwrap();
            library.withdraw(77);
            if observe_withdrawal {
                resume.send(()).unwrap();
                assert!(checkpoint.recv_timeout(timeout).unwrap());
            }
            let (notify, done) = wake();
            assert!(matches!(library.ask(77, None, || panic!("must join the in-flight job"), Asker::Caller, Some(&notify), false), Answer::Pending));
            if !observe_withdrawal {
                resume.send(()).unwrap();
                assert!(!checkpoint.recv_timeout(timeout).unwrap());
            }
            resume.send(()).unwrap();
            done.recv_timeout(timeout).unwrap();
            let attempts = 1 + u64::from(observe_withdrawal);
            assert_eq!(library.ready(77).map(|clip| clip.frames), Some(attempts));
            assert_eq!(library.stats().failed, 0);
            assert_eq!(library.answered(), 1);
            assert_eq!(library.stats().decodes, attempts);
        }
    }

    #[test]
    fn dropping_the_last_owner_cancels_a_running_decode() {
        let timeout = Duration::from_secs(5);
        let library = library(0);
        // Start a joinable worker using the same ownerless handle as a
        // library thread, so the test can await shutdown.
        let worker = MediaLibrary { shared: Arc::clone(&library.shared), _owner: None };
        library.shared.state().threads = 1;
        let shared = Arc::clone(&worker.shared);
        let worker = std::thread::spawn(move || worker.work());
        let (begun, started) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let read = Work::Bank(Box::new(move |cancelled| {
            begun.send(()).unwrap();
            gate.recv_timeout(timeout).unwrap();
            assert!(cancelled());
            Err((SilenceReason::CorruptData, "cancelled".to_owned()))
        }));
        assert!(matches!(library.ask(77, None, || read, Asker::Caller, None, false), Answer::Pending));
        started.recv_timeout(timeout).unwrap();
        drop(library);
        resume.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(shared.answered.load(Ordering::Acquire), 0);
        let state = shared.state();
        assert!(state.jobs.is_empty());
        assert!(state.failures.is_empty());
        assert_eq!(state.pressure.discarded, 1);
    }

    #[test]
    fn speculative_pcm_cannot_push_out_demand_or_exceed_the_budget() {
        let library = MediaLibrary::new(LibraryConfig { workers: 0, budget: 960 });
        let current = tone("playing");
        drop(library.clip(&current, None));
        for frames in [100, 481] {
            library.prefetch(&PlannedMedia {
                media: Arc::new(MediaRef::synthetic("optional", frames, 1, 48_000, 440.0)), localized: None,
            });
        }
        assert_eq!(library.pressure().deferred, 2);
        assert_eq!(library.stats().cached_bytes, 960);
        assert_eq!(library.stats().evictions, 0);
        assert_eq!(library.stats().decodes, 2, "the oversized hint never decoded");
    }

    #[test]
    fn prefetch_is_bounded_and_demand_can_join_or_bypass_it() {
        let library = library(1);
        let (begun, started) = mpsc::channel();
        let (finish, gate) = mpsc::channel();
        let _ = library.clip_from(0, Box::new(move || {
            begun.send(()).unwrap();
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
            Ok(pcm(32))
        }), None);
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        let recordings: Vec<_> = (0..MAX_PREFETCH + 4).map(|n| PlannedMedia {
            media: Arc::new(MediaRef::synthetic("speculate", 32 + n as u64, 1, 48_000, 440.0)), localized: None,
        }).collect();
        for clip in &recordings {
            library.prefetch(clip);
        }
        assert_eq!(library.pressure().queued, MAX_PREFETCH);
        assert_eq!(library.pressure().deferred, 4);
        let (notify, done) = wake();
        for i in [0, MAX_PREFETCH] {
            assert!(matches!(library.clip(&recordings[i], Some(&notify)), ClipState::Pending));
        }
        assert_eq!(library.pressure().queued, MAX_PREFETCH + 1);
        assert_eq!(library.shared.state().behind.len(), MAX_PREFETCH - 1);
        finish.send(()).unwrap();
        for _ in 0..2 {
            done.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        for i in [0, MAX_PREFETCH] {
            assert_eq!(frames(library.clip(&recordings[i], None)), 32 + i as u64);
        }
    }

    /// readiness-reach.md #8 / language-switch.md step 5: a read of the old
    /// bank in flight across a handover is done again; its delayed result
    /// never lands (`[0, 1, 3]` accepted, the old packet 2 rejected; the
    /// native control without the guard took `[0, 1, 3, 2]`).
    #[test]
    fn a_read_across_a_change_of_its_bank_is_done_again() {
        let timeout = Duration::from_secs(5);
        let library = library(1);
        let (begun, begins) = mpsc::channel();
        let (hold, held) = mpsc::channel::<()>();
        let mut packet = 1;
        let read = Work::Bank(Box::new(move |cancelled| {
            packet += 1;
            begun.send(packet).expect("the test listens");
            held.recv_timeout(timeout).expect("the test lets it go");
            if cancelled() {
                assert_eq!(packet, 2);
                return Err((SilenceReason::CorruptData, "cancelled".to_owned()));
            }
            assert_eq!(packet, 3, "the old decode observed the change");
            clip_from_pcm(MediaId(1), pcm(packet), Vec::new()).map(|clip| (clip, None))
        }));
        let (wake, wakes) = wake();
        assert!(matches!(library.ask(5, None, || read, Asker::Caller, Some(&wake), false), Answer::Pending));
        assert_eq!(begins.recv_timeout(timeout), Ok(2));
        library.files_changed(&[PathBuf::from("/nonexistent/blam-audio-test/fmod/pc/german.fsb")]);
        hold.send(()).expect("the old read waits");
        assert_eq!(begins.recv_timeout(timeout), Ok(3));
        hold.send(()).expect("the new read waits");
        wakes.recv_timeout(timeout).expect("woken");
        assert_eq!(library.ready(5).map(|clip| clip.frames), Some(3));
    }

    /// A failure is told to whoever waited before anything is tried again; one
    /// the disk cannot cure stands until files change.
    #[test]
    fn a_failure_is_told_before_it_is_tried_again() {
        let library = library(1);
        let (wake, wakes) = wake();
        let ask = |anew, reason| {
            let read = move || Work::Bank(Box::new(move |_| Err((reason, "no".to_owned()))));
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
        library.shared.state().loads.push(BankLoad::new(&request, None));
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
        let original = Arc::new(BankRequest { packages: Arc::from(Path::new("/sound/pc")), language: None, scope: BankScope::All, packs: None });
        let caller = Arc::new((*original).clone());
        let mut load = BankLoad::new(&original, None);
        let _worker = load.request.clone();
        drop(original);
        assert!(!load.is_awaited());
        assert!(load.is_of(&caller));
        assert!(matches!(load.tell(&caller, None), Some(BanksState::Loading(None))));
        assert!(load.is_awaited());
        drop(caller);
        assert!(!load.is_awaited());
    }

    #[test]
    fn a_queued_bank_load_needs_a_live_waiter_callback_or_recent_poll() {
        let library = library(0);
        let request = Arc::new(BankRequest { packages: Arc::from(Path::new("/sound/pc")), language: None, scope: BankScope::All, packs: None });
        let mut load = BankLoad::new(&request, None);
        let task = Arc::clone(&load.request);
        drop(request);
        assert!(load.is_demanded(load.last_polled));
        let transient = Arc::new((*task).clone());
        assert!(matches!(load.tell(&transient, None), Some(BanksState::Loading(None))));
        let deadline = load.last_polled + BankLoad::POLL_GRACE;
        assert!(load.is_demanded(deadline), "a live waiter has no deadline");
        drop(transient);
        assert!(!load.is_demanded(deadline));
        let wake: Wake = Arc::new(|| {});
        load.wakes.push(wake);
        assert!(load.is_demanded(deadline));
        load.wakes.clear();

        load.last_polled = Instant::now() - BankLoad::POLL_GRACE;
        library.shared.state().loads.push(load);
        assert!(matches!(library.load_banks(&task, false), BanksState::Loading(None)));
        assert!(library.shared.state().loads.is_empty());
        assert_eq!(library.answered(), 0, "the abandoned bank was never read");
    }

    #[test]
    fn bank_handoffs_follow_caller_lifetimes_and_allow_transient_polls() {
        let dir = std::env::temp_dir().join(format!("blam-audio-bank-handoffs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("package folder");
        let id = hash_name("init");
        let mut bank = b"BKHD".to_vec();
        for word in [8, H4_BANK_VERSION, id] {
            bank.extend_from_slice(&word.to_le_bytes());
        }
        bank.extend_from_slice(b"HIRC");
        // Count + type + record length + eight-byte event body.
        for word in [17u32, 1] {
            bank.extend_from_slice(&word.to_le_bytes());
        }
        bank.push(4); // Event
        for word in [8u32, 42, 0] {
            bank.extend_from_slice(&word.to_le_bytes());
        }
        let mut package = b"AKPK".to_vec();
        for word in [52u32, 1, 4, 24, 4, 0, 0, 1, id, 1, bank.len() as u32, 60, 0, 0] {
            package.extend_from_slice(&word.to_le_bytes());
        }
        package.extend_from_slice(&bank);
        std::fs::write(dir.join("sfxbank.pck"), package).expect("write package");

        let library = library(0);
        let request = BankRequest { packages: Arc::from(dir.clone()), language: None, scope: BankScope::All, packs: None };
        let queue = |caller: &Arc<BankRequest>, wake: Option<&Wake>| {
            let load = BankLoad::new(caller, wake);
            let task = Arc::clone(&load.request);
            library.shared.state().loads.push(load);
            task
        };
        let complete = |task: &Arc<BankRequest>| {
            let banks = match library.load_banks(task, false) {
                BanksState::Ready(banks) => banks,
                BanksState::Failed(reason, why) => panic!("bank failed: {reason:?}: {why}"),
                BanksState::Loading(_) => panic!("bank still pending"),
            };
            Arc::downgrade(&banks.graph)
        };
        let unrelated = Arc::new(BankRequest { packages: Arc::from(dir.join("missing")), ..request.clone() });

        let caller = Arc::new(request.clone());
        let task = queue(&caller, None);
        let abandoned = complete(&task);
        // Sweeping on an unrelated ask doesn't take away the live caller's
        // answer, even if the worker has already let go of its request.
        drop(task);
        let _ = library.banks(&unrelated, None);
        assert!(abandoned.upgrade().is_some());
        let worker = Arc::clone(&library.shared.state().loads[0].request);
        drop(caller);
        let _ = library.banks(&unrelated, None);
        assert!(abandoned.upgrade().is_none(), "an internal request Arc is not a waiter");
        drop(worker);

        let wake: Wake = Arc::new(|| {});
        let task = queue(&Arc::new(request.clone()), Some(&wake));
        let warm = complete(&task);
        {
            let mut state = library.shared.state();
            let BankStage::Ready { poll_until: Some(until), .. } = &state.loads[0].stage else { panic!("no transient handoff") };
            let until = *until;
            assert!(state.loads[0].is_alive(until - BankLoad::POLL_GRACE));
            // The matching lookup still claims a warm answer before sweeping,
            // even if the transient handoff window has already passed.
            let BankStage::Ready { poll_until, .. } = &mut state.loads[0].stage else { unreachable!() };
            *poll_until = Some(Instant::now());
        }
        let BanksState::Ready(banks) = library.banks(&Arc::new(request.clone()), None) else { panic!("warm bank was lost") };
        assert!(Weak::ptr_eq(&warm, &Arc::downgrade(&banks.graph)));
        let _ = library.banks(&unrelated, None);
        assert!(warm.upgrade().is_some());
        drop(banks);
        assert!(warm.upgrade().is_none());

        let task = queue(&Arc::new(request), Some(&wake));
        let expired = complete(&task);
        let mut state = library.shared.state();
        let load = state.loads.iter_mut().find(|load| Arc::ptr_eq(&load.request, &task)).expect("completed load");
        let BankStage::Ready { poll_until: Some(until), .. } = &load.stage else { panic!("no transient handoff") };
        let until = *until;
        assert!(!load.is_alive(until));
        assert!(expired.upgrade().is_none());
        drop(state);
        drop(library);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_changed_package_clears_its_prefix_and_rejects_an_old_publication() {
        let library = library(0);
        let first = Arc::new(BankRequest { packages: Arc::from(Path::new("/a/sound/pc")), language: None, scope: BankScope::All, packs: None });
        let second = Arc::new(BankRequest { packages: Arc::from(Path::new("/b/sound/pc")), ..(*first).clone() });
        let prefix = || WwiseGraph::of(Vec::new());
        for request in [&first, &second] {
            library.shared.state().loads.push(BankLoad::new(request, None));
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
