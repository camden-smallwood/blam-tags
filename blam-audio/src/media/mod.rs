//! The media service (spec §7): finds, reads and decodes recordings the
//! plan registered, off the render path, and holds them in a bounded cache
//! of immutable decoded clips that voices share (each voice keeps its own
//! cursor).
//!
//! [`decode`] uses `blam_tags::audio`, and [`cache`] holds the results:
//! inline CE Ogg (`decode_ogg_vorbis`), H2 Opus (one stream across chunks,
//! `decode_opus`), Xbox ADPCM (`decode_xbox_adpcm`), PCM (`decode_pcm`);
//! FMOD subsounds through `SoundBanks` (open per tags root and language
//! once, cached: the class selects the bank and a supplied ID must match.
//! A name-only request also needs `allow_name_fallback`).
//! Halo CE chained pieces: decoded as one chain whose joins are crosslapped
//! (`ov_crosslap`, ce-vorbis.md); each CE Ogg clip keeps its lap state
//! ([`Clip::vorbis_lap`]) for a queued continuation. Workers: `std::thread` with
//! `std::sync::mpsc`; coalesce identical requests; every result carries its
//! ticket; the cache evicts unpinned clips by byte budget; negative results
//! are cached per source generation and retried after 100, 300, 1000 ms of
//! service time, then only on `invalidate`. `deterministic` mode decodes
//! synchronously inside `request` for offline renders and tests.

pub mod cache;
pub mod decode;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use blam_sim::sound::sound_commands::{PlaybackFeedback, SilenceReason};
use blam_sim::sound::sound_ids::MediaId;
use blam_sim::sound::sound_media::MediaRef;
use blam_tags::audio::vorbis::VorbisLap;

use cache::ClipCache;
use decode::BankCache;

/// A decoded recording: interleaved `f32` frames at the recording's own
/// rate and channel count (never resampled or folded here).
#[derive(Debug, Clone)]
pub struct Clip {
    pub media: MediaId,
    pub channels: u16,
    pub sample_rate: u32,
    /// Valid frames (trimmed to the validated length).
    pub frames: u64,
    pub samples: Arc<[f32]>,
    /// `[start, end)` loop span from the recording, when it has one.
    pub loop_span: Option<(u64, u64)>,
    /// Where a decoder can restart (Wwise WEMs, from the Vorbis seek
    /// table; blam-tags `wem::DecodedWem::seek_anchors`): ascending source
    /// frames starting with 0. `None`: no seek table, so only frame 0 is
    /// reachable on a return (a tableless Vorbis WEM, and every clip that is
    /// not a WEM). `Some` and empty: every frame is (a PCM WEM). See
    /// [`Clip::seek_anchor`].
    pub seek_anchors: Option<Arc<[u64]>>,
    /// The WEM's `cue ` positions in source frames, in stored order (empty
    /// without any): the markers an explicit seek snaps to
    /// ([`Clip::nearest_marker`]).
    pub markers: Vec<u64>,
    /// Reach source-frame ends and `can transition` flags, in chunk order.
    /// The last chunk ends at `frames`. Empty for every other title.
    pub reach_chunks: Vec<(u64, bool)>,
    /// A Halo CE Ogg clip's crosslap state: its short half blocksize as the
    /// incoming stream, and its tail as the outgoing one
    /// ([`Clip::crosslapped_head`]). `None` for other codecs.
    pub vorbis_lap: Option<Arc<VorbisLap>>,
    /// The localized FMOD bank the clip was read from (its file stem:
    /// `english`, `dialogue`, `german`), `None` for `sfx.fsb` and every
    /// other source: [`MediaService::invalidate_language_bank`] drops only
    /// these.
    pub language_bank: Option<String>,
    pub label: String,
    /// Approximations or repairs applied while decoding.
    pub notes: Vec<String>,
}

impl Clip {
    /// Bytes the clip holds in memory.
    pub fn bytes(&self) -> usize {
        self.samples.len() * std::mem::size_of::<f32>()
    }

    /// Sample `channel` of `frame`, `0` past the end.
    #[inline]
    pub fn sample(&self, frame: u64, channel: usize) -> f32 {
        let ch = usize::from(self.channels.max(1));
        let i = frame as usize * ch + channel.min(ch - 1);
        self.samples.get(i).copied().unwrap_or(0.0)
    }

    /// The frame a decoder restarts at to reach `target` (an ordinary
    /// Elapsed return): the last seek anchor at or before it (H4
    /// `0x14143DE50` / H2AMP `0x14143B500` accumulate rows while the next
    /// sum is at most the target; WEM 10500590 at 12,000 restarts at 8,768,
    /// marked-seeks.md), the target itself where every frame is addressable
    /// (PCM), and frame 0 for a target of 0. `None`: a nonzero target
    /// without a seek table, which the native seek rejects (the return then
    /// falls back to frame 0, streaming.md §4), or a target at or past the
    /// clip's end (`0x141422790` rejects it).
    pub fn seek_anchor(&self, target: u64) -> Option<u64> {
        if target == 0 {
            return Some(0);
        }
        if target >= self.frames {
            return None;
        }
        let anchors = self.seek_anchors.as_deref()?;
        if anchors.is_empty() {
            return Some(target);
        }
        Some(anchors.iter().copied().take_while(|&a| a <= target).last().unwrap_or(0))
    }

    /// The marker an explicit seek to `target` snaps to (marked-seeks.md
    /// #4, H4 `0x1414232E0` / H2AMP `0x141420990`): scanning in stored
    /// order, a marker replaces the best only at a strictly smaller distance,
    /// so a tie keeps the earlier row. `None` with no markers (the native
    /// path reports 58 and keeps the unsnapped target). Loop folding before
    /// and after the snap is the caller's.
    pub fn nearest_marker(&self, target: u64) -> Option<u64> {
        let mut best: Option<(u64, u64)> = None;
        for &marker in &self.markers {
            let distance = marker.abs_diff(target);
            if best.is_none_or(|(_, d)| distance < d) {
                best = Some((marker, distance));
            }
        }
        best.map(|(marker, _)| marker)
    }

    /// This clip's first frames crosslapped from `predecessor`, the Halo CE
    /// Ogg clip queued before it (CE `0x880980` / `0x87B590`: a queued
    /// continuation calls `ov_crosslap` before its first read; the battle1
    /// `in` → `loops` joins all crosslap, ce-vorbis.md). Play these
    /// interleaved frames in place of the clip's first
    /// `returned.len() / channels`. `None` when either clip has no lap state
    /// or the predecessor's tail is unknown: play the clip as decoded.
    pub fn crosslapped_head(&self, predecessor: &Clip) -> Option<Vec<f32>> {
        let incoming = self.vorbis_lap.as_deref()?;
        let outgoing = predecessor.vorbis_lap.as_deref()?;
        if !outgoing.has_tail() {
            return None;
        }
        let ch = usize::from(self.channels.max(1));
        let frames = incoming.head_half_short.min(outgoing.half_short);
        let mut head = self.samples.get(..(frames * ch).min(self.samples.len()))?.to_vec();
        blam_tags::audio::vorbis::crosslap_interleaved(&mut head, self.channels, incoming.head_half_short, outgoing).then_some(head)
    }
}

/// Where a recording stands.
#[derive(Debug, Clone)]
pub enum MediaState {
    /// Not registered.
    Unknown,
    /// Being read or decoded.
    Pending,
    Ready(Arc<Clip>),
    Failed { reason: SilenceReason, detail: String },
}

impl MediaState {
    pub fn is_pending(&self) -> bool {
        matches!(self, MediaState::Pending)
    }
}

/// The service's limits and timing.
#[derive(Debug, Clone)]
pub struct MediaConfig {
    /// Decode worker threads (0: decode synchronously, deterministic).
    pub workers: usize,
    /// Decoded clip cache budget, bytes.
    pub decoded_budget: usize,
    /// Retry delays for an unavailable package, milliseconds of service time.
    pub retry_ms: [u32; 3],
}

impl Default for MediaConfig {
    fn default() -> Self {
        MediaConfig { workers: 2, decoded_budget: 128 << 20, retry_ms: [100, 300, 1000] }
    }
}

/// Counts for the snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MediaStats {
    pub registered: usize,
    pub ready: usize,
    pub pending: usize,
    pub failed: usize,
    pub cached_bytes: usize,
    pub pinned: usize,
    pub evictions: u64,
    pub decodes: u64,
}

/// A decode job: its ticket and what to decode.
type Job = (u64, Arc<MediaRef>);
/// A finished job: its ticket, the recording, and the outcome.
type Done = (u64, MediaId, Result<(Clip, decode::DecodeExtent), decode::DecodeError>);

/// A change to the opened banks every bank cache applies before its next
/// decode.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BankEvent {
    /// Reopen everything.
    All,
    /// Reopen one language's bank (`<language>.fsb`) and the sets holding
    /// it; `sfx.fsb` and other languages stay open.
    LanguageBank(String),
}

/// The bank changes so far, shared by the service and its workers; each
/// cache remembers how many it applied.
#[derive(Default)]
struct BankEvents {
    published: AtomicUsize,
    log: Mutex<Vec<BankEvent>>,
}

impl BankEvents {
    fn push(&self, event: BankEvent) {
        let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.push(event);
        self.published.store(log.len(), Ordering::Release);
    }

    /// Apply to `banks` the events after the first `seen`.
    fn apply(&self, banks: &mut BankCache, seen: &mut usize) {
        if self.published.load(Ordering::Acquire) == *seen {
            return;
        }
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        for event in log.get(*seen..).unwrap_or_default() {
            match event {
                BankEvent::All => banks.clear(),
                BankEvent::LanguageBank(language) => banks.invalidate_language_bank(language),
            }
        }
        *seen = log.len();
    }
}

/// The decode threads: one job queue they share, one result queue back.
struct Workers {
    jobs: Option<Sender<Job>>,
    done: Receiver<Done>,
    handles: Vec<JoinHandle<()>>,
}

impl Workers {
    /// Start `count` threads; `None` when none could start (the service
    /// then decodes synchronously).
    fn spawn(count: usize, bank_events: &Arc<BankEvents>) -> Option<Self> {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = mpsc::channel::<Done>();
        let mut handles = Vec::with_capacity(count);
        for index in 0..count {
            let jobs = Arc::clone(&job_rx);
            let done = done_tx.clone();
            let events = Arc::clone(bank_events);
            let spawned = std::thread::Builder::new()
                .name(format!("blam-audio media {index}"))
                .spawn(move || worker_loop(&jobs, &done, &events));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        if handles.is_empty() {
            return None;
        }
        Some(Workers { jobs: Some(job_tx), done: done_rx, handles })
    }

    /// Close the job queue and wait for every thread to finish its job.
    fn shut_down(&mut self) {
        self.jobs = None;
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// One decode thread: take a job, decode it with this thread's own bank
/// cache, send the result; stop when the queue closes or nobody listens.
fn worker_loop(jobs: &Mutex<Receiver<Job>>, done: &Sender<Done>, bank_events: &BankEvents) {
    let mut banks = BankCache::new();
    // A new cache has nothing open: earlier events have nothing to drop.
    let mut seen = bank_events.published.load(Ordering::Acquire);
    loop {
        // The lock is held only while waiting for a job, never while
        // decoding.
        let job = {
            let queue = jobs.lock().unwrap_or_else(PoisonError::into_inner);
            queue.recv()
        };
        let Ok((ticket, media)) = job else { break };
        bank_events.apply(&mut banks, &mut seen);
        let result = decode_guarded(&media, &mut banks);
        if done.send((ticket, media.id, result)).is_err() {
            break;
        }
    }
}

/// [`decode::decode_with_extent`], with a decoder panic reported as corrupt
/// data so a job never goes unanswered.
fn decode_guarded(media: &MediaRef, banks: &mut BankCache) -> Result<(Clip, decode::DecodeExtent), decode::DecodeError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode::decode_with_extent(media, banks)))
        .unwrap_or_else(|_| Err((SilenceReason::CorruptData, format!("{}: the decoder panicked", media.label))))
}

/// See the module documentation.
pub struct MediaService {
    config: MediaConfig,
    registry: HashMap<MediaId, Arc<MediaRef>>,
    cache: ClipCache,
    /// The ticket of the one job in flight per recording. A result whose
    /// ticket is not here (invalidated meanwhile) is dropped.
    in_flight: HashMap<MediaId, u64>,
    next_ticket: u64,
    /// `None`: decode synchronously in `request`.
    workers: Option<Workers>,
    /// What `invalidate` and `invalidate_language_bank` changed, for every
    /// worker's bank cache.
    bank_events: Arc<BankEvents>,
    /// The synchronous path's banks.
    banks: BankCache,
    /// Synchronous completions, for the next `poll`.
    finished: Vec<PlaybackFeedback>,
    decodes: u64,
    /// Decodes short of their declared length, played but not cached.
    short_reads: u64,
    /// The last decode of each recording that came back short:
    /// `(decoded, declared)` frames, until a complete decode replaces it
    /// ([`Self::short_read`]).
    short: HashMap<MediaId, (u64, u64)>,
}

impl MediaService {
    /// A service with `config.workers` decode threads.
    pub fn new(config: MediaConfig) -> Self {
        let bank_events = Arc::new(BankEvents::default());
        let workers = if config.workers == 0 { None } else { Workers::spawn(config.workers, &bank_events) };
        MediaService {
            cache: ClipCache::new(config.decoded_budget),
            config,
            registry: HashMap::new(),
            in_flight: HashMap::new(),
            next_ticket: 0,
            workers,
            bank_events,
            banks: BankCache::new(),
            finished: Vec::new(),
            decodes: 0,
            short_reads: 0,
            short: HashMap::new(),
        }
    }

    /// A service that decodes synchronously in [`Self::request`]: offline
    /// renders and tests.
    pub fn deterministic() -> Self {
        Self::new(MediaConfig { workers: 0, ..MediaConfig::default() })
    }

    /// Whether requests decode synchronously (no worker threads): offline
    /// renders and tests. Other loads (Wwise banks) follow the same mode.
    pub fn is_synchronous(&self) -> bool {
        self.workers.is_none()
    }

    /// Make a recording known (idempotent: the first registration of an id
    /// stays; ids hash the stamp, so an edit registers a new id).
    pub fn register(&mut self, media: Arc<MediaRef>) {
        self.registry.entry(media.id).or_insert(media);
    }

    /// The registered recording's marker chunk ends
    /// (`MediaRef::marker_chunk_ends`, fractions of its length); `None` for
    /// an unregistered id.
    pub fn marker_chunk_ends(&self, id: MediaId) -> Option<Arc<[f32]>> {
        self.registry.get(&id).map(|m| Arc::clone(&m.marker_chunk_ends))
    }

    /// Ask for a recording: its state now, starting a read and decode if it
    /// is not ready or pending (coalesced). `now_ms` is service time, for
    /// retries.
    pub fn request(&mut self, id: MediaId, now_ms: u64) -> MediaState {
        if let Some(clip) = self.cache.get(id) {
            return MediaState::Ready(clip);
        }
        if self.in_flight.contains_key(&id) {
            return MediaState::Pending;
        }
        if let Some(negative) = self.cache.negative(id)
            && !self.cache.retry_due(id, now_ms)
        {
            return MediaState::Failed { reason: negative.reason, detail: negative.detail.clone() };
        }
        let Some(media) = self.registry.get(&id).map(Arc::clone) else {
            return MediaState::Unknown;
        };
        self.next_ticket = self.next_ticket.wrapping_add(1);
        let ticket = self.next_ticket;
        self.decodes += 1;
        if let Some(workers) = &self.workers
            && let Some(jobs) = &workers.jobs
            && jobs.send((ticket, Arc::clone(&media))).is_ok()
        {
            self.in_flight.insert(id, ticket);
            return MediaState::Pending;
        }
        // Deterministic mode, or no worker is left to take the job.
        let result = decode_guarded(&media, &mut self.banks);
        let mut out = Vec::with_capacity(1);
        let state = self.complete(&media, result, now_ms, &mut out);
        self.finished.extend(out);
        state
    }

    /// A new owner (a request just admitted) wants `id`: when its miss's
    /// retry schedule is spent, let one more attempt start on the next
    /// [`Self::request`], at most once per the schedule's last delay
    /// ([`ClipCache::rearm`]; research `h3-tail-rerequest.md`: a later owner
    /// rereads a zero or error tail instead of inheriting the old miss).
    /// Returns whether it re-armed.
    pub fn rearm_for_owner(&mut self, id: MediaId, now_ms: u64) -> bool {
        if self.in_flight.contains_key(&id) {
            return false;
        }
        let period = self.config.retry_ms.iter().copied().max().map_or(0, u64::from);
        self.cache.rearm(id, now_ms, period)
    }

    /// Store a finished decode and say so in `out`.
    ///
    /// A clip short of its declared length (a short read,
    /// [`decode::DecodeExtent::short_of_declared`]) is handed to the
    /// requester but not kept as a ready entry: a later request reads again
    /// (research `h3-stream-retirement.md`: "a short read should not become
    /// a reusable ready entry unless its valid extent and remainder policy
    /// are explicit"; `h3-tail-rerequest.md`: H3's resident short tail
    /// replayed 14,900 frames the original read never wrote to a later
    /// owner).
    fn complete(&mut self, media: &MediaRef, result: Result<(Clip, decode::DecodeExtent), decode::DecodeError>, now_ms: u64, out: &mut Vec<PlaybackFeedback>) -> MediaState {
        match result {
            Ok((mut clip, extent)) => {
                // The clip answers for the id it was registered under.
                clip.media = media.id;
                let clip = Arc::new(clip);
                out.push(PlaybackFeedback::MediaReady { media: media.id, frames: clip.frames, channels: clip.channels, sample_rate: clip.sample_rate });
                match extent.short_of_declared() {
                    None => {
                        self.short.remove(&media.id);
                        self.cache.insert(Arc::clone(&clip), &media.stamp);
                    }
                    Some(short) => {
                        self.short_reads += 1;
                        self.short.insert(media.id, short);
                    }
                }
                MediaState::Ready(clip)
            }
            Err((reason, detail)) => {
                out.push(PlaybackFeedback::MediaFailed { media: media.id, reason, detail: detail.clone() });
                self.cache.fail(media.id, &media.stamp, reason, detail.clone(), now_ms, &self.config.retry_ms);
                MediaState::Failed { reason, detail }
            }
        }
    }

    /// The state without starting anything. A recording registered but not
    /// requested (or evicted) reads as `Pending`: a request starts it.
    pub fn state(&self, id: MediaId) -> MediaState {
        if let Some(clip) = self.cache.peek(id) {
            return MediaState::Ready(Arc::clone(clip));
        }
        if self.in_flight.contains_key(&id) {
            return MediaState::Pending;
        }
        if let Some(negative) = self.cache.negative(id) {
            return MediaState::Failed { reason: negative.reason, detail: negative.detail.clone() };
        }
        if self.registry.contains_key(&id) { MediaState::Pending } else { MediaState::Unknown }
    }

    /// Hold a clip in the cache while a voice uses it.
    pub fn pin(&mut self, id: MediaId) {
        self.cache.pin(id);
    }

    /// Release one hold (exactly once per `pin`; extra releases are counted
    /// and ignored).
    pub fn unpin(&mut self, id: MediaId) {
        self.cache.unpin(id);
    }

    /// Releases with no hold to release, so far.
    pub fn extra_unpins(&self) -> u64 {
        self.cache.extra_unpins()
    }

    /// Collect finished work as `MediaReady` / `MediaFailed`, in completion
    /// order.
    pub fn poll(&mut self, now_ms: u64, out: &mut Vec<PlaybackFeedback>) {
        out.append(&mut self.finished);
        let Some(workers) = &self.workers else { return };
        let arrived: Vec<Done> = workers.done.try_iter().collect();
        for (ticket, id, result) in arrived {
            if self.in_flight.get(&id) != Some(&ticket) {
                // Invalidated (or superseded) while it decoded.
                continue;
            }
            self.in_flight.remove(&id);
            let Some(media) = self.registry.get(&id).map(Arc::clone) else { continue };
            let _ = self.complete(&media, result, now_ms, out);
        }
    }

    /// Forget positive and negative results of a source (a kit or tag
    /// revision changed): anything whose stamp's `source` matches, and its
    /// `tag` too when one is named. Jobs in flight for it are disowned (their
    /// results are dropped) and every opened FMOD bank set is reopened on
    /// next use.
    pub fn invalidate(&mut self, source: &str, tag: Option<&str>) {
        self.cache.invalidate(source, tag);
        let registry = &self.registry;
        self.in_flight.retain(|id, _| {
            registry.get(id).is_none_or(|media| !(media.stamp.source == source && tag.is_none_or(|t| media.stamp.tag == t)))
        });
        self.bank_events.push(BankEvent::All);
        self.banks.clear();
    }

    /// One language's FMOD bank changed on disk (`<language>.fsb` or its
    /// `.fsb.info` beside `source`'s tags): forget the clips read from it,
    /// the misses it might now answer, and the derived `.fsb.info` rows and
    /// opened sets that hold it. Clips read from `sfx.fsb` and the open
    /// `sfx.fsb` itself stay (odst-chunk-cache.md: a descriptor derived
    /// from a replaced bank generation is invalidated with it; nothing
    /// else is). FMOD jobs in flight for the source are disowned and
    /// rerun on the next request.
    pub fn invalidate_language_bank(&mut self, source: &str, language: &str) {
        self.cache.invalidate_language_bank(source, language);
        let registry = &self.registry;
        self.in_flight.retain(|id, _| {
            registry.get(id).is_none_or(|media| !(media.stamp.source == source && matches!(media.source, blam_sim::sound::sound_media::MediaSource::Fmod { .. })))
        });
        self.bank_events.push(BankEvent::LanguageBank(language.to_owned()));
        self.banks.invalidate_language_bank(language);
    }

    /// Tests: make `id` read as pending (a read that never completes) until
    /// [`Self::invalidate`] or [`Self::release_hold`].
    #[cfg(test)]
    pub(crate) fn hold_pending(&mut self, id: MediaId) {
        self.in_flight.insert(id, u64::MAX);
    }

    /// Tests: end a [`Self::hold_pending`].
    #[cfg(test)]
    pub(crate) fn release_hold(&mut self, id: MediaId) {
        self.in_flight.remove(&id);
    }

    /// Decodes that came back short of their declared length: handed to
    /// their requester, not cached (h3-stream-retirement.md).
    pub fn short_reads(&self) -> u64 {
        self.short_reads
    }

    /// `(decoded, declared)` frames when the last decode of `id` came back
    /// short of its declared length: the clip a voice gets plays only what
    /// was read, and the session reports it as
    /// [`SilenceReason::ShortRead`] (streaming.md #3: a short read keeps its
    /// own diagnostic, apart from a missing entry or a failed decode).
    pub fn short_read(&self, id: MediaId) -> Option<(u64, u64)> {
        self.short.get(&id).copied()
    }

    pub fn stats(&self) -> MediaStats {
        MediaStats {
            registered: self.registry.len(),
            ready: self.cache.len(),
            pending: self.in_flight.len(),
            failed: self.cache.failed(),
            cached_bytes: self.cache.bytes(),
            pinned: self.cache.pinned(),
            evictions: self.cache.evictions(),
            decodes: self.decodes,
        }
    }
}

impl Drop for MediaService {
    fn drop(&mut self) {
        if let Some(mut workers) = self.workers.take() {
            workers.shut_down();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use blam_sim::sound::sound_media::MediaSource;

    /// Poll until `want` feedback items arrived or ten seconds passed.
    fn poll_until(service: &mut MediaService, want: usize) -> Vec<PlaybackFeedback> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut out = Vec::new();
        while out.len() < want && Instant::now() < deadline {
            service.poll(0, &mut out);
            std::thread::sleep(Duration::from_millis(2));
        }
        out
    }

    #[test]
    fn deterministic_request_decodes_once_and_reports_on_poll() {
        let mut service = MediaService::deterministic();
        let media = Arc::new(MediaRef::synthetic("tone", 4_800, 2, 48_000, 440.0));
        let id = media.id;
        assert!(matches!(service.request(id, 0), MediaState::Unknown));
        service.register(Arc::clone(&media));
        service.register(media);
        let MediaState::Ready(clip) = service.request(id, 0) else { panic!("not ready") };
        assert_eq!(clip.frames, 4_800);
        assert!(matches!(service.request(id, 0), MediaState::Ready(_)));
        let mut out = Vec::new();
        service.poll(0, &mut out);
        assert_eq!(out.len(), 1);
        assert!(matches!(out.first(), Some(PlaybackFeedback::MediaReady { media, frames: 4_800, channels: 2, sample_rate: 48_000 }) if *media == id));
        let stats = service.stats();
        assert_eq!(stats.decodes, 1);
        assert_eq!(stats.registered, 1);
        assert_eq!(stats.ready, 1);
        assert_eq!(stats.cached_bytes, 4_800 * 2 * 4);
    }

    #[test]
    fn workers_coalesce_identical_requests() {
        let mut service = MediaService::new(MediaConfig { workers: 2, ..MediaConfig::default() });
        let media = Arc::new(MediaRef::synthetic("tone", 48_000, 1, 48_000, 440.0));
        let id = media.id;
        service.register(media);
        let first = service.request(id, 0);
        let second = service.request(id, 0);
        // A synthetic decode may finish between the two calls, but only a
        // poll publishes it: both read as pending.
        assert!(first.is_pending());
        assert!(second.is_pending());
        assert_eq!(service.stats().decodes, 1);
        let out = poll_until(&mut service, 1);
        assert_eq!(out.len(), 1);
        assert!(matches!(out.first(), Some(PlaybackFeedback::MediaReady { .. })));
        assert!(matches!(service.request(id, 0), MediaState::Ready(_)));
        assert_eq!(service.stats().decodes, 1);
    }

    #[test]
    fn an_invalidated_job_is_dropped_and_rerun() {
        let mut service = MediaService::new(MediaConfig { workers: 1, ..MediaConfig::default() });
        let media = Arc::new(MediaRef::synthetic("tone", 48_000, 1, 48_000, 440.0));
        let id = media.id;
        service.register(media);
        assert!(service.request(id, 0).is_pending());
        service.invalidate("synthetic", None);
        assert_eq!(service.stats().pending, 0);
        assert!(service.request(id, 0).is_pending());
        assert_eq!(service.stats().decodes, 2);
        let mut out = poll_until(&mut service, 1);
        // The first job's late result never shows.
        std::thread::sleep(Duration::from_millis(50));
        service.poll(0, &mut out);
        assert_eq!(out.len(), 1);
        assert!(matches!(service.state(id), MediaState::Ready(_)));
    }

    #[test]
    fn an_unavailable_bank_is_retried_on_the_schedule() {
        let mut service = MediaService::deterministic();
        let mut media = MediaRef::synthetic("fmod", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Fmod {
            tags_root: PathBuf::from("/nonexistent/blam-audio-test/tags"),
            subsound_id: Some(1),
            key: "loop".to_owned(),
            language: None,
            allow_name_fallback: false,
            localized: None,
            audition: false,
        };
        let id = media.id;
        service.register(Arc::new(media));
        let failed = |state: MediaState| matches!(state, MediaState::Failed { reason: SilenceReason::BankUnavailable, .. });
        assert!(failed(service.request(id, 0)));
        assert!(failed(service.request(id, 99)));
        assert_eq!(service.stats().decodes, 1);
        assert!(failed(service.request(id, 100)));
        assert_eq!(service.stats().decodes, 2);
        assert!(failed(service.request(id, 399)));
        assert!(failed(service.request(id, 400)));
        assert!(failed(service.request(id, 1_400)));
        assert_eq!(service.stats().decodes, 4);
        // The schedule is spent: only an invalidation tries again.
        assert!(failed(service.request(id, 1_000_000)));
        assert_eq!(service.stats().decodes, 4);
        let mut out = Vec::new();
        service.poll(0, &mut out);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|f| matches!(f, PlaybackFeedback::MediaFailed { reason: SilenceReason::BankUnavailable, .. })));
        service.invalidate("synthetic", Some("fmod"));
        assert_eq!(service.stats().failed, 0);
        assert!(failed(service.request(id, 1_000_001)));
        assert_eq!(service.stats().decodes, 5);
    }

    /// h3-stream-retirement.md #2: a decode short of its declared length is
    /// played by its requester but not cached; a later request reads again,
    /// and a complete one is kept.
    #[test]
    fn a_short_read_is_not_a_ready_entry() {
        let mut service = MediaService::deterministic();
        let media = Arc::new(MediaRef::synthetic("tail", 4, 1, 48_000, 440.0));
        let id = media.id;
        service.register(Arc::clone(&media));
        let short = decode::DecodeExtent { decoded: 4, declared: Some(10), silent: false };
        let mut out = Vec::new();
        let state = service.complete(&media, Ok((wem_clip(4, None, Vec::new()), short)), 0, &mut out);
        assert!(matches!(state, MediaState::Ready(ref c) if c.frames == 4), "the requester plays it");
        assert!(matches!(out.as_slice(), [PlaybackFeedback::MediaReady { frames: 4, .. }]));
        assert_eq!(service.short_reads(), 1);
        assert_eq!(service.short_read(id), Some((4, 10)), "the short extent is kept for the ShortRead report");
        assert_eq!(service.stats().ready, 0, "not cached");
        assert!(matches!(service.request(id, 0), MediaState::Ready(_)), "a later request reads again");
        assert_eq!(service.stats().decodes, 1);
        assert_eq!(service.stats().ready, 1, "the complete read is kept");
        assert_eq!(service.short_read(id), None, "a complete read clears it");
    }

    /// h3-tail-rerequest.md: a spent miss is tried again for a new owner,
    /// at most once per the schedule's last delay.
    #[test]
    fn a_new_owner_retries_a_spent_miss() {
        let mut service = MediaService::deterministic();
        let mut media = MediaRef::synthetic("fmod", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Fmod {
            tags_root: PathBuf::from("/nonexistent/blam-audio-test/tags"),
            subsound_id: Some(1),
            key: "loop".to_owned(),
            language: None,
            allow_name_fallback: false,
            localized: None,
            audition: false,
        };
        let id = media.id;
        service.register(Arc::new(media));
        for now in [0, 100, 400, 1_400] {
            let _ = service.request(id, now);
        }
        assert_eq!(service.stats().decodes, 4);
        let _ = service.request(id, 2_000);
        assert_eq!(service.stats().decodes, 4, "spent: no attempt on the clock");
        assert!(!service.rearm_for_owner(id, 2_000), "within a period of the last failure");
        assert!(service.rearm_for_owner(id, 2_400));
        let _ = service.request(id, 2_400);
        let _ = service.request(id, 2_401);
        assert_eq!(service.stats().decodes, 5, "one attempt per re-arm");
    }

    /// readiness-reach.md #8 (language-switch.md): a language handover
    /// disowns the old bank's read in flight; its delayed result never
    /// lands even though it reports, and the fresh read's does
    /// (`[0, 1, 3]` accepted, the old packet 2 rejected).
    #[test]
    fn a_language_handover_rejects_the_old_read() {
        let mut service = MediaService::new(MediaConfig { workers: 1, ..MediaConfig::default() });
        let mut media = MediaRef::synthetic("line", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Fmod {
            tags_root: PathBuf::from("/nonexistent/blam-audio-test/tags"),
            subsound_id: Some(7),
            key: "line".to_owned(),
            language: Some("german".to_owned()),
            allow_name_fallback: false,
            localized: None,
            audition: false,
        };
        let id = media.id;
        service.register(Arc::new(media));
        assert!(service.request(id, 0).is_pending());
        service.invalidate_language_bank("synthetic", "german");
        assert_eq!(service.stats().pending, 0, "the old read is disowned");
        assert!(service.request(id, 0).is_pending());
        assert_eq!(service.stats().decodes, 2);
        let mut out = poll_until(&mut service, 1);
        std::thread::sleep(Duration::from_millis(50));
        service.poll(0, &mut out);
        assert_eq!(out.len(), 1, "only the fresh read reports: {out:?}");
        assert_eq!(service.stats().pending, 0);
    }

    /// readiness-reach.md #8 / language-switch.md step 5, deterministically:
    /// a looping line submits packets 0 and 1 from the old (german) bank;
    /// packet 2's read is in flight when the language hands over. The
    /// replacement reads it again and lands as packet 3; then the old
    /// worker resumes and publishes packet 2, reporting ready. With the
    /// guard the submissions are exactly `[0, 1, 3]` (the native control
    /// without it took `[0, 1, 3, 2]`). The worker queues are stand-ins
    /// this test drives, so the order is fixed, not raced.
    #[test]
    fn a_language_handover_accepts_0_1_3_and_rejects_the_delayed_packet_2() {
        let mut service = MediaService::deterministic();
        // Stand-in workers: jobs go to a queue nobody serves; results are
        // sent by hand with the ticket of the read they answer.
        let (job_tx, _job_rx) = mpsc::channel::<Job>();
        let (done_tx, done_rx) = mpsc::channel::<Done>();
        service.workers = Some(Workers { jobs: Some(job_tx), done: done_rx, handles: Vec::new() });
        let packet = |n: u64| -> Arc<MediaRef> {
            let mut media = MediaRef::synthetic(&format!("line packet {n}"), 1, 1, 48_000, 0.0);
            media.source = MediaSource::Fmod {
                tags_root: PathBuf::from("/nonexistent/blam-audio-test/tags"),
                subsound_id: Some(7),
                key: format!("line packet {n}"),
                language: Some("german".to_owned()),
                allow_name_fallback: false,
                localized: None,
                audition: false,
            };
            Arc::new(media)
        };
        // A decoded packet; its frame count is its marker.
        let decoded = |id: MediaId, marker: u64| -> Result<(Clip, decode::DecodeExtent), decode::DecodeError> {
            let mut clip = wem_clip(100 + marker, None, Vec::new());
            clip.media = id;
            clip.language_bank = Some("german".to_owned());
            Ok((clip, decode::DecodeExtent { decoded: 100 + marker, declared: None, silent: false }))
        };
        let (p0, p1, p2) = (packet(0), packet(1), packet(2));
        for media in [&p0, &p1, &p2] {
            service.register(Arc::clone(media));
        }
        let mut out = Vec::new();
        // Packets 0 and 1 read and land under the old bank.
        for (media, marker) in [(&p0, 0), (&p1, 1)] {
            assert!(service.request(media.id, 0).is_pending());
            let ticket = service.in_flight[&media.id];
            done_tx.send((ticket, media.id, decoded(media.id, marker))).expect("queue open");
            service.poll(0, &mut out);
        }
        // Packet 2's old read is in flight across the handover.
        assert!(service.request(p2.id, 0).is_pending());
        let old_ticket = service.in_flight[&p2.id];
        service.invalidate_language_bank("synthetic", "german");
        assert!(!service.in_flight.contains_key(&p2.id), "the old read is disowned");
        // The replacement read lands first, as packet 3.
        assert!(service.request(p2.id, 0).is_pending());
        let new_ticket = service.in_flight[&p2.id];
        assert_ne!(new_ticket, old_ticket);
        done_tx.send((new_ticket, p2.id, decoded(p2.id, 3))).expect("queue open");
        service.poll(0, &mut out);
        // The old worker resumes and publishes packet 2 as ready.
        done_tx.send((old_ticket, p2.id, decoded(p2.id, 2))).expect("queue open");
        service.poll(0, &mut out);
        let submitted: Vec<u64> = out
            .iter()
            .map(|f| match f {
                PlaybackFeedback::MediaReady { frames, .. } => *frames - 100,
                other => panic!("unexpected feedback {other:?}"),
            })
            .collect();
        assert_eq!(submitted, vec![0, 1, 3]);
        let MediaState::Ready(clip) = service.state(p2.id) else { panic!("packet 2's slot is not ready") };
        assert_eq!(clip.frames, 103, "the replacement's data, not the stale packet's");
        assert_eq!(service.stats().decodes, 4);
    }

    #[test]
    fn pins_hold_clips_through_the_service() {
        let mut service = MediaService::new(MediaConfig { workers: 0, decoded_budget: 400, ..MediaConfig::default() });
        let a = Arc::new(MediaRef::synthetic("a", 100, 1, 48_000, 0.0));
        let b = Arc::new(MediaRef::synthetic("b", 100, 1, 48_000, 0.0));
        let (ia, ib) = (a.id, b.id);
        service.register(a);
        service.register(b);
        service.pin(ia);
        assert!(matches!(service.request(ia, 0), MediaState::Ready(_)));
        assert!(matches!(service.request(ib, 0), MediaState::Ready(_)));
        // Over budget, `a` pinned: both stay until `a` is released.
        assert_eq!(service.stats().ready, 2);
        service.unpin(ia);
        assert_eq!(service.stats().ready, 1);
        assert!(matches!(service.state(ib), MediaState::Ready(_)));
        service.unpin(ia);
        assert_eq!(service.extra_unpins(), 1);
    }

    fn wem_clip(frames: u64, anchors: Option<Vec<u64>>, markers: Vec<u64>) -> Clip {
        Clip {
            media: MediaId(1),
            channels: 1,
            sample_rate: 48_000,
            frames,
            samples: Arc::from(vec![0.0f32; frames as usize]),
            loop_span: None,
            seek_anchors: anchors.map(Arc::from),
            markers,
            reach_chunks: Vec::new(),
            vorbis_lap: None,
            language_bank: None,
            label: "wem".to_owned(),
            notes: Vec::new(),
        }
    }

    /// marked-seeks.md / streaming.md §4: WEM 10500590's anchors 0, 4,672,
    /// 8,768; a return to 12,000 restarts at 8,768, to 8,767 at 4,672.
    #[test]
    fn a_return_restarts_at_the_last_anchor_at_or_before_it() {
        let clip = wem_clip(20_000, Some(vec![0, 4_672, 8_768]), Vec::new());
        assert_eq!(clip.seek_anchor(12_000), Some(8_768));
        assert_eq!(clip.seek_anchor(8_768), Some(8_768));
        assert_eq!(clip.seek_anchor(8_767), Some(4_672));
        assert_eq!(clip.seek_anchor(4_671), Some(0));
        assert_eq!(clip.seek_anchor(20_000), None, "at the end");
        // No table: only frame 0.
        let tableless = wem_clip(20_000, None, Vec::new());
        assert_eq!(tableless.seek_anchor(0), Some(0));
        assert_eq!(tableless.seek_anchor(500), None);
        // PCM: every frame.
        let pcm = wem_clip(20_000, Some(Vec::new()), Vec::new());
        assert_eq!(pcm.seek_anchor(12_345), Some(12_345));
    }

    /// marked-seeks.md #4: strictly nearer replaces; a tie keeps the
    /// earlier stored row, even when the rows are reversed (WEM 187258056:
    /// at 500 ms, 22,050 frames at 44.1 kHz, cues 0 and 44,100 tie).
    #[test]
    fn a_seek_snaps_to_the_nearest_marker_ties_keep_the_first_row() {
        let clip = wem_clip(200_000, None, vec![0, 44_100, 88_200]);
        assert_eq!(clip.nearest_marker(22_050), Some(0));
        assert_eq!(clip.nearest_marker(22_051), Some(44_100));
        let reversed = wem_clip(200_000, None, vec![44_100, 0]);
        assert_eq!(reversed.nearest_marker(22_050), Some(44_100));
        assert_eq!(wem_clip(10, None, Vec::new()).nearest_marker(5), None);
    }

    /// A language bank change drops only what that bank answered; the
    /// synchronous bank cache and the workers' see the same event.
    #[test]
    fn a_language_bank_invalidation_keeps_other_clips() {
        let mut service = MediaService::deterministic();
        let media = Arc::new(MediaRef::synthetic("tone", 480, 1, 48_000, 440.0));
        let id = media.id;
        service.register(media);
        assert!(matches!(service.request(id, 0), MediaState::Ready(_)));
        service.invalidate_language_bank("synthetic", "german");
        assert!(matches!(service.state(id), MediaState::Ready(_)), "a clip from no language bank stays");
        let events = BankEvents::default();
        let mut banks = BankCache::new();
        let mut seen = 0;
        events.push(BankEvent::LanguageBank("german".to_owned()));
        events.push(BankEvent::All);
        events.apply(&mut banks, &mut seen);
        assert_eq!(seen, 2);
        events.apply(&mut banks, &mut seen);
        assert_eq!(seen, 2);
    }
}
