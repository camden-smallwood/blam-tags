//! Media (spec §7): finding, reading and decoding the recordings a plan
//! names, off the render path.
//!
//! - [`library`]: the process's one [`MediaLibrary`]. It has the decode
//!   threads, the open banks and packages and the decoded clips, which are
//!   immutable and shared (each voice keeps its own cursor), under one budget.
//! - [`MediaService`]: one session's registry over it. It knows which
//!   recordings the session's worlds named, what the session waits for, which
//!   ones failed and when to try them again, and tells the worlds.
//! - [`decode`]: the routes from a recording's source to a clip.
//! - [`cache`]: which clips stay, and the retry schedule.
//!
//! Identical requests are one decode, whoever asks. A library without threads
//! ([`MediaService::deterministic`]) decodes inside the request, for offline
//! renders and tests.

pub mod cache;
pub mod decode;
pub mod library;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use blam_sim::sound::sound_commands::{PlaybackFeedback, SilenceReason};
use blam_sim::sound::sound_ids::MediaId;
use blam_sim::sound::sound_media::PlannedMedia;
use blam_tags::audio::vorbis::VorbisLap;

use cache::Misses;
use library::{Answer, clip_key};

pub use library::{BanksState, ClipState, ForeignRead, LibraryConfig, MediaLibrary, Wake, WwiseLibrary};
mod pcm;
pub use pcm::{Pcm, PcmCursor, PcmWindow};

/// A decoded recording: interleaved 16-bit frames at the recording's own
/// rate and channel count (never resampled or folded here).
#[derive(Debug, Clone)]
pub struct Clip {
    /// The recording it was decoded for first. Others with the same content
    /// share the clip.
    pub media: MediaId,
    pub channels: u16,
    pub sample_rate: u32,
    /// Valid frames (trimmed to the validated length).
    pub frames: u64,
    /// The decoder's sample buffer, shared without copying it.
    /// Full scale is 32,768 ([`Clip::sample`]).
    pub samples: Arc<Pcm>,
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
    /// The bank or package file the clip was read from; `None` for samples of
    /// a tag, for a caller's own recording and where no file is known.
    pub bank: Option<Arc<Path>>,
    /// Approximations or repairs applied while decoding.
    pub notes: Vec<String>,
}

impl Clip {
    /// Bytes allocated for PCM samples, including unused capacity.
    pub fn bytes(&self) -> usize {
        self.samples.capacity() * size_of::<i16>()
    }

    /// Sample `channel` of `frame` in `-1.0..1.0`, `0` past the end.
    #[inline]
    pub fn sample(&self, frame: u64, channel: usize) -> f32 {
        if frame >= self.frames {
            return 0.0;
        }
        let ch = usize::from(self.channels.max(1));
        let i = frame as usize * ch + channel.min(ch - 1);
        self.samples.sample(i).map_or(0.0, level)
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
        let mut head: Vec<f32> = self.samples.read(0..(frames * ch).min(self.samples.len())).iter().map(|&sample| level(sample)).collect();
        blam_tags::audio::vorbis::crosslap_interleaved(&mut head, self.channels, incoming.head_half_short, outgoing).then_some(head)
    }
}

/// A 16-bit sample as the mixer takes it.
#[inline]
fn level(sample: i16) -> f32 {
    f32::from(sample) / 32_768.0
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

/// Counts for the snapshot: one session's ([`MediaService::stats`]) or the
/// process's ([`MediaLibrary::stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MediaStats {
    pub registered: usize,
    pub ready: usize,
    pub pending: usize,
    pub failed: usize,
    /// Bytes of the ready clips.
    pub cached_bytes: usize,
    pub pinned: usize,
    /// Of the whole process: the budget is one.
    pub evictions: u64,
    /// Reads asked for, whether they came to a clip or not.
    pub decodes: u64,
}

/// A recording the session knows.
struct Registered {
    planned: PlannedMedia,
    /// Its clip's name in the library.
    key: u64,
    /// The worlds heard that its clip is ready.
    told: bool,
    /// Live queue positions and Wwise sources sharing this request.
    interests: usize,
    /// An explicit request (including a world awaiting MediaReady) must
    /// survive cancellation of its last queued piece.
    independent: bool,
}

/// The last decode of a recording that came back short of its declared length.
struct Short {
    /// `(decoded, declared)` frames.
    extent: (u64, u64),
    /// The clip, until the voice that asked for it has it.
    clip: Option<Arc<Clip>>,
}

/// Voices that play a recording.
struct Hold {
    count: u32,
    /// Holding the clip keeps it in the library.
    clip: Option<Arc<Clip>>,
}

/// One session's registry over the library: what is registered, held, waiting.
/// See the module documentation.
pub struct MediaService {
    library: MediaLibrary,
    registry: HashMap<MediaId, Registered>,
    /// What the library has still to answer, with the order asked in.
    in_flight: HashMap<MediaId, u64>,
    next_order: u64,
    misses: Misses,
    /// [`MediaLibrary::changes`] when `misses` was last looked at.
    changes: u64,
    /// [`MediaLibrary::answered`] at the last [`Self::poll`].
    answered: u64,
    holds: HashMap<MediaId, Hold>,
    /// Until a complete decode takes the place of the short one.
    short: HashMap<MediaId, Short>,
    /// What was answered inside a request, for the next `poll`.
    finished: Vec<PlaybackFeedback>,
    decodes: u64,
    short_reads: u64,
    /// Recordings a test keeps pending.
    #[cfg(test)]
    held_back: HashSet<MediaId>,
}

impl MediaService {
    /// A registry over `library`, with nothing in it.
    pub fn new(library: MediaLibrary) -> Self {
        MediaService {
            registry: HashMap::new(),
            in_flight: HashMap::new(),
            next_order: 0,
            misses: Misses::default(),
            changes: library.changes(),
            answered: library.answered(),
            library,
            holds: HashMap::new(),
            short: HashMap::new(),
            finished: Vec::new(),
            decodes: 0,
            short_reads: 0,
            #[cfg(test)]
            held_back: HashSet::new(),
        }
    }

    /// A service that decodes synchronously in [`Self::request`], over a
    /// library of its own: offline renders and tests.
    pub fn deterministic() -> Self {
        Self::new(MediaLibrary::new(LibraryConfig { workers: 0, ..LibraryConfig::default() }))
    }

    /// Whether requests decode synchronously (no worker threads): offline
    /// renders and tests. Other loads (Wwise banks) follow the same mode.
    pub fn is_synchronous(&self) -> bool {
        self.library.is_synchronous()
    }

    /// The library, for the banks of the session's worlds.
    pub(crate) fn library(&self) -> &MediaLibrary {
        &self.library
    }

    /// Make a recording known (idempotent: the first registration of an id
    /// stays; ids hash the content, so an edit registers a new id).
    pub fn register(&mut self, media: PlannedMedia) {
        self.registry.entry(media.media.id).or_insert_with(|| Registered {
            key: clip_key(&media), planned: media, told: false, interests: 0, independent: false,
        });
    }

    /// The registered recording's marker chunk ends
    /// (`MediaRef::marker_chunk_ends`, fractions of its length); `None` for
    /// an unregistered id and for a recording without any.
    pub fn marker_chunk_ends(&self, id: MediaId) -> Option<Arc<[f32]>> {
        self.registry.get(&id).and_then(|known| known.planned.media.marker_chunk_ends.clone())
    }

    /// Ask for a recording: its state now, starting a read and decode if it
    /// is not ready or pending (coalesced). `now_ms` is service time, for
    /// retries.
    pub fn request(&mut self, id: MediaId, now_ms: u64) -> MediaState {
        let state = self.request_queued(id, now_ms);
        if self.in_flight.contains_key(&id) && let Some(known) = self.registry.get_mut(&id) {
            known.independent = true;
        }
        state
    }

    pub(crate) fn anticipate(&mut self, id: MediaId, now_ms: u64) {
        if let Some(known) = self.registry.get_mut(&id) {
            known.interests += 1;
            let _ = self.request_queued(id, now_ms);
        }
    }

    pub(crate) fn leave(&mut self, id: MediaId) {
        let Some(known) = self.registry.get_mut(&id) else { return };
        known.interests = known.interests.saturating_sub(1);
        if known.interests == 0 && !known.independent && self.in_flight.remove(&id).is_some() {
            self.library.withdraw(known.key);
        }
    }

    pub(crate) fn request_queued(&mut self, id: MediaId, now_ms: u64) -> MediaState {
        #[cfg(test)]
        if self.held_back.contains(&id) {
            return MediaState::Pending;
        }
        if self.in_flight.contains_key(&id) {
            return MediaState::Pending;
        }
        self.notice_changes();
        let Some(known) = self.registry.get_mut(&id) else {
            return MediaState::Unknown;
        };
        if let Some(clip) = self.short.get(&id).and_then(|short| short.clip.clone()) {
            return MediaState::Ready(clip);
        }
        if let Some(clip) = self.library.ready(known.key) {
            // Another session may have had it decoded: the worlds of this one
            // hear of it all the same.
            if !std::mem::replace(&mut known.told, true) {
                self.finished.push(ready(id, &clip));
            }
            return MediaState::Ready(clip);
        }
        known.told = false;
        if let Some(miss) = self.misses.standing(id, now_ms) {
            return MediaState::Failed { reason: miss.reason, detail: miss.detail.to_string() };
        }
        self.decodes += 1;
        let answer = self.library.ask_for_session(known.key, &known.planned, self.misses.get(id).is_some());
        if matches!(answer, Answer::Pending) {
            self.next_order += 1;
            self.in_flight.insert(id, self.next_order);
            return MediaState::Pending;
        }
        let mut out = Vec::with_capacity(1);
        let state = self.settle(id, answer, now_ms, &mut out);
        self.finished.append(&mut out);
        state
    }

    /// A new owner (a request just admitted) wants `id`: when its miss's
    /// retry schedule is spent, let one more attempt start on the next
    /// [`Self::request`], at most once per the schedule's last delay
    /// (`Misses::rearm`; research `h3-tail-rerequest.md`: a later owner
    /// rereads a zero or error tail instead of inheriting the old miss).
    /// Returns whether it re-armed.
    pub fn rearm_for_owner(&mut self, id: MediaId, now_ms: u64) -> bool {
        !self.in_flight.contains_key(&id) && self.misses.rearm(id, now_ms)
    }

    /// Take the library's answer and say so in `out`.
    ///
    /// A clip short of its declared length (a short read,
    /// `decode::short_of_declared`) is handed to the requester but is no
    /// ready entry: a later request reads again (research
    /// `h3-stream-retirement.md`: "a short read should not become a reusable
    /// ready entry unless its valid extent and remainder policy are
    /// explicit"; `h3-tail-rerequest.md`: H3's resident short tail replayed
    /// 14,900 frames the original read never wrote to a later owner).
    fn settle(&mut self, id: MediaId, answer: Answer, now_ms: u64, out: &mut Vec<PlaybackFeedback>) -> MediaState {
        match answer {
            Answer::Pending => MediaState::Pending,
            Answer::Ready { clip, short } => {
                out.push(ready(id, &clip));
                self.misses.remove(id);
                match short {
                    None => {
                        self.short.remove(&id);
                        if let Some(known) = self.registry.get_mut(&id) {
                            known.told = true;
                        }
                        // Held before it was there.
                        if let Some(hold) = self.holds.get_mut(&id) {
                            hold.clip = Some(Arc::clone(&clip));
                        }
                    }
                    Some(extent) => {
                        self.short_reads += 1;
                        self.short.insert(id, Short { extent, clip: Some(Arc::clone(&clip)) });
                    }
                }
                MediaState::Ready(clip)
            }
            Answer::Failed(reason, detail) => {
                out.push(PlaybackFeedback::MediaFailed { media: id, reason, detail: detail.to_string() });
                self.misses.fail(id, reason, Arc::clone(&detail), now_ms);
                MediaState::Failed { reason, detail: detail.to_string() }
            }
        }
    }

    /// Files changed since the misses were noted: they may be asked for again.
    fn notice_changes(&mut self) {
        let changes = self.library.changes();
        if self.changes != changes {
            self.changes = changes;
            self.misses.clear();
        }
    }

    /// The state without starting anything. A recording registered but not
    /// requested (or evicted) reads as `Pending`: a request starts it.
    pub fn state(&self, id: MediaId) -> MediaState {
        #[cfg(test)]
        if self.held_back.contains(&id) {
            return MediaState::Pending;
        }
        if self.in_flight.contains_key(&id) {
            return MediaState::Pending;
        }
        let Some(known) = self.registry.get(&id) else {
            return MediaState::Unknown;
        };
        let short = self.short.get(&id).and_then(|short| short.clip.clone());
        if let Some(clip) = short.or_else(|| self.library.peek(known.key)) {
            return MediaState::Ready(clip);
        }
        match self.misses.get(id) {
            Some(miss) => MediaState::Failed { reason: miss.reason, detail: miss.detail.to_string() },
            None => MediaState::Pending,
        }
    }

    /// Hold a clip in the library while a voice uses it. The voice has taken
    /// it: one that came back short is not there for the next.
    pub fn pin(&mut self, id: MediaId) {
        let short = self.short.get_mut(&id).and_then(|short| short.clip.take());
        let clip = short.or_else(|| self.registry.get(&id).and_then(|known| self.library.ready(known.key)));
        let hold = self.holds.entry(id).or_insert(Hold { count: 0, clip: None });
        hold.count = hold.count.saturating_add(1);
        // Its bank may have changed since the last hold: the newest counts.
        if clip.is_some() {
            hold.clip = clip;
        }
    }

    /// Release one hold (exactly once per `pin`; a release with none is
    /// ignored). The last release lets the clip go if the library is over
    /// budget.
    pub fn unpin(&mut self, id: MediaId) {
        let Some(hold) = self.holds.get_mut(&id) else { return };
        if hold.count > 1 {
            hold.count -= 1;
            return;
        }
        self.holds.remove(&id);
        self.library.trim();
    }

    /// Collect finished work as `MediaReady` / `MediaFailed`, in the order it
    /// was asked for.
    pub fn poll(&mut self, now_ms: u64, out: &mut Vec<PlaybackFeedback>) {
        out.append(&mut self.finished);
        self.notice_changes();
        let answered = self.library.answered();
        if self.in_flight.is_empty() || self.answered == answered {
            return;
        }
        self.answered = answered;
        let mut waiting: Vec<(MediaId, u64)> = self.in_flight.iter().map(|(&id, &order)| (id, order)).collect();
        waiting.sort_unstable_by_key(|&(_, order)| order);
        for (id, _) in waiting {
            let Some(known) = self.registry.get(&id) else {
                self.in_flight.remove(&id);
                continue;
            };
            if self.library.is_pending(known.key) {
                continue;
            }
            let answer = self.library.collect(known.key, &known.planned);
            if matches!(answer, Answer::Pending) {
                // The clip is gone again already: it is on its way anew.
                self.decodes += 1;
                continue;
            }
            self.in_flight.remove(&id);
            if let Some(known) = self.registry.get_mut(&id) {
                known.independent = false;
            }
            let _ = self.settle(id, answer, now_ms, out);
        }
    }

    /// The ids a retired world alone had registered: nobody asks for them any
    /// more. What was only waited for is not decoded; clips stay in the
    /// library while the budget lasts.
    pub fn forget(&mut self, media: &[MediaId]) {
        for id in media {
            let known = self.registry.remove(id);
            if self.in_flight.remove(id).is_some()
                && let Some(known) = known
            {
                self.library.withdraw(known.key);
            }
            self.misses.remove(*id);
            self.short.remove(id);
        }
    }

    /// Tests: make `id` read as pending (a read that never completes) until
    /// [`Self::release_hold`].
    #[cfg(test)]
    pub(crate) fn hold_pending(&mut self, id: MediaId) {
        self.held_back.insert(id);
    }

    /// Tests: end a [`Self::hold_pending`].
    #[cfg(test)]
    pub(crate) fn release_hold(&mut self, id: MediaId) {
        self.held_back.remove(&id);
    }

    /// Decodes that came back short of their declared length: handed to
    /// their requester, not kept (h3-stream-retirement.md).
    pub fn short_reads(&self) -> u64 {
        self.short_reads
    }

    /// `(decoded, declared)` frames when the last decode of `id` came back
    /// short of its declared length: the clip a voice gets plays only what
    /// was read, and the session reports it as
    /// [`SilenceReason::ShortRead`] (streaming.md #3: a short read keeps its
    /// own diagnostic, apart from a missing entry or a failed decode).
    pub fn short_read(&self, id: MediaId) -> Option<(u64, u64)> {
        self.short.get(&id).map(|short| short.extent)
    }

    pub fn stats(&self) -> MediaStats {
        // Two recordings may share a clip.
        let keys: HashSet<u64> = self.registry.values().map(|known| known.key).collect();
        let (ready, cached_bytes) = self.library.count(&keys);
        MediaStats {
            registered: self.registry.len(),
            ready,
            pending: self.in_flight.len(),
            // None of them stands once files changed.
            failed: if self.changes == self.library.changes() { self.misses.len() } else { 0 },
            cached_bytes,
            pinned: self.holds.len(),
            evictions: self.library.stats().evictions,
            decodes: self.decodes,
        }
    }
}

impl Drop for MediaService {
    fn drop(&mut self) {
        let waiting: Vec<MediaId> = self.in_flight.keys().copied().collect();
        self.forget(&waiting);
        self.holds.clear();
        self.library.trim();
    }
}

fn ready(media: MediaId, clip: &Clip) -> PlaybackFeedback {
    PlaybackFeedback::MediaReady { media, frames: clip.frames, channels: clip.channels, sample_rate: clip.sample_rate }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use blam_sim::sound::sound_media::{MediaRef, MediaSource};
    use blam_tags::audio::DecodedPcm;

    use super::*;

    fn planned(media: MediaRef) -> PlannedMedia {
        PlannedMedia { media: Arc::new(media), localized: None }
    }

    fn tone(tag: &str, frames: u64) -> PlannedMedia {
        planned(MediaRef::synthetic(tag, frames, 1, 48_000, 440.0))
    }

    /// A recording of a kit that is not there.
    fn unavailable() -> PlannedMedia {
        let mut media = MediaRef::synthetic("fmod", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Fmod {
            tags_root: Arc::from(Path::new("/nonexistent/blam-audio-test/tags")),
            subsound_id: Some(1),
            key: Arc::from("loop"),
            language: None,
            allow_name_fallback: false,
            audition: false,
        };
        planned(media)
    }

    /// Wait until the library's one thread has done everything asked for so
    /// far.
    fn wait(library: &MediaLibrary) {
        let (done, is_done) = mpsc::channel();
        let read: ForeignRead = Box::new(|| Ok(DecodedPcm { samples: vec![0], channels: 1, sample_rate: 48_000 }));
        let wake: Wake = Arc::new(move || done.send(()).expect("the test listens"));
        if matches!(library.clip_from(library.answered(), read, Some(&wake)), ClipState::Pending) {
            is_done.recv().expect("woken");
        }
    }

    #[test]
    fn deterministic_request_decodes_once_and_reports_on_poll() {
        let mut service = MediaService::deterministic();
        let media = planned(MediaRef::synthetic("tone", 4_800, 2, 48_000, 440.0));
        let id = media.media.id;
        assert!(matches!(service.request(id, 0), MediaState::Unknown));
        service.register(media.clone());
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
        assert_eq!(stats.cached_bytes, 4_800 * 2 * 2);
    }

    #[test]
    fn workers_coalesce_identical_requests() {
        let library = MediaLibrary::new(LibraryConfig { workers: 1, ..LibraryConfig::default() });
        let mut service = MediaService::new(library.clone());
        let media = tone("tone", 48_000);
        let id = media.media.id;
        service.register(media);
        // A synthetic decode may finish between the two calls, but only a
        // poll publishes it: both read as pending.
        assert!(service.request(id, 0).is_pending());
        wait(&library);
        assert!(service.request(id, 0).is_pending());
        assert_eq!(service.stats().decodes, 1);
        let mut out = Vec::new();
        service.poll(0, &mut out);
        assert!(matches!(out.as_slice(), [PlaybackFeedback::MediaReady { .. }]), "{out:?}");
        assert!(matches!(service.request(id, 0), MediaState::Ready(_)));
        assert_eq!(service.stats().decodes, 1);
    }

    /// What one session had decoded another has at once, and its worlds hear
    /// of it as if it had been decoded for them.
    #[test]
    fn a_clip_of_another_session_is_ready_and_reported() {
        let library = MediaLibrary::new(LibraryConfig { workers: 0, ..LibraryConfig::default() });
        let (mut first, mut second) = (MediaService::new(library.clone()), MediaService::new(library.clone()));
        let (a, b) = (tone("a", 480), tone("b", 480));
        let (ia, ib) = (a.media.id, b.media.id);
        first.register(a);
        second.register(b);
        assert!(matches!(first.request(ia, 0), MediaState::Ready(_)));
        for _ in 0..2 {
            assert!(matches!(second.request(ib, 0), MediaState::Ready(_)));
        }
        let mut out = Vec::new();
        second.poll(0, &mut out);
        assert!(matches!(out.as_slice(), [PlaybackFeedback::MediaReady { media, frames: 480, .. }] if *media == ib), "{out:?}");
        assert_eq!(library.stats().decodes, 1);
        // A retired world's recordings are unknown again; the clip stays.
        first.forget(&[ia]);
        assert!(matches!(first.state(ia), MediaState::Unknown));
        assert!(matches!(second.state(ib), MediaState::Ready(_)));
    }

    #[test]
    fn an_unavailable_bank_is_retried_on_the_schedule() {
        let mut service = MediaService::deterministic();
        let media = unavailable();
        let id = media.media.id;
        service.register(media);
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
        // The schedule is spent: only a change of the files tries again.
        assert!(failed(service.request(id, 1_000_000)));
        assert_eq!(service.stats().decodes, 4);
        let mut out = Vec::new();
        service.poll(0, &mut out);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|f| matches!(f, PlaybackFeedback::MediaFailed { reason: SilenceReason::BankUnavailable, .. })));
        service.library().files_changed(&[]);
        assert_eq!(service.stats().failed, 0);
        assert!(failed(service.request(id, 1_000_001)));
        assert_eq!(service.stats().decodes, 5);
    }

    /// h3-stream-retirement.md #2: a decode short of its declared length is
    /// played by its requester but not kept; a later request reads again, and
    /// a complete one is kept.
    #[test]
    fn a_short_read_is_not_a_ready_entry() {
        let mut service = MediaService::deterministic();
        let media = tone("tail", 4);
        let id = media.media.id;
        service.register(media);
        let short = Answer::Ready { clip: Arc::new(wem_clip(4, None, Vec::new())), short: Some((4, 10)) };
        let mut out = Vec::new();
        let state = service.settle(id, short, 0, &mut out);
        assert!(matches!(state, MediaState::Ready(ref c) if c.frames == 4));
        assert!(matches!(out.as_slice(), [PlaybackFeedback::MediaReady { frames: 4, .. }]));
        assert_eq!(service.short_reads(), 1);
        assert_eq!(service.stats().ready, 0, "not kept");
        // Its requester may wait for others before it plays it.
        assert!(matches!(service.request(id, 0), MediaState::Ready(_)));
        assert_eq!(service.stats().decodes, 0);
        service.pin(id);
        assert_eq!(service.short_read(id), Some((4, 10)), "the short extent is kept for the ShortRead report");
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
        let media = unavailable();
        let id = media.media.id;
        service.register(media);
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

    #[test]
    fn queued_interest_can_be_cancelled_without_losing_a_shared_or_explicit_request() {
        let library = MediaLibrary::new(LibraryConfig { workers: 1, ..LibraryConfig::default() });
        let (gate, blocked) = mpsc::channel();
        let (begun, started) = mpsc::channel();
        let read = Box::new(move || {
            begun.send(()).unwrap();
            blocked.recv().unwrap();
            Ok(DecodedPcm { samples: vec![1], channels: 1, sample_rate: 48_000 })
        });
        assert!(matches!(library.clip_from(11, read, None), ClipState::Pending));
        started.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
        let mut service = MediaService::new(library.clone());
        let mut ids = Vec::new();
        for n in 1..=3 {
            let recording = tone("shared", 100 + n);
            ids.push(recording.media.id);
            service.register(recording);
        }
        for id in &ids {
            service.anticipate(*id, 0);
        }
        service.anticipate(ids[1], 0);
        assert!(matches!(service.request(ids[2], 0), MediaState::Pending));
        for id in &ids {
            service.leave(*id);
        }
        assert_eq!(library.pressure().queued, 2);
        assert_eq!(library.pressure().cancelled, 1);
        gate.send(()).unwrap();
        wait(&library);
        let mut replies = Vec::new();
        service.poll(1, &mut replies);
        assert_eq!(replies.len(), 2);
        assert!(matches!(service.state(ids[0]), MediaState::Pending));
        for id in &ids[1..] {
            assert!(matches!(service.state(*id), MediaState::Ready(_)));
        }
        service.leave(ids[1]);
    }

    #[test]
    fn pins_hold_clips_through_the_service() {
        let library = MediaLibrary::new(LibraryConfig { workers: 0, budget: 200 });
        let mut service = MediaService::new(library);
        // 200 bytes each, of different content.
        let (a, b) = (tone("a", 100), planned(MediaRef::synthetic("b", 100, 1, 48_000, 880.0)));
        let (ia, ib) = (a.media.id, b.media.id);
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
        assert_eq!(service.stats().pinned, 0);
    }

    fn wem_clip(frames: u64, anchors: Option<Vec<u64>>, markers: Vec<u64>) -> Clip {
        Clip {
            media: MediaId(1),
            channels: 1,
            sample_rate: 48_000,
            frames,
            samples: Arc::new(vec![0i16; frames as usize].into()),
            loop_span: None,
            seek_anchors: anchors.map(Arc::from),
            markers,
            reach_chunks: Vec::new(),
            vorbis_lap: None,
            bank: None,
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
}
