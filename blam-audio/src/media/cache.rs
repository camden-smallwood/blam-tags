//! What the library keeps of its work (`ClipCache`: immutable decoded
//! [`Clip`]s shared by [`Arc`], evicted least recently used first when their
//! bytes pass the budget, never while someone holds one), and what a session
//! remembers of recordings that failed (`Misses`: the reason and when to try
//! again).
//!
//! Retries follow the spec's editor policy (§7.2; no game counterpart: the
//! game reads its own installed packages, while the preview's may be missing
//! or remounted): an unavailable package is tried again after 100, 300 and
//! 1,000 ms of service time ([`RETRY_MS`]), then only once its files are said
//! to have changed ([`super::MediaLibrary::files_changed`]) or a new owner
//! asks (`Misses::rearm`). Only failures a change on disk can cure
//! ([`is_retryable`]) are retried on the clock; a corrupt, rejected or
//! unsupported recording stays failed until its files change.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::MediaId;

use super::Clip;

/// Retry delays for a recording or a bank that could not be read,
/// milliseconds of service time.
pub const RETRY_MS: [u64; 3] = [100, 300, 1_000];

/// Whether a failure may cure itself without an edit (files put back).
pub fn is_retryable(reason: SilenceReason) -> bool {
    matches!(reason, SilenceReason::BankUnavailable | SilenceReason::MissingMedia | SilenceReason::MissingPackageEntry | SilenceReason::ShortRead | SilenceReason::SeekFailed)
}

/// What a clip was read from, for a change on disk to find it by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Origin {
    /// Named by its content alone: samples of a tag, made-up test media. No
    /// file change makes it another.
    Content,
    /// An FMOD bank: [`Clip::bank`].
    Bank,
    /// The packages of this folder.
    Packages(Arc<Path>),
    /// What a caller read by itself.
    Foreign,
}

/// `(decoded, declared)` frames of a clip that came back short.
pub(super) type ShortClipExtent = (u64, u64);

/// A clip the cache holds.
struct Entry {
    clip: Arc<Clip>,
    origin: Origin,
    /// A short clip goes to one asker and is not kept.
    short: Option<ShortClipExtent>,
    /// Session requests completed by a worker but not yet collected.
    deliveries: u32,
    /// A non-session worker caller may still be waking to collect this result.
    unclaimed: bool,
    /// The cache's clock at the last use: smallest is evicted first.
    used: u64,
}

impl Entry {
    /// Someone besides the cache has the clip, or its samples. Every clone is
    /// made under the lock the cache is behind, so a count of one stays one.
    fn is_held(&self) -> bool {
        self.deliveries != 0 || Arc::strong_count(&self.clip) > 1 || Arc::strong_count(&self.clip.samples) > 1
    }
}

/// See the module documentation. Keys name a recording's content and how it
/// is read (`library::clip_key`).
pub(super) struct ClipCache {
    budget: usize,
    entries: HashMap<u64, Entry>,
    clock: u64,
    bytes: usize,
    backing: usize,
    evictions: u64,
}

impl ClipCache {
    pub(super) fn new(budget: usize) -> Self {
        ClipCache { budget, entries: HashMap::new(), clock: 0, bytes: 0, backing: 0, evictions: 0 }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// The clip, marking it used, with its extent if it came back short: then
    /// this asker takes it out of the cache, and the next one reads again.
    pub(super) fn get(&mut self, key: u64) -> Option<(Arc<Clip>, Option<ShortClipExtent>)> {
        let used = self.tick();
        let entry = self.entries.get_mut(&key)?;
        entry.used = used;
        entry.unclaimed = false;
        if entry.short.is_none() {
            return Some((Arc::clone(&entry.clip), None));
        }
        let entry = self.remove(key)?;
        Some((entry.clip, entry.short))
    }

    /// The clip without marking it used; not one that came back short.
    pub(super) fn peek(&self, key: u64) -> Option<&Arc<Clip>> {
        self.entries.get(&key).filter(|entry| entry.short.is_none()).map(|entry| &entry.clip)
    }

    pub(super) fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    /// Keep a decoded clip. Evicts others nobody holds past the budget (the
    /// new one stays even when it alone is over it: it was asked for now).
    pub(super) fn insert(&mut self, key: u64, clip: Arc<Clip>, origin: Origin, short: Option<ShortClipExtent>) {
        let used = self.tick();
        self.remove(key);
        self.bytes = self.bytes.saturating_add(clip.bytes());
        self.backing += clip.samples.backing_bytes();
        self.entries.insert(key, Entry { clip, origin, short, used, deliveries: 0, unclaimed: false });
        self.evict(Some(key));
    }

    pub(super) fn published(&mut self, key: u64, deliveries: u32, caller: bool) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.deliveries = deliveries;
            entry.unclaimed = caller;
        }
    }

    pub(super) fn acknowledge(&mut self, key: u64) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.deliveries = entry.deliveries.saturating_sub(1);
        }
    }

    /// Unlike budget eviction, an idle sweep must not lose a worker reply
    /// while an audition is still waking up to receive it.
    pub(super) fn take_idle(&mut self) -> Vec<Arc<Clip>> {
        let mut gone = Vec::new();
        for (_, entry) in self.entries.extract_if(|_, entry| !entry.is_held() && !entry.unclaimed) {
            self.bytes -= entry.clip.bytes();
            self.backing -= entry.clip.samples.backing_bytes();
            self.evictions += 1;
            gone.push(entry.clip);
        }
        gone
    }

    pub(super) fn pinned_bytes(&self) -> usize {
        self.entries.values().filter(|entry| entry.is_held()).map(|entry| entry.clip.bytes()).sum()
    }

    fn remove(&mut self, key: u64) -> Option<Entry> {
        let entry = self.entries.remove(&key)?;
        self.bytes = self.bytes.saturating_sub(entry.clip.bytes());
        self.backing -= entry.clip.samples.backing_bytes();
        Some(entry)
    }

    /// Let clips go that were held when the budget was last looked at.
    pub(super) fn trim(&mut self) {
        self.evict(None);
    }

    /// Evict clips nobody holds, least recently used first, until the cache is
    /// within budget or only held clips (and `keep`) are left.
    fn evict(&mut self, keep: Option<u64>) {
        while self.bytes > self.budget || self.backing > self.budget {
            let victim = self.entries.iter()
                .filter(|(key, entry)| Some(**key) != keep && !entry.is_held())
                .filter(|(_, entry)| self.bytes > self.budget || entry.clip.samples.backing_bytes() > 0)
                .min_by_key(|(key, entry)| (entry.used, **key)).map(|(key, _)| *key);
            let Some(victim) = victim else { break };
            self.remove(victim);
            self.evictions += 1;
        }
    }

    /// Forget the clips `changed` says so of. A holder keeps what it holds.
    pub(super) fn forget(&mut self, changed: impl Fn(&Origin, &Clip) -> bool) {
        let mut freed = 0usize;
        self.entries.retain(|_, entry| {
            let keep = !changed(&entry.origin, &entry.clip);
            if !keep {
                freed = freed.saturating_add(entry.clip.bytes());
                self.backing -= entry.clip.samples.backing_bytes();
            }
            keep
        });
        self.bytes = self.bytes.saturating_sub(freed);
    }

    /// What the kept clips were read from.
    pub(super) fn sources(&self) -> impl Iterator<Item = (&Origin, &Clip)> {
        self.entries.values().map(|entry| (&entry.origin, &*entry.clip))
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Clips somebody holds.
    pub(super) fn held(&self) -> usize {
        self.entries.values().filter(|entry| entry.is_held()).count()
    }

    pub(super) fn evictions(&self) -> u64 {
        self.evictions
    }
}

/// A recording that could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Miss {
    pub(super) reason: SilenceReason,
    pub(super) detail: Arc<str>,
    /// Failures in a row.
    failures: u32,
    /// Service time at which a new attempt may start; `None`: only after
    /// [`Misses::clear`] or a new owner's [`Misses::rearm`].
    retry_at: Option<u64>,
    /// Service time of the last failure.
    at_ms: u64,
}

/// One session's failed recordings. See the module documentation.
#[derive(Debug, Default)]
pub(super) struct Misses(HashMap<MediaId, Miss>);

impl Misses {
    /// Record a failure at service time `now_ms`: the next attempt waits
    /// [`RETRY_MS`]`[failures - 1]` when the reason is retryable and the
    /// schedule has a step left.
    pub(super) fn fail(&mut self, id: MediaId, reason: SilenceReason, detail: Arc<str>, now_ms: u64) {
        let failures = self.0.get(&id).map_or(0, |miss| miss.failures).saturating_add(1);
        let retry_at = if is_retryable(reason) {
            usize::try_from(failures - 1).ok().and_then(|step| RETRY_MS.get(step)).map(|&delay| now_ms.saturating_add(delay))
        } else {
            None
        };
        self.0.insert(id, Miss { reason, detail, failures, retry_at, at_ms: now_ms });
    }

    /// A new owner asks for a recording whose retry schedule is spent: let
    /// one more attempt start now, when the failure is one a change on disk
    /// can cure ([`is_retryable`]) and at least the schedule's last delay old.
    /// Research `h3-tail-rerequest.md` (H3 `0x1800acf9c` → `0x180174018`): a
    /// zero or error completion lost its cache key when its last reference
    /// dropped, so a later owner of the same tail enqueued a fresh read and
    /// recovered. The age bound keeps a stream of new owners to one probe per
    /// period, and a waiter while the schedule still runs does not restart it
    /// (integration.md: coalesce package probes). Returns whether it re-armed.
    pub(super) fn rearm(&mut self, id: MediaId, now_ms: u64) -> bool {
        let Some(miss) = self.0.get_mut(&id) else { return false };
        let period = RETRY_MS.iter().copied().max().unwrap_or(0);
        if miss.retry_at.is_some() || !is_retryable(miss.reason) || now_ms < miss.at_ms.saturating_add(period) {
            return false;
        }
        miss.retry_at = Some(now_ms);
        true
    }

    pub(super) fn get(&self, id: MediaId) -> Option<&Miss> {
        self.0.get(&id)
    }

    /// The miss that still answers at `now_ms`; `None` when there is none or
    /// it may be tried again.
    pub(super) fn standing(&self, id: MediaId, now_ms: u64) -> Option<&Miss> {
        self.get(id).filter(|miss| miss.retry_at.is_none_or(|at| now_ms < at))
    }

    pub(super) fn remove(&mut self, id: MediaId) {
        self.0.remove(&id);
    }

    /// Files changed: everything may be tried again.
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(frames: usize) -> Arc<Clip> {
        Arc::new(Clip {
            media: MediaId(1),
            channels: 1,
            sample_rate: 48_000,
            frames: frames as u64,
            samples: Arc::new(vec![0i16; frames].into()),
            loop_span: None,
            seek_anchors: None,
            markers: Vec::new(),
            reach_chunks: Vec::new(),
            vorbis_lap: None,
            bank: None,
            notes: Vec::new(),
        })
    }

    fn keep(cache: &mut ClipCache, key: u64) {
        cache.insert(key, clip(100), Origin::Content, None);
    }

    #[test]
    fn unused_sample_capacity_counts_toward_the_budget() {
        let mut recording = (*clip(100)).clone();
        let mut samples = Vec::with_capacity(200);
        samples.resize(100, 0);
        let bytes = samples.capacity() * size_of::<i16>();
        recording.samples = Arc::new(samples.into());

        let mut cache = ClipCache::new(bytes);
        cache.insert(1, Arc::new(recording), Origin::Content, None);
        assert_eq!(cache.bytes(), bytes);
        keep(&mut cache, 2);
        assert!(cache.peek(1).is_none());
        assert_eq!(cache.bytes(), 200);
    }

    #[test]
    fn eviction_is_lru_and_respects_holders() {
        // Budget: two 100-frame clips (200 bytes each).
        let mut cache = ClipCache::new(400);
        keep(&mut cache, 1);
        let held = cache.get(1);
        keep(&mut cache, 2);
        keep(&mut cache, 3);
        // 1 is oldest but held: 2 goes.
        assert!(cache.peek(1).is_some());
        assert!(cache.peek(2).is_none());
        assert!(cache.peek(3).is_some());
        assert_eq!(cache.evictions(), 1);
        assert_eq!(cache.bytes(), 400);
        // Using 3 makes 1 the least recent once it is let go.
        drop(held);
        assert!(cache.get(3).is_some());
        keep(&mut cache, 4);
        assert!(cache.peek(1).is_none());
        assert!(cache.peek(3).is_some());
        assert!(cache.peek(4).is_some());
    }

    /// Whoever keeps only the samples holds the clip too: they are what the
    /// budget counts.
    #[test]
    fn held_clips_stay_over_budget_and_go_on_release() {
        let mut cache = ClipCache::new(200);
        keep(&mut cache, 1);
        let samples = cache.get(1).map(|(clip, _)| Arc::clone(&clip.samples));
        keep(&mut cache, 2);
        let whole = cache.get(2);
        assert_eq!((cache.len(), cache.held()), (2, 2));
        cache.trim();
        assert_eq!(cache.len(), 2);
        drop(samples);
        cache.trim();
        assert!(cache.peek(1).is_none());
        assert!(cache.peek(2).is_some());
        drop(whole);
    }

    /// h3-stream-retirement.md #2: a decode short of its declared length is
    /// played by its requester but is no ready entry for a later one.
    #[test]
    fn delivery_survives_pressure_until_the_last_session_collects_or_withdraws() {
        let mut cache = ClipCache::new(200);
        keep(&mut cache, 1);
        cache.published(1, 2, false);
        keep(&mut cache, 2);
        cache.acknowledge(1);
        cache.trim();
        assert!(cache.contains(1));
        assert_eq!(cache.pinned_bytes(), 200);
        assert!(cache.take_idle().is_empty());
        cache.acknowledge(1);
        let samples = Arc::clone(&cache.peek(1).unwrap().samples);
        assert!(cache.take_idle().is_empty());
        drop(samples);
        assert_eq!(cache.take_idle().len(), 1);
        assert_eq!((cache.bytes(), cache.held()), (0, 0));
    }

    #[test]
    fn a_short_clip_goes_to_one_asker() {
        let mut cache = ClipCache::new(1 << 20);
        cache.insert(1, clip(4), Origin::Content, Some((4, 10)));
        assert!(cache.peek(1).is_none());
        assert!(matches!(cache.get(1), Some((clip, Some((4, 10)))) if clip.frames == 4));
        assert!(cache.get(1).is_none());
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn a_change_forgets_only_what_came_from_the_file() {
        let mut cache = ClipCache::new(1 << 20);
        let from = |bank: &str| {
            let mut clip = (*clip(10)).clone();
            clip.bank = Some(Arc::from(Path::new(bank)));
            Arc::new(clip)
        };
        cache.insert(1, from("fmod/pc/german.fsb"), Origin::Bank, None);
        cache.insert(2, from("fmod/pc/sfx.fsb"), Origin::Bank, None);
        cache.insert(3, clip(10), Origin::Content, None);
        cache.forget(|origin, clip| *origin == Origin::Bank && clip.bank.as_deref() == Some(Path::new("fmod/pc/german.fsb")));
        assert!(cache.peek(1).is_none());
        assert!(cache.peek(2).is_some());
        assert!(cache.peek(3).is_some());
        assert_eq!(cache.bytes(), 40);
    }

    /// streaming.md #3: a missing package entry, a short read and a failed
    /// seek can be cured on disk (files put back) and are retried on the
    /// clock; a rejected load and corrupt data are not.
    #[test]
    fn package_level_failures_are_retried_on_the_clock() {
        for reason in [SilenceReason::BankUnavailable, SilenceReason::MissingMedia, SilenceReason::MissingPackageEntry, SilenceReason::ShortRead, SilenceReason::SeekFailed] {
            assert!(is_retryable(reason), "{reason:?}");
        }
        for reason in [SilenceReason::LoadRejected, SilenceReason::CorruptData, SilenceReason::MissingExternalSource, SilenceReason::UnsupportedCodec] {
            assert!(!is_retryable(reason), "{reason:?}");
        }
    }

    fn fail(misses: &mut Misses, id: MediaId, reason: SilenceReason, now_ms: u64) {
        misses.fail(id, reason, Arc::from("no banks"), now_ms);
    }

    #[test]
    fn negative_retry_schedule() {
        let mut misses = Misses::default();
        let id = MediaId(9);
        let stands = |misses: &Misses, now_ms| misses.standing(id, now_ms).is_some();
        fail(&mut misses, id, SilenceReason::BankUnavailable, 0);
        assert!(stands(&misses, 99));
        assert!(!stands(&misses, 100));
        fail(&mut misses, id, SilenceReason::BankUnavailable, 100);
        assert!(stands(&misses, 399));
        assert!(!stands(&misses, 400));
        fail(&mut misses, id, SilenceReason::BankUnavailable, 400);
        assert!(!stands(&misses, 1_400));
        fail(&mut misses, id, SilenceReason::BankUnavailable, 1_400);
        assert_eq!(misses.get(id).map(|miss| miss.failures), Some(4));
        assert!(stands(&misses, u64::MAX));
        // Corrupt data is not retried on the clock.
        let corrupt = MediaId(10);
        fail(&mut misses, corrupt, SilenceReason::CorruptData, 0);
        assert!(misses.standing(corrupt, u64::MAX).is_some());
    }

    /// h3-tail-rerequest.md: after the schedule is spent, a later owner
    /// re-arms one attempt (at most one per period); a corrupt recording and
    /// a schedule still running are left alone.
    #[test]
    fn a_new_owner_rearms_a_spent_miss() {
        let mut misses = Misses::default();
        let id = MediaId(9);
        for now_ms in [0, 100, 400] {
            fail(&mut misses, id, SilenceReason::MissingMedia, now_ms);
        }
        assert!(!misses.rearm(id, 5_000), "the schedule still runs");
        fail(&mut misses, id, SilenceReason::MissingMedia, 1_400);
        assert!(misses.standing(id, u64::MAX).is_some());
        assert!(!misses.rearm(id, 2_399), "too soon after the last failure");
        assert!(misses.rearm(id, 2_400));
        assert!(misses.standing(id, 2_400).is_none());
        // The attempt fails again: spent again, failures keep counting.
        fail(&mut misses, id, SilenceReason::MissingMedia, 2_400);
        assert_eq!(misses.get(id).map(|miss| (miss.failures, miss.retry_at)), Some((5, None)));
        fail(&mut misses, MediaId(10), SilenceReason::CorruptData, 0);
        assert!(!misses.rearm(MediaId(10), u64::MAX));
        assert!(!misses.rearm(MediaId(11), 0), "no miss to re-arm");
    }
}
