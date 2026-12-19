//! The decoded clip cache (spec §7.2): immutable [`Clip`]s shared by
//! [`Arc`], evicted least recently used first when their bytes pass the
//! budget, never while a voice pins them; and the negative results, kept per
//! recording with the reason and when to try again.
//!
//! Retries follow the spec's editor policy (§7.2; no game counterpart: the
//! game reads its own installed packages, while the preview's may be
//! missing or remounted): an unavailable package is tried again after 100, 300 and
//! 1,000 ms of service time ([`super::MediaConfig::retry_ms`]), then only
//! after [`ClipCache::invalidate`]. Only failures a change on disk can cure
//! (`BankUnavailable`, `MissingMedia`, and the package-level
//! `MissingPackageEntry`, `ShortRead`, `SeekFailed`) are retried on the
//! clock; a corrupt, rejected or unsupported recording stays failed until
//! its source is invalidated.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::MediaId;
use blam_sim::sound::sound_media::ResourceStamp;

use super::Clip;

/// The identity [`ClipCache::invalidate`] matches on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StampKey {
    source: String,
    tag: String,
    /// The selected language the recording was planned for.
    language: Option<String>,
}

impl StampKey {
    fn of(stamp: &ResourceStamp) -> Self {
        StampKey { source: stamp.source.clone(), tag: stamp.tag.clone(), language: stamp.language.clone() }
    }

    /// The kit matches, and the tag when one is named.
    fn matches(&self, source: &str, tag: Option<&str>) -> bool {
        self.source == source && tag.is_none_or(|t| self.tag == t)
    }
}

struct Entry {
    clip: Arc<Clip>,
    stamp: StampKey,
    /// The cache's clock at the last use: smallest is evicted first.
    used: u64,
}

/// A recording that could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Negative {
    pub reason: SilenceReason,
    pub detail: String,
    /// Failures in a row.
    pub failures: u32,
    /// Service time at which a new attempt may start; `None`: only after an
    /// invalidation or a new owner's [`ClipCache::rearm`].
    pub retry_at: Option<u64>,
    /// Service time of the last failure.
    at_ms: u64,
    stamp: StampKey,
}

/// Whether a failure may cure itself without an edit (files put back).
pub fn is_retryable(reason: SilenceReason) -> bool {
    matches!(reason, SilenceReason::BankUnavailable | SilenceReason::MissingMedia | SilenceReason::MissingPackageEntry | SilenceReason::ShortRead | SilenceReason::SeekFailed)
}

/// See the module documentation.
pub struct ClipCache {
    budget: usize,
    entries: HashMap<MediaId, Entry>,
    negative: HashMap<MediaId, Negative>,
    /// Holds per recording; a pin may precede the clip's arrival.
    pins: HashMap<MediaId, u32>,
    clock: u64,
    bytes: usize,
    evictions: u64,
    /// `unpin`s with no hold to release.
    extra_unpins: u64,
}

impl ClipCache {
    pub fn new(budget: usize) -> Self {
        ClipCache {
            budget,
            entries: HashMap::new(),
            negative: HashMap::new(),
            pins: HashMap::new(),
            clock: 0,
            bytes: 0,
            evictions: 0,
            extra_unpins: 0,
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// The clip, marking it used.
    pub fn get(&mut self, id: MediaId) -> Option<Arc<Clip>> {
        let now = self.tick();
        let entry = self.entries.get_mut(&id)?;
        entry.used = now;
        Some(Arc::clone(&entry.clip))
    }

    /// The clip without marking it used.
    pub fn peek(&self, id: MediaId) -> Option<&Arc<Clip>> {
        self.entries.get(&id).map(|e| &e.clip)
    }

    pub fn contains(&self, id: MediaId) -> bool {
        self.entries.contains_key(&id)
    }

    /// Keep a decoded clip; clears the recording's negative entry. Evicts
    /// other unpinned clips past the budget (the new one stays even when it
    /// alone is over it: it was asked for now).
    pub fn insert(&mut self, clip: Arc<Clip>, stamp: &ResourceStamp) {
        let id = clip.media;
        let used = self.tick();
        self.negative.remove(&id);
        let bytes = clip.bytes();
        if let Some(old) = self.entries.insert(id, Entry { clip, stamp: StampKey::of(stamp), used }) {
            self.bytes = self.bytes.saturating_sub(old.clip.bytes());
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.evict(Some(id));
    }

    /// Evict unpinned clips, least recently used first, until the cache is
    /// within budget or only pinned clips (and `keep`) are left.
    fn evict(&mut self, keep: Option<MediaId>) {
        while self.bytes > self.budget {
            let victim = self
                .entries
                .iter()
                .filter(|(id, _)| Some(**id) != keep && !self.is_pinned(**id))
                .min_by_key(|(id, e)| (e.used, id.0))
                .map(|(id, _)| *id);
            let Some(victim) = victim else { break };
            if let Some(entry) = self.entries.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(entry.clip.bytes());
                self.evictions += 1;
            }
        }
    }

    pub fn is_pinned(&self, id: MediaId) -> bool {
        self.pins.get(&id).is_some_and(|&n| n > 0)
    }

    pub fn pin(&mut self, id: MediaId) {
        let n = self.pins.entry(id).or_insert(0);
        *n = n.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&id) {
            self.clock = self.clock.wrapping_add(1);
            entry.used = self.clock;
        }
    }

    /// Release one hold; a release with none is counted and ignored. The
    /// last release lets the clip go if the cache is over budget.
    pub fn unpin(&mut self, id: MediaId) {
        let Some(n) = self.pins.get_mut(&id) else {
            self.extra_unpins += 1;
            return;
        };
        if *n > 1 {
            *n -= 1;
            return;
        }
        self.pins.remove(&id);
        self.evict(None);
    }

    /// Record a failure at service time `now_ms`: the next attempt waits
    /// `retry_ms[failures - 1]` when the reason is retryable and the schedule
    /// has a step left.
    pub fn fail(&mut self, id: MediaId, stamp: &ResourceStamp, reason: SilenceReason, detail: String, now_ms: u64, retry_ms: &[u32]) {
        let failures = self.negative.get(&id).map_or(0, |n| n.failures).saturating_add(1);
        let retry_at = if is_retryable(reason) {
            usize::try_from(failures - 1).ok().and_then(|i| retry_ms.get(i)).map(|&d| now_ms.saturating_add(u64::from(d)))
        } else {
            None
        };
        self.negative.insert(id, Negative { reason, detail, failures, retry_at, at_ms: now_ms, stamp: StampKey::of(stamp) });
    }

    /// A new owner asks for a recording whose retry schedule is spent: let
    /// one more attempt start now, when the failure is one a change on disk
    /// can cure ([`is_retryable`]) and at least `min_age_ms` old. Research
    /// `h3-tail-rerequest.md` (H3 `0x1800acf9c` → `0x180174018`): a zero or
    /// error completion lost its cache key when its last reference dropped,
    /// so a later owner of the same tail enqueued a fresh read and
    /// recovered; only an explicit invalidation did that here before. The
    /// age bound keeps a stream of new owners to one probe per period, and a
    /// waiter while the schedule still runs does not restart it
    /// (integration.md: coalesce package probes). A corrupt or unsupported
    /// recording stays failed until its source is invalidated (re-reading
    /// the same bytes gives the same answer; an edit changes the id).
    /// Returns whether it re-armed.
    pub fn rearm(&mut self, id: MediaId, now_ms: u64, min_age_ms: u64) -> bool {
        let Some(n) = self.negative.get_mut(&id) else { return false };
        if n.retry_at.is_some() || !is_retryable(n.reason) || now_ms < n.at_ms.saturating_add(min_age_ms) {
            return false;
        }
        n.retry_at = Some(now_ms);
        true
    }

    pub fn negative(&self, id: MediaId) -> Option<&Negative> {
        self.negative.get(&id)
    }

    /// Whether a failed recording may be tried again at `now_ms`.
    pub fn retry_due(&self, id: MediaId, now_ms: u64) -> bool {
        self.negative.get(&id).and_then(|n| n.retry_at).is_some_and(|at| now_ms >= at)
    }

    /// Forget positive and negative entries whose stamp matches (`tag`
    /// `None`: everything from `source`). Returns how many went.
    pub fn invalidate(&mut self, source: &str, tag: Option<&str>) -> usize {
        let before = self.entries.len() + self.negative.len();
        let mut freed = 0usize;
        self.entries.retain(|_, e| {
            let keep = !e.stamp.matches(source, tag);
            if !keep {
                freed = freed.saturating_add(e.clip.bytes());
            }
            keep
        });
        self.bytes = self.bytes.saturating_sub(freed);
        self.negative.retain(|_, n| !n.stamp.matches(source, tag));
        before - (self.entries.len() + self.negative.len())
    }

    /// Forget what one language's FMOD bank (`<language>.fsb`) answered
    /// for `source`: the clips read from it ([`Clip::language_bank`]) and
    /// the misses planned for that language or the default set, which the
    /// replaced bank may now answer. Clips read from `sfx.fsb` stay, whatever
    /// language they were planned for. Returns how many went.
    pub fn invalidate_language_bank(&mut self, source: &str, language: &str) -> usize {
        let before = self.entries.len() + self.negative.len();
        let mut freed = 0usize;
        self.entries.retain(|_, e| {
            let from_bank = e.clip.language_bank.as_deref().is_some_and(|bank| bank.eq_ignore_ascii_case(language));
            let keep = !(e.stamp.source == source && from_bank);
            if !keep {
                freed = freed.saturating_add(e.clip.bytes());
            }
            keep
        });
        self.bytes = self.bytes.saturating_sub(freed);
        self.negative.retain(|_, n| {
            let planned = n.stamp.language.as_deref().is_none_or(|l| l.eq_ignore_ascii_case(language));
            !(n.stamp.source == source && planned)
        });
        before - (self.entries.len() + self.negative.len())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn failed(&self) -> usize {
        self.negative.len()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Recordings with at least one hold.
    pub fn pinned(&self) -> usize {
        self.pins.values().filter(|&&n| n > 0).count()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn extra_unpins(&self) -> u64 {
        self.extra_unpins
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(id: u64, frames: usize) -> Arc<Clip> {
        Arc::new(Clip {
            media: MediaId(id),
            channels: 1,
            sample_rate: 48_000,
            frames: frames as u64,
            samples: Arc::from(vec![0.0f32; frames]),
            loop_span: None,
            seek_anchors: None,
            markers: Vec::new(),
            reach_chunks: Vec::new(),
            vorbis_lap: None,
            language_bank: None,
            label: format!("c{id}"),
            notes: Vec::new(),
        })
    }

    fn stamp(source: &str, tag: &str) -> ResourceStamp {
        ResourceStamp { source: source.to_owned(), tag: tag.to_owned(), ..ResourceStamp::default() }
    }

    #[test]
    fn eviction_is_lru_and_respects_pins() {
        // Budget: two 100-frame clips (400 bytes each).
        let mut cache = ClipCache::new(800);
        let s = stamp("k", "t");
        cache.insert(clip(1, 100), &s);
        cache.pin(MediaId(1));
        cache.insert(clip(2, 100), &s);
        cache.insert(clip(3, 100), &s);
        // 1 is oldest but pinned: 2 goes.
        assert!(cache.contains(MediaId(1)));
        assert!(!cache.contains(MediaId(2)));
        assert!(cache.contains(MediaId(3)));
        assert_eq!(cache.evictions(), 1);
        assert_eq!(cache.bytes(), 800);
        // Using 3 makes 1 the least recent once unpinned.
        cache.unpin(MediaId(1));
        assert_eq!(cache.get(MediaId(3)).map(|c| c.media), Some(MediaId(3)));
        cache.insert(clip(4, 100), &s);
        assert!(!cache.contains(MediaId(1)));
        assert!(cache.contains(MediaId(3)));
        assert!(cache.contains(MediaId(4)));
    }

    #[test]
    fn pinned_clips_stay_over_budget_and_go_on_release() {
        let mut cache = ClipCache::new(400);
        let s = stamp("k", "t");
        cache.pin(MediaId(1));
        cache.pin(MediaId(2));
        cache.insert(clip(1, 100), &s);
        cache.insert(clip(2, 100), &s);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.pinned(), 2);
        cache.unpin(MediaId(1));
        assert!(!cache.contains(MediaId(1)));
        assert!(cache.contains(MediaId(2)));
        // An extra release is counted and ignored.
        cache.unpin(MediaId(1));
        assert_eq!(cache.extra_unpins(), 1);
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

    #[test]
    fn negative_retry_schedule() {
        let mut cache = ClipCache::new(1 << 20);
        let s = stamp("k", "t");
        let id = MediaId(9);
        let schedule = [100, 300, 1000];
        cache.fail(id, &s, SilenceReason::BankUnavailable, "no banks".to_owned(), 0, &schedule);
        assert!(!cache.retry_due(id, 99));
        assert!(cache.retry_due(id, 100));
        cache.fail(id, &s, SilenceReason::BankUnavailable, "no banks".to_owned(), 100, &schedule);
        assert!(!cache.retry_due(id, 399));
        assert!(cache.retry_due(id, 400));
        cache.fail(id, &s, SilenceReason::BankUnavailable, "no banks".to_owned(), 400, &schedule);
        assert!(cache.retry_due(id, 1400));
        cache.fail(id, &s, SilenceReason::BankUnavailable, "no banks".to_owned(), 1400, &schedule);
        assert_eq!(cache.negative(id).map(|n| n.failures), Some(4));
        assert!(!cache.retry_due(id, u64::MAX));
        // Corrupt data is not retried on the clock.
        cache.fail(MediaId(10), &s, SilenceReason::CorruptData, "bad".to_owned(), 0, &schedule);
        assert!(!cache.retry_due(MediaId(10), u64::MAX));
    }

    /// h3-tail-rerequest.md: after the schedule is spent, a later owner
    /// re-arms one attempt (at most one per `min_age_ms`); a corrupt
    /// recording and a schedule still running are left alone.
    #[test]
    fn a_new_owner_rearms_a_spent_miss() {
        let mut cache = ClipCache::new(1 << 20);
        let s = stamp("k", "t");
        let id = MediaId(9);
        let schedule = [100];
        cache.fail(id, &s, SilenceReason::MissingMedia, "gone".to_owned(), 0, &schedule);
        assert!(!cache.rearm(id, 5_000, 1_000), "the schedule still runs");
        cache.fail(id, &s, SilenceReason::MissingMedia, "gone".to_owned(), 100, &schedule);
        assert!(!cache.retry_due(id, u64::MAX));
        assert!(!cache.rearm(id, 1_099, 1_000), "too soon after the last failure");
        assert!(cache.rearm(id, 1_100, 1_000));
        assert!(cache.retry_due(id, 1_100));
        // The attempt fails again: spent again, failures keep counting.
        cache.fail(id, &s, SilenceReason::MissingMedia, "gone".to_owned(), 1_100, &schedule);
        assert_eq!(cache.negative(id).map(|n| (n.failures, n.retry_at)), Some((3, None)));
        cache.fail(MediaId(10), &s, SilenceReason::CorruptData, "bad".to_owned(), 0, &schedule);
        assert!(!cache.rearm(MediaId(10), u64::MAX, 0));
        assert!(!cache.rearm(MediaId(11), 0, 0), "no miss to re-arm");
    }

    #[test]
    fn invalidate_clears_matching_positive_and_negative() {
        let mut cache = ClipCache::new(1 << 20);
        cache.insert(clip(1, 10), &stamp("kit_a", "sound\\a"));
        cache.insert(clip(2, 10), &stamp("kit_a", "sound\\b"));
        cache.insert(clip(3, 10), &stamp("kit_b", "sound\\a"));
        cache.fail(MediaId(4), &stamp("kit_a", "sound\\a"), SilenceReason::MissingMedia, "gone".to_owned(), 0, &[]);
        assert_eq!(cache.invalidate("kit_a", Some("sound\\a")), 2);
        assert!(!cache.contains(MediaId(1)));
        assert!(cache.contains(MediaId(2)));
        assert!(cache.contains(MediaId(3)));
        assert!(cache.negative(MediaId(4)).is_none());
        assert_eq!(cache.invalidate("kit_a", None), 1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes(), 40);
    }

    /// odst-chunk-cache.md: a replaced language bank takes what it answered
    /// with it; `sfx.fsb` clips and other kits stay.
    #[test]
    fn a_language_bank_change_keeps_sfx_clips() {
        let mut cache = ClipCache::new(1 << 20);
        let german = ResourceStamp { language: Some("german".to_owned()), ..stamp("kit", "sound\\a") };
        let from = |id: u64, bank: Option<&str>| {
            let mut c = (*clip(id, 10)).clone();
            c.language_bank = bank.map(str::to_owned);
            Arc::new(c)
        };
        cache.insert(from(1, Some("german")), &german);
        cache.insert(from(2, None), &german);
        cache.insert(from(3, Some("German")), &stamp("other kit", "sound\\a"));
        cache.fail(MediaId(4), &german, SilenceReason::MissingMedia, "absent".to_owned(), 0, &[]);
        cache.fail(MediaId(5), &ResourceStamp { language: Some("french".to_owned()), ..stamp("kit", "sound\\b") }, SilenceReason::MissingMedia, "absent".to_owned(), 0, &[]);
        assert_eq!(cache.invalidate_language_bank("kit", "GERMAN"), 2);
        assert!(!cache.contains(MediaId(1)));
        assert!(cache.contains(MediaId(2)), "an sfx clip stays");
        assert!(cache.contains(MediaId(3)), "another kit stays");
        assert!(cache.negative(MediaId(4)).is_none());
        assert!(cache.negative(MediaId(5)).is_some(), "another language's miss stays");
        assert_eq!(cache.bytes(), 80);
    }
}
