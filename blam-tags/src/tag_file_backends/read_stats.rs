//! Logical reads through the loose-tag backend, aggregated across workers in
//! a single benchmark process. Filesystem readahead and caching are separate.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::collections::hash_map::RandomState;
use std::fs::{File, Metadata};
use std::hash::BuildHasher;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::SystemTime;

static WHOLE: AtomicU64 = AtomicU64::new(0);
static WHOLE_BYTES: AtomicU64 = AtomicU64::new(0);
static SKIMS: AtomicU64 = AtomicU64::new(0);
static SKIM_BYTES: AtomicU64 = AtomicU64::new(0);
static SEEKS: AtomicU64 = AtomicU64::new(0);
static RANGES: AtomicU64 = AtomicU64::new(0);
static RANGE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Counts at the time of the call; workers may advance between loads.
pub fn snapshot() -> [u64; 7] {
    [&WHOLE, &WHOLE_BYTES, &SKIMS, &SKIM_BYTES, &SEEKS, &RANGES, &RANGE_BYTES].map(|v| v.load(Relaxed))
}

pub(super) fn whole(len: usize) {
    WHOLE.fetch_add(1, Relaxed);
    WHOLE_BYTES.fetch_add(len as u64, Relaxed);
}

pub(super) fn range(len: usize) {
    RANGES.fetch_add(1, Relaxed);
    RANGE_BYTES.fetch_add(len as u64, Relaxed);
}

pub(super) struct Skim<R>(R);

impl<R> Skim<R> {
    pub(super) fn new(input: R) -> Self {
        SKIMS.fetch_add(1, Relaxed);
        Self(input)
    }
}

impl<R: Read> Read for Skim<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let bytes = self.0.read(out)?;
        SKIM_BYTES.fetch_add(bytes as u64, Relaxed);
        Ok(bytes)
    }
}

impl<R: Seek> Seek for Skim<R> {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        SEEKS.fetch_add(1, Relaxed);
        self.0.seek(from)
    }
}

/// Completed positive-length reads. An exact duplicate has the same start
/// and end as a previous read of that file generation. Repeated bytes are
/// the intersection with the union of all its previous reads, counted once
/// per byte of each new read. Exact duplicates also contribute repeated bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct IntervalTotals {
    pub reads: u64,
    pub bytes: u64,
    pub exact_duplicate_reads: u64,
    pub exact_duplicate_bytes: u64,
    pub repeated_bytes: u64,
    pub unique_bytes: u64,
    /// An unreadable generation stamp, or metadata changed during the read.
    /// These reads count towards `reads` and `bytes` only.
    pub unversioned_reads: u64,
    pub unversioned_bytes: u64,
}

impl IntervalTotals {
    fn add(&mut self, other: Self) {
        self.reads += other.reads;
        self.bytes += other.bytes;
        self.exact_duplicate_reads += other.exact_duplicate_reads;
        self.exact_duplicate_bytes += other.exact_duplicate_bytes;
        self.repeated_bytes += other.repeated_bytes;
        self.unique_bytes += other.unique_bytes;
        self.unversioned_reads += other.unversioned_reads;
        self.unversioned_bytes += other.unversioned_bytes;
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct KindIntervals {
    /// FourCC as a big-endian integer, or `None` for a path-only read.
    pub group_tag: Option<u32>,
    pub totals: IntervalTotals,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct GenerationIntervals {
    /// Opaque within a capture; no path, timestamp or filesystem ID.
    pub generation: u64,
    pub group_tag: Option<u32>,
    pub totals: IntervalTotals,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct IntervalSnapshot {
    pub by_kind: Vec<KindIntervals>,
    pub by_generation: Vec<GenerationIntervals>,
}

static ACTIVE_CAPTURE: AtomicU64 = AtomicU64::new(0);
static INTERVALS: Mutex<Tracking> = Mutex::new(Tracking { capture: 0, intervals: None });

struct Tracking {
    capture: u64,
    intervals: Option<Intervals>,
}

/// Start a fresh process-wide interval capture. The existing [`snapshot`]
/// counters keep running independently. Reads on files opened before this
/// call are excluded, including reads from a previous capture still in flight.
pub fn start_interval_tracking() {
    let mut tracking = INTERVALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    tracking.capture += 1;
    tracking.intervals = Some(Intervals::default());
    ACTIVE_CAPTURE.store(tracking.capture, Relaxed);
}

/// Interval totals for completed file operations, including whole reads,
/// header probes, successful skim reads (also on fallback), and explicit
/// ranges. Take phase snapshots after the corresponding workers drain.
/// Intervals are compared within the same resolved path spelling and group.
pub fn interval_snapshot() -> IntervalSnapshot {
    let tracking = INTERVALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    tracking.intervals.as_ref().map_or_else(IntervalSnapshot::default, Intervals::snapshot)
}

/// Cumulative phase sample without cloning and sorting every file generation.
/// Only completed reads contribute; snapshot after the load has drained.
pub fn interval_kinds() -> Vec<KindIntervals> {
    let tracking = INTERVALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    tracking.intervals.as_ref().map_or_else(Vec::new, Intervals::by_kind)
}

/// Stop recording, return the final totals, and release all interval history.
/// Drain workers first to include their reads.
pub fn stop_interval_tracking() -> IntervalSnapshot {
    let mut tracking = INTERVALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    ACTIVE_CAPTURE.store(0, Relaxed);
    tracking.intervals.take().map_or_else(IntervalSnapshot::default, |intervals| intervals.snapshot())
}

type Span = (u64, u64);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FileGeneration {
    len: u64,
    modified: SystemTime,
    created: Option<SystemTime>,
    #[cfg(unix)]
    identity_and_change_time: (u64, u64, i64, i64),
}

impl FileGeneration {
    fn of(metadata: &Metadata) -> Option<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        Some(Self {
            len: metadata.len(),
            modified: metadata.modified().ok()?,
            created: metadata.created().ok(),
            #[cfg(unix)]
            identity_and_change_time: (metadata.dev(), metadata.ino(), metadata.ctime(), metadata.ctime_nsec()),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Asset {
    path: (u64, u64),
    group_tag: Option<u32>,
}

#[derive(Default)]
struct Intervals {
    path_hashers: [RandomState; 2],
    kinds: BTreeMap<Option<u32>, IntervalTotals>,
    generations: HashMap<(Asset, FileGeneration), Generation>,
}

impl Intervals {
    fn record(&mut self, asset: Asset, stamp: Option<FileGeneration>, spans: Vec<Span>) {
        if spans.is_empty() {
            return;
        }
        let next_id = self.generations.len() as u64 + 1;
        let kind = self.kinds.entry(asset.group_tag).or_default();
        if let Some(stamp) = stamp {
            let generation = self.generations.entry((asset, stamp)).or_insert_with(|| Generation {
                id: next_id,
                ..Generation::default()
            });
            for span in spans {
                let added = generation.record(span);
                generation.totals.add(added);
                kind.add(added);
            }
        } else {
            let reads = spans.len() as u64;
            let bytes = spans.iter().map(|(start, end)| end - start).sum();
            kind.add(IntervalTotals { reads, bytes, unversioned_reads: reads, unversioned_bytes: bytes, ..IntervalTotals::default() });
        }
    }

    fn by_kind(&self) -> Vec<KindIntervals> {
        self.kinds.iter().map(|(&group_tag, &totals)| KindIntervals { group_tag, totals }).collect()
    }

    fn snapshot(&self) -> IntervalSnapshot {
        let by_kind = self.by_kind();
        let mut by_generation: Vec<_> = self.generations.iter().map(|((asset, _), generation)| GenerationIntervals {
            generation: generation.id,
            group_tag: asset.group_tag,
            totals: generation.totals,
        }).collect();
        by_generation.sort_unstable_by_key(|row| row.generation);
        IntervalSnapshot { by_kind, by_generation }
    }
}

#[derive(Default)]
struct Generation {
    id: u64,
    totals: IntervalTotals,
    requests: HashSet<Span>,
    // Disjoint, non-adjacent intervals, ordered by their start.
    covered: BTreeMap<u64, u64>,
}

impl Generation {
    fn record(&mut self, (start, end): Span) -> IntervalTotals {
        let bytes = end - start;
        if !self.requests.insert((start, end)) {
            return IntervalTotals {
                reads: 1, bytes, exact_duplicate_reads: 1, exact_duplicate_bytes: bytes,
                repeated_bytes: bytes, ..IntervalTotals::default()
            };
        }

        let mut merged_start = start;
        let mut merged_end = end;
        let mut repeated_bytes = 0;
        if let Some((&left, &right)) = self.covered.range(..=start).next_back()
            && right >= start
        {
            merged_start = left;
            merged_end = end.max(right);
            repeated_bytes += end.min(right) - start;
            self.covered.remove(&left);
        }
        while let Some((&left, &right)) = self.covered.range(start..=merged_end).next() {
            repeated_bytes += end.min(right).saturating_sub(left);
            merged_end = merged_end.max(right);
            self.covered.remove(&left);
        }
        self.covered.insert(merged_start, merged_end);
        IntervalTotals { reads: 1, bytes, repeated_bytes, unique_bytes: bytes - repeated_bytes, ..IntervalTotals::default() }
    }
}

/// File just opened at offset zero. Retains only spans, captured against
/// metadata from the same open handle before and after I/O. Unix includes
/// file identity and change time; other targets use creation time when
/// available, size and modification time. These are observable generations,
/// not a digest of the contents or a replacement for store validation.
pub(super) struct ObservedFile {
    file: File,
    read: Option<ObservedRead>,
}

struct ObservedRead {
    capture: u64,
    asset: Asset,
    before: Option<FileGeneration>,
    position: u64,
    spans: Vec<Span>,
}

impl ObservedFile {
    pub(super) fn new(file: File, path: &Path, group_tag: Option<u32>) -> Self {
        let capture = ACTIVE_CAPTURE.load(Relaxed);
        let read = if capture == 0 {
            None
        } else {
            let tracking = INTERVALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            tracking.intervals.as_ref().filter(|_| tracking.capture == capture).map(|intervals| {
                let [first, second] = &intervals.path_hashers;
                Asset { path: (first.hash_one(path), second.hash_one(path)), group_tag }
            })
        };
        let read = read.map(|asset| ObservedRead {
            capture, asset, before: file.metadata().ok().as_ref().and_then(FileGeneration::of), position: 0, spans: Vec::new(),
        });
        Self { file, read }
    }

    fn saw(&mut self, bytes: usize) {
        if let Some(read) = &mut self.read
            && bytes > 0
        {
            let end = read.position + bytes as u64;
            read.spans.push((read.position, end));
            read.position = end;
        }
    }
}

impl Read for ObservedFile {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let bytes = self.file.read(out)?;
        self.saw(bytes);
        Ok(bytes)
    }

    fn read_exact(&mut self, out: &mut [u8]) -> io::Result<()> {
        self.file.read_exact(out)?;
        self.saw(out.len());
        Ok(())
    }

    fn read_to_end(&mut self, out: &mut Vec<u8>) -> io::Result<usize> {
        let bytes = self.file.read_to_end(out)?;
        self.saw(bytes);
        Ok(bytes)
    }
}

impl Seek for ObservedFile {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = self.file.seek(from)?;
        if let Some(read) = &mut self.read {
            read.position = position;
        }
        Ok(position)
    }
}

impl Drop for ObservedFile {
    fn drop(&mut self) {
        let Some(read) = self.read.take().filter(|read| !read.spans.is_empty()) else { return };
        let after = self.file.metadata().ok().as_ref().and_then(FileGeneration::of);
        let stamp = read.before.filter(|before| Some(*before) == after);
        let mut tracking = INTERVALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if tracking.capture == read.capture
            && let Some(intervals) = &mut tracking.intervals
        {
            intervals.record(read.asset, stamp, read.spans);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_file_backends::single_tag_file_backend::{read_observed_file, read_range_at_path};

    #[test]
    fn a_bridge_read_counts_each_previously_covered_byte_once() {
        let mut generation = Generation::default();
        assert_eq!(generation.record((0, 10)).unique_bytes, 10);
        assert_eq!(generation.record((20, 30)).unique_bytes, 10);

        let bridge = generation.record((5, 25));
        assert_eq!((bridge.unique_bytes, bridge.repeated_bytes, bridge.exact_duplicate_reads), (10, 10, 0));
        assert_eq!(generation.covered, BTreeMap::from([(0, 30)]));

        let covered = generation.record((0, 30));
        assert_eq!((covered.unique_bytes, covered.repeated_bytes, covered.exact_duplicate_reads), (0, 30, 0));
        let exact = generation.record((5, 25));
        assert_eq!((exact.repeated_bytes, exact.exact_duplicate_reads, exact.exact_duplicate_bytes), (20, 1, 20));
    }

    #[test]
    fn backend_intervals_do_not_cross_file_generations_or_assets() {
        let dir = crate::test_kits::TempDir::new("loose-read-intervals");
        let path = dir.join("first");
        let other = dir.join("second");
        let group_tag = Some(u32::from_be_bytes(*b"ddup"));
        std::fs::write(&path, [0; 10]).unwrap();
        std::fs::write(&other, [0; 10]).unwrap();

        start_interval_tracking();
        read_range_at_path(&path, 2..6, group_tag).unwrap();
        read_range_at_path(&path, 2..6, group_tag).unwrap();
        read_observed_file(&path, group_tag).unwrap();
        read_range_at_path(&other, 2..6, group_tag).unwrap();

        #[cfg(unix)]
        {
            // Preserve size and mtime; the open handle's identity must still
            // distinguish this replacement from the old file.
            let old = std::fs::metadata(&path).unwrap();
            let replacement = dir.join("replacement");
            std::fs::write(&replacement, [1; 10]).unwrap();
            File::options().write(true).open(&replacement).unwrap().set_modified(old.modified().unwrap()).unwrap();
            std::fs::rename(&replacement, &path).unwrap();
            let new = std::fs::metadata(&path).unwrap();
            assert_eq!(old.len(), new.len());
            assert_eq!(old.modified().unwrap(), new.modified().unwrap());
        }
        #[cfg(not(unix))]
        std::fs::write(&path, [1; 11]).unwrap();

        read_range_at_path(&path, 2..6, group_tag).unwrap();
        read_range_at_path(&path, 4..9, group_tag).unwrap();
        read_range_at_path(&path, 4..9, group_tag).unwrap();
        read_range_at_path(&path, 10..10, group_tag).unwrap();
        assert!(read_range_at_path(&path, 8..12, group_tag).is_err());
        let snapshot = stop_interval_tracking();

        let generations: Vec<_> = snapshot.by_generation.iter().filter(|row| row.group_tag == group_tag).collect();
        assert_eq!(generations.len(), 3);
        assert_eq!((generations[0].totals.unique_bytes, generations[0].totals.repeated_bytes), (10, 8));
        assert_eq!((generations[1].totals.unique_bytes, generations[1].totals.repeated_bytes), (4, 0));
        assert_eq!((generations[2].totals.unique_bytes, generations[2].totals.repeated_bytes), (7, 7));
        let kind = snapshot.by_kind.iter().find(|row| row.group_tag == group_tag).unwrap();
        assert_eq!(kind.totals, IntervalTotals {
            reads: 7,
            bytes: 36,
            exact_duplicate_reads: 2,
            exact_duplicate_bytes: 9,
            repeated_bytes: 15,
            unique_bytes: 21,
            ..IntervalTotals::default()
        });
        assert!(interval_snapshot().by_kind.is_empty());
    }

    #[test]
    fn unversioned_bytes_do_not_create_history() {
        let mut intervals = Intervals::default();
        let asset = Asset { path: (0, 0), group_tag: None };
        intervals.record(asset, None, vec![(4, 8), (4, 8)]);
        let snapshot = intervals.snapshot();
        assert!(snapshot.by_generation.is_empty());
        assert_eq!(snapshot.by_kind[0].totals, IntervalTotals {
            reads: 2, bytes: 8, unversioned_reads: 2, unversioned_bytes: 8, ..IntervalTotals::default()
        });
    }
}
