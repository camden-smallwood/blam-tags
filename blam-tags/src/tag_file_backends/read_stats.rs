//! Logical reads through the loose-tag backend, aggregated across workers in
//! a single benchmark process. Filesystem readahead and caching are separate.
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
