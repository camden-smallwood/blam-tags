//! Opt-in counters for one simulation load, shared by all its workers.

use std::sync::atomic::{AtomicU64, Ordering};

/// Activity through a job's [`Tags`](super::Tags). Pair with the job's read
/// list for source keys and versions, and the store's instance/form statistics
/// for cache activity. These are request counts and logical bytes, not physical
/// I/O or retained allocations. A skim may use a whole tag from a document,
/// the raw cache, or a backend that cannot read ranges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TagLoadStats {
    pub raw_requests: u64,
    pub skim_requests: u64,
    pub payload_requests: u64,
    pub payload_bytes_returned: u64,
    pub forms_built: u64,
    pub forms_served: u64,
    /// Form sizes and heap estimates summed over successful builds, even when
    /// the cache finds an identical old form. Shared storage may be counted
    /// more than once.
    pub form_bytes_estimated: u64,
}

#[derive(Default)]
pub(super) struct Counters {
    pub raw_requests: AtomicU64,
    pub skim_requests: AtomicU64,
    pub payload_requests: AtomicU64,
    pub payload_bytes_returned: AtomicU64,
    pub forms_built: AtomicU64,
    pub forms_served: AtomicU64,
    pub form_bytes_estimated: AtomicU64,
}

impl Counters {
    /// Exact after the job's workers have joined. While they run, counters may
    /// reflect different instants.
    pub fn snapshot(&self) -> TagLoadStats {
        let read = |value: &AtomicU64| value.load(Ordering::Relaxed);
        TagLoadStats {
            raw_requests: read(&self.raw_requests),
            skim_requests: read(&self.skim_requests),
            payload_requests: read(&self.payload_requests),
            payload_bytes_returned: read(&self.payload_bytes_returned),
            forms_built: read(&self.forms_built),
            forms_served: read(&self.forms_served),
            form_bytes_estimated: read(&self.form_bytes_estimated),
        }
    }
}
