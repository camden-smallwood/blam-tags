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
    /// Form lookups with exactly one candidate, held inline during validation.
    pub single_state_reads: u64,
    /// Form sizes and heap estimates summed over successful builds, even when
    /// the cache finds an identical old form. Shared storage may be counted
    /// more than once.
    pub form_bytes_estimated: u64,
    pub reach_bsp_lighting_builds: u64,
    pub reach_bsp_lighting_reuses: u64,
    /// Logical table and packed probe bytes a reuse did not rebuild. Summed
    /// per consumer, including across zone handoffs; not a footprint reading.
    pub reach_bsp_lighting_bytes_avoided: u64,
}

#[derive(Default)]
pub(super) struct Counters {
    pub raw_requests: AtomicU64,
    pub skim_requests: AtomicU64,
    pub payload_requests: AtomicU64,
    pub payload_bytes_returned: AtomicU64,
    pub forms_built: AtomicU64,
    pub forms_served: AtomicU64,
    pub single_state_reads: AtomicU64,
    pub form_bytes_estimated: AtomicU64,
    pub reach_bsp_lighting_builds: AtomicU64,
    pub reach_bsp_lighting_reuses: AtomicU64,
    pub reach_bsp_lighting_bytes_avoided: AtomicU64,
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
            single_state_reads: read(&self.single_state_reads),
            form_bytes_estimated: read(&self.form_bytes_estimated),
            reach_bsp_lighting_builds: read(&self.reach_bsp_lighting_builds),
            reach_bsp_lighting_reuses: read(&self.reach_bsp_lighting_reuses),
            reach_bsp_lighting_bytes_avoided: read(&self.reach_bsp_lighting_bytes_avoided),
        }
    }
}
