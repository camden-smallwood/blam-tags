//! Index-only batches for lights and shadows that redraw the BSP.

use std::sync::Arc;

use crate::render::render_stages::ViewIndices;
use crate::render_methods::render_method_submit::next_revision;

#[derive(Debug, Clone, Default)]
pub struct ReceiverIndices {
    pub indices: Arc<ViewIndices>,
    pub surfaces: u32,
}

#[derive(Default)]
pub(super) struct ReceiverRuns(ViewIndices);

impl ReceiverRuns {
    pub(super) fn push(&mut self, slot: u32, part: u16, indices: &[u32]) {
        let first = self.0.indices.len() as u32;
        self.0.indices.extend_from_slice(indices);
        self.0.runs.push((slot, part, first..self.0.indices.len() as u32));
    }

    pub(super) fn finish(mut self, surfaces: u32) -> ReceiverIndices {
        self.0.revision = next_revision();
        ReceiverIndices { indices: Arc::new(self.0), surfaces }
    }
}
