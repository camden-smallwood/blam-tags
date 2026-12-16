//! Halo CE's part of preparing a frame.

use crate::render::render::ModelGpuFrame;

/// The frame's point lights, once the rest of it is set.
pub fn prepare(frame: &mut ModelGpuFrame) {
    frame.ce.points = frame.ce_point_lights();
}
