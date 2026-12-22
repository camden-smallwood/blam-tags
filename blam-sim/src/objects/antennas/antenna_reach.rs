//! The sprite sizing rule for Reach and later antennas.

/// What Reach takes off a sprite's pixels besides its spacing:
/// `get_vertex_scale_by_distance` (the 360's 0x82C93A88, its
/// constant at 0x82C93BFC) takes half a pixel.
pub(super) const REACH_ANTENNA_TRIM: f32 = 0.5;

