//! What a slot binds.

use blam_tags::render_method::BitmapAddressMode;

use crate::render_methods::render_method_forms::MethodBitmap;

/// A bitmap as one slot shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotBitmap {
    /// The bitmap, which of its images, and how the shader samples it.
    pub map: MethodBitmap,
    /// How often it repeats over the surface's texture coordinates, along u
    /// and v.
    pub scale: [f32; 2],
}

/// Whether an address mode tiles.
///
/// `Mirror` counts as tiling: the slots are sampled with a plain repeat, and a
/// mirrored map drawn tiled is far closer to right than the same map drawn
/// clamped, which would smear one edge texel across everything past 1.
pub fn address_mode_repeats(mode: BitmapAddressMode) -> bool {
    matches!(mode, BitmapAddressMode::Wrap | BitmapAddressMode::Mirror)
}
