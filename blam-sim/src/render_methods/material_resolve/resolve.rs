//! A render method's slot maps: what a Halo 3, ODST or Reach material draws
//! with when its own passes are not compiled.

use super::binding::{BitmapCache, Values, cached_bitmap, slot_binding};
use super::slots::SLOT_PARAMETERS;
use super::textures::MaterialTextures;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::render_method::GlobalRenderMethodFlags;

/// The slot maps `values`' render method binds (through its resolved
/// definition when that read, its own parameters when not), decoded once
/// into `bitmaps`, with its shield flags; `group` is the shader's tag group.
pub fn render_method_slots(
    loader: &TagLoader,
    values: &Values<'_>,
    group: [u8; 4],
    bitmaps: &mut BitmapCache,
) -> MaterialTextures {
    let flags = &values.method.flags;
    let mut textures = MaterialTextures {
        used_shader_parameters_only: values.resolved.is_none(),
        shield_only: flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields),
        never_shield: flags.contains(GlobalRenderMethodFlags::NeverRenderForShields),
        ..Default::default()
    };
    for (slot, parameter) in SLOT_PARAMETERS {
        let Some(binding) = slot_binding(values, parameter) else {
            continue;
        };
        textures.set(slot, cached_bitmap(loader, &binding, bitmaps));
    }
    // Foliage is the one family whose base alpha IS coverage: leaves are
    // authored as cutouts in the base map and the shader often names no
    // `alpha_test_map` at all. Everywhere else a base map's alpha carries a
    // mask (usually specular), which is why this stays scoped to `rmfl`
    // instead of becoming a general fallback.
    if group == *b"rmfl" {
        textures.alpha_test_from_base();
    }
    textures
}
