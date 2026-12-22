//! What Halo 4's and Halo 2 Anniversary's shield impact has of its own over
//! Reach's ([`render_shield_reach`](crate::render::render_shield_reach)): the
//! names its shader, `rasterizer_globals`' explicit shader 61
//! (`c_render_shield::render_object_internal`, X360 0x83AE5FD8, MCC
//! 0x1408EE840), has for the noise maps, and version 5 of the tag with its
//! `Hit Intensity`.

use blam_tags::{BlobFunction, TagStruct};

use crate::render::render_shield_reach::ShieldChannel;

/// What the shader calls the two plasma maps and the vertex stage's two
/// oscillation maps, in that order.
pub(super) const TEXTURES: [&str; 4] = [
    "shield_impact_noise_texture1_texture",
    "shield_impact_noise_texture2_texture",
    "vs_shield_impact_noise_texture1_texture",
    "vs_shield_impact_noise_texture2_texture",
];

/// The last version without a `Hit Intensity`.
const WITHOUT_HIT_INTENSITY: i64 = 4;

/// `Hit Intensity` of a tag of `version`: the load step (Halo 4 0x1406E81A0,
/// Halo 2 Anniversary 0x1406E6890) writes a constant 4, Reach's own number,
/// into one of version 4 or older. A version below 0 is left as it is.
pub(super) fn hit_intensity(root: &TagStruct<'_>, version: i64) -> Option<ShieldChannel> {
    const NAME: &str = "Hit Intensity";
    if (0..=WITHOUT_HIT_INTENSITY).contains(&version) {
        Some(ShieldChannel::replaced(root, NAME, BlobFunction::new_constant(4.0).into()))
    } else {
        ShieldChannel::read(*root, NAME)
    }
}
