//! How far a placed object draws whole and where it is gone: Halo 3's
//! `visibility_render_objects_compute_lod_transparency` inputs (Ares
//! `visibility/visibility_render_objects.cpp:299`), with MCC's object fade
//! modifier (Ares `render/render_objects.cpp`). The renderer turns an
//! [`ObjectFade`] into its alpha rule; Reach's rule is
//! [`render_objects_reach`](super::render_objects_reach).

use blam_tags::math::real_math::BoundingSphere;

/// A placed object's fade, as numbers: which rule its alpha follows and its
/// distances (world units, the modifier applied).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum ObjectFade {
    /// Never faded (a sky's object: `expand_sky_object` sets
    /// `lod_transparency` 255).
    #[default]
    None,
    /// Halo 3's: full at `begin`, nothing from `disappear` measured from the
    /// drawn sphere; an empty range (`disappear <= 0` or `disappear − begin
    /// <= 1e-4`) falls back to the projected-size rule.
    Halo3 { begin: f32, disappear: f32 },
    /// Reach's: the linear rule over the object's LOD distance from its root
    /// object's sphere ([`render_objects_reach::reach_object_fade`](super::render_objects_reach::reach_object_fade)).
    /// `midrange` and `close`: the object's own model's midrange and close
    /// detail disappear distances (postprocessed), which cull the parts
    /// flagged for them ([`render_objects_reach::reach_detail_part_draws`](super::render_objects_reach::reach_detail_part_draws));
    /// infinite where unknown. `imposter`: how the model hands over to its
    /// imposter, where one is drawn ([`render_objects_reach::ReachImposterSwap`](super::render_objects_reach::ReachImposterSwap)).
    /// `instance`: the object's own model's instance disappear distance
    /// (postprocessed), which fades its instance placements; infinite where
    /// unknown.
    Reach { center: [f32; 3], radius: f32, begin: f32, disappear: f32, midrange: f32, close: f32, imposter: super::render_objects_reach::ReachImposterSwap, instance: f32 },
}

/// MCC's `object fade modifier`: the throttle's (1 in
/// `globals\default.performance_throttles`) times 0.5, 1 or 3 for video
/// setting 0, 1 or 2, clamped to [0.1, 8]
/// (`performance_throttles_apply_video_settings_mcc`, MCC halo3.dll
/// `0x1800D862C`, field +20), then to [0.001, 3] where
/// `visibility_render_objects_compute_lod_transparency` (`0x18020B868`)
/// reads it.
pub fn mcc_object_fade_modifier(tag: f32, setting: u8) -> f32 {
    let scale = match setting {
        0 => 0.5,
        2 => 3.0,
        _ => 1.0,
    };
    (scale * tag).clamp(0.1, 8.0).clamp(0.001, 3.0)
}

/// The modifier objects draw at: the tag's 1 at MCC's default video
/// setting 2 (`sub_180006BB0` writes `0x02020202`), the highest.
pub const OBJECT_FADE_MODIFIER: f32 = 3.0;

/// The object fade modifier a Halo 3-family level draws at: Halo 3 MCC's
/// [`OBJECT_FADE_MODIFIER`]; ODST the tags' 1, as atlas_tag_test leaves it
/// (its video-settings scale `sub_140345B10` never runs: the gate
/// `sub_14014E0F0` returns 0; the owner: ODST follows atlas_tag_test).
pub fn object_fade_modifier(game: blam_tags::game::GameId) -> f32 {
    if game == blam_tags::game::GameId::Halo3Odst { mcc_object_fade_modifier(1.0, 1) } else { OBJECT_FADE_MODIFIER }
}

/// A Halo 3 object's fade with MCC's object fade modifier `m`:
/// `compute_lod_transparency` multiplies the model's `begin fade distance`
/// and `disappear distance` by `m` before choosing the distance rule; the
/// size rule is unchanged.
pub fn mcc_object_fade(begin: f32, disappear: f32, m: f32) -> ObjectFade {
    ObjectFade::Halo3 { begin: begin * m, disappear: disappear * m }
}

/// The fade of an object whose root object has `sphere` and whose root's
/// definition gives `fade` (`begin fade distance`, `disappear distance`),
/// by its rule: Reach's ([`super::render_objects_reach::reach_object_fade`])
/// when `reach`, else Halo 3's at `game`'s modifier.
pub fn object_fade(fade: (f32, f32), reach: bool, game: blam_tags::game::GameId, sphere: &BoundingSphere) -> ObjectFade {
    use super::render_objects_reach::{REACH_OBJECT_FADE_MODIFIER, reach_object_fade};
    if reach { reach_object_fade(fade.0, fade.1, REACH_OBJECT_FADE_MODIFIER, sphere) } else { mcc_object_fade(fade.0, fade.1, object_fade_modifier(game)) }
}
