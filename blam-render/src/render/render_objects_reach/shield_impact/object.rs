//! Reach's rules for [`ShieldLayer`](crate::render::render_shields::ShieldLayer)
//! (`c_render_shield::render_object_internal`, X360 0x82790E30, MCC
//! `haloreach.dll` 0x180280334, Sapien 0x140B9C110).
//!
//! - **When:** the shield of an object's damage sections, picked by
//!   `object_get_active_shield_render_parameters` (X360 0x82B96818, MCC
//!   0x18049DFE4, asked by 0x18024B2F4), and the `shit` parts of running effects
//!   (`effects_submit_cheap_attachments`, X360 0x82EA9570), whose callback
//!   (0x82790CC8) passes a vitality of 1.
//! - **Parts:** `render_model_postprocess` leaves flag 0x40 off a part whose
//!   shader renders for shields only, and off an ordinary part whose shader does
//!   not refuse them ([`draws_shield`]).
//! - **Pass:** the explicit shader 61 (`explicit\shield_impact`), or 119
//!   (`_procedural_uv`) for a tag that asks for it. The two noise pairs have one
//!   name in the source: the pixel stage reads the plasma, the vertex stage the
//!   oscillation.
//! - **State:** added to the picture, both faces, tested against the depth and
//!   not written.
//! - **Order:** `add_effect_object_to_transparency_list` (X360 0x82790A40) puts
//!   it into the sorted transparents 0.05 nearer than it is. The three callers
//!   of `add_element` (Sapien 0x140BB51C0) that pass that number are
//!   0x140B9B0E0, 0x140B9B220 and 0x140B9B3C0.

use blam_shade::shader_library::engine_shaders::{REACH_SHIELD_IMPACT, REACH_SHIELD_IMPACT_PROCEDURAL_UV};
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::render::render_shield_reach::{OSCILLATION, ShieldImpactDefinition, draws_shield};
use blam_tags::render_method::GlobalRenderMethodFlags;

use crate::render::render_shields::{ReachShieldRules, ShieldDrawRules, ShieldPass, method_under};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialSort, SortLayer};

/// The vertex stage's maps, by the shader's name and by the tag form's.
const VERTEX_NOISE: &[(&str, &str)] =
    &[("shield_oscillation_texture1", OSCILLATION[0]), ("shield_oscillation_texture2", OSCILLATION[1])];

impl ShieldDrawRules for ReachShieldRules {
    fn material(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, of: &MaterialEntry) -> Option<MaterialEntry> {
        let under = method_under(cx, of)?;
        let flags = &under.method.flags;
        let shield_only = flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields);
        let never_shield = flags.contains(GlobalRenderMethodFlags::NeverRenderForShields);
        if !draws_shield(shield_only, never_shield, under.decal.is_some()) {
            return None;
        }
        let pass = ShieldPass {
            plain: REACH_SHIELD_IMPACT,
            procedural: Some(REACH_SHIELD_IMPACT_PROCEDURAL_UV),
            renamed: VERTEX_NOISE,
            fixed: Vec::new(),
            sort: MaterialSort { layer: SortLayer::NORMAL, offset: self.bias().offset() },
            two_sided: true,
        };
        pass.build(cx, impact)
    }

    fn bias(&self) -> SortBias {
        SortBias::steps(-1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_shield_reach::PLASMA;

    #[test]
    fn a_shield_sorts_nearer_than_what_it_covers() {
        assert_eq!(ReachShieldRules.bias().offset(), -0.05);
    }

    /// Both pairs have one name in the shader's source.
    #[test]
    fn the_vertex_stages_noise_is_not_the_pixel_stages() {
        for (shader, tag) in VERTEX_NOISE {
            assert!(OSCILLATION.contains(tag) && !PLASMA.contains(tag), "{shader}");
        }
        assert_ne!(VERTEX_NOISE[0], VERTEX_NOISE[1]);
    }
}
