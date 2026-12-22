//! Halo 4's and Halo 2 Anniversary's rules for
//! [`ShieldLayer`](crate::render::render_shields::ShieldLayer)
//! (`c_render_shield::render_object_internal`, X360 0x83AE5FD8, MCC
//! `halo4_tag_test.exe` 0x1408EE840). The MCC addresses below are of the same
//! program.
//!
//! - **Effect shields** (`shit` parts): `EffectsSubmitCheapParts` (0x14036BFF0)
//!   walks each live effect's running events and their parts. One on an effect
//!   that has an object goes, at its location's first instance (0x140371560)
//!   placed by `effect_get_part_to_world` (0x140370A30), in third person to
//!   0x1408EDD00, with the event's age over its duration and the effect's scale
//!   A. That refuses a tag flagged `dont render third person` and keeps object,
//!   tag, age, point and scale (0x14088F1F0). The callback (0x1408EE610) draws
//!   with a recent and a current damage of 1 and the scale A where Reach passes
//!   a vitality of 1.
//! - **An object's own shield:** `get_object_values` (0x140657470) asks
//!   0x140F28760 only for a model with the runtime flag 0x200 (`model can have
//!   shield impact effect`): the last live damage section with a `rendering`
//!   gives its third-person parameters, shown with no damage only under `render
//!   always`. It is Reach's rule.
//! - **Parts:** a material has no word on shields, so all but the decals take
//!   one ([`draws_shield`]).
//! - **Pass:** the explicit shader 61, or 119 (`_procedural_uv`) for a tag that
//!   asks for it, technique 0. Technique 1 adds the blob of a hit, and none
//!   lands here.
//! - **State:** added to the picture, both faces, tested against the depth and
//!   not written.
//!
//! In the 21 levels of Halo 4's kit no attachment has a `shit` part at rest, and
//! the only models whose shield renders always are the drop shield's bubble and
//! the Storm hologram. Equipment makes both at run time, and a scenario may
//! still place them.

use blam_shade::shader_library::engine_shaders::{HALO4_SHIELD_IMPACT, HALO4_SHIELD_IMPACT_PROCEDURAL_UV};
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::render::render_shield_reach::{ShieldImpactDefinition, draws_shield};
use blam_sim::render_methods::surface_shader::SurfaceShader;

use crate::render::render_shields::{Halo4ShieldRules, ShieldDrawRules, ShieldPass, shader_under};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialSort, SortLayer};

impl ShieldDrawRules for Halo4ShieldRules {
    fn material(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, of: &MaterialEntry) -> Option<MaterialEntry> {
        let under = match shader_under(cx, of)? {
            SurfaceShader::Material(material) => material,
            SurfaceShader::Method(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => return None,
        };
        if !draws_shield(false, false, under.decal().is_some()) {
            return None;
        }
        let pass = ShieldPass {
            plain: HALO4_SHIELD_IMPACT,
            procedural: Some(HALO4_SHIELD_IMPACT_PROCEDURAL_UV),
            renamed: &[],
            fixed: Vec::new(),
            sort: MaterialSort { layer: SortLayer::NORMAL, offset: self.bias().offset() },
            two_sided: true,
        };
        pass.build(cx, impact)
    }

    fn bias(&self) -> SortBias {
        SortBias::default()
    }
}
