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
//! - **Pass:** the explicit shader 61 over the model while its byte is not 0
//!   (Halo 4 Sapien `0x140C6EC30`, Halo 2 Anniversary Sapien `0x140C6D2F0`).
//!   Where it is 0 and the imposter's is 255, 119
//!   (`shield_impact_procedural_uv`) over the imposter's mesh of each region
//!   (`0x140C7C4D0`, `0x140C7AB40`); between the two no shield is drawn. No
//!   flag of the tag asks for 119, as one does in Reach. Technique 0 of each:
//!   technique 1 adds the blob of a hit, and none lands here.
//! - **State:** added to the picture, both faces, tested against the depth and
//!   not written.
//!
//! In the 21 levels of Halo 4's kit no attachment has a `shit` part at rest, and
//! the only models whose shield renders always are the drop shield's bubble and
//! the Storm hologram. Equipment makes both at run time, and a scenario may
//! still place them.

use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO4_SHIELD_IMPACT, HALO4_SHIELD_IMPACT_IMPOSTER};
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
        self.pass(HALO4_SHIELD_IMPACT).build(cx, impact)
    }

    fn over_imposter(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, rigid: bool) -> Option<MaterialEntry> {
        self.pass(HALO4_SHIELD_IMPACT_IMPOSTER).build_over_imposter(cx, impact, rigid)
    }

    fn bias(&self) -> SortBias {
        SortBias::default()
    }
}

impl Halo4ShieldRules {
    /// Both shaders draw with the same state.
    fn pass(self, shader: EngineShaderId) -> ShieldPass {
        ShieldPass {
            plain: shader,
            procedural: None,
            renamed: &[],
            fixed: Vec::new(),
            sort: MaterialSort { layer: SortLayer::NORMAL, offset: self.bias().offset() },
            two_sided: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render::render_shield_reach::ShieldValues;
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;

    use super::*;
    use crate::render::render_object_imposters::ImposterPacking;

    /// Both kits' shaders translate and name every value a frame writes, but
    /// Reach's `depth_constants`, which they declare and do not read. The
    /// one over an imposter reads only what an imposter's vertex has, and
    /// whether it is rigid.
    #[test]
    fn the_kits_shields_cover_models_and_imposters() {
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = shaders.session(TagShaderFiles::new(&tags));
            for (shader, imposter) in [(HALO4_SHIELD_IMPACT, false), (HALO4_SHIELD_IMPACT_IMPOSTER, true)] {
                let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).unwrap_or_else(|fault| panic!("{game:?} imposter {imposter}: {fault:?}"));
                let has = |name: &str| pass.interface.members().any(|(_, member)| member.name == name);
                for name in ShieldValues::NAMES.into_iter().filter(|name| *name != "depth_constants") {
                    assert!(has(name), "{game:?} imposter {imposter}: {name}");
                }
                assert_eq!(has("vs_render_rigid_imposter"), imposter, "{game:?}");
                let layout = ImposterPacking::of(game).layout();
                let fed = pass.interface.attributes.iter().all(|read| layout.attributes.iter().any(|given| given.location == read.location));
                assert_eq!(fed, imposter, "{game:?}");
            }
        }
    }
}
