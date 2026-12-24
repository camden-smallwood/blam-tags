//! What an object's part draws into its shadow's map
//! (`rasterizer_environment_shadow_model_draw`, MCC Sapien 0x6828F0).
//!
//! The map is drawn by the object's model with the shadow bit (0x581D20): its
//! first pass alone, where a `shader_model` that is not an `alpha-blended
//! decal` reaches 0x6828F0 (0x581FEA) and a decal waits for the second pass,
//! which a shadow never has (0x581EE5). 0x6828F0 draws a `shader_model` alone
//! (type 4, 0x682963): an environment, a transparent shader, a decal cast
//! nothing.
//!
//! The draw is the kit's `model_shadow.vsh` and `fx\model_shadow.psh`, which
//! writes the alpha of the map bound at t0 to every channel. Unless the
//! shader is `not alpha-tested`, that map is the base map, wrapped and
//! filtered (0x682A3E, 0x682A55), through its scale and animation (vertex
//! c10 to c12 by 0x601DB0, 0x682B6F). The begin of the shadow (0x6822E0)
//! turns on an alpha test at 127, but MCC Sapien keeps that state nowhere
//! (render states 0x0F, 0x18, 0x19 write one dummy, table 0xA23DD0): the map
//! holds the base map's alpha as it is.
//!
//! A shader with `not alpha-tested` binds nothing: t0 holds what the draw
//! before left there, which no draw of ours can repeat. It is drawn here as
//! the shared solid caster is, all of its pixels 1.

use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use crate::render_methods::render_method_submit_halo1::base::{RGB, cull, map, request, wrapped};
use crate::render::render_shadow_pass::SHADOW_GENERATE;
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::Halo1Vertex;
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::{Halo1ModelShader, Halo1Shader};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::render_methods::render_state_dx9::{Dx9Compare, Dx9Depth};
use std::sync::Arc;

/// The begin of the shadow turns the depth off (0x6822E0, render state 7).
const NO_DEPTH: Dx9Depth = Dx9Depth { compare: Some(Dx9Compare::Always), write: false };

/// The pass of a part of an object in its shadow's map, if it casts.
pub(super) fn shadow_pass(shader: &Halo1Shader, image: u32) -> Option<Dx9DrawPass> {
    match shader {
        Halo1Shader::Model(model) if !model.alpha_blended_decal => Some(model_shadow(model, image)),
        Halo1Shader::Model(_)
        | Halo1Shader::Environment(_)
        | Halo1Shader::TransparentGeneric(_)
        | Halo1Shader::TransparentChicago(_)
        | Halo1Shader::TransparentChicagoExtended(_)
        | Halo1Shader::Water(_)
        | Halo1Shader::Glass(_)
        | Halo1Shader::Meter(_)
        | Halo1Shader::Plasma(_) => None,
    }
}

fn model_shadow(shader: &Halo1ModelShader, image: u32) -> Dx9DrawPass {
    static WHITE: BitmapUse = BitmapUse::Empty(DefaultImage::White);
    let mut pass = Dx9DrawPass::new(SHADOW_GENERATE, Dx9Layer::ShadowCaster, request(Halo1Vertex::Model, "model_shadow.psh", "main", 0.0), NO_DEPTH);
    // Two-sided: no culling, else the back faces are (0x6829AA).
    pass.cull = cull(shader.two_sided);
    // Color writes 7 (0x6822E0).
    pass.channels = RGB;
    let base = if shader.not_alpha_tested { &WHITE } else { &shader.base_map };
    pass.textures = vec![wrapped(map(0, TextureKind::D2, base, image))];
    pass.texture_rows[0] = [shader.map_scale[0], 0.0, 0.0, 0.0];
    pass.texture_rows[1] = [0.0, shader.map_scale[1], 0.0, 0.0];
    if !shader.not_alpha_tested {
        let maps = shader.animation.maps.clone();
        pass.own_animation = Some(Arc::new(CeModelAnimation { maps, ..CeModelAnimation::default() }));
    }
    pass
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::dx9_material::Dx9Place;
    use crate::render_methods::render_method_submit_dx9::Dx9TextureSource;
    use crate::render_methods::render_method_submit_halo1::halo1_passes;
    use crate::render_methods::render_method_submit_halo1::model::tests::plain_model;
    use blam_shade::shader_library::PassRequest;

    fn shadows(shader: &Halo1Shader, place: Dx9Place) -> Vec<Dx9DrawPass> {
        halo1_passes(shader, 0, place).into_iter().filter(|pass| pass.entry == SHADOW_GENERATE).collect()
    }

    /// Sapien 0x6828F0: an object's `shader_model` casts through
    /// `model_shadow.psh`, which hands on the base map's alpha with no test
    /// (MCC drops the alpha test state); so a hole in the map is a hole in the
    /// shadow.
    #[test]
    fn a_model_part_casts_its_base_maps_alpha() {
        let base = BitmapUse::Empty(DefaultImage::Black);
        let model = Halo1Shader::Model(Halo1ModelShader { map_scale: [2.0, 3.0], base_map: base.clone(), ..plain_model() });
        let [cast]: [Dx9DrawPass; 1] = shadows(&model, Dx9Place::Object).try_into().unwrap();
        let PassRequest::Halo1 { file, alpha_reference, .. } = &cast.request else { panic!("a Halo CE pass") };
        assert_eq!((file.as_str(), *alpha_reference), ("model_shadow.psh", None), "the alpha goes to the map, untested");
        assert!(matches!(&cast.textures[0].source, Dx9TextureSource::Bitmap { bitmap, .. } if *bitmap == base), "the base map at t0");
        assert_eq!((cast.texture_rows[0][0], cast.texture_rows[1][1]), (2.0, 3.0), "by the map's scale");
        assert_eq!(cast.channels, RGB);
        assert!(cast.own_animation.is_some(), "the map moves as the model's own does");
    }

    /// `not alpha-tested` binds no map; the part casts whole.
    #[test]
    fn a_part_without_alpha_test_casts_whole() {
        let model = Halo1Shader::Model(Halo1ModelShader { not_alpha_tested: true, base_map: BitmapUse::Empty(DefaultImage::Black), ..plain_model() });
        let [cast]: [Dx9DrawPass; 1] = shadows(&model, Dx9Place::Object).try_into().unwrap();
        assert!(matches!(&cast.textures[0].source, Dx9TextureSource::Bitmap { bitmap: BitmapUse::Empty(DefaultImage::White), .. }));
    }

    /// Only an object's `shader_model` that is not a decal casts (0x682963,
    /// 0x581EE5): no environment part, no decal, nothing on a sky or a level.
    #[test]
    fn only_a_model_shader_on_an_object_casts() {
        let model = Halo1Shader::Model(plain_model());
        assert!(shadows(&model, Dx9Place::Sky).is_empty());
        assert!(shadows(&model, Dx9Place::Effect).is_empty());
        let decal = Halo1Shader::Model(Halo1ModelShader { alpha_blended_decal: true, ..plain_model() });
        assert!(shadows(&decal, Dx9Place::Object).is_empty());
        let wall = Halo1Shader::Environment(super::super::environment::tests::wall());
        assert!(shadows(&wall, Dx9Place::Object).is_empty());
        let two_sided = Halo1Shader::Model(Halo1ModelShader { two_sided: true, ..plain_model() });
        assert_eq!(shadows(&two_sided, Dx9Place::Object)[0].cull, cull(true), "a two-sided part keeps both faces");
    }
}
