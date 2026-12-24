//! Active camouflage over an object's solid parts
//! (`rasterizer_active_camouflage_draw`, MCC Sapien 0x62DC00).

use crate::render_methods::render_method_submit_dx9::{Dx9DrawPass, Dx9DrawTexture, Dx9TextureSource};
use crate::render_methods::render_method_submit_halo1::base::{
    AGAIN, HANDED_ALPHA_REFERENCE, NO_COLOR, RGB, SOLID, blend, cull, kit_vertex, map, request,
};
use crate::render_methods::render_method_submit_halo1::{CAMOUFLAGE, CAMOUFLAGE_DEPTH};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::Halo1Vertex;
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::{Halo1ModelShader, Halo1Shader};
use blam_sim::render_methods::render_state_dx9::Dx9Depth;
use std::sync::Arc;

/// How an object's part looks under a full camouflage: a `shader_model` lays
/// its depth, then the camouflage draws where that depth is its own. Only a
/// `shader_model` is camouflaged (MCC Sapien 0x62DC00 is reached from the
/// transparent list's model case, 0x75471D); any other part of a camouflaged
/// object is drawn after it with its own shader, and a `shader_environment`
/// one is refused there and not drawn (0x755B17).
pub(super) fn camouflage_passes(shader: &Halo1Shader, image: u32) -> Vec<Dx9DrawPass> {
    match shader {
        Halo1Shader::Model(shader) => vec![depth_pass(shader, image), camouflage_pass(shader.two_sided, AGAIN)],
        Halo1Shader::Environment(_)
        | Halo1Shader::TransparentGeneric(_)
        | Halo1Shader::TransparentChicago(_)
        | Halo1Shader::TransparentChicagoExtended(_)
        | Halo1Shader::Water(_)
        | Halo1Shader::Glass(_)
        | Halo1Shader::Meter(_)
        | Halo1Shader::Plasma(_) => Vec::new(),
    }
}

/// The depth a camouflaged `shader_model` lays: no color, and only where the
/// base map's alpha is above 127, whatever `not alpha-tested` says. The map
/// moves by its texture animation on the game's clock, as in the model's own
/// pass.
fn depth_pass(shader: &Halo1ModelShader, image: u32) -> Dx9DrawPass {
    let request = request(Halo1Vertex::Model, "decal_shader.psh", "main", HANDED_ALPHA_REFERENCE);
    let mut pass = Dx9DrawPass::new(CAMOUFLAGE_DEPTH, Dx9Layer::ActiveCamo, request, SOLID);
    pass.cull = cull(shader.two_sided);
    pass.channels = NO_COLOR;
    pass.textures = vec![map(0, TextureKind::D2, &shader.base_map, image)];
    // The branch of `add`, which hands the map's own alpha to the test.
    pass.constants = vec![(0, [1.0, 0.0, 0.0, 0.0]), (1, [HANDED_ALPHA_REFERENCE; 4])];
    pass.texture_rows[0] = [shader.map_scale[0], 0.0, 0.0, 0.0];
    pass.texture_rows[1] = [0.0, shader.map_scale[1], 0.0, 0.0];
    let maps = shader.animation.maps.clone();
    pass.own_animation = Some(Arc::new(CeModelAnimation { maps, ..CeModelAnimation::default() }));
    pass
}

/// The camouflage itself. A copy of the frame behind stands in for the
/// game's own target. How much it bends and tints, and the map it bends by,
/// are the globals' (`CeActiveCamo`), which a shader does not name: the
/// material puts them in. The amount of camouflage is the pass's alpha, so a
/// partial one covers the object's own look by that much, and it scales the
/// bend (0x62E943).
fn camouflage_pass(two_sided: bool, depth: Dx9Depth) -> Dx9DrawPass {
    let vertex = kit_vertex("model_active_camouflage.vsh");
    let request = request(vertex, "active_camouflage_draw.psh", "main_T0_P0", 0.0);
    let mut pass = Dx9DrawPass::new(CAMOUFLAGE, Dx9Layer::ActiveCamo, request, depth);
    pass.blend = blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::OneMinusSrcAlpha);
    pass.cull = cull(two_sided);
    pass.channels = RGB;
    pass.textures = vec![Dx9DrawTexture::of(2, TextureKind::D2, Dx9TextureSource::FrameCopy)];
    // How strong it is, and the part of the screen the view covers: all of it,
    // as offset and size along each axis.
    pass.constants = vec![(0, [1.0; 4]), (1, [0.0, 1.0, 0.0, 1.0])];
    pass.camo_amounts = vec![(0, 3)];
    pass
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::dx9_material::Dx9Place;
    use crate::render_methods::render_method_submit_halo1::halo1_passes;
    use crate::render_methods::render_method_submit_halo1::model::tests::plain_model;

    #[test]
    fn a_camouflaged_model_draws_where_its_base_map_laid_depth() {
        let model = Halo1Shader::Model(Halo1ModelShader { map_scale: [2.0, 3.0], ..plain_model() });
        let [own, depth, camouflage, shadow, fog_depth, fog_coverage]: [Dx9DrawPass; 6] = halo1_passes(&model, 0, Dx9Place::Object).try_into().unwrap();
        assert_eq!(shadow.entry, crate::render::render_shadow_pass::SHADOW_GENERATE);
        assert_eq!(fog_depth.entry, super::super::FOG_SCREEN_DEPTH);
        assert_eq!(fog_coverage.entry, super::super::FOG_SCREEN_COVERAGE);
        assert_eq!(own.layer, Dx9Layer::Lightmap);
        assert_eq!((depth.entry, depth.depth, depth.channels), (CAMOUFLAGE_DEPTH, SOLID, NO_COLOR));
        assert_eq!((depth.texture_rows[0][0], depth.texture_rows[1][1]), (2.0, 3.0), "the base map's own scale");
        assert_eq!((camouflage.entry, camouflage.depth), (CAMOUFLAGE, AGAIN));
        // The depth goes down in the stage before the camouflage's.
        assert!(depth.blend.is_none());
        assert_eq!(camouflage.blend, blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::OneMinusSrcAlpha));
        assert_eq!(camouflage.camo_amounts, [(0, 3)], "its alpha is the amount");

        assert_eq!(halo1_passes(&model, 0, Dx9Place::Effect).len(), 1, "only an object is camouflaged");
    }

    /// Only a `shader_model` is camouflaged: an environment part of a
    /// camouflaged object is refused by the transparent list.
    #[test]
    fn only_a_model_shader_is_camouflaged() {
        let wall = Halo1Shader::Environment(super::super::environment::tests::wall());
        assert!(camouflage_passes(&wall, 0).is_empty());
        assert!(halo1_passes(&wall, 0, Dx9Place::Object).iter().all(|pass| pass.entry != CAMOUFLAGE));
    }
}
