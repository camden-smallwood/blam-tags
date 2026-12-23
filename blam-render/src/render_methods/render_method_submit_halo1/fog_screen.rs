//! Sapien's fog-screen geometry redraws, `0x628F80`, and kit `fog[_akill].psh`.

use blam_shade::interface::TextureKind;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::Halo1Shader;
use blam_sim::render_methods::render_state_dx9::Dx9Cull;

use super::base::{AGAIN, ALPHA, NO_COLOR, SOLID, kit_vertex, map, request, wrapped};
use super::{FOG_SCREEN_COVERAGE, FOG_SCREEN_DEPTH};
use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;

pub(super) fn passes(shader: &Halo1Shader, image: u32, place: Dx9Place) -> Option<[Dx9DrawPass; 2]> {
    let (vertex, cutout) = match (place, shader) {
        (Dx9Place::Structure, Halo1Shader::Environment(_)) => ("environment_fog_screen.vsh", None),
        (Dx9Place::Object, Halo1Shader::Environment(_) | Halo1Shader::Glass(_)) => ("model_fog_screen.vsh", None),
        (Dx9Place::Object, Halo1Shader::Model(model)) if !model.alpha_blended_decal => {
            ("model_fog_screen.vsh", (!model.not_alpha_tested).then_some(model))
        }
        _ => return None,
    };
    let pixel = if cutout.is_some() { "shaders\\psh\\fog_akill.psh" } else { "shaders\\psh\\fog.psh" };
    let mut depth = Dx9DrawPass::new(FOG_SCREEN_DEPTH, Dx9Layer::Environment, request(kit_vertex(vertex), pixel, "main", 0.0), SOLID);
    depth.channels = NO_COLOR;
    depth.cull = Dx9Cull::Back;
    if let Some(model) = cutout {
        let [u, v] = model.map_scale;
        depth.texture_rows[0] = [u, v, 0.0, 0.0];
        depth.textures.push(wrapped(map(1, TextureKind::D2, &model.base_map, image)));
    }
    let coverage = Dx9DrawPass { entry: FOG_SCREEN_COVERAGE, depth: AGAIN, channels: ALPHA, ..depth.clone() };
    Some([depth, coverage])
}
