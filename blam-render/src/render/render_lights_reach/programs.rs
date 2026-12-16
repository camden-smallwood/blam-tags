//! Reach's `light_apply` passes, translated once per model for its screen-space lights (their translation is
//! `rasterizer::rasterizer_shader_definitions_reach`).

use crate::host::RenderLoader;
use blam_sim::models::models::LoadedRenderModel;
use blam_sim::tag_files::tag_loader::TagLoader;
use std::sync::Arc;

use crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources;
use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;


/// `render_screenspace_light_callback`'s `99 + combo`, gels aside: the
/// `light_apply` passes the object's lights draw with, compiled once.
pub fn read_reach_light_passes(
    reader: &TagLoader,
    preview: &LoadedRenderModel,
) -> Vec<Option<Arc<Gen3Pass>>> {
    let lit = !(preview.reach.lights.is_empty() && preview.reach.cheap_lights.is_empty());
    if !lit {
        return Vec::new();
    }
    let mut sources = Gen3Sources::new(crate::host::RenderLoader::host(reader), reader.source());
    let files = [
        "light_apply",
        "light_apply_frustum",
        "light_apply_specular",
        "light_apply_frustum_specular",
    ];
    files
        .iter()
        .map(|file| {
            sources
                .reach_light_pass(file, blam_sim::models::render_models::SKINNING_NODE_LIMIT)
                .map_err(|error| reader.note(format!("Reach {file} not translated: {error}")))
                .ok()
        })
        .collect()
}
