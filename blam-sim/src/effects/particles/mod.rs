//! The particle systems on an attached effect, for Halo 2, Halo 3, ODST, Reach
//! and Halo 4. The game updates most of these on the card, but nothing in the
//! update needs it, so they run here, a fixed step at a time, with their
//! movement controllers, and draw as sprites, particle models or distortion.

use crate::tag_files::tag_fields::{elements, has_flag, has_flag_labelled};
use crate::bitmaps::bitmap_images::Image;
use crate::math::function_definitions::tag_function_at;
use crate::render::render_view::ViewFrame;
use crate::effects::effects::EffectOnsets;
use crate::effects::effects::{
    EffectTimes, OpenEffect, for_each_attached_effect, part_runs_by,
};
use crate::objects::object_functions::FunctionValues;
use crate::effects::strips::{Gen3StripAt, read_carried_strips};
use crate::bitmaps::bitmap_images::Gen3Bitmap;
use crate::render::render_exposure::H3_RENDER_EXPOSURE as FIXED_EXPOSURE;
use crate::render::render_exposure::{probe_of_lighting, stops_alt_exposure, stops_exposure};
use blam_tags::render_method::AlphaBlendMode;
use crate::bitmaps::bitmap_texels::TextureImage;
use crate::objects::object_attachments::attached;
use crate::bitmaps::bitmap_images::Sampler;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::{clamped_unit, cross, dot, minus};
use blam_tags::bitmap::SamplerKind;

pub mod rules;
pub use rules::*;
pub mod property;
pub use property::*;
pub mod seeds;
pub use seeds::*;
pub mod shader;
pub use shader::*;
pub mod look;
pub use look::*;
pub mod emitter;
pub use emitter::*;
pub mod movement;
pub mod global_force;
pub mod collision_heap;
pub use movement::*;
pub mod system;
pub use system::*;
pub mod sim;
pub use sim::*;
pub mod vertices;
pub use vertices::*;
pub mod live;
pub use live::*;
pub mod emitter_terms_halo4;
pub mod particle_definitions_halo4;

/// Where particles land: the grid, or under the object if that hangs below
/// it. It depends on the mesh alone, so it is found when the mesh uploads.
pub fn particle_ground(preview: &crate::models::models::LoadedRenderModel) -> f32 {
    preview.vertices.iter().map(|vertex| vertex.position[2]).fold(0.0, f32::min)
}

#[cfg(test)]
mod particle_ground_tests {
    use super::particle_ground;
    use crate::models::models::{LoadedRenderModel, RenderModelVertex};

    /// Particles land on the grid, or under the object where it hangs below.
    #[test]
    fn particles_land_on_the_grid_or_under_the_object() {
        let vertex = |z: f32| RenderModelVertex { position: [0.0, 0.0, z], ..Default::default() };
        let mut preview = LoadedRenderModel { vertices: vec![vertex(1.0), vertex(3.0)], ..Default::default() };
        assert_eq!(particle_ground(&preview), 0.0);
        preview.vertices.push(vertex(-2.5));
        assert_eq!(particle_ground(&preview), -2.5);
    }
}
