//! Ares `render/`: the scene and its stages (`render_scene`, `render_stages`), objects, meshes, structure, sky, water, transparents, lights, lightmap shadows, lens flares, patchy fog, occlusion, visibility, debug lines, post-processing, colour grading, depth of field, camera FX (GPU half), the chocolate mountain, and `views/`. Per-game variants take the suffix rule (unsuffixed = Halo 3 base, `_reach`, `_halo4`, `_halo1`, `_halo2`, `_dx9`, `_gen3`).
//!
//! Frames as data: stages that select drawables by tag and pass
//! (`render_stages`), and the executor that runs them (`render`);
//! `render_plain` is the frame that needs no game shader.

pub mod camera_fx_settings;
pub mod color_grading_halo4;
pub mod lighting_interface;
pub mod lighting_interface_halo4;
pub mod lighting_interface_reach;
pub mod old_render_debug;
#[allow(clippy::module_inception)]
pub mod render;
pub mod render_debug;
pub mod render_debug_commands;
pub mod render_debug_label_occlusion;
pub mod render_debug_structure;
pub mod render_distortions;
pub mod render_fog_halo1;
pub mod render_halo1;
pub mod render_halo2;
pub mod render_holograms_halo4;
pub mod render_instance;
pub mod render_layer_filter;
pub mod render_lens_flares;
pub mod render_lens_flares_halo1;
pub mod render_lens_flares_halo2;
pub mod render_lens_flares_halo4;
pub mod render_lens_flares_reach;
pub mod render_light_cones_halo4;
pub mod render_light_suppression_halo2;
pub mod render_lightmap_shadows;
pub mod render_lightmap_shadows_dx9;
pub mod render_lightmap_shadows_halo1;
pub mod render_lightmap_shadows_halo2;
pub mod render_lightmap_shadows_halo4;
pub mod render_lightmap_shadows_reach;
pub mod render_lights;
pub mod render_lights_halo1;
pub mod render_lights_halo2;
pub mod render_lights_halo4;
pub mod render_lights_reach;
pub mod render_mesh;
pub mod render_objects;
pub mod render_objects_dx9;
pub mod render_objects_halo1;
pub mod render_objects_halo4;
pub mod render_objects_reach;
pub mod render_patchy_fog;
pub mod render_patchy_fog_halo2;
pub mod render_patchy_fog_halo4;
pub mod render_patchy_fog_reach;
pub mod render_picking;
pub mod render_picking_placements;
pub mod render_plain;
pub mod render_plain_object;
pub mod render_planar_fog_reach;
pub mod render_scene;
pub mod render_scene_followers;
pub mod render_scene_patch;
pub mod render_sky;
pub mod render_sort;
pub mod render_sprite_dx9;
pub mod render_stages;
pub mod render_structure;
pub mod render_structure_halo1;
pub mod render_structure_halo2;
pub mod render_structure_halo4;
pub mod render_structure_reach;
pub mod render_sun_glow_halo1;
pub mod render_sun_glow_halo2;
pub mod render_transparents;
pub mod render_transparents_halo1;
pub mod render_transparents_halo2;
pub mod render_visibility;
pub mod render_visibility_publish;
pub mod render_visibility_reach;
pub mod render_water;
pub mod render_water_h2a;
pub mod render_water_halo2;
pub mod render_water_halo4;
pub mod render_water_reach;
pub mod render_weather_halo2;
pub mod screen_postprocess;
pub mod screen_postprocess_halo2;
pub mod screen_postprocess_halo4;
pub mod screen_postprocess_reach;
pub mod views;
pub mod vision_mode_odst;

pub use render::{FrameStats, run_frame};
pub use render_stages::{
    ClearValues, DrawOrder, FrameDesc, PassFilter, Select, StageDesc, StageKind, StageView, TargetDesc, TargetRef, TargetSet,
};
