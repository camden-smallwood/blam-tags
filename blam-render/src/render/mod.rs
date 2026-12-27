//! Ares `render/`: a loaded world and its rows (`render_world`,
//! `render_instance`), objects, meshes, structure, sky, water, transparents,
//! lights, shadows, lens flares, patchy fog, visibility, debug lines, the end of
//! the picture, and `views/`. A file without a suffix serves every game or Halo
//! 3; what only one game needs has `_halo1`, `_halo2`, `_halo4`, `_reach`,
//! `_odst`, `_h2a` or `_dx9` (Halo CE and Halo 2) at the end.
//!
//! Frames are data: a game's frame (`render_game_frame`) lists stages that
//! select instances by tag and pass (`render_stages`), and the executor turns
//! the list into passes and draws (`render`). `render_plain` is the look that
//! needs no game shader.

pub mod camera_fx_settings;
pub mod color_grading_halo4;
pub mod lighting_interface_reach;
pub mod old_render_debug;
pub mod picture_rules;
#[allow(clippy::module_inception)]
pub mod render;
pub mod render_debug;
pub mod render_debug_commands;
pub mod render_debug_label_occlusion;
pub mod render_debug_structure;
pub mod render_distortions;
mod render_facial;
pub mod render_flares;
pub mod render_fog_halo1;
pub mod render_frame_graph;
pub mod render_frame_ids;
pub mod render_frame_slots;
pub mod render_game_frame;
pub mod render_holograms_halo4;
pub mod render_instance;
pub mod render_layer_filter;
pub mod render_lens_flares;
pub mod render_lens_flares_halo1;
pub mod render_lens_flares_halo2;
pub mod render_lens_flares_halo4;
pub mod render_light_cones_halo4;
pub mod render_light_patterns;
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
pub mod render_lights_screen;
pub mod render_mesh;
pub mod render_object_imposters;
pub mod render_object_layer;
pub mod render_object_model;
pub mod render_objects_halo1;
pub mod render_objects_halo2;
pub mod render_objects_halo3;
pub mod render_objects_halo4;
pub mod render_objects_reach;
pub mod render_patchy_fog;
pub mod render_patchy_fog_halo2;
pub mod render_patchy_fog_halo4;
pub mod render_patchy_fog_reach;
pub mod render_picking;
pub mod render_picking_placements;
pub mod render_plain;
pub mod render_plan;
pub mod render_planar_fog_reach;
pub mod render_prepare;
pub mod render_quad_batches;
pub mod render_receivers;
pub mod render_record;
pub mod render_rules;
pub mod render_scene;
pub mod render_scene_patch;
pub mod render_scene_sink;
pub mod render_scope_screen;
pub mod render_screen_stages;
pub mod render_shadow_pass;
pub mod render_shields;
pub mod render_sky;
pub mod render_sort;
pub(crate) mod render_speartest;
pub mod render_ssao;
pub mod render_ssao_reach;
pub mod render_stages;
pub mod render_structure;
pub mod render_structure_halo1;
pub mod render_structure_halo2;
pub mod render_structure_halo3;
pub mod render_structure_halo4;
pub mod render_structure_reach;
pub mod render_studio;
pub mod render_sun_glow;
pub mod render_surface_library;
pub mod render_target_pool;
pub mod render_transparents;
pub mod render_transparents_halo1;
pub mod render_view_features;
pub mod render_visibility;
pub mod render_visibility_reach;
pub mod render_volume_meshes;
pub mod render_water;
pub mod render_water_h2a;
pub mod render_water_halo2;
pub mod render_water_halo4;
pub mod render_water_reach;
pub mod render_weather_halo2;
pub mod render_world;
pub mod screen_bloom;
pub mod screen_fxaa;
pub mod screen_motion_blur;
pub mod screen_picture_end;
pub mod screen_postprocess;
pub(crate) mod studio_camouflage;
pub(crate) mod screen_postprocess_halo1;
pub mod screen_postprocess_halo2;
pub(crate) mod screen_effects_halo2;
pub mod screen_postprocess_halo4;
pub mod screen_postprocess_reach;
pub mod shadow_rules;
pub mod views;
pub mod vision_mode_odst;

#[cfg(test)]
mod render_frame_tests;
#[cfg(test)]
mod render_plan_tests;

pub use render::FrameStats;
pub use render_stages::{
    ClearValues, DrawOrder, FrameDesc, PassFilter, Select, StageDesc, StageKind, StageView, TargetDesc, TargetRef, TargetSet,
};
