//! Ares `render/`: the scene and its stages (`render_scene`, `render_stages`), objects, meshes, structure, sky, water, transparents, lights, lightmap shadows, lens flares, patchy fog, occlusion, visibility, debug lines, post-processing, colour grading, depth of field, camera FX (GPU half), the chocolate mountain, and `views/`. Per-game variants take the suffix rule (unsuffixed = Halo 3 base, `_reach`, `_halo4`, `_halo1`, `_halo2`, `_dx9`, `_gen3`).

pub mod camera_fx_settings;
pub mod lighting_interface;
pub mod render;
pub mod render_lens_flares;
pub mod render_lightmap_shadows;
pub mod render_lights;
pub mod render_lights_reach;
pub mod render_objects;
pub mod render_patchy_fog;
pub mod render_sky;
pub mod render_transparents;
pub mod render_water;
pub mod screen_postprocess;
pub mod views;
pub mod vision_mode_odst;
