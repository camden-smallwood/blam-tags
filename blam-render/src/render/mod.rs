//! Ares `render/`: the scene and its stages (`render_scene`, `render_stages`), objects, meshes, structure, sky, water, transparents, lights, lightmap shadows, lens flares, patchy fog, occlusion, visibility, debug lines, post-processing, colour grading, depth of field, camera FX (GPU half), the chocolate mountain, and `views/`. Per-game variants take the suffix rule (unsuffixed = Halo 3 base, `_reach`, `_halo4`, `_halo1`, `_halo2`, `_dx9`, `_gen3`).
pub mod render_halo2;
pub mod render_lens_flares_halo2;
pub mod render_lightmap_shadows_halo2;
pub mod render_lights_halo2;
pub mod render_patchy_fog_halo2;
pub mod render_structure_halo2;
pub mod render_sun_glow_halo2;
pub mod render_transparents_halo2;
pub mod render_water_halo2;
pub mod render_weather_halo2;
pub mod screen_postprocess_halo2;
pub mod views;
