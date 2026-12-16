//! Ares `render/`: the scene and its stages (`render_scene`, `render_stages`), objects, meshes, structure, sky, water, transparents, lights, lightmap shadows, lens flares, patchy fog, occlusion, visibility, debug lines, post-processing, colour grading, depth of field, camera FX (GPU half), the chocolate mountain, and `views/`. Per-game variants take the suffix rule (unsuffixed = Halo 3 base, `_reach`, `_halo4`, `_halo1`, `_halo2`, `_dx9`, `_gen3`).

pub mod render_holograms_halo4;
pub mod render_lens_flares_halo4;
pub mod lighting_interface_halo4;
pub mod render_light_cones_halo4;
pub mod render_lights_halo4;
pub mod render_lightmap_shadows_halo4;
pub mod render_objects_halo4;
pub mod color_grading_halo4;
pub mod render_patchy_fog_halo4;
pub mod render_structure_halo4;
pub mod render_water_h2a;
pub mod render_water_halo4;
pub mod screen_postprocess_halo4;
pub mod views;
