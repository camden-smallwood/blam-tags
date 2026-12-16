//! Ares `render/`: the scene and its stages (`render_scene`, `render_stages`), objects, meshes, structure, sky, water, transparents, lights, lightmap shadows, lens flares, patchy fog, occlusion, visibility, debug lines, post-processing, colour grading, depth of field, camera FX (GPU half), the chocolate mountain, and `views/`. Per-game variants take the suffix rule (unsuffixed = Halo 3 base, `_reach`, `_halo4`, `_halo1`, `_halo2`, `_dx9`, `_gen3`).

pub mod render_distortions;
pub mod render_lens_flares;
pub mod render_lightmap_shadows_dx9;
pub mod render_objects_dx9;
pub mod render_transparents;
pub mod views;
