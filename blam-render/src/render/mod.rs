//! Ares `render/`: the scene and its stages (`render_scene`, `render_stages`), objects, meshes, structure, sky, water, transparents, lights, lightmap shadows, lens flares, patchy fog, occlusion, visibility, debug lines, post-processing, colour grading, depth of field, camera FX (GPU half), the chocolate mountain, and `views/`. Per-game variants take the suffix rule (unsuffixed = Halo 3 base, `_reach`, `_halo4`, `_halo1`, `_halo2`, `_dx9`, `_gen3`).

#[allow(clippy::module_inception)]
pub mod render;
pub mod old_render_debug;
pub mod render_debug_commands;
pub mod render_debug_label_occlusion;
pub mod render_debug_structure;
pub mod render_layer_filter;
pub mod render_objects;
pub mod render_picking;
pub mod render_picking_placements;
pub mod render_scene_patch;
pub mod render_structure;
pub mod render_visibility;
pub mod screen_postprocess;
pub mod views;
