//! Object type definitions and their part chains, the object datum, functions, attachments and widgets (Ares `objects/`).

pub mod object_placement;
pub mod object_types;
#[cfg(test)]
mod object_placement_riverworld_tests;
pub mod object_definitions;
pub mod object_change_colors;
pub mod object_rest_pose;
#[allow(clippy::module_inception)]
pub mod objects;
pub mod objects_reach;
pub mod damage_reach;
pub mod object_placement_halo2;
pub mod objects_halo2;
pub mod objects_halo4;
pub mod object_definitions_reach;
pub mod object_change_colors_halo2;
pub mod object_attachments_halo1;
pub mod object_attachments_halo2;
pub mod object_rest_pose_halo2;
pub mod object_lod_halo4;
pub mod object_markers;
pub mod object_attachments;
pub mod object_attachments_reach;
pub mod object_attachments_halo4;
pub mod object_functions;
pub mod function_exports_halo2;
pub mod light_definitions;
pub mod lights;
pub mod object_lights_reach;
pub mod object_lights_halo4;
pub mod object_lights_halo3;
pub mod attachment_markers_halo2;
pub mod antennas;
pub mod lights_halo2;
pub mod cloth;
pub mod object_markers_halo1;
pub mod widgets_halo1;
pub mod lights_halo1;
pub mod flags_halo1;
pub mod objects_halo1;
pub mod object_definitions_halo1;
pub mod object_features;
pub mod object_features_gen3;
pub mod object_features_halo1;
pub mod object_features_halo2;
pub mod object_features_reach;
pub mod object_features_halo4;
