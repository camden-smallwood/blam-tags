//! The scenario and the level it loads: the scenario tag with its resource
//! and child merges, zone sets, skies, PVS repair and lightmap records, and
//! the active zone set's BSPs assembled into a [`scenario_zone_state::Level`]
//! (Ares `scenario/`).
//!
//! Files without an Ares counterpart (Halo CE, Halo 4) sit beside the generic
//! one with a game suffix.

// Ares names the file after its folder (`scenario/scenario.cpp`).
#[allow(clippy::module_inception)]
pub mod scenario;
pub mod scenario_children_halo1;
pub mod scenario_children_halo4;
pub mod scenario_constants;
pub mod scenario_level_assembly;
pub mod scenario_level_assembly_odst;
pub mod scenario_level_assembly_reach;
pub mod scenario_lightmap;
pub mod scenario_lightmap_reach;
pub mod scenario_object_names;
pub mod scenario_pvs;
pub mod scenario_pvs_generate;
pub mod scenario_resources;
pub mod scenario_sky;
pub mod scenario_zone_sets;
pub mod scenario_subjects;
pub mod scenario_edit;
pub mod scenario_ai_shapes;
pub mod scenario_pathfinding_view;
pub mod scenario_zone_state;
pub mod structure_meta_halo4;
pub mod scenario_fog_halo2;
pub mod scenario_level_assembly_halo2;
pub mod scenario_structure_objects_halo2;
pub mod scenario_level_assembly_halo1;
pub mod scenario_level_assembly_halo4;
pub mod scenario_lightmap_halo4;
pub mod wind_definitions;
pub mod wind_halo2;
pub mod scenario_edit_sync;
pub mod scenario_level_digest;
pub mod scenario_lights;
pub mod wind_halo4;
