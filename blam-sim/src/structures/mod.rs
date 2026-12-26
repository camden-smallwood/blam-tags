//! Structure BSPs: clusters, instances, materials and leaves; seams between
//! BSPs; clusters near a sphere (Ares `structures/`).
//!
//! Halo CE and Halo 2 structure decodes sit beside the generic one with a
//! game suffix.

pub mod cluster_partitions;
pub mod effect_decals_reach;
pub mod instance_collector;
pub mod structure_bsp_constants;
pub mod structure_cluster_palettes;
pub mod structure_instance_groups_halo4;
pub mod structure_lighting_info_reach;
pub mod structure_parts;
pub mod structure_prefabs_halo4;
pub mod structure_runtime_decals;
pub mod structure_runtime_decals_reach;
pub mod structure_seams;
pub mod structure_super_nodes_reach;
// Ares names the file after its folder (`structures/structures.cpp`).
#[allow(clippy::module_inception)]
pub mod structures;
pub mod structures_halo1;
pub mod structures_halo2;
pub mod structure_runtime_decals_halo2;
pub mod structure_detail_objects_halo1;
pub mod structure_runtime_decals_halo1;
pub mod structure_lighting_info_halo4;
pub mod structure_instance_imposters_reach;
pub mod structure_instance_group_visibility_reach;
pub mod detail_object_definitions_halo1;
pub mod detail_object_tool_handler_halo1;
pub mod structure_runtime_decals_halo4;
