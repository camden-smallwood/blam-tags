//! Decorators: the games' bake of a scenario's decorator placements into
//! each BSP's groups and instance buffers, lit in place (Ares `decorators/`,
//! MCC `tool.exe`).

pub mod decorator_rules;
pub mod decorator_bake;
pub mod decorator_light;
pub mod decorators_halo2;
pub mod decorator_tag_definitions;
pub mod decorator_tag_definitions_halo2;
pub mod decorator_placement;
pub mod decorator_placement_reach;
pub mod decorator_set_model;
pub mod decorator_set_patch;
pub mod decorator_lod_reach;
pub mod decorator_draw;
pub mod decorator_draw_halo4;
