//! Character physics, vehicle physics and collision queries, over a physics
//! backend still to be chosen (Ares `physics/`). The level's BSP queries are
//! here: 3D and 2D BSPs, collision BSPs, instanced geometry, and the level's
//! queries over all of them.

pub mod bsp2d;
pub mod bsp3d;
pub mod collision_bsp;
pub mod collision_instanced_geometry;
pub mod collisions;
pub mod havok_broadphase_halo3;
pub mod havok_environment_halo4;
pub mod havok_tagfile;
pub mod water_physics;
pub mod water_physics_reach;
pub mod water_physics_h2a;
pub mod point_physics;
pub mod collision_models;
pub mod collision_models_halo1;
