//! What the camera sees: a BSP's portals and the graph that joins them,
//! projections and volumes, the per-frame portal walk, door portals, and the
//! collection that ties them together (Ares `visibility/`).
//!
//! Halo CE's walk sits beside the generic one with a game suffix.

pub mod structure_visibility;
pub mod visibility_collection;
pub mod visibility_doors_level;
pub mod visibility_portal_activation;
pub mod visibility_portal_traversal;
pub mod visibility_portal_traversal_halo1;
pub mod visibility_projections_and_volumes;
