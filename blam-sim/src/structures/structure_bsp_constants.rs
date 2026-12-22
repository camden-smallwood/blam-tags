//! Index types for a structure BSP's clusters (Ares
//! `structures/structure_bsp_constants.h`).

use crate::scenario::scenario_constants::BspIndex;

/// A cluster of one of the level's BSPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClusterReference {
    pub bsp: BspIndex,
    pub cluster: u16,
}
