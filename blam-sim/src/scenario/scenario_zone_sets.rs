//! Zone sets: Sapien's postprocess and its initial selection (Ares
//! `scenario/scenario_zone_sets.cpp`). Halo CE and Halo 2 have no zone sets:
//! BSP 0. Owned by package E-A.

use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::{BspIndex, BspMask, ZoneSetIndex};

/// Whose zone-set postprocess to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneSetMode {
    /// Sapien's, on an editor load.
    Editor,
    /// The cache build's.
    Cache,
}

/// What a level shows: a zone set's BSPs, or one BSP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BspSelection {
    ZoneSet(ZoneSetIndex),
    SingleBsp(BspIndex),
}

/// The zone-set postprocess for `mode`: a scenario with no valid set gets one
/// set per BSP.
pub fn scenario_postprocess_zone_sets(m: &mut ScenarioModel, mode: ZoneSetMode) {
    let _ = (m, mode);
    todo!("E-A")
}

/// What Sapien selects on open: zone set 0; Halo CE and Halo 2, BSP 0.
pub fn sapien_initial_selection(m: &ScenarioModel) -> BspSelection {
    let _ = m;
    todo!("E-A")
}

/// The BSPs a selection makes active.
pub fn active_bsps(m: &ScenarioModel, s: BspSelection) -> BspMask {
    let _ = (m, s);
    todo!("E-A")
}
