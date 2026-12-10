//! The stored PVS: the stale-PVS test and the audio-cluster and attached-sky
//! repair (Ares `scenario/scenario_pvs.cpp`). Halo 3 and ODST follow tool's
//! rule (`0x140991EF0`); Reach checks version 11. Owned by package E-D.

use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::ZoneSetIndex;
use crate::visibility::visibility_collection::PortalGraph;

/// A zone set's PVS arrays as stored, or rebuilt where stale. Fields: E-D.
#[derive(Debug, Clone, Default)]
pub struct RepairedPvs {}

/// Zone set `zs`'s audio arrays and attached skies, rebuilt from the portal
/// graph where the stored ones are stale.
pub fn scenario_zone_set_pvs_repair(m: &ScenarioModel, zs: ZoneSetIndex, g: &PortalGraph) -> RepairedPvs {
    let _ = (m, zs, g);
    todo!("E-D")
}
