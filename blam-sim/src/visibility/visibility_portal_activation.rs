//! Which portals are open: door portals from the zone set's `portal=>device
//! mapping` (Halo 3, ODST) or the nearest door machine (Halo 2, Reach,
//! Halo 4) (Ares `visibility/visibility_portal_activation.cpp`). Owned by
//! package E-D.

use crate::visibility::visibility_collection::PortalGraph;

/// One bit per portal of the graph: set where open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PortalActivity(pub Vec<u32>);

/// A door machine's bounding sphere, for the nearest-door rule. Fields: E-D.
#[derive(Debug, Clone, Default)]
pub struct MachineSphere {}

/// The portals one door closes. Fields: E-D.
#[derive(Debug, Clone, Default)]
pub struct DoorPortals {}

impl PortalActivity {
    /// Every portal open.
    pub fn all_open(g: &PortalGraph) -> Self {
        let _ = g;
        todo!("E-D")
    }

    /// Door portals open as their devices' positions (`position` of a device
    /// id) leave them.
    pub fn from_devices(g: &PortalGraph, position: &dyn Fn(u32) -> f32, machines: &[MachineSphere]) -> Self {
        let _ = (g, position, machines);
        todo!("E-D")
    }
}
