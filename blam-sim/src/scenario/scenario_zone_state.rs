//! The loaded level: the active zone set's BSPs read and assembled, with
//! collision, the portal graph and the objects created (Ares
//! `scenario/scenario_zone_state.cpp`). Package E-A, stage 2.

use crate::geometry::geometry_definitions::LevelGeometry;
use crate::objects::object_placement::{CreatedObject, CreationOptions};
use crate::physics::collisions::LevelCollision;
use crate::scenario::scenario::{ScenarioError, ScenarioModel};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_lightmap::LightmapBsp;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::structures::structures::{StructureBspModel, StructureError};
use crate::tag_files::TagProvider;
use crate::visibility::visibility_collection::PortalGraph;

/// A level ready to draw and query, owned and `Send`.
#[derive(Debug)]
pub struct Level {
    pub scenario: ScenarioModel,
    pub active: BspMask,
    pub bsps: Vec<LoadedBsp>,
    pub collision: LevelCollision,
    pub portals: PortalGraph,
    pub objects: Vec<CreatedObject>,
}

/// One active BSP.
#[derive(Debug)]
pub struct LoadedBsp {
    pub index: BspIndex,
    pub structure: StructureBspModel,
    pub geometry: LevelGeometry,
    pub lightmap: Option<LightmapBsp>,
}

/// Why a level couldn't be loaded. Variants beyond these: E-A.
#[derive(Debug, Clone)]
pub enum LevelError {
    Scenario(ScenarioError),
    Structure(StructureError),
}

// A level is built on a worker and handed back.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<Level>();
};

/// The level of `scenario` for `sel` (Sapien's initial selection when
/// `None`), each tag read once and dropped.
pub fn level_load(p: &mut dyn TagProvider, scenario: &str, sel: Option<BspSelection>, o: &CreationOptions) -> Result<Level, LevelError> {
    let _ = (p, scenario, sel, o);
    todo!("E-A stage 2")
}
