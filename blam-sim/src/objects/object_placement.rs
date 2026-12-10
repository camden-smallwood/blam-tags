//! Objects created from the scenario's placements as Sapien creates them:
//! creation rules, BSP membership, devices at rest (Ares
//! `objects/object_placement.cpp`). Owned by package E-A.
//!
//! `not automatically` placements only under the option; the BSP test
//! bypassed for `startup` placements and those whose parent exists; palette
//! NONE skipped; no multiplayer filter in the editor path; Halo CE creates
//! every placement with a valid palette entry.

use crate::physics::collisions::BspPointQuery;
use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::BspMask;

/// A placement's object type. Variants beyond these: E-A.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectType {
    Biped,
    Vehicle,
    Weapon,
    Equipment,
    Scenery,
    Machine,
    Control,
    Terminal,
    SoundScenery,
    Crate,
    Creature,
    Giant,
    EffectScenery,
}

/// Which game mode's placements to create. Fields: E-A.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GameModeFilter {}

/// Sapien's creation options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreationOptions {
    /// Sapien's checkbox; off by default.
    pub not_automatically: bool,
    /// No game-mode filter in the editor path unless asked.
    pub game_mode: Option<GameModeFilter>,
}

/// An object created from a placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreatedObject {
    /// The placement's index in [`ScenarioModel::placements`].
    pub placement: u32,
    pub bsps: BspMask,
    /// A device's position at rest.
    pub device_position: Option<f32>,
}

/// The objects Sapien creates for the active BSPs.
pub fn objects_create_from_scenario(m: &ScenarioModel, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery) -> Vec<CreatedObject> {
    let _ = (m, active, o, q);
    todo!("E-A")
}
