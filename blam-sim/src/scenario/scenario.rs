//! The scenario model: the scenario tag read through its generated type, with
//! its resource tags or child scenarios merged in, and every placement in one
//! list (Ares `scenario/scenario.cpp`).
//!
//! Per family: resource merge for Halo 2, Halo 3, ODST and Reach (the
//! resource wins; inline blocks count only where the reference is NONE);
//! child append for Halo CE and Halo 4. Placement flags are read by option
//! name. Owned by package E-A.

use blam_tags::game::GameId;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealRgbColor};

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily};
use crate::scenario::scenario_sky::ScenarioSky;
use crate::tag_files::{TagLoadError, TagProvider, TagRef};

/// A scenario with its resources merged: everything a level load needs from
/// the scenario tag, owned and `Send`.
#[derive(Debug, Clone)]
pub struct ScenarioModel {
    pub game: GameId,
    pub family: LevelFamily,
    /// The scenario's tag path.
    pub path: String,
    /// Path, lightmap reference, default sky, cubemap bitmaps, wind, default
    /// instance fade.
    pub bsps: Vec<ScenarioBsp>,
    /// Name, BSP mask, PVS index, flags (by option name).
    pub zone_sets: Vec<ZoneSet>,
    /// Checksums, version, audio arrays, attached and visible sky, portal to
    /// device map.
    pub zone_set_pvs: Vec<ZoneSetPvs>,
    pub skies: Vec<ScenarioSky>,
    /// One list, tagged by [`ObjectType`]; palettes resolved to [`TagRef`].
    pub placements: Vec<Placement>,
    pub object_names: Vec<ObjectName>,
    pub device_groups: Vec<DeviceGroup>,
    pub decals: Vec<ScenarioDecal>,
    pub decorators: Vec<DecoratorSet>,
    pub light_volumes: Vec<LightPlacement>,
    pub cubemaps: Vec<ScenarioCubemap>,
    pub cluster_data: Vec<ScenarioClusterData>,
    pub atmosphere_palette: Vec<TagRef>,
    pub camera_fx_palette: Vec<TagRef>,
    pub weather_palette: Vec<TagRef>,
    /// `audio_cluster*` naming, for PVS repair.
    pub cutscene_flags: Vec<CutsceneFlag>,
    pub structure_seams: Option<TagRef>,
    pub lightmap: Option<TagRef>,
    pub global_lighting: Option<TagRef>,
    /// What came from which resource or child scenario.
    pub merges: MergeLog,
}

/// One of the scenario's structure BSPs. Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ScenarioBsp {
    pub structure: Option<TagRef>,
    pub lightmap: Option<TagRef>,
}

/// One zone set. Fields beyond these: E-A.
#[derive(Debug, Clone, Default)]
pub struct ZoneSet {
    pub name: String,
    pub bsps: BspMask,
    pub pvs_index: Option<u16>,
}

/// One zone set's stored PVS. Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ZoneSetPvs {}

/// A placed object of any type.
#[derive(Debug, Clone)]
pub struct Placement {
    pub kind: ObjectType,
    pub definition: Option<TagRef>,
    pub name: Option<u16>,
    pub position: RealPoint3d,
    pub rotation: RealEulerAngles3d,
    pub scale: f32,
    pub flags: PlacementFlags,
    pub stored_can_attach: BspMask,
    pub manual_bsps: BspMask,
    pub origin_bsp: Option<BspIndex>,
    pub unique_id: u32,
    pub source: PlacementSource,
    pub editor_folder: Option<u16>,
    pub parent: Option<ParentRef>,
    pub variant: Option<String>,
    pub change_colors: Option<[RealRgbColor; 4]>,
    pub device: Option<DeviceData>,
    pub multiplayer: Option<MultiplayerData>,
}

/// A placement's flags, read by option name (Halo 3 files carry 12 options
/// where the binaries test 9 bits). Fields beyond these: E-A.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacementFlags {
    pub not_automatically: bool,
    pub startup: bool,
    pub never_placed: bool,
    pub pvs_bound: bool,
    pub dead: bool,
}

/// Where a placement was read from. Variants: E-A.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PlacementSource {
    #[default]
    Scenario,
}

/// A placement's parent object. Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ParentRef {}

/// A device placement's power, position and group. Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct DeviceData {}

/// A placement's multiplayer properties. Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct MultiplayerData {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ObjectName {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct DeviceGroup {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ScenarioDecal {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct DecoratorSet {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct LightPlacement {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ScenarioCubemap {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct ScenarioClusterData {}

/// Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct CutsceneFlag {}

/// What a load merged from where. Fields: E-A.
#[derive(Debug, Clone, Default)]
pub struct MergeLog {}

/// Why a scenario couldn't be read. Variants beyond these: E-A.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScenarioError {
    /// A game with no level family.
    UnsupportedGame(GameId),
    /// The scenario or a tag it needs couldn't be read.
    Tag(TagLoadError),
}

impl From<TagLoadError> for ScenarioError {
    fn from(e: TagLoadError) -> Self {
        ScenarioError::Tag(e)
    }
}

/// The scenario at `path`, with its resource tags or child scenarios merged.
pub fn scenario_load(p: &mut dyn TagProvider, path: &str) -> Result<ScenarioModel, ScenarioError> {
    let _ = (p, path);
    todo!("E-A")
}
