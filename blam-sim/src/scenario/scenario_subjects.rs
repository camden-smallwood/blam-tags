//! The scenario's subjects: every block an editor shows, selects and draws in
//! the world (placements, markers, volumes, AI points, probes), one
//! declarative row per block per game, and a reader that fills the rows from
//! a loaded scenario. No Ares counterpart: this is the table Sapien's
//! hierarchy, selection and overlays all walk, kept in one place so nothing
//! else spells a block name.
//!
//! Every row names its block and fields by their schema names, resolved
//! through the tag's own layout at read time (and checked against each game's
//! definitions by the tests): nothing is read by offset, and an option is
//! tested by its name (`sector`). A path is the tag API's grammar
//! ([`TagStruct::field_path`]): `/` steps into a struct or block.
//!
//! Placement rows use the blocks and palettes `read_placements` uses
//! (`scenario.rs`, `BlockNames::SCENARIO` / `RESOURCE`); the kit test proves
//! the merged counts equal `scenario_load`'s per object type and source.
//!
//! Merges follow the engine as `scenario_load` does:
//!
//! - Halo 4 appends its child scenarios
//!   ([`crate::scenario::scenario_children_halo4`]). Halo CE's are not merged:
//!   Sapien's scenario postprocess never merges them
//!   ([`crate::scenario::scenario_children_halo1`]).
//! - Halo 2, Halo 3, ODST and Reach take a block from its resource tag when
//!   that tag loaded, else the inline block
//!   ([`crate::scenario::scenario_resources`]); per-BSP layers append.
//!
//! Halo 4's `structure_meta` placements are not read here: they come from
//! other tags (`structure_meta_merge_halo4`) and `ScenarioModel` holds them.
//!
//! What an editor selects is named here too ([`SubjectRef`]): a placement,
//! an element of a subject block, or a structure cluster, by where it is
//! stored, with the remap a block edit applies to it.

use std::fmt::Write as _;

use blam_tags::game::GameId;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealQuaternion, RealVector3d};
use blam_tags::{TagBlock, TagFieldData, TagFieldDefinition, TagFieldType, TagFile, TagStruct, TagStructDefinition, clean_field_name};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::{DecoratorLayer, MergeLog, MergeSource, Placement, PlacementSource, ScenarioError, tag_ref};
use crate::scenario::scenario_constants::BspIndex;
use blam_tags::game::GameFamily;
use crate::scenario::scenario_resources::{RESOURCE_TYPES, load_resources, resource_references};
use crate::tag_files::BackendTags;

// ---------------------------------------------------------------------------
// The table

/// Which subject a row describes. One id may have several rows (one per set
/// of games whose fields differ); a game has at most one row per id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SubjectBlockId {
    /// A placed object: the `read_placements` blocks.
    Object(ObjectType),
    /// Halo 2 to Reach `light volumes` (Halo 3 on: light objects).
    LightVolume,
    Decal,
    PlayerStartingLocation,
    /// Halo CE, Halo 2.
    NetgameFlag,
    /// Halo CE, Halo 2.
    NetgameEquipment,
    TriggerVolume,
    CutsceneFlag,
    CutsceneCameraPoint,
    Comment,
    /// Halo CE `encounters/squads/starting locations`.
    EncounterSquadStartingLocation,
    /// Halo CE `encounters/squads/move positions`.
    EncounterSquadMovePosition,
    /// Halo CE `encounters/firing positions`.
    EncounterFiringPosition,
    /// Halo CE `encounters/player starting locations`.
    EncounterPlayerStartingLocation,
    /// Halo CE `command lists/points`.
    CommandListPoint,
    /// Halo 2 `squads/starting locations`, Halo 3 `squads/fire-teams/starting
    /// locations`.
    SquadStartingLocation,
    /// ODST on.
    SquadSpawnPoint,
    /// ODST on.
    SquadSpawnFormation,
    /// Halo 2 on: `zones/firing positions`.
    FiringPosition,
    /// Halo 2 on: `scripting data/point sets/points`.
    ScriptPoint,
    /// Halo 2, Halo 3, ODST.
    StaticRespawnZone,
    /// Halo 2, Halo 3, ODST.
    StaticInitialSpawnZone,
    FlockSource,
    /// Halo 2, Halo 3, ODST.
    FlockSink,
    /// Reach, Halo 4.
    FlockDestination,
    /// Halo 3 on.
    Cubemap,
    /// Halo 3 on.
    Airprobe,
    /// Halo 3 on: `decorators/sets/placements`.
    DecoratorPlacement,
    /// Halo 3, ODST.
    AcousticSpace,
    /// Reach, Halo 4.
    NamedLocationVolume,
    /// Reach, Halo 4.
    AcousticSector,
    /// Reach, Halo 4.
    AtmosphereDumpling,
    /// Reach, Halo 4.
    WeatherDumpling,
}

/// What kind of thing a row's elements are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubjectKind {
    Placement(ObjectType),
    LightVolume,
    Decal,
    /// A marker with a position (and maybe a facing).
    Point,
    /// A named flag (cutscene flags, netgame flags).
    Flag,
    Camera,
    Volume,
    Ai,
    Comment,
    /// Cubemaps, airprobes.
    Probe,
    Decorator,
}

/// How a row's orientation is stored. Paths are in the element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    None,
    /// One `angle`: yaw.
    Yaw(&'static str),
    /// Two `angle` fields.
    YawPitch { yaw: &'static str, pitch: &'static str },
    Euler2d(&'static str),
    Euler3d(&'static str),
    Quaternion(&'static str),
    /// A forward vector (up is the world's).
    Forward(&'static str),
    ForwardUp { forward: &'static str, up: &'static str },
    /// Halo CE / Halo 2 decals: two `char_integer` fields, read raw.
    DecalYawPitch { yaw: &'static str, pitch: &'static str },
    /// Halo CE trigger volumes: from the parameter array.
    Halo1TriggerVolume,
}

/// A row's shape. Paths are in the element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Point,
    /// A box from the position (a corner) along the orientation's axes.
    OrientedBox { extents: &'static str },
    /// ODST on: a box, or a sector when the `kind` enum holds `sector`.
    TriggerVolume { extents: &'static str, kind: &'static str, sector_points: &'static str, point: &'static str, z_sink: Option<&'static str> },
    Sphere { radius: &'static str },
    Cylinder { radius: &'static str, lower: &'static str, upper: &'static str },
    /// A polygon of `point` in each element of the `points` block, extruded
    /// by `height`.
    Polygon { points: &'static str, point: &'static str, height: &'static str },
    /// A camera point (its field of view is not read).
    Frustum,
    /// Halo CE trigger volumes: the element's unnamed 15-real array.
    Halo1TriggerVolume,
}

/// Where an element's name comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameField {
    /// A string or string id in the element.
    Text(&'static str),
    /// A block index into its tag's object names.
    ObjectName(&'static str),
}

/// A row's palette: the element's index field, the palette block at the tag
/// root, and the reference in a palette entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaletteFields {
    pub index: &'static str,
    pub block: &'static str,
    pub reference: &'static str,
}

/// The resource tag that owns a row's block (Halo 2, Halo 3, ODST, Reach),
/// and the names it gives the block and its palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBlock {
    pub group: &'static str,
    /// Replaces the row's first hop inside the resource.
    pub block: &'static str,
    pub palette: Option<&'static str>,
}

/// One in-scope block of one set of games.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubjectBlock {
    pub id: SubjectBlockId,
    pub games: &'static [GameId],
    pub label: &'static str,
    pub kind: SubjectKind,
    /// Block hops from the tag root, one block each, outermost first
    /// (`["squads", "spawn points"]`). A hop may step through structs.
    pub block: &'static [&'static str],
    /// The position field; `None` where the shape gives it.
    pub position: Option<&'static str>,
    pub orientation: Orientation,
    pub shape: Shape,
    pub name: Option<NameField>,
    pub palette: Option<PaletteFields>,
    pub resource: Option<ResourceBlock>,
}

/// The most hops a row has (`scripting data/point sets/points`).
pub const MAX_DEPTH: usize = 4;

impl SubjectBlock {
    pub fn depth(&self) -> usize {
        self.block.len()
    }

    /// The element's path in the scenario, one index per hop:
    /// `squads[3]/spawn points[1]`.
    pub fn element_path(&self, index: &ElementIndex) -> String {
        let mut out = String::new();
        for (hop, i) in self.block.iter().zip(index.as_slice()) {
            if !out.is_empty() {
                out.push('/');
            }
            let _ = write!(out, "{hop}[{i}]");
        }
        out
    }

    /// A field of the element: `squads[3]/spawn points[1]/position`.
    pub fn field_path(&self, index: &ElementIndex, field: &str) -> String {
        let mut out = self.element_path(index);
        let _ = write!(out, "/{field}");
        out
    }

    /// The scalar fields the row reads from an element, with the field
    /// types each may have (older layouts' types included, matched by name),
    /// and whether an older layout may lack the field (it then reads as its
    /// default: a box volume, no name).
    fn leaves(&self) -> Vec<(&'static str, &'static [TagFieldType], bool)> {
        let mut out = Vec::new();
        if let Some(p) = self.position {
            out.push((p, POINT, false));
        }
        match self.orientation {
            Orientation::None | Orientation::Halo1TriggerVolume => {}
            Orientation::Yaw(p) | Orientation::Euler2d(p) | Orientation::Euler3d(p) => out.push((p, FACING, false)),
            Orientation::YawPitch { yaw, pitch } => out.extend([(yaw, ANGLE, false), (pitch, ANGLE, false)]),
            Orientation::Quaternion(p) => out.push((p, QUATERNION, false)),
            Orientation::Forward(p) => out.push((p, VECTOR, false)),
            Orientation::ForwardUp { forward, up } => out.extend([(forward, VECTOR, false), (up, VECTOR, false)]),
            Orientation::DecalYawPitch { yaw, pitch } => out.extend([(yaw, CHAR, false), (pitch, CHAR, false)]),
        }
        match self.shape {
            Shape::Point | Shape::Frustum | Shape::Halo1TriggerVolume | Shape::Polygon { .. } => {}
            Shape::OrientedBox { extents } => out.push((extents, POINT, false)),
            // Pre-sector layouts (ODST's oldest) have no `type`, `z sink` or
            // `sector points`: every volume is a box.
            Shape::TriggerVolume { extents, kind, z_sink, .. } => {
                out.extend([(extents, POINT, false), (kind, ENUM, true)]);
                if let Some(z) = z_sink {
                    out.push((z, REAL, true));
                }
            }
            Shape::Sphere { radius } => out.push((radius, REAL, false)),
            Shape::Cylinder { radius, lower, upper } => out.extend([(radius, REAL, false), (lower, REAL, false), (upper, REAL, false)]),
        }
        if let Shape::Polygon { height, .. } = self.shape {
            out.push((height, REAL, false));
        }
        match self.name {
            // Older layouts may predate an element's name (Reach flocks).
            Some(NameField::Text(p)) => out.push((p, TEXT, true)),
            Some(NameField::ObjectName(p)) => out.push((p, INDEX, false)),
            None => {}
        }
        if let Some(p) = self.palette {
            out.push((p.index, PALETTE_INDEX, false));
        }
        out
    }
}

const POINT: &[TagFieldType] = &[TagFieldType::RealPoint3d, TagFieldType::RealVector3d];
const VECTOR: &[TagFieldType] = &[TagFieldType::RealVector3d];
const ANGLE: &[TagFieldType] = &[TagFieldType::Angle];
/// A facing: one angle (yaw), or yaw and pitch, or yaw, pitch and roll.
/// Layouts differ in which they store (Halo 4's oldest cutscene flags keep
/// an euler 2d where the current layout has a 3d), so a facing row reads any.
const FACING: &[TagFieldType] = &[TagFieldType::Angle, TagFieldType::RealEulerAngles2d, TagFieldType::RealEulerAngles3d];
const QUATERNION: &[TagFieldType] = &[TagFieldType::RealQuaternion];
const CHAR: &[TagFieldType] = &[TagFieldType::CharInteger];
const REAL: &[TagFieldType] = &[TagFieldType::Real, TagFieldType::RealFraction];
const ENUM: &[TagFieldType] = &[TagFieldType::CharEnum, TagFieldType::ShortEnum, TagFieldType::LongEnum];
const TEXT: &[TagFieldType] = &[TagFieldType::String, TagFieldType::LongString, TagFieldType::StringId, TagFieldType::OldStringId];
const INDEX: &[TagFieldType] = &[TagFieldType::CharBlockIndex, TagFieldType::ShortBlockIndex, TagFieldType::LongBlockIndex];
/// A palette index: a block index, or a short integer in older layouts
/// (Halo 3 / ODST test levels' `decal palette index`).
const PALETTE_INDEX: &[TagFieldType] =
    &[TagFieldType::CharBlockIndex, TagFieldType::ShortBlockIndex, TagFieldType::LongBlockIndex, TagFieldType::ShortInteger];
const REFERENCE: &[TagFieldType] = &[TagFieldType::TagReference];

// Game sets.
const CE: &[GameId] = &[GameId::HaloCe];
const H2: &[GameId] = &[GameId::Halo2];
const H3: &[GameId] = &[GameId::Halo3];
const OD: &[GameId] = &[GameId::Halo3Odst];
const CE_H2: &[GameId] = &[GameId::HaloCe, GameId::Halo2];
const ALL: &[GameId] = &[GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const H2_ON: &[GameId] = &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const H3_ON: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const H2_H3: &[GameId] = &[GameId::Halo2, GameId::Halo3];
const H2_TO_OD: &[GameId] = &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst];
const H2_TO_R: &[GameId] = &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];
const CE_TO_R: &[GameId] = &[GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];
const OD_ON: &[GameId] = &[GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const R_ON: &[GameId] = &[GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
/// Halo 4 and H2AMP: H2AMP's scenario carries Halo 4's definitions for every
/// block here (the definitions test proves each row resolves in both).
const H4: &[GameId] = &[GameId::Halo4, GameId::Halo2Amp];

const fn resource(group: &'static str, block: &'static str, palette: Option<&'static str>) -> Option<ResourceBlock> {
    Some(ResourceBlock { group, block, palette })
}

/// A placement row: Halo CE keeps position and rotation at the element
/// root, Halo 2 on under `object data`.
const fn placement(
    kind: ObjectType,
    games: &'static [GameId],
    label: &'static str,
    block: &'static [&'static str],
    palette: &'static str,
    object_data: bool,
    resource: Option<ResourceBlock>,
) -> SubjectBlock {
    let (position, rotation) = if object_data { ("object data/position", "object data/rotation") } else { ("position", "rotation") };
    SubjectBlock {
        id: SubjectBlockId::Object(kind),
        games,
        label,
        kind: SubjectKind::Placement(kind),
        block,
        position: Some(position),
        orientation: Orientation::Euler3d(rotation),
        shape: Shape::Point,
        name: Some(NameField::ObjectName("name")),
        palette: Some(PaletteFields { index: "type", block: palette, reference: "name" }),
        resource,
    }
}

/// A row without a palette.
#[allow(clippy::too_many_arguments)]
const fn marker(
    id: SubjectBlockId,
    games: &'static [GameId],
    label: &'static str,
    kind: SubjectKind,
    block: &'static [&'static str],
    position: Option<&'static str>,
    orientation: Orientation,
    shape: Shape,
    name: Option<NameField>,
    resource: Option<ResourceBlock>,
) -> SubjectBlock {
    SubjectBlock { id, games, label, kind, block, position, orientation, shape, name, palette: None, resource }
}

use ObjectType as T;
use SubjectBlockId as Id;
use SubjectKind as K;

const NAME: Option<NameField> = Some(NameField::Text("name"));

static ROWS: &[SubjectBlock] = &[
    // --- Placements (the `read_placements` blocks and palettes) ---
    placement(T::Scenery, CE, "Scenery", &["scenery"], "scenery palette", false, None),
    placement(T::Scenery, H2_ON, "Scenery", &["scenery"], "scenery palette", true, resource("scenario_scenery_resource", "scenerys", Some("scenery palette"))),
    placement(T::Biped, CE, "Bipeds", &["bipeds"], "biped palette", false, None),
    placement(T::Biped, H2_ON, "Bipeds", &["bipeds"], "biped palette", true, resource("scenario_bipeds_resource", "bipeds", Some("biped palette"))),
    placement(T::Vehicle, CE, "Vehicles", &["vehicles"], "vehicle palette", false, None),
    placement(T::Vehicle, H2_ON, "Vehicles", &["vehicles"], "vehicle palette", true, resource("scenario_vehicles_resource", "vehicles", Some("vehicle palette"))),
    placement(T::Equipment, CE, "Equipment", &["equipment"], "equipment palette", false, None),
    placement(
        T::Equipment,
        H2_ON,
        "Equipment",
        &["equipment"],
        "equipment palette",
        true,
        resource("scenario_equipment_resource", "equipments", Some("equipment palette")),
    ),
    placement(T::Weapon, CE, "Weapons", &["weapons"], "weapon palette", false, None),
    placement(T::Weapon, H2_ON, "Weapons", &["weapons"], "weapon palette", true, resource("scenario_weapons_resource", "weapons", Some("weapon palette"))),
    placement(T::Machine, CE, "Machines", &["machines"], "machine palette", false, None),
    placement(T::Machine, H2_ON, "Machines", &["machines"], "machine palette", true, resource("scenario_devices_resource", "machines", Some("machine palette"))),
    placement(T::Control, CE, "Controls", &["controls"], "control palette", false, None),
    placement(T::Control, H2_ON, "Controls", &["controls"], "control palette", true, resource("scenario_devices_resource", "controls", Some("control palette"))),
    placement(T::Terminal, H3_ON, "Terminals", &["terminals"], "terminal palette", true, resource("scenario_devices_resource", "terminals", Some("terminal palette"))),
    placement(T::ArgDevice, OD, "Arg devices", &["arg devices"], "arg device palette", true, resource("scenario_devices_resource", "arg devices", Some("arg device palette"))),
    placement(T::SoundScenery, CE, "Sound scenery", &["sound scenery"], "sound scenery palette", false, None),
    placement(
        T::SoundScenery,
        H2_ON,
        "Sound scenery",
        &["sound scenery"],
        "sound scenery palette",
        true,
        resource("scenario_sound_scenery_resource", "sound_scenerys", Some("sound_scenery palette")),
    ),
    placement(T::Crate, H2_ON, "Crates", &["crates"], "crate palette", true, resource("scenario_scenery_resource", "crates", Some("crate palette"))),
    placement(T::Creature, H2_ON, "Creatures", &["creatures"], "creature palette", true, resource("scenario_creature_resource", "creatures", Some("creature palette"))),
    placement(T::Giant, H3_ON, "Giants", &["giants"], "giant palette", true, None),
    placement(
        T::EffectScenery,
        H3_ON,
        "Effect scenery",
        &["effect scenery"],
        "effect scenery palette",
        true,
        resource("scenario_effect_scenery_resource", "effect_scenerys", Some("effect_scenery palette")),
    ),
    placement(T::LightFixture, CE, "Light fixtures", &["light fixtures"], "light fixtures palette", false, None),
    placement(
        T::LightFixture,
        H2,
        "Light fixtures",
        &["light fixtures"],
        "light fixtures palette",
        true,
        resource("scenario_devices_resource", "light fixtures", Some("light fixture palette")),
    ),
    placement(T::Dispenser, H4, "Dispensers", &["dispensers"], "dispenser palette", true, None),
    placement(T::Spawner, H4, "Spawners", &["spawners"], "spawner palette", true, None),
    SubjectBlock {
        id: Id::LightVolume,
        kind: K::LightVolume,
        ..placement(T::Scenery, H2_TO_R, "Light volumes", &["light volumes"], "light volumes palette", true, resource("scenario_lights_resource", "lights", Some("light palette")))
    },
    SubjectBlock {
        id: Id::Decal,
        games: CE_H2,
        label: "Decals",
        kind: K::Decal,
        block: &["decals"],
        position: Some("position"),
        orientation: Orientation::DecalYawPitch { yaw: "yaw", pitch: "pitch" },
        shape: Shape::Point,
        name: None,
        palette: Some(PaletteFields { index: "decal type", block: "decal palette", reference: "reference" }),
        resource: resource("scenario_decals_resource", "decals", Some("palette")),
    },
    SubjectBlock {
        id: Id::Decal,
        games: H3_ON,
        label: "Decals",
        kind: K::Decal,
        block: &["decals"],
        position: Some("position"),
        orientation: Orientation::Quaternion("rotation"),
        shape: Shape::Point,
        name: None,
        palette: Some(PaletteFields { index: "decal palette index", block: "decal palette", reference: "reference" }),
        resource: resource("scenario_decals_resource", "decals", Some("palette")),
    },
    // --- Game data markers ---
    marker(Id::PlayerStartingLocation, CE_H2, "Player starting locations", K::Point, &["player starting locations"], Some("position"), Orientation::Yaw("facing"), Shape::Point, None, None),
    marker(
        Id::PlayerStartingLocation,
        H3_ON,
        "Player starting locations",
        K::Point,
        &["player starting locations"],
        Some("position"),
        Orientation::YawPitch { yaw: "facing", pitch: "pitch" },
        Shape::Point,
        None,
        None,
    ),
    marker(Id::NetgameFlag, CE_H2, "Netgame flags", K::Flag, &["netgame flags"], Some("position"), Orientation::Yaw("facing"), Shape::Point, None, None),
    marker(Id::NetgameEquipment, CE, "Netgame equipment", K::Point, &["netgame equipment"], Some("position"), Orientation::Yaw("facing"), Shape::Point, None, None),
    marker(
        Id::NetgameEquipment,
        H2,
        "Netgame equipment",
        K::Point,
        &["netgame equipment"],
        Some("position"),
        Orientation::Euler3d("orientation/orientation"),
        Shape::Point,
        None,
        None,
    ),
    // --- Volumes ---
    marker(Id::TriggerVolume, CE, "Trigger volumes", K::Volume, &["trigger volumes"], None, Orientation::Halo1TriggerVolume, Shape::Halo1TriggerVolume, NAME, None),
    marker(
        Id::TriggerVolume,
        H2_H3,
        "Trigger volumes",
        K::Volume,
        &["trigger volumes"],
        Some("position"),
        Orientation::ForwardUp { forward: "forward", up: "up" },
        Shape::OrientedBox { extents: "extents" },
        NAME,
        resource("scenario_trigger_volumes_resource", "trigger volumes", None),
    ),
    marker(
        Id::TriggerVolume,
        OD_ON,
        "Trigger volumes",
        K::Volume,
        &["trigger volumes"],
        Some("position"),
        Orientation::ForwardUp { forward: "forward", up: "up" },
        Shape::TriggerVolume { extents: "extents", kind: "type", sector_points: "sector points", point: "position", z_sink: Some("z sink") },
        NAME,
        resource("scenario_trigger_volumes_resource", "trigger volumes", None),
    ),
    marker(
        Id::NamedLocationVolume,
        R_ON,
        "Named location volumes",
        K::Volume,
        &["named location volumes"],
        None,
        Orientation::None,
        Shape::Polygon { points: "points", point: "position", height: "height" },
        None,
        resource("scenario_trigger_volumes_resource", "named location volumes", None),
    ),
    // --- Cinematics and comments ---
    marker(
        Id::CutsceneFlag,
        CE_TO_R,
        "Cutscene flags",
        K::Flag,
        &["cutscene flags"],
        Some("position"),
        Orientation::Euler2d("facing"),
        Shape::Point,
        NAME,
        resource("scenario_cinematics_resource", "flags", None),
    ),
    marker(Id::CutsceneFlag, H4, "Cutscene flags", K::Flag, &["cutscene flags"], Some("position"), Orientation::Euler3d("facing"), Shape::Point, NAME, None),
    marker(
        Id::CutsceneCameraPoint,
        ALL,
        "Cutscene camera points",
        K::Camera,
        &["cutscene camera points"],
        Some("position"),
        Orientation::Euler3d("orientation"),
        Shape::Frustum,
        NAME,
        resource("scenario_cinematics_resource", "camera points", None),
    ),
    marker(Id::Comment, CE, "Comments", K::Comment, &["comments"], Some("position"), Orientation::None, Shape::Point, None, None),
    marker(
        Id::Comment,
        H2_ON,
        "Comments",
        K::Comment,
        &["comments"],
        Some("position"),
        Orientation::None,
        Shape::Point,
        NAME,
        resource("scenario_comments_resource", "comments", None),
    ),
    // --- Halo CE AI ---
    marker(
        Id::EncounterSquadStartingLocation,
        CE,
        "Squad starting locations",
        K::Ai,
        &["encounters", "squads", "starting locations"],
        Some("position"),
        Orientation::Yaw("facing"),
        Shape::Point,
        None,
        None,
    ),
    marker(
        Id::EncounterSquadMovePosition,
        CE,
        "Squad move positions",
        K::Ai,
        &["encounters", "squads", "move positions"],
        Some("position"),
        Orientation::Yaw("facing"),
        Shape::Point,
        None,
        None,
    ),
    marker(Id::EncounterFiringPosition, CE, "Firing positions", K::Ai, &["encounters", "firing positions"], Some("position"), Orientation::None, Shape::Point, None, None),
    marker(
        Id::EncounterPlayerStartingLocation,
        CE,
        "Encounter player starting locations",
        K::Ai,
        &["encounters", "player starting locations"],
        Some("position"),
        Orientation::Yaw("facing"),
        Shape::Point,
        None,
        None,
    ),
    marker(Id::CommandListPoint, CE, "Command list points", K::Ai, &["command lists", "points"], Some("position"), Orientation::None, Shape::Point, None, None),
    // --- Halo 2 on AI ---
    marker(
        Id::SquadStartingLocation,
        H2,
        "Squad starting locations",
        K::Ai,
        &["squads", "starting locations"],
        Some("position"),
        Orientation::Euler2d("facing (yaw, pitch)"),
        Shape::Point,
        NAME,
        None,
    ),
    marker(
        Id::SquadStartingLocation,
        H3,
        "Squad starting locations",
        K::Ai,
        &["squads", "fire-teams", "starting locations"],
        Some("position"),
        Orientation::Euler2d("facing (yaw, pitch)"),
        Shape::Point,
        NAME,
        None,
    ),
    marker(
        Id::SquadSpawnPoint,
        OD_ON,
        "Squad spawn points",
        K::Ai,
        &["squads", "spawn points"],
        Some("position"),
        Orientation::Euler2d("facing (yaw, pitch)"),
        Shape::Point,
        NAME,
        None,
    ),
    marker(
        Id::SquadSpawnFormation,
        OD_ON,
        "Squad spawn formations",
        K::Ai,
        &["squads", "spawn formations"],
        Some("position"),
        Orientation::Euler2d("facing (yaw, pitch)"),
        Shape::Point,
        NAME,
        None,
    ),
    marker(Id::FiringPosition, H2, "Firing positions", K::Ai, &["zones", "firing positions"], Some("position (local)"), Orientation::Euler2d("normal"), Shape::Point, None, None),
    marker(Id::FiringPosition, H3_ON, "Firing positions", K::Ai, &["zones", "firing positions"], Some("position (local)"), Orientation::Yaw("facing"), Shape::Point, None, None),
    marker(
        Id::ScriptPoint,
        H2_ON,
        "Script points",
        K::Point,
        &["scripting data", "point sets", "points"],
        Some("position"),
        Orientation::Euler2d("facing direction"),
        Shape::Point,
        NAME,
        None,
    ),
    marker(
        Id::FlockSource,
        H2_TO_OD,
        "Flock sources",
        K::Ai,
        &["flocks", "sources"],
        Some("position"),
        Orientation::Euler2d("starting yaw, pitch"),
        Shape::Sphere { radius: "radius" },
        None,
        None,
    ),
    marker(
        Id::FlockSource,
        R_ON,
        "Flock sources",
        K::Ai,
        &["flocks", "sources"],
        Some("position"),
        Orientation::Euler2d("starting yaw, pitch"),
        Shape::Sphere { radius: "radius" },
        NAME,
        None,
    ),
    marker(Id::FlockSink, H2_TO_OD, "Flock sinks", K::Ai, &["flocks", "sinks"], Some("position"), Orientation::None, Shape::Sphere { radius: "radius" }, None, None),
    marker(
        Id::FlockDestination,
        R_ON,
        "Flock destinations",
        K::Ai,
        &["flocks", "destinations"],
        Some("position"),
        Orientation::None,
        Shape::Sphere { radius: "radius" },
        NAME,
        None,
    ),
    // --- Multiplayer spawn zones (Halo 2 to ODST) ---
    marker(
        Id::StaticRespawnZone,
        H2_TO_OD,
        "Respawn zones",
        K::Volume,
        &["spawn data", "static respawn zones"],
        Some("position"),
        Orientation::None,
        Shape::Cylinder { radius: "outer radius", lower: "lower height", upper: "upper height" },
        None,
        None,
    ),
    marker(
        Id::StaticInitialSpawnZone,
        H2_TO_OD,
        "Initial spawn zones",
        K::Volume,
        &["spawn data", "static initial spawn zones"],
        Some("position"),
        Orientation::None,
        Shape::Cylinder { radius: "outer radius", lower: "lower height", upper: "upper height" },
        None,
        None,
    ),
    // --- Lighting and decorators (Halo 3 on) ---
    marker(
        Id::Cubemap,
        H3_ON,
        "Cubemaps",
        K::Probe,
        &["cubemaps"],
        Some("cubemap position"),
        Orientation::None,
        Shape::Point,
        None,
        resource("scenario_cubemap_resource", "cubemaps", None),
    ),
    marker(Id::Airprobe, H3_ON, "Airprobes", K::Probe, &["airprobes"], Some("airprobe position"), Orientation::None, Shape::Point, None, None),
    marker(
        Id::DecoratorPlacement,
        H3_ON,
        "Decorators",
        K::Decorator,
        &["decorators", "sets", "placements"],
        Some("position"),
        Orientation::Quaternion("rotation"),
        Shape::Point,
        None,
        resource("scenario_decorators_resource", "decorators", None),
    ),
    // --- Sound ---
    marker(
        Id::AcousticSpace,
        H3,
        "Acoustic spaces",
        K::Volume,
        &["acoustic spaces"],
        Some("volume/position"),
        Orientation::Forward("volume/forward"),
        Shape::OrientedBox { extents: "volume/extents" },
        None,
        None,
    ),
    marker(
        Id::AcousticSpace,
        OD,
        "Acoustic spaces",
        K::Volume,
        &["acoustic spaces"],
        Some("volume/position"),
        Orientation::Forward("volume/forward"),
        Shape::TriggerVolume { extents: "volume/extents", kind: "volume/type", sector_points: "volume/sector points", point: "position", z_sink: None },
        None,
        None,
    ),
    marker(
        Id::AcousticSector,
        R_ON,
        "Acoustic sectors",
        K::Volume,
        &["acoustic sectors"],
        None,
        Orientation::None,
        Shape::Polygon { points: "points", point: "position", height: "height" },
        None,
        resource("scenario_sound_scenery_resource", "acoustic sectors", None),
    ),
    marker(
        Id::AtmosphereDumpling,
        R_ON,
        "Atmosphere dumplings",
        K::Volume,
        &["atmosphere dumplings"],
        Some("dumpling/center point"),
        Orientation::None,
        Shape::Polygon { points: "dumpling/outer points", point: "position", height: "dumpling/height" },
        None,
        resource("scenario_dumplings_resource", "atmosphere dumplings", None),
    ),
    marker(
        Id::WeatherDumpling,
        R_ON,
        "Weather dumplings",
        K::Volume,
        &["weather dumplings"],
        Some("dumpling/center point"),
        Orientation::None,
        Shape::Polygon { points: "dumpling/outer points", point: "position", height: "dumpling/height" },
        None,
        resource("scenario_dumplings_resource", "weather dumplings", None),
    ),
];

/// Every row, every game, in table order.
pub fn subject_rows() -> &'static [SubjectBlock] {
    ROWS
}

/// The rows of one game, in table order.
pub fn rows_for(game: GameId) -> impl Iterator<Item = &'static SubjectBlock> {
    ROWS.iter().filter(move |r| r.games.contains(&game))
}

/// The game's row for `id`.
pub fn row(game: GameId, id: SubjectBlockId) -> Option<&'static SubjectBlock> {
    rows_for(game).find(|r| r.id == id)
}

// ---------------------------------------------------------------------------
// What a read gives

/// An element's indices, one per hop of its row, outermost first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ElementIndex {
    at: [u32; MAX_DEPTH],
    len: u8,
}

impl ElementIndex {
    /// From indices outermost first; more than [`MAX_DEPTH`] are dropped.
    pub fn new(indices: &[u32]) -> Self {
        let mut out = ElementIndex::default();
        for (depth, &i) in indices.iter().take(MAX_DEPTH).enumerate() {
            out.set(depth, i);
        }
        out
    }

    /// The index in its own block.
    pub fn own(&self) -> u32 {
        self.as_slice().last().copied().unwrap_or(0)
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.at[..self.len as usize]
    }

    /// The indices of the enclosing elements.
    pub fn parents(&self) -> &[u32] {
        let s = self.as_slice();
        &s[..s.len().saturating_sub(1)]
    }

    fn set(&mut self, depth: usize, i: u32) {
        if depth < MAX_DEPTH {
            self.at[depth] = i;
            self.len = (depth + 1) as u8;
        }
    }
}

/// An element's orientation as read (radians, as stored).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SubjectOrientation {
    None,
    /// Yaw, pitch, roll; a facing or a yaw/pitch pair leaves the rest zero.
    Euler(RealEulerAngles3d),
    Quaternion(RealQuaternion),
    /// Forward, and up where the row stores one.
    Basis { forward: RealVector3d, up: Option<RealVector3d> },
    /// Halo CE / Halo 2 decal yaw and pitch, raw (-127 to 127).
    DecalYawPitch { yaw: i8, pitch: i8 },
}

/// An element's shape as read.
#[derive(Debug, Clone, PartialEq)]
pub enum SubjectShape {
    Point,
    /// From the position (a corner) to `extents` along the orientation's
    /// forward, left and up (Ares `scenario_trigger_volume_test_point`).
    OrientedBox { extents: RealPoint3d },
    /// A trigger volume of type `sector`: its points and z sink (how the
    /// engine extrudes them is not read here).
    Sector { extents: RealPoint3d, points: Vec<RealPoint3d>, z_sink: f32 },
    Sphere { radius: f32 },
    Cylinder { radius: f32, lower: f32, upper: f32 },
    Polygon { points: Vec<RealPoint3d>, height: f32 },
    Frustum,
}

/// One element of a row.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectElement {
    pub source: PlacementSource,
    pub index: ElementIndex,
    /// As stored (firing positions: relative to their reference frame when
    /// one is set).
    pub position: RealPoint3d,
    pub orientation: SubjectOrientation,
    pub shape: SubjectShape,
    /// The element's text name, or the object name its index names (in its
    /// own tag's object names).
    pub name: Option<String>,
    /// An index into its own tag's palette.
    pub palette_index: Option<u16>,
    /// The tag that palette entry names.
    pub definition: Option<TagReference>,
    /// Optional fields the tag's own (older) layout lacks, read as their
    /// defaults (`type`: a box volume; `z sink`: 0; `sector points`: none;
    /// a name: none). Empty in a current layout.
    pub defaulted: Vec<&'static str>,
}

/// A row and its elements, in merge order.
#[derive(Debug, Clone)]
pub struct SubjectBlockRead {
    pub row: &'static SubjectBlock,
    pub elements: Vec<SubjectElement>,
}

/// A field a row needs that the tag's own layout lacks or stores with a type
/// no layout gives it: a genuine miss (the row names it wrongly). Reported
/// once per row and tag, never read as a silent zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unresolved {
    pub id: SubjectBlockId,
    pub source: PlacementSource,
    pub path: String,
}

/// A block, or an optional field, of a row that the tag's own layout does
/// not have because the tag was saved in an older layout (Baboon's
/// multi-layout kits: ODST tags before `arg devices` or sector trigger
/// volumes, Halo 4 tags before `dispensers`). The block yields no elements;
/// the field reads as its default. Informational, not a failure.
///
/// `path` runs from the tag's root through every hop
/// (`squads/spawn points`, `trigger volumes/type`): the tests prove each one
/// resolves in the game's current definitions, so a row that names a block
/// wrongly is not hidden here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbsentInLayout {
    pub id: SubjectBlockId,
    pub source: PlacementSource,
    pub path: String,
}

/// Every row of a game, read from a scenario.
#[derive(Debug, Clone)]
pub struct SubjectTable {
    pub game: GameId,
    /// One per row of the game, in table order (rows with no elements
    /// included).
    pub blocks: Vec<SubjectBlockRead>,
    /// The merged tags, indexed by [`PlacementSource::Merged`]; empty for
    /// [`read_subjects`].
    pub merges: MergeLog,
    /// Genuine misses: see [`Unresolved`].
    pub unresolved: Vec<Unresolved>,
    /// Blocks and optional fields an older layout lacks: see
    /// [`AbsentInLayout`]. Once per row, tag and path.
    pub absent_in_layout: Vec<AbsentInLayout>,
}

impl SubjectTable {
    pub fn block(&self, id: SubjectBlockId) -> Option<&SubjectBlockRead> {
        self.blocks.iter().find(|b| b.row.id == id)
    }

    pub fn count(&self, id: SubjectBlockId) -> usize {
        self.block(id).map_or(0, |b| b.elements.len())
    }

    pub fn element(&self, id: SubjectBlockId, source: PlacementSource, index: &ElementIndex) -> Option<&SubjectElement> {
        self.block(id)?.elements.iter().find(|e| e.source == source && e.index == *index)
    }
}

// ---------------------------------------------------------------------------
// Reading

/// The scenario tag's own blocks as stored: what the document holds, unsaved
/// edits included. Every element is [`PlacementSource::Scenario`]; inline
/// blocks a resource tag owns are read as they are (stale copies the merge
/// would replace).
pub fn read_subjects(root: TagStruct<'_>, game: GameId) -> SubjectTable {
    read_layers(game, rows_for(game), &[Layer { root, source: PlacementSource::Scenario, kind: LayerKind::Root }], &[], &[])
}

/// The scenario at `path` merged as Sapien merges it: child scenarios
/// appended (Halo 4; Halo CE's are not merged), resource tags winning over the inline blocks
/// they own (Halo 2, Halo 3, ODST, Reach). [`PlacementSource::Merged`]
/// indexes [`SubjectTable::merges`] in the order `scenario_load` gives its
/// own merge log; the resource tags only this table reads (trigger volumes,
/// comments, dumplings) come after those.
pub fn read_subjects_merged(p: &BackendTags, path: &str) -> Result<SubjectTable, ScenarioError> {
    let game = p.game();
    let family = game.family().ok_or(ScenarioError::UnsupportedGame(game))?;
    let root_tag = p.read_tag_shared("scenario", path)?;
    let root = root_tag.root();
    let root_layer = Layer { root, source: PlacementSource::Scenario, kind: LayerKind::Root };
    let mut merges = MergeLog::default();
    let mut table = match family {
        GameFamily::Halo1 | GameFamily::Halo4 => {
            // Halo CE's children stay out, as in `scenario_load` (Sapien's
            // scenario postprocess never merges them).
            let children = if family == GameFamily::Halo1 {
                Vec::new()
            } else {
                crate::scenario::scenario_children_halo4::load_children(p, root, &mut merges)
            };
            let mut layers = vec![root_layer];
            layers.extend(children.iter().map(|(tag, source)| Layer { root: tag.root(), source: *source, kind: LayerKind::Child }));
            read_layers(game, rows_for(game), &layers, &[], &[])
        }
        GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach => {
            let resources = load_resources(p, root, &mut merges);
            let extras = load_extra_resources(p, root, game, &mut merges);
            // A primary resource that loaded owns its blocks; the root's
            // copies are dropped (per-BSP layers append to whichever won).
            let owned: Vec<&str> =
                resources.iter().filter(|r| !r.per_bsp).map(|r| r.kind.group).chain(extras.iter().filter(|x| !x.per_bsp).map(|x| x.group)).collect();
            let mut layers = vec![root_layer];
            layers.extend(resources.iter().map(|r| Layer { root: r.tag.root(), source: r.source, kind: LayerKind::Resource(r.kind.group) }));
            layers.extend(extras.iter().map(|x| Layer { root: x.tag.root(), source: x.source, kind: LayerKind::Resource(x.group) }));
            read_layers(game, rows_for(game), &layers, &owned, &merges.decorator_layers)
        }
    };
    table.merges = merges;
    Ok(table)
}

/// A resource tag `load_resources` does not read (its group owns no block
/// `ScenarioModel` keeps) that a row of this game reads.
struct ExtraResource {
    group: &'static str,
    per_bsp: bool,
    tag: TagFile,
    source: PlacementSource,
}

fn load_extra_resources(p: &BackendTags, root: TagStruct<'_>, game: GameId, merges: &mut MergeLog) -> Vec<ExtraResource> {
    let mut out = Vec::new();
    for (r, per_bsp) in resource_references(root, game) {
        let Some(kind) = RESOURCE_TYPES.iter().find(|k| k.group == crate::tag_files::reference_group_name(&r)) else { continue };
        if !kind.categories.is_empty() || !rows_for(game).any(|row| row.resource.is_some_and(|x| x.group == kind.group)) {
            continue;
        }
        match p.read_tag(kind.group, &r.path) {
            Ok(tag) => {
                let source = PlacementSource::Merged(merges.sources.len() as u16);
                merges.sources.push(MergeSource { group: kind.group.to_owned(), path: r.path, blocks: Vec::new() });
                out.push(ExtraResource { group: kind.group, per_bsp, tag, source });
            }
            Err(e) => {
                merges.missing.push((kind.group.to_owned(), r.path.clone(), e.to_string()));
                merges.unmerged_resources.push(r);
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    Root,
    Child,
    /// A resource tag of this group.
    Resource(&'static str),
}

/// One tag whose blocks are read.
struct Layer<'a> {
    root: TagStruct<'a>,
    source: PlacementSource,
    kind: LayerKind,
}

impl Layer<'_> {
    /// The row's first hop and palette block in this tag, or `None` when the
    /// row is not read from it.
    fn view(&self, row: &SubjectBlock, owned: &[&str], family: Option<GameFamily>) -> Option<(&'static str, Option<&'static str>)> {
        let own = (row.block[0], row.palette.map(|p| p.block));
        match self.kind {
            LayerKind::Root => match row.resource {
                Some(r) if owned.contains(&r.group) => None,
                _ => Some(own),
            },
            // Halo CE's merge skips the children's player starting locations.
            LayerKind::Child if family == Some(GameFamily::Halo1) && row.id == SubjectBlockId::PlayerStartingLocation => None,
            LayerKind::Child => Some(own),
            LayerKind::Resource(group) => match row.resource {
                Some(r) if r.group == group => Some((r.block, r.palette)),
                _ => None,
            },
        }
    }

    /// The tag's object names, in order (a resource names its block `names`).
    fn object_names(&self) -> Vec<String> {
        let block = if matches!(self.kind, LayerKind::Resource(_)) { "names" } else { "object names" };
        let Some(names) = self.root.field_path(block).and_then(|f| f.as_block()) else { return Vec::new() };
        names.iter().map(|e| e.field("name").and_then(|f| f.value()).and_then(text).unwrap_or_default()).collect()
    }
}

fn read_layers(
    game: GameId,
    rows: impl Iterator<Item = &'static SubjectBlock>,
    layers: &[Layer<'_>],
    owned: &[&str],
    decorators: &[DecoratorLayer],
) -> SubjectTable {
    let family = game.family();
    let mut table = SubjectTable {
        game,
        blocks: rows.map(|row| SubjectBlockRead { row, elements: Vec::new() }).collect(),
        merges: MergeLog::default(),
        unresolved: Vec::new(),
        absent_in_layout: Vec::new(),
    };
    let needs_names = table.blocks.iter().any(|b| matches!(b.row.name, Some(NameField::ObjectName(_))));
    let mut by_set = Vec::new();
    for layer in layers {
        let names = if needs_names { layer.object_names() } else { Vec::new() };
        let mapping = decorators.iter().find(|d| d.source == layer.source);
        for read in &mut table.blocks {
            let row = read.row;
            if let Some((first, palette)) = layer.view(row, owned, family) {
                let sets = mapping.filter(|_| row.id == SubjectBlockId::DecoratorPlacement).map(|m| (m, &mut by_set));
                read_row(row, layer, first, palette, sets, &names, &mut read.elements, &mut table.unresolved, &mut table.absent_in_layout);
            }
        }
    }
    if !by_set.is_empty()
        && let Some(read) = table.blocks.iter_mut().find(|b| b.row.id == SubjectBlockId::DecoratorPlacement)
    {
        read.elements = by_set.into_iter().flatten().collect();
    }
    table
}

#[allow(clippy::too_many_arguments)]
fn read_row(
    row: &'static SubjectBlock,
    layer: &Layer<'_>,
    first: &'static str,
    palette_block: Option<&'static str>,
    mut sets: Option<(&DecoratorLayer, &mut Vec<Vec<SubjectElement>>)>,
    names: &[String],
    out: &mut Vec<SubjectElement>,
    unresolved: &mut Vec<Unresolved>,
    absent_in_layout: &mut Vec<AbsentInLayout>,
) {
    let mut misses: Vec<String> = Vec::new();
    // A block the tag's own layout does not have: an older layout, no
    // elements (the tests prove the path is in the current definitions).
    let Some(block) = layer.root.field_path(first).and_then(|f| f.as_block()) else {
        absent_in_layout.push(AbsentInLayout { id: row.id, source: layer.source, path: first.to_owned() });
        return;
    };
    let palette: Vec<Option<TagReference>> = match (row.palette, palette_block) {
        (Some(p), Some(at)) if !block.is_empty() => match layer.root.field_path(at).and_then(|f| f.as_block()) {
            Some(entries) => entries.iter().map(|e| e.field_path(p.reference).and_then(|f| f.value()).and_then(tag_ref_of)).collect(),
            None => {
                note(&mut misses, at);
                Vec::new()
            }
        },
        _ => Vec::new(),
    };
    let source = layer.source;
    let element_path = std::iter::once(first).chain(row.block[1..].iter().copied()).collect::<Vec<_>>().join("/");
    let mut absent: Vec<String> = Vec::new();
    let mut defaulted: Vec<String> = Vec::new();
    let mut index = ElementIndex::default();
    walk(block, first, &row.block[1..], 0, &mut index, &mut absent, &mut |e, index| {
        // Traverse by merged set, retaining the source-local address for edits.
        let target = if let Some((mapping, by_set)) = &mut sets {
            let [0, set] = index.parents() else { return };
            let Some(&Some(slot)) = mapping.set_indices.get(*set as usize) else { return };
            if by_set.len() <= slot {
                by_set.resize_with(slot + 1, Vec::new);
            }
            &mut by_set[slot]
        } else {
            &mut *out
        };
        let element = read_element(row, e, *index, source, names, &palette, &mut misses);
        for field in &element.defaulted {
            note(&mut defaulted, &format!("{element_path}/{field}"));
        }
        target.push(element);
    });
    for path in defaulted {
        note(&mut absent, &path);
    }
    unresolved.extend(misses.into_iter().map(|path| Unresolved { id: row.id, source, path }));
    absent_in_layout.extend(absent.into_iter().map(|path| AbsentInLayout { id: row.id, source, path }));
}

type Visit<'v, 'a> = dyn FnMut(TagStruct<'a>, &ElementIndex) + 'v;

/// Every element under `block` (at `path` from the tag root) through the
/// remaining hops. A hop the tag's own layout lacks is an older layout's
/// absence, noted in `absent` by its full path.
fn walk<'a>(
    block: TagBlock<'a>,
    path: &str,
    rest: &[&'static str],
    depth: usize,
    index: &mut ElementIndex,
    absent: &mut Vec<String>,
    visit: &mut Visit<'_, 'a>,
) {
    let Some((hop, deeper)) = rest.split_first() else {
        for (i, e) in block.iter().enumerate() {
            index.set(depth, i as u32);
            visit(e, &*index);
        }
        return;
    };
    let inner_path = format!("{path}/{hop}");
    for (i, e) in block.iter().enumerate() {
        index.set(depth, i as u32);
        match e.field_path(hop).and_then(|f| f.as_block()) {
            Some(inner) => walk(inner, &inner_path, deeper, depth + 1, index, absent, visit),
            None => note(absent, &inner_path),
        }
    }
}

fn note(misses: &mut Vec<String>, path: &str) {
    if !misses.iter().any(|m| m == path) {
        misses.push(path.to_owned());
    }
}

/// The value at `path` in the element; a path the layout lacks is noted.
fn value(e: TagStruct<'_>, path: &str, misses: &mut Vec<String>) -> Option<TagFieldData> {
    let v = e.field_path(path).and_then(|f| f.value());
    if v.is_none() {
        note(misses, path);
    }
    v
}

fn read_element(
    row: &SubjectBlock,
    e: TagStruct<'_>,
    index: ElementIndex,
    source: PlacementSource,
    names: &[String],
    palette: &[Option<TagReference>],
    misses: &mut Vec<String>,
) -> SubjectElement {
    let point_at = |path: &str, misses: &mut Vec<String>| value(e, path, misses).as_ref().and_then(point).unwrap_or_default();
    let vector_at = |path: &str, misses: &mut Vec<String>| value(e, path, misses).as_ref().and_then(vector).unwrap_or_default();
    let real_at = |path: &str, misses: &mut Vec<String>| value(e, path, misses).as_ref().and_then(real).unwrap_or(0.0);
    // An optional field: absent from an older layout, it reads as its
    // default and is noted in `defaulted`; present, it must read.
    let mut defaulted: Vec<&'static str> = Vec::new();
    let optional = |path: &'static str, defaulted: &mut Vec<&'static str>, misses: &mut Vec<String>| match e.field_path(path) {
        None => {
            defaulted.push(path);
            None
        }
        Some(f) => {
            let v = f.value();
            if v.is_none() {
                note(misses, path);
            }
            v
        }
    };
    let facing_at = |path: &str, misses: &mut Vec<String>| match value(e, path, misses).as_ref().and_then(facing) {
        Some(a) => SubjectOrientation::Euler(a),
        None => {
            note(misses, path);
            SubjectOrientation::None
        }
    };

    let halo1 = matches!(row.shape, Shape::Halo1TriggerVolume).then(|| halo1_trigger_volume(e)).flatten();
    if matches!(row.shape, Shape::Halo1TriggerVolume) && halo1.is_none() {
        note(misses, "trigger volume parameters");
    }
    let p = halo1.unwrap_or([0.0; 15]);
    let triple = |i: usize| RealVector3d { i: p[i], j: p[i + 1], k: p[i + 2] };

    let mut position = match row.position {
        Some(path) => point_at(path, misses),
        None => RealPoint3d::default(),
    };

    let orientation = match row.orientation {
        Orientation::None => SubjectOrientation::None,
        // Any facing type a layout stores (one angle, euler 2d or 3d).
        Orientation::Yaw(path) | Orientation::Euler2d(path) | Orientation::Euler3d(path) => facing_at(path, misses),
        Orientation::YawPitch { yaw, pitch } => {
            SubjectOrientation::Euler(RealEulerAngles3d { yaw: real_at(yaw, misses), pitch: real_at(pitch, misses), roll: 0.0 })
        }
        Orientation::Quaternion(path) => match value(e, path, misses) {
            Some(TagFieldData::RealQuaternion(q)) => SubjectOrientation::Quaternion(q),
            _ => SubjectOrientation::None,
        },
        Orientation::Forward(forward) => SubjectOrientation::Basis { forward: vector_at(forward, misses), up: None },
        Orientation::ForwardUp { forward, up } => SubjectOrientation::Basis { forward: vector_at(forward, misses), up: Some(vector_at(up, misses)) },
        Orientation::DecalYawPitch { yaw, pitch } => {
            let raw = |path: &str, misses: &mut Vec<String>| value(e, path, misses).as_ref().and_then(int).and_then(|v| i8::try_from(v).ok()).unwrap_or(0);
            SubjectOrientation::DecalYawPitch { yaw: raw(yaw, misses), pitch: raw(pitch, misses) }
        }
        // 3 unknown, forward, up, position (a corner), extents: H2's named
        // order after `name` ([U] in the notes until read in the engine).
        Orientation::Halo1TriggerVolume => SubjectOrientation::Basis { forward: triple(3), up: Some(triple(6)) },
    };

    let shape = match row.shape {
        Shape::Point => SubjectShape::Point,
        Shape::Frustum => SubjectShape::Frustum,
        Shape::OrientedBox { extents } => SubjectShape::OrientedBox { extents: point_at(extents, misses) },
        Shape::TriggerVolume { extents, kind, sector_points, point: at, z_sink } => {
            let extents = point_at(extents, misses);
            // No `type` in a pre-sector layout: a box.
            let sector = match e.field_path(kind) {
                Some(f) => f.enum_is("sector"),
                None => {
                    defaulted.push(kind);
                    false
                }
            };
            if sector {
                let points = match e.field_path(sector_points).and_then(|f| f.as_block()) {
                    Some(_) => points_of(e, sector_points, at, misses),
                    None => {
                        defaulted.push(sector_points);
                        Vec::new()
                    }
                };
                let z_sink = z_sink.and_then(|z| optional(z, &mut defaulted, misses)).as_ref().and_then(real).unwrap_or(0.0);
                SubjectShape::Sector { extents, points, z_sink }
            } else {
                SubjectShape::OrientedBox { extents }
            }
        }
        Shape::Sphere { radius } => SubjectShape::Sphere { radius: real_at(radius, misses) },
        Shape::Cylinder { radius, lower, upper } => {
            SubjectShape::Cylinder { radius: real_at(radius, misses), lower: real_at(lower, misses), upper: real_at(upper, misses) }
        }
        Shape::Polygon { points, point: at, height } => {
            let points = points_of(e, points, at, misses);
            if row.position.is_none() {
                position = points.first().copied().unwrap_or_default();
            }
            SubjectShape::Polygon { points, height: real_at(height, misses) }
        }
        Shape::Halo1TriggerVolume => {
            let corner = triple(9);
            position = RealPoint3d { x: corner.i, y: corner.j, z: corner.k };
            let extents = triple(12);
            SubjectShape::OrientedBox { extents: RealPoint3d { x: extents.i, y: extents.j, z: extents.k } }
        }
    };

    let name = match row.name {
        Some(NameField::Text(path)) => optional(path, &mut defaulted, misses).and_then(text).filter(|s| !s.is_empty()),
        Some(NameField::ObjectName(path)) => value(e, path, misses)
            .as_ref().and_then(int)
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| names.get(i).cloned())
            .filter(|s| !s.is_empty()),
        None => None,
    };
    let palette_index = row.palette.and_then(|p| value(e, p.index, misses)).as_ref().and_then(int).and_then(|i| u16::try_from(i).ok());
    let definition = palette_index.and_then(|i| palette.get(i as usize).cloned().flatten());

    SubjectElement { source, index, position, orientation, shape, name, palette_index, definition, defaulted }
}

/// The points of a polygon or sector block.
fn points_of(e: TagStruct<'_>, block: &str, at: &str, misses: &mut Vec<String>) -> Vec<RealPoint3d> {
    match e.field_path(block).and_then(|f| f.as_block()) {
        Some(points) => points.iter().filter_map(|p| p.field_path(at).and_then(|f| f.value()).as_ref().and_then(point)).collect(),
        None => {
            note(misses, block);
            Vec::new()
        }
    }
}

/// Halo CE's trigger volume parameters: the element's one array, 15 reals.
fn halo1_trigger_volume(e: TagStruct<'_>) -> Option<[f32; 15]> {
    let array = e.fields_all().find(|f| f.field_type() == TagFieldType::Array)?.as_array()?;
    if array.len() != 15 {
        return None;
    }
    let mut out = [0.0; 15];
    for (slot, element) in out.iter_mut().zip(array.iter()) {
        *slot = element.field("parameters").and_then(|f| f.value()).as_ref().and_then(real)?;
    }
    Some(out)
}

fn point(v: &TagFieldData) -> Option<RealPoint3d> {
    match *v {
        TagFieldData::RealPoint3d(p) => Some(p),
        TagFieldData::RealVector3d(v) => Some(RealPoint3d { x: v.i, y: v.j, z: v.k }),
        _ => None,
    }
}

/// A facing as yaw, pitch, roll: one angle (yaw), euler 2d or euler 3d.
fn facing(v: &TagFieldData) -> Option<RealEulerAngles3d> {
    match *v {
        TagFieldData::Angle(yaw) => Some(RealEulerAngles3d { yaw, pitch: 0.0, roll: 0.0 }),
        TagFieldData::RealEulerAngles2d(a) => Some(RealEulerAngles3d { yaw: a.yaw, pitch: a.pitch, roll: 0.0 }),
        TagFieldData::RealEulerAngles3d(a) => Some(a),
        _ => None,
    }
}

fn vector(v: &TagFieldData) -> Option<RealVector3d> {
    match *v {
        TagFieldData::RealVector3d(v) => Some(v),
        TagFieldData::RealPoint3d(p) => Some(RealVector3d { i: p.x, j: p.y, k: p.z }),
        _ => None,
    }
}

fn real(v: &TagFieldData) -> Option<f32> {
    match *v {
        TagFieldData::Real(x) | TagFieldData::RealFraction(x) | TagFieldData::RealSlider(x) | TagFieldData::Angle(x) => Some(x),
        _ => None,
    }
}

fn int(v: &TagFieldData) -> Option<i64> {
    match *v {
        TagFieldData::CharInteger(x) | TagFieldData::CharBlockIndex(x) | TagFieldData::CustomCharBlockIndex(x) => Some(i64::from(x)),
        TagFieldData::ShortInteger(x) | TagFieldData::ShortBlockIndex(x) | TagFieldData::CustomShortBlockIndex(x) => Some(i64::from(x)),
        TagFieldData::LongInteger(x) | TagFieldData::LongBlockIndex(x) | TagFieldData::CustomLongBlockIndex(x) => Some(i64::from(x)),
        _ => None,
    }
}

fn text(v: TagFieldData) -> Option<String> {
    match v {
        TagFieldData::String(s) | TagFieldData::LongString(s) => Some(s),
        TagFieldData::StringId(s) | TagFieldData::OldStringId(s) => Some(s.string),
        _ => None,
    }
}

fn tag_ref_of(v: TagFieldData) -> Option<TagReference> {
    let TagFieldData::TagReference(r) = v else { return None };
    let (group, path) = r.group_tag_and_name?;
    tag_ref(&TagReference { group: Some(group), path })
}

// ---------------------------------------------------------------------------
// Schema checks

/// A row's paths checked against a layout: the genuine misses, and what an
/// older layout may lack (a block hop, an optional field), each by its path
/// from the tag root (`squads/spawn points`, `trigger volumes/type`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathCheck {
    /// A field the row needs that is not there, or has a type no layout
    /// gives it (`path: Type`).
    pub unresolved: Vec<String>,
    /// A block hop or optional field not in this layout.
    pub absent: Vec<String>,
}

/// The row's paths that do not resolve, with the field types it reads, in a
/// game's current definitions (its `scenario.json`): everything the row
/// names must be there, optional fields and every hop included. Empty when
/// every block, field and palette resolves.
pub fn unresolved_paths(row: &SubjectBlock, scenario_root: TagStructDefinition<'_>) -> Vec<String> {
    let check = check_definition(row, scenario_root, row.block[0], row.palette.map(|p| p.block));
    check.unresolved.into_iter().chain(check.absent).collect()
}

/// [`unresolved_paths`] inside the row's resource tag definition; empty for a
/// row no resource owns.
pub fn unresolved_resource_paths(row: &SubjectBlock, resource_root: TagStructDefinition<'_>) -> Vec<String> {
    match row.resource {
        Some(r) => {
            let check = check_definition(row, resource_root, r.block, r.palette);
            check.unresolved.into_iter().chain(check.absent).collect()
        }
        None => Vec::new(),
    }
}

/// The row against a scenario tag's own layout (possibly older than the
/// definitions): what it lacks because it is older is `absent`, the rest
/// `unresolved`. Whether an absence is the layout's age, not the row's
/// misspelling, is for the definitions to say ([`unresolved_paths`]).
pub fn layout_paths(row: &SubjectBlock, scenario_root: TagStructDefinition<'_>) -> PathCheck {
    check_definition(row, scenario_root, row.block[0], row.palette.map(|p| p.block))
}

fn check_definition(row: &SubjectBlock, root: TagStructDefinition<'_>, first: &str, palette_block: Option<&str>) -> PathCheck {
    let mut check = PathCheck::default();
    let mut element = root;
    let mut prefix = String::new();
    for (i, &hop) in row.block.iter().enumerate() {
        let hop = if i == 0 { first } else { hop };
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(hop);
        match def_field(element, hop).and_then(|f| f.as_block()) {
            Some(b) => element = b.struct_definition(),
            None => {
                check.absent.push(prefix);
                return check;
            }
        }
    }
    let bad = &mut check.unresolved;
    for (path, types, optional) in row.leaves() {
        match def_field(element, path) {
            Some(f) if types.contains(&f.field_type()) => {}
            Some(f) => bad.push(format!("{path}: {:?}", f.field_type())),
            None if optional => check.absent.push(format!("{prefix}/{path}")),
            None => bad.push(path.to_owned()),
        }
    }
    match row.shape {
        Shape::TriggerVolume { kind, sector_points, point: at, .. } => {
            // A layout with a `type` must offer `sector`; one without (pre-
            // sector) has only boxes, and its absence is noted above.
            if let Some(f) = def_field(element, kind)
                && !f.option_names().any(|n| clean_field_name(n) == "sector")
            {
                bad.push(format!("{kind}: option `sector`"));
            }
            match def_field(element, sector_points).and_then(|f| f.as_block()) {
                Some(b) => expect(b.struct_definition(), at, POINT, bad),
                None => check.absent.push(format!("{prefix}/{sector_points}")),
            }
        }
        Shape::Polygon { points, point: at, .. } => expect_in_block(element, points, at, POINT, bad),
        Shape::Halo1TriggerVolume => {
            let array = element.fields().find(|f| f.field_type() == TagFieldType::Array).and_then(|f| f.as_array());
            let ok = array.is_some_and(|a| a.count() == 15 && def_field(a.struct_definition(), "parameters").is_some_and(|f| REAL.contains(&f.field_type())));
            if !ok {
                bad.push("trigger volume parameters".to_owned());
            }
        }
        _ => {}
    }
    if let Some(p) = row.palette {
        match palette_block.and_then(|at| def_field(root, at)).and_then(|f| f.as_block()) {
            Some(b) => expect(b.struct_definition(), p.reference, REFERENCE, bad),
            None => bad.push(palette_block.unwrap_or(p.block).to_owned()),
        }
    }
    check
}

/// The field at `path` (`/` steps into structs and blocks), matched by
/// clean name as the tag API matches: the first field of that name, a
/// container for every segment but the last.
fn def_field<'a>(root: TagStructDefinition<'a>, path: &str) -> Option<TagFieldDefinition<'a>> {
    let mut at = root;
    let mut segments = path.split('/').peekable();
    while let Some(segment) = segments.next() {
        let last = segments.peek().is_none();
        let field = at.fields().find(|f| clean_field_name(f.name()) == segment && (last || container(f).is_some()))?;
        if last {
            return Some(field);
        }
        at = container(&field)?;
    }
    None
}

fn container<'a>(f: &TagFieldDefinition<'a>) -> Option<TagStructDefinition<'a>> {
    f.as_struct().or_else(|| f.as_block().map(|b| b.struct_definition())).or_else(|| f.as_array().map(|a| a.struct_definition()))
}

fn expect(at: TagStructDefinition<'_>, path: &str, types: &[TagFieldType], bad: &mut Vec<String>) {
    match def_field(at, path) {
        Some(f) if types.contains(&f.field_type()) => {}
        Some(f) => bad.push(format!("{path}: {:?}", f.field_type())),
        None => bad.push(path.to_owned()),
    }
}

fn expect_in_block(at: TagStructDefinition<'_>, block: &str, path: &str, types: &[TagFieldType], bad: &mut Vec<String>) {
    match def_field(at, block).and_then(|f| f.as_block()) {
        Some(b) => expect(b.struct_definition(), path, types, bad),
        None => bad.push(block.to_owned()),
    }
}

// ---------------------------------------------------------------------------

// What the editor selects: a [`SubjectRef`] names one placed object, one
// element of another subject block (a marker, volume, AI point, comment;
// nested ones too, such as a squad's spawn point) or one structure cluster,
// by where it is stored rather than by what a scene built from it. Element
// blocks are this table's [`SubjectBlockId`] and [`ElementIndex`] (one index
// per block hop, outermost first). A placement is the table's
// `SubjectBlockId::Object(kind)` with a one-hop index;
// [`SubjectRef::element`] folds that case into [`SubjectRef::Placement`], so
// the two spellings compare equal.
//
// A reference is its block and its index in that block, so an edit that
// deletes or inserts before it moves it: [`SubjectRef::after_delete`],
// [`SubjectRef::after_insert`] and, for a delete named by block path (a
// parent such as a squad, which is no subject itself),
// [`SubjectRef::after_block_delete`] are the remap the block op applies.

/// Where an element is stored: the scenario tag's own block, or a resource
/// tag or child scenario merged into the level (an index into the level's
/// `MergeLog::sources`). [`PlacementSource`] with the traits a key needs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SubjectSource {
    #[default]
    Scenario,
    Merged(u16),
}

impl From<PlacementSource> for SubjectSource {
    fn from(source: PlacementSource) -> Self {
        match source {
            PlacementSource::Scenario => Self::Scenario,
            PlacementSource::Merged(index) => Self::Merged(index),
        }
    }
}

impl From<SubjectSource> for PlacementSource {
    fn from(source: SubjectSource) -> Self {
        match source {
            SubjectSource::Scenario => Self::Scenario,
            SubjectSource::Merged(index) => Self::Merged(index),
        }
    }
}

impl SubjectSource {
    /// The scenario's own block: the tab's document holds it.
    pub fn is_scenario(self) -> bool {
        self == Self::Scenario
    }
}

/// One selectable thing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubjectRef {
    /// A placed object: its block (by object type) and index in it.
    Placement { source: SubjectSource, kind: ObjectType, block_index: u32 },
    /// An element of another subject block: the table's row and the
    /// element's index per hop. Never `SubjectBlockId::Object` with one hop
    /// when built through [`SubjectRef::element`].
    Element { source: SubjectSource, block: SubjectBlockId, index: ElementIndex },
    /// A structure cluster (C14).
    Cluster { bsp: BspIndex, cluster: u16 },
}

/// Every object type, in [`ObjectType`]'s declaration order.
pub const OBJECT_TYPES: [ObjectType; 17] = [
    ObjectType::Biped,
    ObjectType::Vehicle,
    ObjectType::Weapon,
    ObjectType::Equipment,
    ObjectType::Scenery,
    ObjectType::Machine,
    ObjectType::Control,
    ObjectType::Terminal,
    ObjectType::SoundScenery,
    ObjectType::Crate,
    ObjectType::Creature,
    ObjectType::Giant,
    ObjectType::EffectScenery,
    ObjectType::LightFixture,
    ObjectType::ArgDevice,
    ObjectType::Dispenser,
    ObjectType::Spawner,
];

/// The type's key in labels and environment specs: its option name in
/// `object id / type` ([`crate::scenario::scenario_edit::object_type_option`]).
pub fn object_type_key(kind: ObjectType) -> &'static str {
    crate::scenario::scenario_edit::object_type_option(kind)
}

/// The type a key names, case ignored.
pub fn object_type_from_key(key: &str) -> Option<ObjectType> {
    OBJECT_TYPES.into_iter().find(|&kind| object_type_key(kind).eq_ignore_ascii_case(key.trim()))
}

/// A block id's key in labels: the variant's name (`TriggerVolume`); an
/// object row's is its type's key.
pub fn block_key(block: SubjectBlockId) -> String {
    match block {
        SubjectBlockId::Object(kind) => object_type_key(kind).to_owned(),
        other => format!("{other:?}"),
    }
}

/// The block id a key names (see [`block_key`]), case ignored.
pub fn block_from_key(key: &str) -> Option<SubjectBlockId> {
    if let Some(kind) = object_type_from_key(key) {
        return Some(SubjectBlockId::Object(kind));
    }
    subject_rows().iter().map(|r| r.id).find(|&id| block_key(id).eq_ignore_ascii_case(key.trim()))
}

impl SubjectRef {
    /// The placement's reference: its type's block, its own index as
    /// stored, where it was read from.
    pub fn of_placement(p: &Placement) -> SubjectRef {
        SubjectRef::Placement { source: p.source.into(), kind: p.kind, block_index: p.block_index }
    }

    /// An element of the table's `block` at `index`; a one-hop object row
    /// is the [`SubjectRef::Placement`] it names.
    pub fn element(source: SubjectSource, block: SubjectBlockId, index: ElementIndex) -> SubjectRef {
        match (block, index.as_slice()) {
            (SubjectBlockId::Object(kind), &[block_index]) => SubjectRef::Placement { source, kind, block_index },
            _ => SubjectRef::Element { source, block, index },
        }
    }

    /// Its table row id; `None` for a cluster.
    pub fn block_id(&self) -> Option<SubjectBlockId> {
        match *self {
            SubjectRef::Placement { kind, .. } => Some(SubjectBlockId::Object(kind)),
            SubjectRef::Element { block, .. } => Some(block),
            SubjectRef::Cluster { .. } => None,
        }
    }

    /// Its index per hop; `None` for a cluster.
    pub fn element_index(&self) -> Option<ElementIndex> {
        match *self {
            SubjectRef::Placement { block_index, .. } => Some(ElementIndex::new(&[block_index])),
            SubjectRef::Element { index, .. } => Some(index),
            SubjectRef::Cluster { .. } => None,
        }
    }

    /// Its index in its own block; `None` for a cluster.
    pub fn index(&self) -> Option<u32> {
        self.element_index().map(|i| i.own())
    }

    /// Where it is stored; `None` for a cluster.
    pub fn source(&self) -> Option<SubjectSource> {
        match *self {
            SubjectRef::Placement { source, .. } | SubjectRef::Element { source, .. } => Some(source),
            SubjectRef::Cluster { .. } => None,
        }
    }

    /// Whether both are elements of one block instance: one row, one
    /// source, the same parents (`squads[3]/spawn points` is not
    /// `squads[4]/spawn points`).
    pub fn same_block(&self, other: &SubjectRef) -> bool {
        match (self.block_id(), other.block_id(), self.element_index(), other.element_index()) {
            (Some(a), Some(b), Some(i), Some(j)) => a == b && self.source() == other.source() && i.parents() == j.parents(),
            _ => false,
        }
    }

    /// This reference with its own index replaced.
    fn with_own(self, own: u32) -> SubjectRef {
        self.with_hop(None, own)
    }

    /// This reference with the index at `hop` (its own when `None`)
    /// replaced.
    fn with_hop(self, hop: Option<usize>, value: u32) -> SubjectRef {
        let (Some(source), Some(block), Some(index)) = (self.source(), self.block_id(), self.element_index()) else { return self };
        let mut indices = index.as_slice().to_vec();
        let at = hop.unwrap_or(indices.len().saturating_sub(1));
        if let Some(slot) = indices.get_mut(at) {
            *slot = value;
        }
        SubjectRef::element(source, block, ElementIndex::new(&indices))
    }

    /// Where this reference points once `deleted` is removed from its block:
    /// `None` when it is the one removed, one lower when it lay above it in
    /// the same block, else unchanged.
    pub fn after_delete(self, deleted: &SubjectRef) -> Option<SubjectRef> {
        if !self.same_block(deleted) {
            return Some(self);
        }
        match (self.index(), deleted.index()) {
            (Some(mine), Some(gone)) if mine == gone => None,
            (Some(mine), Some(gone)) if mine > gone => Some(self.with_own(mine - 1)),
            _ => Some(self),
        }
    }

    /// Where this reference points once an element is inserted at
    /// `inserted`'s index of its block: one higher at or above it.
    pub fn after_insert(self, inserted: &SubjectRef) -> SubjectRef {
        if !self.same_block(inserted) {
            return self;
        }
        match (self.index(), inserted.index()) {
            (Some(mine), Some(at)) if mine >= at => self.with_own(mine + 1),
            _ => self,
        }
    }

    /// The block hops from the scenario root to its element (the table
    /// row's `block`) in `game`.
    fn hops(&self, game: GameId) -> Option<&'static [&'static str]> {
        row(game, self.block_id()?).map(|r| r.block)
    }

    /// Where this reference points once the element at `indices` (one per
    /// hop of `hops`, outermost first: the block op's path, which need not
    /// be a subject block, such as `["squads"]`) is deleted from `source`'s
    /// tag in `game`: `None` when it is that element or lies inside it, the
    /// index at that hop one lower when it lies inside a later sibling,
    /// else unchanged.
    pub fn after_block_delete(self, game: GameId, source: SubjectSource, hops: &[&str], indices: &[u32]) -> Option<SubjectRef> {
        let Some(at) = self.shared_hop(game, source, hops, indices) else { return Some(self) };
        let mine = self.element_index()?.as_slice()[at];
        let gone = indices[at];
        match mine.cmp(&gone) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(self.with_hop(Some(at), mine - 1)),
            std::cmp::Ordering::Less => Some(self),
        }
    }

    /// The mirror of [`Self::after_block_delete`] for an element inserted
    /// at `indices`: the index at that hop one higher at or after it.
    pub fn after_block_insert(self, game: GameId, source: SubjectSource, hops: &[&str], indices: &[u32]) -> SubjectRef {
        let Some(at) = self.shared_hop(game, source, hops, indices) else { return self };
        let Some(index) = self.element_index() else { return self };
        let mine = index.as_slice()[at];
        if mine >= indices[at] { self.with_hop(Some(at), mine + 1) } else { self }
    }

    /// The hop the op's block is, when this reference lies in that block
    /// of the same tag under the same parents.
    fn shared_hop(&self, game: GameId, source: SubjectSource, hops: &[&str], indices: &[u32]) -> Option<usize> {
        if self.source()? != source || hops.is_empty() || hops.len() != indices.len() {
            return None;
        }
        let mine = self.hops(game)?;
        let index = self.element_index()?;
        let at = hops.len() - 1;
        let inside = mine.len() >= hops.len()
            && index.as_slice().len() == mine.len()
            && mine.iter().zip(hops).all(|(a, b)| a.eq_ignore_ascii_case(b))
            && index.as_slice()[..at] == indices[..at];
        inside.then_some(at)
    }

    /// Whether the tab's own document stores it (a merged element lives in
    /// another tag).
    pub fn is_editable_here(&self) -> bool {
        self.source().is_none_or(SubjectSource::is_scenario)
    }

    /// `scenery[12]`, `scenery@2[12]` (merged source 2),
    /// `SquadSpawnPoint[3/1]` (nested), `cluster 0:5`: what the log and
    /// readouts show, and what [`SubjectRef::parse`] reads.
    pub fn label(&self) -> String {
        let (Some(block), Some(source), Some(index)) = (self.block_id(), self.source(), self.element_index()) else {
            return match *self {
                SubjectRef::Cluster { bsp, cluster } => format!("cluster {bsp}:{cluster}"),
                _ => String::new(),
            };
        };
        let mut out = block_key(block);
        if let SubjectSource::Merged(m) = source {
            let _ = write!(out, "@{m}");
        }
        out.push('[');
        for (k, i) in index.as_slice().iter().enumerate() {
            if k > 0 {
                out.push('/');
            }
            let _ = write!(out, "{i}");
        }
        out.push(']');
        out
    }

    /// A reference from its [`label`](SubjectRef::label), or the shorter
    /// `scenery:12` / `scenery@2:12`.
    pub fn parse(spec: &str) -> Result<SubjectRef, String> {
        let spec = spec.trim();
        if let Some(rest) = spec.strip_prefix("cluster") {
            let (bsp, cluster) = rest.trim().split_once(':').ok_or_else(|| format!("{spec:?}: cluster <bsp>:<cluster>"))?;
            let bsp = bsp.trim().parse().map_err(|_| format!("{spec:?}: bad bsp"))?;
            let cluster = cluster.trim().parse().map_err(|_| format!("{spec:?}: bad cluster"))?;
            return Ok(SubjectRef::Cluster { bsp, cluster });
        }
        let (head, index) = if let Some(open) = spec.find('[') {
            let close = spec.rfind(']').filter(|&c| c > open).ok_or_else(|| format!("{spec:?}: unclosed ["))?;
            (&spec[..open], &spec[open + 1..close])
        } else {
            spec.rsplit_once(':').ok_or_else(|| format!("{spec:?}: <block>[<index>] or <block>:<index>"))?
        };
        let indices: Vec<u32> = index.split('/').map(|i| i.trim().parse()).collect::<Result<_, _>>().map_err(|_| format!("{spec:?}: bad index"))?;
        if indices.is_empty() {
            return Err(format!("{spec:?}: no index"));
        }
        let (name, source) = match head.split_once('@') {
            Some((name, merged)) => (name, SubjectSource::Merged(merged.trim().parse().map_err(|_| format!("{spec:?}: bad source"))?)),
            None => (head, SubjectSource::Scenario),
        };
        let block = block_from_key(name).ok_or_else(|| format!("{spec:?}: no object type or subject block {name:?}"))?;
        Ok(SubjectRef::element(source, block, ElementIndex::new(&indices)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::path::{Path, PathBuf};

    use blam_tags::test_kits::{definition, definitions_root, kit_tags, kit_var};

    use super::*;
    use crate::scenario::scenario::scenario_load;
    use crate::tag_files::BackendTags;

    const GAMES: [GameId; 7] = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn schema(game: GameId, group: &str) -> Option<TagFile> {
        let path = definition(&format!("{}/{group}.json", game.as_str()));
        path.exists().then(|| TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
    }

    fn has_resources(game: GameId) -> bool {
        matches!(game.family(), Some(GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach))
    }

    #[test]
    fn every_row_resolves_in_its_games_definitions() {
        let mut failures = Vec::new();
        for game in GAMES {
            let scenario = schema(game, "scenario").expect("scenario.json");
            let root = scenario.definitions().root_struct();
            let mut resources: HashMap<&str, Option<TagFile>> = HashMap::new();
            let (mut rows, mut resource_rows) = (0, 0);
            for r in rows_for(game) {
                rows += 1;
                for path in unresolved_paths(r, root) {
                    failures.push(format!("{} {:?}: {path}", game.as_str(), r.id));
                }
                if let Some(res) = r.resource.filter(|_| has_resources(game)) {
                    let tag = resources.entry(res.group).or_insert_with(|| schema(game, res.group));
                    match tag {
                        Some(tag) => {
                            resource_rows += 1;
                            for path in unresolved_resource_paths(r, tag.definitions().root_struct()) {
                                failures.push(format!("{} {:?} in {}: {path}", game.as_str(), r.id, res.group));
                            }
                        }
                        None => failures.push(format!("{} {:?}: no {} definition", game.as_str(), r.id, res.group)),
                    }
                }
            }
            eprintln!("{}: {rows} rows, {resource_rows} resource rows", game.as_str());
            // One row per id per game.
            let mut ids: Vec<_> = rows_for(game).map(|r| r.id).collect();
            let n = ids.len();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), n, "{}: an id has two rows", game.as_str());
            // Every object type the engine creates has its row (each game's
            // own creation table: Halo 3's has no arg device,
            // ida_q_halo3_odst.md).
            for kind in ObjectType::creation_order(game) {
                assert!(row(game, SubjectBlockId::Object(kind)).is_some(), "{}: no row for {kind:?}", game.as_str());
            }
        }
        assert!(failures.is_empty(), "unresolved:\n{}", failures.join("\n"));
    }

    #[test]
    fn a_misspelt_field_or_another_games_block_fails() {
        let h3 = schema(GameId::Halo3, "scenario").expect("halo3 scenario.json");
        let root = h3.definitions().root_struct();
        let scenery = *row(GameId::Halo3, SubjectBlockId::Object(ObjectType::Scenery)).expect("scenery row");
        assert!(unresolved_paths(&scenery, root).is_empty());

        let misspelt = SubjectBlock { position: Some("object data/positon"), ..scenery };
        let bad = unresolved_paths(&misspelt, root);
        eprintln!("misspelt: {bad:?}");
        assert_eq!(bad, vec!["object data/positon".to_owned()]);

        // A field of the wrong type is caught too: scale is a real.
        let wrong_type = SubjectBlock { position: Some("object data/scale"), ..scenery };
        assert_eq!(unresolved_paths(&wrong_type, root).len(), 1);

        // Halo 4's dispensers against Halo 3's scenario.
        let dispensers = row(GameId::Halo4, SubjectBlockId::Object(ObjectType::Dispenser)).expect("dispenser row");
        let bad = unresolved_paths(dispensers, root);
        eprintln!("dispensers on halo3: {bad:?}");
        assert_eq!(bad, vec!["dispensers".to_owned()]);
        assert!(row(GameId::Halo3, SubjectBlockId::Object(ObjectType::Dispenser)).is_none());

        // A nested hop that is not there: ODST's spawn points on Halo 3.
        let spawn_points = row(GameId::Halo3Odst, SubjectBlockId::SquadSpawnPoint).expect("spawn point row");
        assert_eq!(unresolved_paths(spawn_points, root), vec!["squads/spawn points".to_owned()]);
    }

    #[test]
    fn element_paths_name_every_hop() {
        let points = row(GameId::Halo3, SubjectBlockId::ScriptPoint).expect("script point row");
        let index = ElementIndex::new(&[0, 2, 5]);
        assert_eq!(points.element_path(&index), "scripting data[0]/point sets[2]/points[5]");
        assert_eq!(points.field_path(&index, "position"), "scripting data[0]/point sets[2]/points[5]/position");
        assert_eq!((index.own(), index.parents()), (5, &[0, 2][..]));
        assert_ne!(index, ElementIndex::new(&[0, 2, 6]));
    }

    // --- Kits ---------------------------------------------------------------

    const KITS: [GameId; 7] = [
        GameId::HaloCe,
        GameId::Halo2,
        GameId::Halo3,
        GameId::Halo3Odst,
        GameId::HaloReach,
        GameId::Halo4,
        GameId::Halo2Amp,
    ];

    fn kit(game: GameId) -> Option<BackendTags> {
        kit_tags(kit_var(game)?).map(|tags| BackendTags::kit_folder(game, tags, definitions_root()))
    }

    /// Every `.scenario` under `dir`, as tag paths (`\`, no extension).
    fn scenarios(tags: &Path) -> Vec<String> {
        fn visit(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else { return };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    visit(&path, out);
                } else if path.extension().is_some_and(|e| e == "scenario") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        visit(tags, &mut files);
        let mut out: Vec<String> = files
            .iter()
            .filter_map(|f| f.strip_prefix(tags).ok())
            .map(|r| r.with_extension("").components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("\\"))
            .collect();
        out.sort();
        out
    }

    /// What a kit tag's own layout lacks for a row, judged against the
    /// game's current definitions: an absence the definitions also lack is
    /// the row's mistake (a misspelt or another game's block), so a failure;
    /// one they have is the tag's older layout (informational).
    fn judge_absent(defs: TagStructDefinition<'_>, what: &str, absent: &str, failures: &mut Vec<String>) -> bool {
        if def_field(defs, absent).is_some() {
            true
        } else {
            failures.push(format!("{what}: {absent} (absent in the definitions too)"));
            false
        }
    }

    /// One tag, the given rows: layout check and read. Genuine misses go to
    /// `failures`; absences the definitions confirm are counted.
    #[allow(clippy::too_many_arguments)]
    fn check_kit_tag(
        game: GameId,
        defs: TagStructDefinition<'_>,
        path: &str,
        tag: &TagFile,
        rows: &[&'static SubjectBlock],
        failures: &mut Vec<String>,
        absent: &mut BTreeMap<String, usize>,
        defaulted: &mut usize,
    ) {
        let root = tag.definitions().root_struct();
        for r in rows {
            let check = layout_paths(r, root);
            for bad in check.unresolved {
                failures.push(format!("{}: {path}: {:?}: {bad}", game.as_str(), r.id));
            }
            for a in check.absent {
                if judge_absent(defs, &format!("{}: {path}: {:?}", game.as_str(), r.id), &a, failures) {
                    *absent.entry(format!("layout {a}")).or_default() += 1;
                }
            }
        }
        let table = read_layers(game, rows.iter().copied(), &[Layer { root: tag.root(), source: PlacementSource::Scenario, kind: LayerKind::Root }], &[], &[]);
        for u in &table.unresolved {
            failures.push(format!("{}: {path}: read {:?}: {}", game.as_str(), u.id, u.path));
        }
        for a in &table.absent_in_layout {
            if judge_absent(defs, &format!("{}: {path}: read {:?}", game.as_str(), a.id), &a.path, failures) {
                *absent.entry(format!("read {}", a.path)).or_default() += 1;
            }
        }
        *defaulted += table.blocks.iter().flat_map(|b| &b.elements).filter(|e| !e.defaulted.is_empty()).count();
    }

    /// Every kit scenario: each row's paths resolve in the tag's own layout
    /// or are absent from it because the layout is older (proven by the
    /// game's definitions having them), and reading it leaves nothing
    /// unresolved. Counts printed per row, absences per game.
    #[test]
    fn every_kit_scenario_resolves_every_row() {
        let mut failures = Vec::new();
        for game in KITS {
            let Some(k) = kit(game) else {
                eprintln!("{}: kit unset, skipped", game.as_str());
                continue;
            };
            let defs_tag = schema(game, "scenario").expect("scenario.json");
            let defs = defs_tag.definitions().root_struct();
            let rows: Vec<&'static SubjectBlock> = rows_for(game).collect();
            let paths = scenarios(k.tags());
            let mut totals: BTreeMap<String, usize> = BTreeMap::new();
            let mut absent: BTreeMap<String, usize> = BTreeMap::new();
            let mut defaulted = 0;
            let mut read = 0;
            for path in &paths {
                let tag = match k.read_tag_shared("scenario", path) {
                    Ok(tag) => tag,
                    Err(e) => {
                        failures.push(format!("{}: {path}: {e}", game.as_str()));
                        continue;
                    }
                };
                read += 1;
                check_kit_tag(game, defs, path, &tag, &rows, &mut failures, &mut absent, &mut defaulted);
                let table = read_subjects(tag.root(), game);
                for b in &table.blocks {
                    *totals.entry(b.row.label.to_owned()).or_default() += b.elements.len();
                }
            }
            eprintln!("{}: {read} of {} scenarios", game.as_str(), paths.len());
            for (label, n) in &totals {
                eprintln!("    {label:<36} {n:>8}");
            }
            let tags_absent: usize = absent.iter().filter(|(k, _)| k.starts_with("layout ")).map(|(_, n)| n).sum();
            eprintln!("  absent in layout: {tags_absent} (row, tag) pairs; {defaulted} elements read optional fields as defaults");
            for (what, n) in &absent {
                eprintln!("    {what:<52} {n:>6}");
            }
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    /// The controls for the kit check: a misspelt field, another game's
    /// block, and a block no definition has are failures on a real kit tag,
    /// never absences of an older layout.
    #[test]
    fn kit_check_controls_fail() {
        let mut ran = 0;
        if let Some(k) = kit(GameId::Halo3) {
            let path = "levels\\multi\\guardian\\guardian";
            let tag = k.read_tag_shared("scenario", path).expect("guardian");
            let defs_tag = schema(GameId::Halo3, "scenario").expect("halo3 scenario.json");
            let defs = defs_tag.definitions().root_struct();
            let scenery = *row(GameId::Halo3, SubjectBlockId::Object(ObjectType::Scenery)).expect("scenery row");
            let run = |r: SubjectBlock| {
                let (mut failures, mut absent, mut defaulted) = (Vec::new(), BTreeMap::new(), 0);
                let r: &'static SubjectBlock = Box::leak(Box::new(r));
                check_kit_tag(GameId::Halo3, defs, path, &tag, &[r], &mut failures, &mut absent, &mut defaulted);
                failures
            };
            assert!(run(scenery).is_empty(), "the real row passes");
            // Misspelt: a genuine miss, in the layout check and in the read.
            let misspelt = run(SubjectBlock { position: Some("object data/positon"), ..scenery });
            eprintln!("misspelt on guardian: {misspelt:?}");
            assert!(misspelt.iter().any(|f| f.ends_with(": object data/positon")) && misspelt.iter().any(|f| f.contains(": read ")));
            // Another game's block: absent from the tag and from Halo 3's
            // definitions.
            let dispensers = *row(GameId::Halo4, SubjectBlockId::Object(ObjectType::Dispenser)).expect("dispenser row");
            let wrong_game = run(dispensers);
            eprintln!("halo4 dispensers on guardian: {wrong_game:?}");
            assert!(!wrong_game.is_empty() && wrong_game.iter().all(|f| f.contains("absent in the definitions too")));
            // A nested hop no definition has.
            let points = *row(GameId::Halo3, SubjectBlockId::ScriptPoint).expect("script point row");
            let nested = run(SubjectBlock { block: &["scripting data", "point sets", "pointz"], ..points });
            eprintln!("nested on guardian: {nested:?}");
            assert!(nested.iter().any(|f| f.contains("scripting data/point sets/pointz (absent in the definitions too)")));
            ran += 1;
        }
        if let Some(k) = kit(GameId::Halo3Odst) {
            // A row absent in the definitions, not just the tag: on a tag
            // whose older layout lacks `arg devices` (so the real row is an
            // informational absence), a misspelt block still fails.
            let defs_tag = schema(GameId::Halo3Odst, "scenario").expect("odst scenario.json");
            let defs = defs_tag.definitions().root_struct();
            let arg = *row(GameId::Halo3Odst, SubjectBlockId::Object(ObjectType::ArgDevice)).expect("arg device row");
            let old = scenarios(k.tags()).into_iter().find_map(|p| {
                let tag = k.read_tag_shared("scenario", &p).ok()?;
                layout_paths(&arg, tag.definitions().root_struct()).absent.contains(&"arg devices".to_owned()).then_some((p, tag))
            });
            let (path, tag) = old.expect("an ODST kit scenario in a layout before arg devices");
            let run = |r: SubjectBlock| {
                let (mut failures, mut absent, mut defaulted) = (Vec::new(), BTreeMap::new(), 0);
                let r: &'static SubjectBlock = Box::leak(Box::new(r));
                check_kit_tag(GameId::Halo3Odst, defs, &path, &tag, &[r], &mut failures, &mut absent, &mut defaulted);
                (failures, absent)
            };
            let (failures, absent) = run(arg);
            eprintln!("{path}: real arg devices row: absent {absent:?}");
            assert!(failures.is_empty() && absent.get("read arg devices") == Some(&1));
            let (failures, _) = run(SubjectBlock { block: &["arg devicez"], ..arg });
            eprintln!("{path}: misspelt arg devices row: {failures:?}");
            assert_eq!(failures.len(), 2, "layout and read both fail");
            assert!(failures.iter().all(|f| f.contains("arg devicez (absent in the definitions too)")));
            ran += 1;
        }
        if ran == 0 {
            eprintln!("no Halo 3 / ODST kit: controls skipped");
        }
    }

    /// The merged table against `scenario_load`: per object type and source
    /// the counts agree (so the rows and `read_placements` name the same
    /// blocks), and so do light volumes, decals, cutscene flags and
    /// cubemaps. The scenario tag alone (the document) must disagree where
    /// a resource replaced its inline copy.
    fn agree_with_scenario_load(k: &mut BackendTags, path: &str) -> SubjectTable {
        let model = scenario_load(k, path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let table = read_subjects_merged(k, path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        assert!(table.unresolved.is_empty(), "{path}: {:?}", table.unresolved);
        let structure_meta = |s: PlacementSource| match s {
            PlacementSource::Merged(i) => model.merges.sources.get(i as usize).is_some_and(|m| m.group == "structure_meta"),
            PlacementSource::Scenario => false,
        };
        let mut want: BTreeMap<(ObjectType, String), usize> = BTreeMap::new();
        for p in model.placements.iter().filter(|p| !structure_meta(p.source)) {
            *want.entry((p.kind, format!("{:?}", p.source))).or_default() += 1;
        }
        let mut got: BTreeMap<(ObjectType, String), usize> = BTreeMap::new();
        for b in &table.blocks {
            if let SubjectBlockId::Object(kind) = b.row.id {
                for e in &b.elements {
                    *got.entry((kind, format!("{:?}", e.source))).or_default() += 1;
                }
            }
        }
        let total: usize = got.values().sum();
        eprintln!("{path}: {total} placements, {} merged tags", table.merges.sources.len());
        for block in table.blocks.iter().filter(|b| !b.elements.is_empty()) {
            eprintln!("    {:<36} {:>8}", block.row.label, block.elements.len());
        }
        // Halo 4's `structure_meta` merge deletes the scenario's structure
        // placements of each BSP it copies (`CopyObjects`); this table keeps
        // them (the document holds them), so only the totals compare there.
        let deleted = model.structure_meta.as_ref().map_or(0, |m| m.placements_deleted);
        if deleted == 0 {
            assert_eq!(got, want, "{path}: placements per type and source");
        } else {
            eprintln!("    structure_meta deleted {deleted} structure placements");
            assert_eq!(total, want.values().sum::<usize>() + deleted, "{path}: placements");
        }
        // The shared merge order: every source `scenario_load` logged is
        // the same tag at the same index here.
        for (i, s) in model.merges.sources.iter().filter(|s| s.group != "structure_meta").enumerate() {
            let mine = &table.merges.sources[i];
            assert_eq!((&mine.group, &mine.path), (&s.group, &s.path), "{path}: merge source {i}");
        }
        assert_eq!(table.count(SubjectBlockId::LightVolume), model.light_volumes.len(), "{path}: light volumes");
        assert_eq!(table.count(SubjectBlockId::Decal), model.decals.len(), "{path}: decals");
        let flags = model.cutscene_flags.len() - model_structure_meta_flags(&model);
        assert_eq!(table.count(SubjectBlockId::CutsceneFlag), flags, "{path}: cutscene flags");
        if row(table.game, SubjectBlockId::Cubemap).is_some() {
            assert_eq!(table.count(SubjectBlockId::Cubemap), model.cubemaps.len(), "{path}: cubemaps");
        }
        table
    }

    /// Halo 4's `structure_meta` merge appends cutscene flags this table
    /// does not read.
    fn model_structure_meta_flags(model: &crate::scenario::scenario::ScenarioModel) -> usize {
        model.structure_meta.as_ref().map_or(0, |m| m.flags_added)
    }

    /// The direct read: the scenario tag's own block, by its length.
    fn direct_count(k: &mut BackendTags, path: &str, block: &str) -> usize {
        let tag = k.read_tag_shared("scenario", path).unwrap_or_else(|e| panic!("{path}: {e}"));
        tag.root().field_path(block).and_then(|f| f.as_block()).map_or(0, |b| b.len())
    }

    #[test]
    fn gate_levels_agree_with_scenario_load_and_a_direct_read() {
        let levels: [(GameId, &[&str]); 7] = [
            (GameId::HaloCe, &["levels\\a10\\a10", "levels\\test\\beavercreek\\beavercreek"]),
            (GameId::Halo2, &["scenarios\\solo\\07a_highcharity\\07a_highcharity", "scenarios\\multi\\lockout\\lockout"]),
            (GameId::Halo3, &["levels\\multi\\guardian\\guardian", "levels\\solo\\040_voi\\040_voi", "levels\\multi\\riverworld\\riverworld"]),
            (GameId::Halo3Odst, &["levels\\atlas\\sc100\\sc100", "levels\\atlas\\h100\\h100"]),
            (GameId::HaloReach, &["levels\\solo\\m60\\m60", "levels\\multi\\52_ivory_tower\\52_ivory_tower"]),
            (GameId::Halo4, &["levels\\multi\\ca_warhouse\\ca_warhouse"]),
            (GameId::Halo2Amp, &[]),
        ];
        for (game, paths) in levels {
            let Some(mut k) = kit(game) else { continue };
            for path in paths {
                if k.read_tag_shared("scenario", path).is_err() {
                    eprintln!("{}: {path}: not in this kit", game.as_str());
                    continue;
                }
                let table = agree_with_scenario_load(&mut k, path);
                // Player starts: the scenario's own block, plus each Halo 4
                // child's (Halo CE's children never add theirs; no resource
                // owns the block).
                let mut direct = direct_count(&mut k, path, "player starting locations");
                if game.family() == Some(GameFamily::Halo4) {
                    for child in table.merges.sources.iter().filter(|s| s.group == "scenario") {
                        direct += direct_count(&mut k, &child.path, "player starting locations");
                    }
                }
                eprintln!("    player starting locations {} (direct {direct})", table.count(SubjectBlockId::PlayerStartingLocation));
                assert_eq!(table.count(SubjectBlockId::PlayerStartingLocation), direct, "{path}");
            }
        }
    }

    /// A level with known player starts: the count is not zero (so the
    /// equality above is not two empty reads agreeing), and the document
    /// read disagrees with the merged one where a resource won.
    #[test]
    fn known_levels_counts_and_the_document_disagreeing() {
        if let Some(mut k) = kit(GameId::Halo3) {
            // A campaign level: its players start somewhere.
            let path = "levels\\solo\\040_voi\\040_voi";
            let table = read_subjects_merged(&k, path).expect("040_voi");
            let direct = direct_count(&mut k, path, "player starting locations");
            eprintln!("040_voi: {} player starts (direct {direct})", table.count(SubjectBlockId::PlayerStartingLocation));
            assert!(direct > 0);
            assert_eq!(table.count(SubjectBlockId::PlayerStartingLocation), direct);

            // riverworld's inline scenery is 143 and crates 82; the scenery
            // resource holds 142 and 102 and wins (2-h3 §1.8).
            let path = "levels\\multi\\riverworld\\riverworld";
            let tag = k.read_tag_shared("scenario", path).expect("riverworld");
            let document = read_subjects(tag.root(), GameId::Halo3);
            let merged = read_subjects_merged(&k, path).expect("riverworld merged");
            let scenery = SubjectBlockId::Object(ObjectType::Scenery);
            let crates = SubjectBlockId::Object(ObjectType::Crate);
            eprintln!(
                "riverworld: document scenery {} crates {}, merged {} {}",
                document.count(scenery),
                document.count(crates),
                merged.count(scenery),
                merged.count(crates)
            );
            assert_eq!((document.count(scenery), document.count(crates)), (143, 82));
            assert_eq!((merged.count(scenery), merged.count(crates)), (142, 102));
            assert!(merged.block(scenery).expect("scenery").elements.iter().all(|e| e.source != PlacementSource::Scenario));
            // The resource's own palette names the tags.
            assert!(merged.block(scenery).expect("scenery").elements.iter().any(|e| e.definition.is_some()));
        }
        if let Some(k) = kit(GameId::HaloCe) {
            let path = "levels\\a10\\a10";
            let table = read_subjects_merged(&k, path).expect("a10");
            let own = table
                .blocks
                .iter()
                .filter(|b| matches!(b.row.id, SubjectBlockId::Object(_)))
                .flat_map(|b| &b.elements)
                .filter(|e| e.source == PlacementSource::Scenario)
                .count();
            eprintln!("a10: {own} placements from the root, {} children", table.merges.sources.len());
            // Its 602 own placements; the four children are not merged (Sapien).
            assert_eq!((own, table.merges.sources.len()), (602, 0));
        }
    }
}

#[cfg(test)]
mod subject_ref_tests {
    use super::*;

    fn scenery(i: u32) -> SubjectRef {
        SubjectRef::Placement { source: SubjectSource::Scenario, kind: ObjectType::Scenery, block_index: i }
    }

    fn spawn_point(squad: u32, point: u32) -> SubjectRef {
        SubjectRef::element(SubjectSource::Scenario, SubjectBlockId::SquadSpawnPoint, ElementIndex::new(&[squad, point]))
    }

    /// A delete at 2 removes 2 and shifts 5 to 4; below it and other blocks
    /// stay. Control: the same index in another block (a biped, a merged
    /// scenery, an element, a spawn point of another squad) is untouched.
    #[test]
    fn a_delete_removes_its_own_and_shifts_only_those_above_in_its_block() {
        let gone = scenery(2);
        assert_eq!(scenery(2).after_delete(&gone), None);
        assert_eq!(scenery(5).after_delete(&gone), Some(scenery(4)));
        assert_eq!(scenery(1).after_delete(&gone), Some(scenery(1)));
        let biped = SubjectRef::Placement { source: SubjectSource::Scenario, kind: ObjectType::Biped, block_index: 5 };
        let merged = SubjectRef::Placement { source: SubjectSource::Merged(0), kind: ObjectType::Scenery, block_index: 5 };
        let element = SubjectRef::element(SubjectSource::Scenario, SubjectBlockId::TriggerVolume, ElementIndex::new(&[5]));
        for other in [biped, merged, element] {
            assert_eq!(other.after_delete(&gone), Some(other), "{other:?}");
            assert_eq!(other.after_insert(&gone), other, "{other:?}");
        }
        assert_eq!(scenery(2).after_insert(&gone), scenery(3), "at the insert point it moves up");
        assert_eq!(scenery(1).after_insert(&gone), scenery(1));
        // Nested: only the same squad's points move.
        assert_eq!(spawn_point(3, 4).after_delete(&spawn_point(3, 1)), Some(spawn_point(3, 3)));
        assert_eq!(spawn_point(4, 4).after_delete(&spawn_point(3, 1)), Some(spawn_point(4, 4)), "another squad's points stay");
    }

    /// Deleting squad 3 by its block path drops its spawn points and moves
    /// squad 5's down to squad 4; control: a delete in another block path
    /// or another tag leaves them.
    #[test]
    fn a_parent_delete_by_path_removes_its_children_and_shifts_later_ones() {
        let game = GameId::Halo3Odst;
        let Some(hops) = row(game, SubjectBlockId::SquadSpawnPoint).map(|r| r.block) else {
            eprintln!("skip: the subject table has no ODST spawn point row");
            return;
        };
        let squads = &hops[..1];
        let source = SubjectSource::Scenario;
        assert_eq!(spawn_point(3, 1).after_block_delete(game, source, squads, &[3]), None);
        assert_eq!(spawn_point(5, 1).after_block_delete(game, source, squads, &[3]), Some(spawn_point(4, 1)));
        assert_eq!(spawn_point(2, 1).after_block_delete(game, source, squads, &[3]), Some(spawn_point(2, 1)));
        assert_eq!(spawn_point(5, 1).after_block_insert(game, source, squads, &[3]), spawn_point(6, 1));
        assert_eq!(spawn_point(5, 1).after_block_delete(game, source, &["zones"], &[3]), Some(spawn_point(5, 1)));
        assert_eq!(spawn_point(5, 1).after_block_delete(game, SubjectSource::Merged(0), squads, &[3]), Some(spawn_point(5, 1)));
    }

    #[test]
    fn labels_parse_back_and_unknown_names_are_refused() {
        let cases = [
            scenery(12),
            SubjectRef::Placement { source: SubjectSource::Merged(2), kind: ObjectType::SoundScenery, block_index: 0 },
            SubjectRef::element(SubjectSource::Scenario, SubjectBlockId::TriggerVolume, ElementIndex::new(&[3])),
            spawn_point(3, 1),
            SubjectRef::Cluster { bsp: 1, cluster: 40 },
        ];
        for case in cases {
            assert_eq!(SubjectRef::parse(&case.label()), Ok(case), "{}", case.label());
        }
        assert_eq!(SubjectRef::parse("Scenery:7"), Ok(scenery(7)));
        assert!(SubjectRef::parse("dispensers[1]").is_err(), "control: no such block");
        assert!(SubjectRef::parse("scenery").is_err());
        for kind in OBJECT_TYPES {
            assert_eq!(object_type_from_key(object_type_key(kind)), Some(kind));
        }
        // The two spellings of a placement are one reference.
        assert_eq!(SubjectRef::element(SubjectSource::Scenario, SubjectBlockId::Object(ObjectType::Scenery), ElementIndex::new(&[12])), scenery(12));
    }
}
