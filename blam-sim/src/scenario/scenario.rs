//! The scenario model: the scenario tag read through its generated type, with
//! its resource tags or child scenarios merged in, and every placement in one
//! list (Ares `scenario/scenario.cpp`).
//!
//! Per family: resource merge for Halo 2, Halo 3, ODST and Reach (the
//! resource wins; inline blocks count only where the resource reference is
//! NONE, [`crate::scenario::scenario_resources`]); child append for Halo 4
//! ([`crate::scenario::scenario_children_halo4`]). Halo CE's children are not
//! merged, as in Sapien ([`crate::scenario::scenario_children_halo1`]). Placement flags are read by
//! option name. Owned by package E-A.
//!
//! # How a merge is modelled
//!
//! The engine merges tag blocks in memory and rewrites indices through
//! remap tables. Here every source of blocks (the scenario itself, a
//! resource tag, a child scenario) is a [`Layer`] read once, with index maps
//! from its own block order into the merged model's for object names,
//! editor folders and structure BSPs. Palette indices are resolved inside
//! their own layer to a [`TagReference`], so a placement never carries a palette
//! index that needs remapping. Device-group and palette indices into
//! appended blocks are rebased by the merged count before the layer, as an
//! append does.

use std::collections::HashMap;

use blam_tags::game::GameId;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealQuaternion, RealRgbColor, RgbColor};
use blam_tags::{TagFieldData, TagStruct};
use blam_tags_definitions::editor::editor_scenario_definitions::ScenarioEditorFolder;
use blam_tags_definitions::objects::object_definitions::MultiplayerObjectPropertiesDefinitionGameEnginePlacementFlags as GenEngine;
use blam_tags_definitions::runtime::{FlagStorage, TagBlockIndex, TagFlags, TagReference, TagStructDecode};
use blam_tags_definitions::scenario::scenario_cubemap_definitions::ScenarioCubemapInfo;
use blam_tags_definitions::scenario::scenario_decorator_definitions::ScenarioNewDecoratorDefinition;
use blam_tags_definitions::scenario::scenario_definitions::{
    ManualBspFlagsReferences, ScenarioClusterData as GenClusterData, ScenarioCutsceneFlag, ScenarioDecal as GenDecal,
    ScenarioDecalPaletteEntry, ScenarioDecoratorSetPaletteEntryBlockStruct, ScenarioLightFixtureBlockStruct,
    ScenarioObjectName as GenObjectName, ScenarioStructureBspReference, ScenarioStructureBspReferenceFlags,
    ScenarioZoneSet as GenZoneSet, ScenarioZoneSetClusterPvs, ScenarioZoneSetPvs as GenZoneSetPvs, ScenarioZoneSetPvsFlags,
};
use blam_tags_definitions::scenario::scenario_object_definitions::{
    ScenarioArgDeviceBlock, ScenarioControlBlock, ScenarioCrate, ScenarioCreature, ScenarioCreature2, ScenarioCreature2Flags,
    ScenarioCreature3, ScenarioCreature3MultiplayerSpawnFlags as CeVehicleSpawn, ScenarioCreature4, ScenarioCreature5,
    ScenarioCreature6, ScenarioCreature7, ScenarioCreature8, ScenarioCreature9, ScenarioCreature10, ScenarioCreatureNotPlaced,
    ScenarioDeviceDatum, ScenarioDeviceDatumFlags, ScenarioDeviceGroup as GenDeviceGroup, ScenarioDeviceGroupFlags,
    ScenarioDispenserBlock, ScenarioMachineBlock, ScenarioMachineBlockFlags, ScenarioMultiplayerObjectProperties,
    ScenarioMultiplayerObjectPropertiesGameEngineSymmetricPlacement as GenSymmetry,
    ScenarioMultiplayerObjectPropertiesSpawnFlags as GenSpawnFlags, ScenarioObjectDatumStruct,
    ScenarioObjectDatumStructBspPolicy, ScenarioObjectDatumStructPlacementFlags as GenPlacementFlags,
    ScenarioObjectIdStructSource, ScenarioObjectPaletteEntry, ScenarioObjectPermutationStruct,
    ScenarioObjectPermutationStructActiveChangeColors as ChangeColor, ScenarioSceneryDatumValidMultiplayerGames,
    ScenarioSpawnerBlock, ScenarioTerminal, ScenarioUnitDatum, ScenarioUnitDatumFlags,
};
use blam_tags_definitions::scenario::scenario_resource_definitions::{
    ScenarioDeviceStruct2Flags, ScenarioLightFixtureBlockStruct as H2ResourceLightFixture,
};
use blam_tags_definitions::structures::structure_bsp_definitions::{
    ScenarioCameraFxPaletteEntry, ScenarioWeatherPaletteEntry, StructureAtmospherePaletteEntry,
};

use crate::objects::object_placement::{GameEngine, ObjectType};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_zone_sets::{BspSelection, ZoneSetMode, sapien_initial_selection, scenario_postprocess_zone_sets};
use blam_tags::game::GameFamily;
use crate::scenario::scenario_level_digest::LevelDigest;
use crate::scenario::scenario_lights::{LightShape, custom_geometry};
use crate::scenario::scenario_sky::ScenarioSky;
use crate::tag_files::{TagLoadError, BackendTags, decode_block};

/// A scenario with its resources merged: everything a level load needs from
/// the scenario tag, owned and `Send`.
#[derive(Debug, Clone)]
pub struct ScenarioModel {
    pub game: GameId,
    pub family: GameFamily,
    /// The scenario's tag path.
    pub path: String,
    /// Path, lightmap reference, default sky, cubemap bitmaps, wind, default
    /// instance fade.
    pub bsps: Vec<ScenarioBsp>,
    /// Name, BSP mask, PVS index, flags (by option name). As stored: run
    /// [`crate::scenario::scenario_zone_sets::scenario_postprocess_zone_sets`]
    /// for the list an editor or a cache build works with.
    pub zone_sets: Vec<ZoneSet>,
    /// Checksums, version, audio arrays, attached and visible sky, portal to
    /// device map.
    pub zone_set_pvs: Vec<ZoneSetPvs>,
    pub skies: Vec<ScenarioSky>,
    /// One list, tagged by [`ObjectType`]; palettes resolved to [`TagReference`].
    /// In the family's creation order: object types in the engine's enum
    /// order, each block in element order.
    pub placements: Vec<Placement>,
    pub object_names: Vec<ObjectName>,
    pub device_groups: Vec<DeviceGroup>,
    pub decals: Vec<ScenarioDecal>,
    pub decorators: Vec<DecoratorSet>,
    pub light_volumes: Vec<LightPlacement>,
    pub cubemaps: Vec<ScenarioCubemap>,
    pub cluster_data: Vec<ScenarioClusterData>,
    pub atmosphere_palette: Vec<TagReference>,
    pub camera_fx_palette: Vec<TagReference>,
    pub weather_palette: Vec<TagReference>,
    /// `audio_cluster*` naming, for PVS repair.
    pub cutscene_flags: Vec<CutsceneFlag>,
    pub structure_seams: Option<TagReference>,
    /// The scenario lightmap (`new lightmaps`, Halo 3 on).
    pub lightmap: Option<TagReference>,
    /// Halo 2's `global lighting`.
    pub global_lighting: Option<TagReference>,
    /// A change to either reference rebuilds the level's atmosphere passes.
    pub performance_throttles: Option<TagReference>,
    /// `atmosphere globals` and `camera effects`: the scenario's own from
    /// Halo 3 to Reach, the first a child scenario gives in Halo 4, as the
    /// atmosphere and camera FX assembly reads them.
    pub atmosphere_globals: Option<TagReference>,
    pub camera_effects: Option<TagReference>,
    /// What the level reads of the scenario beside this model's fields.
    pub level_digest: LevelDigest,
    /// `editor folders`, merged as the object names are.
    pub editor_folders: Vec<EditorFolder>,
    /// What came from which resource or child scenario.
    pub merges: MergeLog,
    /// Halo 4: what the `structure_meta` merge added beside placements,
    /// names and cutscene flags (attached effects, lens flares, light cones,
    /// airprobes); `None` for the other games.
    pub structure_meta: Option<crate::scenario::structure_meta_halo4::StructureMetaMerge>,
}

/// One of the scenario's structure BSPs.
#[derive(Debug, Clone, Default)]
pub struct ScenarioBsp {
    pub structure: Option<TagReference>,
    /// Halo 2's `structure lightmap`; later games find their lightmap through
    /// [`ScenarioModel::lightmap`].
    pub lightmap: Option<TagReference>,
    /// `default sky`, a [`ScenarioModel::skies`] index (Halo 3 on).
    pub default_sky: Option<u16>,
    /// `flags`: `default sky enabled`.
    pub default_sky_enabled: bool,
    /// `cubemap bitmap group reference` (Halo 3, ODST, Reach) or
    /// `bsp specific cubemap` (Halo 4).
    pub cubemap_bitmaps: Option<TagReference>,
    pub wind: Option<TagReference>,
    /// `default instance fade start / end pixels` (Halo 3, ODST, Reach).
    pub default_instance_fade: Option<(i16, i16)>,
    /// `structure lighting_info` (Halo 3 on).
    pub lighting_info: Option<TagReference>,
    /// Halo 4's `structure metadata`.
    pub structure_metadata: Option<TagReference>,
}

/// One zone set.
#[derive(Debug, Clone, Default)]
pub struct ZoneSet {
    pub name: String,
    /// `bsp zone flags`.
    pub bsps: BspMask,
    /// `zone set pvs index`.
    pub pvs_index: Option<u16>,
    /// Flag `debug purposes only` (0x2).
    pub debug_purposes_only: bool,
    /// Flag `interal zone set` (0x4): a set the postprocess generated.
    pub internal: bool,
    /// Flag `begin loading next level`.
    pub begin_loading_next_level: bool,
    /// Flag `disable sky clearing` (Halo 4).
    pub disable_sky_clearing: bool,
    /// Flag `override sky clear color` (Halo 4).
    pub override_sky_clear_color: bool,
    pub required_designer_zones: u32,
    pub forbidden_designer_zones: u32,
    pub cinematic_zones: u32,
}

/// One zone set's stored PVS.
#[derive(Debug, Clone, Default)]
pub struct ZoneSetPvs {
    /// `structure bsp mask`.
    pub bsps: BspMask,
    pub version: i16,
    /// Flag `empty debug pvs`.
    pub empty_debug_pvs: bool,
    /// Per BSP of the mask, lowest first: the import checksum it was built
    /// against.
    pub checksums: Vec<i32>,
    /// Per BSP of the mask, lowest first.
    pub bsp_pvs: Vec<ZoneSetBspPvs>,
    /// Per BSP, indexed by the BSP's *scenario* index (not its place in the
    /// mask): the doors and the game portals they drive
    /// (`structure_portal_device_mapping_block[structure_bsp_index]`).
    pub portal_device_map: Vec<PortalDeviceMap>,
}

/// One BSP's rows of a zone set's PVS.
#[derive(Debug, Clone, Default)]
pub struct ZoneSetBspPvs {
    /// Per cluster, per BSP of the zone set: the visible clusters' bits.
    pub cluster_pvs: Vec<Vec<Vec<u32>>>,
    /// The same with every door closed.
    pub cluster_pvs_doors_closed: Vec<Vec<Vec<u32>>>,
    /// Per cluster: the sky attached to it (Halo 3, ODST, Reach).
    pub attached_sky: Vec<Option<u16>>,
    /// Per cluster: the sky visible from it.
    pub visible_sky: Vec<Option<u16>>,
    pub multiple_skies_visible: Vec<u32>,
    /// Halo 3 and ODST: per cluster, the audio clusters' bits.
    pub audio_bit_vector: Vec<u32>,
    /// Halo 3 and ODST: per cluster, its audio neighbours as stored.
    pub audio_neighbors: Vec<Vec<u8>>,
}

/// One BSP's door to portal map.
#[derive(Debug, Clone, Default)]
pub struct PortalDeviceMap {
    pub devices: Vec<DevicePortals>,
    pub game_portal_to_portal: Vec<i16>,
}

/// A door machine and the game portals it opens.
#[derive(Debug, Clone, Default)]
pub struct DevicePortals {
    pub unique_id: u32,
    pub origin_bsp: Option<BspIndex>,
    pub first_game_portal: i16,
    pub game_portal_count: i16,
}

/// A placed object of any type.
#[derive(Debug, Clone)]
pub struct Placement {
    pub kind: ObjectType,
    pub definition: Option<TagReference>,
    /// An [`ScenarioModel::object_names`] index.
    pub name: Option<u16>,
    pub position: RealPoint3d,
    pub rotation: RealEulerAngles3d,
    /// As stored; 0 and below mean 1.0 to the engine ([`Placement::scale_or_one`]).
    pub scale: f32,
    pub flags: PlacementFlags,
    /// `can attach to bsp flags` as stored (Halo 3 on), in the merged
    /// scenario's BSP order. Zero in most loose tags: the tools compute it.
    pub stored_can_attach: BspMask,
    /// `manual bsp flags` (Halo 2 on); Halo 4's rebuilt from its references.
    pub manual_bsps: BspMask,
    /// `object id / origin bsp index`, in the merged scenario's BSP order.
    pub origin_bsp: Option<BspIndex>,
    /// `object id / unique id`.
    pub unique_id: u32,
    /// Where this placement was read from.
    pub source: PlacementSource,
    /// An [`ScenarioModel::editor_folders`] index.
    pub editor_folder: Option<u16>,
    pub parent: Option<ParentRef>,
    /// `permutation data / variant name`; Halo CE's `desired permutation`
    /// as its number.
    pub variant: Option<String>,
    /// The four colours of `permutation data` when an `active change colors`
    /// bit is set (white where its bit is clear); `None` where none is.
    pub change_colors: Option<[RealRgbColor; 4]>,
    pub device: Option<DeviceData>,
    pub multiplayer: Option<MultiplayerData>,
    /// `object id / source` (Halo 2 on).
    pub id_source: Option<ObjectIdSource>,
    /// `bsp policy` (Halo 2 on).
    pub bsp_policy: BspPolicy,
    /// The placement's index in its own block, as stored.
    pub block_index: u32,
    /// The definition's bounding sphere (offset from the placement origin in
    /// object space, radius before scale), when a caller has read it; the
    /// BSP tests then use it as the tools do.
    pub bounds: Option<(RealPoint3d, f32)>,
}

impl Placement {
    /// The scale the engine applies: a stored 0 or less is 1.0 (H2 M
    /// `0x8E6D80`, H3 G `0x18037867C`).
    pub fn scale_or_one(&self) -> f32 {
        if self.scale > 0.0 { self.scale } else { 1.0 }
    }
}

/// A placement's flags, read by option name (Halo 3 files carry 12 options
/// where the binaries test 9 bits).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacementFlags {
    /// `not automatically`; Halo CE's `not placed / automatically`.
    pub not_automatically: bool,
    pub startup: bool,
    pub never_placed: bool,
    pub pvs_bound: bool,
    /// A unit's `dead`.
    pub dead: bool,
    pub create_at_rest: bool,
    pub lock_type_to_env_object: bool,
    pub lock_transform_to_env_object: bool,
    pub lock_name_to_env_object: bool,
    pub store_orientations: bool,
    pub attach_physically: bool,
    /// ODST's `render as default in vision mode`.
    pub render_as_default_in_vision_mode: bool,
}

/// Where a placement was read from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlacementSource {
    /// The scenario tag's own block.
    #[default]
    Scenario,
    /// A resource tag or child scenario: an index into
    /// [`MergeLog::sources`].
    Merged(u16),
}

/// `object id / source`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectIdSource {
    Structure,
    Editor,
    Dynamic,
    Legacy,
    Sky,
    Parent,
}

/// `bsp policy`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BspPolicy {
    #[default]
    Default,
    AlwaysPlaced,
    ManualBspPlacement,
}

/// A placement's parent object (Halo 3 on).
#[derive(Debug, Clone, Default)]
pub struct ParentRef {
    /// The parent's [`ScenarioModel::object_names`] index (a sky's name
    /// counts: H3 `020_base` parents `ark_closed_base` to `main_sky`).
    pub name: u16,
    pub parent_marker: String,
    pub connection_marker: String,
}

/// A device placement's power, position and group.
#[derive(Debug, Clone, Default)]
pub struct DeviceData {
    /// A [`ScenarioModel::device_groups`] index.
    pub power_group: Option<u16>,
    pub position_group: Option<u16>,
    pub initially_open: bool,
    pub initially_off: bool,
    pub can_change_only_once: bool,
    pub position_reversed: bool,
    pub not_usable_from_any_side: bool,
    /// ODST on.
    pub closes_without_power: bool,
}

/// A placement's multiplayer properties.
#[derive(Debug, Clone, Default)]
pub struct MultiplayerData {
    /// `game engine symmetric placement` (Halo 3 on).
    pub symmetry: Symmetry,
    /// The engines named in `game engine flags`; empty = every engine.
    /// Halo CE vehicles: the `allowed` spawn flags; Halo 2 scenery: `valid
    /// multiplayer games` (empty when it names none or all).
    pub engines: Vec<GameEngine>,
    /// Halo CE vehicles: the engines whose `default` spawn flag is set.
    pub default_engines: Vec<GameEngine>,
    pub not_initially_placed: bool,
    /// `spawn flags / hide unless megalo required` (Reach on).
    pub hide_unless_megalo_required: bool,
    /// `spawn flags / is shortcut object` (Reach on).
    pub is_shortcut_object: bool,
    pub megalo_labels: Vec<String>,
}

/// `game engine symmetric placement`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Symmetry {
    #[default]
    Ignore,
    Symmetric,
    Asymmetric,
}

/// An object name, and the first placement that uses it (filled as the
/// engine's postprocess does: CE MCC `0x7FD1B0`, H2 M `0x8E6F70`, H4 X
/// `0x84A62728`).
#[derive(Debug, Clone, Default)]
pub struct ObjectName {
    pub name: String,
    /// A [`ScenarioModel::placements`] index.
    pub placement: Option<u32>,
}

/// A device group.
#[derive(Debug, Clone, Default)]
pub struct DeviceGroup {
    pub name: String,
    pub initial_value: f32,
    pub can_change_only_once: bool,
}

/// A scenario decal.
#[derive(Debug, Clone, Default)]
pub struct ScenarioDecal {
    pub definition: Option<TagReference>,
    pub position: RealPoint3d,
    /// Halo 3 on.
    pub rotation: Option<RealQuaternion>,
    /// Halo CE and Halo 2: yaw and pitch as stored (−127…127).
    pub yaw_pitch: Option<(i8, i8)>,
    pub scale: (f32, f32),
    pub manual_bsps: BspMask,
}

/// One decorator set and its placements (Halo 3 on), or one entry of Halo
/// 2's decorator palette (whose placements are baked in cache blocks).
#[derive(Debug, Clone, Default)]
pub struct DecoratorSet {
    pub set: Option<TagReference>,
    pub placements: usize,
}

/// A light volume placement (`light volumes`, Halo 2 to Reach): not an
/// object type (H2 2-h2 §1.2, H3 2-h3 §1.1).
#[derive(Debug, Clone, Default)]
pub struct LightPlacement {
    pub definition: Option<TagReference>,
    pub name: Option<u16>,
    pub position: RealPoint3d,
    pub rotation: RealEulerAngles3d,
    pub flags: PlacementFlags,
    /// Halo 2: the placement's `light data.lightmap type` is `lightmaps
    /// only`, read by option name. `light_new_from_scenario` (MCC
    /// `halo2_tag_test.exe` M `0x8EB8E0`) compares the short at placement
    /// +64 with 3 and creates no light for it outside game modes 4 and 5
    /// (`sub_8EDE70`) unless the tag names a `lens flare`.
    pub lightmaps_only: bool,
    /// The placement's `light data.target point`, which its light aims at.
    pub target_point: Option<RealPoint3d>,
    /// The shape its `custom geometry` gives in place of the tag's.
    pub custom_geometry: Option<LightShape>,
}

/// A cubemap sample point (Halo 3 on).
#[derive(Debug, Clone, Default)]
pub struct ScenarioCubemap {
    pub position: RealPoint3d,
    /// In stored order after the origin. Keep them with their owner across
    /// resource and child merges, including unsaved reference-point edits.
    pub reference_points: Vec<RealPoint3d>,
    pub name: String,
    pub manual_bsps: BspMask,
}

/// One BSP's per-cluster palette choices as stored.
#[derive(Debug, Clone, Default)]
pub struct ScenarioClusterData {
    pub bsp: Option<TagReference>,
    pub bsp_checksum: i32,
    pub centroids: Vec<RealPoint3d>,
    /// Reach and Halo 4: the row's acoustic fallback, rebased with the
    /// palette. It can survive a BSP reassignment that clears the centroids.
    pub default_acoustic_palette: Option<u16>,
    /// Per cluster: an [`ScenarioModel::atmosphere_palette`] index.
    pub atmosphere: Vec<Option<u16>>,
    /// Per cluster: a [`ScenarioModel::camera_fx_palette`] index.
    pub camera_fx: Vec<Option<u16>>,
    /// Per cluster: a [`ScenarioModel::weather_palette`] index.
    pub weather: Vec<Option<u16>>,
    /// Per cluster: an `acoustics palette` index (Halo 2's `background sound
    /// palette`), rebased across merged layers.
    pub acoustics: Vec<Option<u16>>,
    /// Halo 3 and ODST: per cluster, an `OLD background sound palette` index.
    pub background_sounds: Vec<Option<u16>>,
    /// Halo 2, Halo 3, ODST: per cluster, a `sound environment palette` index.
    pub sound_environments: Vec<Option<u16>>,
}

/// A cutscene flag.
#[derive(Debug, Clone, Default)]
pub struct CutsceneFlag {
    pub name: String,
    pub position: RealPoint3d,
    pub facing: RealEulerAngles3d,
}

/// An editor folder.
#[derive(Debug, Clone, Default)]
pub struct EditorFolder {
    pub name: String,
    pub parent: Option<u16>,
}

/// What a load merged from where.
#[derive(Debug, Clone, Default)]
pub struct MergeLog {
    /// Every selected resource tag and child scenario, in merge order.
    pub sources: Vec<MergeSource>,
    /// Named resources of the model that did not contribute a source.
    /// A later edit can make one of these layers the owner of a BSP. Watch
    /// its document without assigning it a placement or edit ordinal.
    pub unmerged_resources: Vec<TagReference>,
    /// Resource or child references naming a tag that could not be read:
    /// `(group, path, why)`. A missing primary leaves its inline blocks;
    /// a missing per-BSP layer contributes nothing.
    pub missing: Vec<(String, String, String)>,
    /// Non-NONE resource-local placement origins with no destination BSP.
    /// The placement survives, and both BSP masks are remapped separately.
    pub unmapped_bsp_indices: usize,
    /// Halo 3 and ODST: the inline or primary decorator block, then the
    /// selected layers. Both the bake and the editor use these set indices.
    pub decorator_layers: Vec<DecoratorLayer>,
}

/// How one source's `decorators[0]/sets` map into the merged scenario.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoratorLayer {
    pub source: PlacementSource,
    /// For each local set, the destination slot, or NONE when the layer
    /// names a set missing from the base block.
    pub set_indices: Vec<Option<usize>>,
}

/// One merged tag.
#[derive(Debug, Clone, Default)]
pub struct MergeSource {
    /// `scenario_scenery_resource`, `scenario` (a child) …
    pub group: String,
    pub path: String,
    /// Blocks taken from it and their element counts.
    pub blocks: Vec<(String, usize)>,
}

/// Why a scenario couldn't be read.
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
///
/// Every tag is read once through `p` and dropped when the load returns.
/// Zone sets are as stored: run
/// [`crate::scenario::scenario_zone_sets::scenario_postprocess_zone_sets`]
/// next. Halo 4's `structure_meta` tags are merged after its children
/// ([`crate::scenario::structure_meta_halo4`], `StructureMetadata::
/// CopyDataToScenario` at scenario postprocess); its prefabs merge per BSP
/// at level load (`structures::structure_prefabs_halo4`). Not merged: the
/// sbsp `environment objects` synchronization of Halo 2 to Reach (the kit's
/// scenarios already hold those placements).
///
/// Halo CE's child scenarios are not merged: Sapien's scenario postprocess
/// (CE MCC Sapien `0x53F2B0`, the `scnr` group's postprocess proc) fills the
/// object names, the AI conversations and the BSP switch volumes but never
/// calls the merge the tag build runs (`scenario_merge_child_scenarios`, CE
/// MCC tag_test `0x8733D0`), so Sapien shows the parent's own placements only.
pub fn scenario_load(p: &BackendTags, path: &str) -> Result<ScenarioModel, ScenarioError> {
    scenario_load_with(p, path, false)
}

/// The starting selection and its name, available before a level load.
/// Only the open document's two small selection tables are needed. Run
/// the same editor postprocess as level_load, including generated sets.
pub fn editor_initial_selection(document: &blam_tags::TagFile, game: GameId) -> Option<(BspSelection, String)> {
    let mut builder = Builder::new(game, game.family()?, "");
    builder.read_selection_tables(document.root());
    let mut scenario = builder.model;
    scenario_postprocess_zone_sets(&mut scenario, ZoneSetMode::Editor);
    let selection = sapien_initial_selection(&scenario);
    Some((selection, selection.name(&scenario)?.to_owned()))
}

/// [`scenario_load`], with Halo CE's child scenarios appended when
/// `merge_halo1_children` (the game's and tag build's level, 2-ce §1.8).
fn scenario_load_with(p: &BackendTags, path: &str, merge_halo1_children: bool) -> Result<ScenarioModel, ScenarioError> {
    let game = p.game();
    let family = game.family().ok_or(ScenarioError::UnsupportedGame(game))?;
    let root_tag = p.read_tag_shared("scenario", path)?;
    let root = root_tag.root();
    let mut b = Builder::new(game, family, path);
    b.read_root_tables(root);

    match family {
        GameFamily::Halo1 | GameFamily::Halo4 => {
            let children = if family == GameFamily::Halo1 {
                if merge_halo1_children {
                    crate::scenario::scenario_children_halo1::load_children(p, root, &mut b.model.merges)
                } else {
                    Vec::new()
                }
            } else {
                crate::scenario::scenario_children_halo4::load_children(p, root, &mut b.model.merges)
            };
            // The root, then each child in merge order, every block appended.
            let mut layers = vec![Layer::root(root, Category::ALL)];
            layers.extend(children.iter().map(|(child, source)| Layer::child(child.root(), *source, family)));
            b.read_layers(&mut layers);
            b.model.level_digest = LevelDigest::read(p, root, &layers, &b.model);
        }
        GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach => {
            let resources = crate::scenario::scenario_resources::load_resources(p, root, &mut b.model.merges);
            let mut layers = crate::scenario::scenario_resources::layers(root, &resources, &b.model.bsps, game);
            b.read_layers(&mut layers);
            b.model.level_digest = LevelDigest::read(p, root, &layers, &b.model);
        }
    }
    b.finish();
    let mut model = b.model;
    if family == GameFamily::Halo4 {
        // Placements and names are in place, so the structure objects go
        // after their type's run and their names after the merged names.
        model.structure_meta = Some(crate::scenario::structure_meta_halo4::structure_meta_merge_halo4(p, &mut model));
    }
    Ok(model)
}

// ---------------------------------------------------------------------------
// Layers

/// What a layer contributes. A resource tag owns some of these; the scenario
/// root keeps the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Category {
    Scenery,
    Crates,
    Bipeds,
    Vehicles,
    Equipment,
    Weapons,
    SoundScenery,
    LightVolumes,
    /// Device groups, machines, terminals, ODST's arg devices, controls and
    /// light fixtures (Halo CE, Halo 2).
    Devices,
    EffectScenery,
    Decals,
    CutsceneFlags,
    /// Cluster data and the weather, atmosphere and camera-fx palettes.
    ClusterData,
    Creatures,
    Decorators,
    Skies,
    Cubemaps,
    /// Blocks no resource owns: giants, dispensers, spawners.
    Unowned,
}

impl Category {
    pub(crate) const ALL: &'static [Category] = &[
        Category::Scenery,
        Category::Crates,
        Category::Bipeds,
        Category::Vehicles,
        Category::Equipment,
        Category::Weapons,
        Category::SoundScenery,
        Category::LightVolumes,
        Category::Devices,
        Category::EffectScenery,
        Category::Decals,
        Category::CutsceneFlags,
        Category::ClusterData,
        Category::Creatures,
        Category::Decorators,
        Category::Skies,
        Category::Cubemaps,
        Category::Unowned,
    ];
}

/// How a layer's own name and folder indices reach the merged model's.
#[derive(Debug, Clone)]
enum IndexMap {
    /// Appended: add the merged count before the layer.
    Append(u16),
    /// Matched by content (a resource's `names`, `editor folders`).
    Matched(Vec<Option<u16>>),
}

/// One source of blocks.
pub(crate) struct Layer<'a> {
    root: TagStruct<'a>,
    source: PlacementSource,
    categories: Vec<Category>,
    /// Block names in this tag (a resource names `scenerys` what the scenario
    /// names `scenery`).
    names: BlockNames,
    /// Whether names and folders are matched (resources) or appended
    /// (children, root).
    match_names: bool,
    /// The layer's own `structure references` → merged BSP index; `None` =
    /// identity (root, children, or Reach's empty local table with root BSPs).
    bsp_map: Option<Vec<Option<BspIndex>>>,
    name_map: IndexMap,
    folder_map: IndexMap,
}

impl<'a> Layer<'a> {
    pub(crate) fn root(root: TagStruct<'a>, categories: &[Category]) -> Self {
        Layer::new(root, PlacementSource::Scenario, categories.to_vec(), BlockNames::SCENARIO, false, None)
    }

    /// A child scenario: every block appended, except the nine Halo CE never
    /// merges (`scenario_merge_child_scenarios` CE MCC `0x8733D0`: skies among
    /// them; the BSPs, scripts and AI blocks are not read here anyway).
    fn child(root: TagStruct<'a>, source: PlacementSource, family: GameFamily) -> Self {
        let categories = Category::ALL.iter().copied().filter(|c| !(family == GameFamily::Halo1 && *c == Category::Skies)).collect();
        Layer::new(root, source, categories, BlockNames::SCENARIO, false, None)
    }

    pub(crate) fn new(
        root: TagStruct<'a>,
        source: PlacementSource,
        categories: Vec<Category>,
        names: BlockNames,
        match_names: bool,
        bsp_map: Option<Vec<Option<BspIndex>>>,
    ) -> Self {
        Layer { root, source, categories, names, match_names, bsp_map, name_map: IndexMap::Append(0), folder_map: IndexMap::Append(0) }
    }

    pub(crate) fn has(&self, c: Category) -> bool {
        self.categories.contains(&c)
    }

    /// The struct the layer's blocks are read from.
    pub(crate) fn tag_root(&self) -> TagStruct<'a> {
        self.root
    }

    /// The blocks of placed objects this layer gives, by the names its tag
    /// has for them.
    pub(crate) fn object_blocks(&self) -> impl Iterator<Item = (ObjectType, &'static str)> + '_ {
        let n = &self.names;
        [
            (Category::Scenery, ObjectType::Scenery, n.scenery.0),
            (Category::Crates, ObjectType::Crate, n.crates.0),
            (Category::Bipeds, ObjectType::Biped, n.bipeds.0),
            (Category::Vehicles, ObjectType::Vehicle, n.vehicles.0),
            (Category::Equipment, ObjectType::Equipment, n.equipment.0),
            (Category::Weapons, ObjectType::Weapon, n.weapons.0),
            (Category::SoundScenery, ObjectType::SoundScenery, n.sound_scenery.0),
            (Category::Devices, ObjectType::Machine, n.machines.0),
            (Category::Devices, ObjectType::Terminal, n.terminals.0),
            (Category::Devices, ObjectType::ArgDevice, n.arg_devices.0),
            (Category::Devices, ObjectType::Control, n.controls.0),
            (Category::EffectScenery, ObjectType::EffectScenery, n.effect_scenery.0),
            (Category::Creatures, ObjectType::Creature, n.creatures.0),
            (Category::Unowned, ObjectType::Giant, "giants"),
        ]
        .into_iter()
        .filter(move |(category, ..)| self.has(*category))
        .map(|(_, kind, block)| (kind, block))
    }

    fn name(&self, i: Option<u32>) -> Option<u16> {
        map_index(&self.name_map, i)
    }

    fn folder(&self, i: Option<u32>) -> Option<u16> {
        map_index(&self.folder_map, i)
    }

    /// A BSP index from the layer into the merged order: `Err` when it names
    /// a BSP the scenario lacks.
    fn bsp(&self, i: Option<u32>) -> Result<Option<BspIndex>, ()> {
        let Some(i) = i else { return Ok(None) };
        match &self.bsp_map {
            None => Ok(u8::try_from(i).ok()),
            Some(map) => map.get(i as usize).copied().flatten().map(Some).ok_or(()),
        }
    }

    /// A BSP bit mask from the layer into the merged order: each bit through
    /// the same map (field types 41–49 are remapped alike, H4 X `0x8311C7B0`).
    fn bsp_mask(&self, bits: u32) -> BspMask {
        match &self.bsp_map {
            None => BspMask(bits),
            Some(map) => {
                let mut out = BspMask::EMPTY;
                for i in BspMask(bits).iter() {
                    if let Some(Some(to)) = map.get(i as usize) {
                        out = out.with(*to);
                    }
                }
                out
            }
        }
    }
}

fn map_index(map: &IndexMap, i: Option<u32>) -> Option<u16> {
    let i = i?;
    match map {
        IndexMap::Append(base) => u16::try_from(i).ok().and_then(|i| i.checked_add(*base)),
        IndexMap::Matched(table) => table.get(i as usize).copied().flatten(),
    }
}

/// The block names of one tag kind.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockNames {
    object_names: &'static str,
    editor_folders: &'static str,
    scenery: (&'static str, &'static str),
    crates: (&'static str, &'static str),
    bipeds: (&'static str, &'static str),
    vehicles: (&'static str, &'static str),
    equipment: (&'static str, &'static str),
    weapons: (&'static str, &'static str),
    sound_scenery: (&'static str, &'static str),
    light_volumes: (&'static str, &'static str),
    machines: (&'static str, &'static str),
    terminals: (&'static str, &'static str),
    arg_devices: (&'static str, &'static str),
    controls: (&'static str, &'static str),
    light_fixtures: (&'static str, &'static str),
    effect_scenery: (&'static str, &'static str),
    creatures: (&'static str, &'static str),
    decals: (&'static str, &'static str),
    cutscene_flags: &'static str,
    cluster_data: &'static str,
    atmosphere_palette: &'static str,
    skies_names: &'static str,
}

impl BlockNames {
    pub(crate) const SCENARIO: BlockNames = BlockNames {
        object_names: "object names",
        editor_folders: "editor folders",
        scenery: ("scenery", "scenery palette"),
        crates: ("crates", "crate palette"),
        bipeds: ("bipeds", "biped palette"),
        vehicles: ("vehicles", "vehicle palette"),
        equipment: ("equipment", "equipment palette"),
        weapons: ("weapons", "weapon palette"),
        sound_scenery: ("sound scenery", "sound scenery palette"),
        light_volumes: ("light volumes", "light volumes palette"),
        machines: ("machines", "machine palette"),
        terminals: ("terminals", "terminal palette"),
        arg_devices: ("arg devices", "arg device palette"),
        controls: ("controls", "control palette"),
        light_fixtures: ("light fixtures", "light fixtures palette"),
        effect_scenery: ("effect scenery", "effect scenery palette"),
        creatures: ("creatures", "creature palette"),
        decals: ("decals", "decal palette"),
        cutscene_flags: "cutscene flags",
        cluster_data: "scenario cluster data",
        atmosphere_palette: "atmosphere",
        skies_names: "object names",
    };

    /// The names the `scenario_*_resource` groups give the same blocks.
    pub(crate) const RESOURCE: BlockNames = BlockNames {
        object_names: "names",
        editor_folders: "editor folders",
        scenery: ("scenerys", "scenery palette"),
        crates: ("crates", "crate palette"),
        bipeds: ("bipeds", "biped palette"),
        vehicles: ("vehicles", "vehicle palette"),
        equipment: ("equipments", "equipment palette"),
        weapons: ("weapons", "weapon palette"),
        sound_scenery: ("sound_scenerys", "sound_scenery palette"),
        light_volumes: ("lights", "light palette"),
        machines: ("machines", "machine palette"),
        terminals: ("terminals", "terminal palette"),
        arg_devices: ("arg devices", "arg device palette"),
        controls: ("controls", "control palette"),
        light_fixtures: ("light fixtures", "light fixture palette"),
        effect_scenery: ("effect_scenerys", "effect_scenery palette"),
        creatures: ("creatures", "creature palette"),
        decals: ("decals", "palette"),
        cutscene_flags: "flags",
        cluster_data: "cluster data",
        atmosphere_palette: "atmosphere palette",
        // The sky resource names its names block `object names`.
        skies_names: "object names",
    };
}

// ---------------------------------------------------------------------------
// The builder

struct Builder {
    game: GameId,
    model: ScenarioModel,
    /// Placements per object type, in block order, merged across layers.
    by_type: HashMap<ObjectType, Vec<Placement>>,
    /// Structure BSP paths, lowercased, for cluster order and Halo 4 masks.
    bsp_paths: Vec<String>,
    /// The sound palettes merged so far (acoustics, background sounds, sound
    /// environments): this model keeps only the cluster indices into them,
    /// rebased by these counts.
    sound_palette_counts: [u16; 3],
}

impl Builder {
    fn new(game: GameId, family: GameFamily, path: &str) -> Self {
        Builder {
            game,
            model: ScenarioModel {
                game,
                family,
                path: path.to_owned(),
                bsps: Vec::new(),
                zone_sets: Vec::new(),
                zone_set_pvs: Vec::new(),
                skies: Vec::new(),
                placements: Vec::new(),
                object_names: Vec::new(),
                device_groups: Vec::new(),
                decals: Vec::new(),
                decorators: Vec::new(),
                light_volumes: Vec::new(),
                cubemaps: Vec::new(),
                cluster_data: Vec::new(),
                atmosphere_palette: Vec::new(),
                camera_fx_palette: Vec::new(),
                weather_palette: Vec::new(),
                cutscene_flags: Vec::new(),
                structure_seams: None,
                lightmap: None,
                global_lighting: None,
                performance_throttles: None,
                atmosphere_globals: None,
                camera_effects: None,
                level_digest: LevelDigest::default(),
                editor_folders: Vec::new(),
                merges: MergeLog::default(),
                structure_meta: None,
            },
            by_type: HashMap::new(),
            bsp_paths: Vec::new(),
            sound_palette_counts: [0; 3],
        }
    }

    fn read_selection_tables(&mut self, root: TagStruct<'_>) {
        let game = self.game;
        let (bsps, _) = decode_block::<ScenarioStructureBspReference>(root, "structure bsps", game);
        for b in &bsps {
            let structure = tag_ref(&b.structure_bsp);
            self.bsp_paths.push(structure.as_ref().map(|r| r.path.to_ascii_lowercase()).unwrap_or_default());
            self.model.bsps.push(ScenarioBsp {
                structure,
                lightmap: b.structure_lightmap.as_ref().and_then(tag_ref),
                default_sky: b.default_sky_reference_index.and_then(|i| idx16(i.index)),
                default_sky_enabled: b.flags.is_some_and(|f| f.contains(ScenarioStructureBspReferenceFlags::DefaultSkyEnabled)),
                cubemap_bitmaps: b
                    .cubemap_bitmap_group_reference
                    .as_ref()
                    .and_then(tag_ref)
                    .or_else(|| b.bsp_specific_cubemap.as_ref().and_then(tag_ref)),
                wind: b.wind_reference.as_ref().and_then(tag_ref),
                default_instance_fade: b.default_instance_fade_start_pixels.zip(b.default_instance_fade_end_pixels),
                lighting_info: b.structure_lighting_info.as_ref().and_then(tag_ref),
                structure_metadata: b.structure_metadata.as_ref().and_then(tag_ref),
            });
        }

        let (zone_sets, _) = decode_block::<GenZoneSet>(root, "zone sets", game);
        self.model.zone_sets = zone_sets.iter().map(zone_set).collect();
    }

    /// The root-only tables: BSPs, zone sets and their PVS, the scenario-wide
    /// references.
    fn read_root_tables(&mut self, root: TagStruct<'_>) {
        self.read_selection_tables(root);
        let game = self.game;
        let (pvs, _) = decode_block::<GenZoneSetPvs>(root, "zone set pvs", game);
        self.model.zone_set_pvs = pvs.iter().map(zone_set_pvs).collect();

        // Single references: read from the root struct by name (decoding the
        // whole `Scenario` would allocate every block).
        let read_ref = |name: &str| -> Option<TagReference> {
            match root.field(name)?.value()? {
                TagFieldData::TagReference(r) => {
                    let (group, path) = r.group_tag_and_name?;
                    tag_ref(&TagReference { group: Some(group), path })
                }
                _ => None,
            }
        };
        self.model.structure_seams = read_ref("structure seams");
        self.model.lightmap = read_ref("new lightmaps");
        self.model.global_lighting = read_ref("global lighting");
        self.model.performance_throttles = read_ref("performance throttles");
        // Halo 4 takes these from any layer (`read_layer`).
        if matches!(self.model.family, GameFamily::Halo3 | GameFamily::Reach) {
            self.model.atmosphere_globals = read_ref("atmosphere globals");
            self.model.camera_effects = read_ref("camera effects");
        }
    }

    fn read_layers(&mut self, layers: &mut [Layer<'_>]) {
        // Names and folders first, across every layer, so the root's come
        // first and every placement index resolves.
        for layer in layers.iter_mut() {
            self.read_names_and_folders(layer);
        }
        for layer in layers.iter() {
            self.read_layer(layer);
        }
    }

    fn read_names_and_folders(&mut self, layer: &mut Layer<'_>) {
        let game = self.game;
        let names_block = if layer.has(Category::Skies) && layer.match_names { layer.names.skies_names } else { layer.names.object_names };
        let (names, _) = decode_block::<GenObjectName>(layer.root, names_block, game);
        let names: Vec<String> = names.iter().map(object_name_string).collect();
        if layer.match_names {
            // `scenario_resource_copy_fields` field type 6: a resource name
            // maps to the scenario's equal name, else it is appended (H2 M
            // `0x4BD9C0`, comparator `0x4BC210`; ODST M `0x1404F07A0`).
            let table = names
                .iter()
                .map(|n| {
                    let at = self.model.object_names.iter().position(|o| o.name.eq_ignore_ascii_case(n)).unwrap_or_else(|| {
                        self.model.object_names.push(ObjectName { name: n.clone(), placement: None });
                        self.model.object_names.len() - 1
                    });
                    u16::try_from(at).ok()
                })
                .collect();
            layer.name_map = IndexMap::Matched(table);
        } else {
            layer.name_map = IndexMap::Append(self.model.object_names.len() as u16);
            self.model.object_names.extend(names.into_iter().map(|name| ObjectName { name, placement: None }));
        }

        let (folders, _) = decode_block::<ScenarioEditorFolder>(layer.root, layer.names.editor_folders, game);
        if layer.match_names {
            // Editor folders: matched by name (H2 comparator M `0x4BC230`).
            let mut table = Vec::with_capacity(folders.len());
            let mut added = Vec::new();
            for f in &folders {
                let at = self.model.editor_folders.iter().position(|o| o.name.eq_ignore_ascii_case(&f.name)).unwrap_or_else(|| {
                    self.model.editor_folders.push(EditorFolder { name: f.name.clone(), parent: None });
                    added.push((self.model.editor_folders.len() - 1, f.parent_folder_index.index));
                    self.model.editor_folders.len() - 1
                });
                table.push(u16::try_from(at).ok());
            }
            for (at, parent) in added {
                self.model.editor_folders[at].parent = parent.and_then(|p| table.get(p as usize).copied().flatten());
            }
            layer.folder_map = IndexMap::Matched(table);
        } else {
            let base = self.model.editor_folders.len() as u16;
            layer.folder_map = IndexMap::Append(base);
            self.model.editor_folders.extend(folders.iter().map(|f| EditorFolder {
                name: f.name.clone(),
                parent: f.parent_folder_index.index.and_then(|p| u16::try_from(p).ok()).and_then(|p| p.checked_add(base)),
            }));
        }
    }

    fn read_layer(&mut self, layer: &Layer<'_>) {
        let game = self.game;
        if self.model.family == GameFamily::Halo4 {
            use crate::structures::structures::tag_ref_field;
            if self.model.atmosphere_globals.is_none() {
                self.model.atmosphere_globals = tag_ref_field(&layer.root, "atmosphere globals");
            }
            if self.model.camera_effects.is_none() {
                self.model.camera_effects = tag_ref_field(&layer.root, "camera effects");
            }
        }
        let n = layer.names;
        let mut taken: Vec<(String, usize)> = Vec::new();
        let device_group_base = self.model.device_groups.len() as u16;
        if layer.has(Category::Devices) {
            let (groups, _) = decode_block::<GenDeviceGroup>(layer.root, "device groups", game);
            taken.push(("device groups".into(), groups.len()));
            self.model.device_groups.extend(groups.iter().map(|g| DeviceGroup {
                name: g.name.clone(),
                initial_value: g.initial_value,
                can_change_only_once: g.flags.contains(ScenarioDeviceGroupFlags::CanChangeOnlyOnce),
            }));
        }

        macro_rules! read {
            ($cat:expr, $ty:ty, $kind:expr, $names:expr) => {
                if layer.has($cat) {
                    let count = self.read_placements::<$ty>(layer, device_group_base, $kind, $names);
                    taken.push(($names.0.to_owned(), count));
                }
            };
        }
        read!(Category::Scenery, ScenarioCreature, ObjectType::Scenery, n.scenery);
        read!(Category::Crates, ScenarioCrate, ObjectType::Crate, n.crates);
        read!(Category::Bipeds, ScenarioCreature2, ObjectType::Biped, n.bipeds);
        read!(Category::Vehicles, ScenarioCreature3, ObjectType::Vehicle, n.vehicles);
        read!(Category::Equipment, ScenarioCreature4, ObjectType::Equipment, n.equipment);
        read!(Category::Weapons, ScenarioCreature5, ObjectType::Weapon, n.weapons);
        read!(Category::SoundScenery, ScenarioCreature6, ObjectType::SoundScenery, n.sound_scenery);
        read!(Category::Devices, ScenarioMachineBlock, ObjectType::Machine, n.machines);
        read!(Category::Devices, ScenarioTerminal, ObjectType::Terminal, n.terminals);
        read!(Category::Devices, ScenarioArgDeviceBlock, ObjectType::ArgDevice, n.arg_devices);
        read!(Category::Devices, ScenarioControlBlock, ObjectType::Control, n.controls);
        read!(Category::EffectScenery, ScenarioCreature8, ObjectType::EffectScenery, n.effect_scenery);
        read!(Category::Creatures, ScenarioCreature10, ObjectType::Creature, n.creatures);
        read!(Category::Unowned, ScenarioCreature7, ObjectType::Giant, ("giants", "giant palette"));
        read!(Category::Unowned, ScenarioDispenserBlock, ObjectType::Dispenser, ("dispensers", "dispenser palette"));
        read!(Category::Unowned, ScenarioSpawnerBlock, ObjectType::Spawner, ("spawners", "spawner palette"));
        // Light fixtures (Halo CE and Halo 2 only): Halo 2's devices resource
        // stores them with its own copies of the object and device structs.
        if matches!(game, GameId::HaloCe | GameId::Halo2) && layer.has(Category::Devices) {
            let count = if layer.match_names {
                self.read_placements::<H2ResourceLightFixture>(layer, device_group_base, ObjectType::LightFixture, n.light_fixtures)
            } else {
                self.read_placements::<ScenarioLightFixtureBlockStruct>(layer, device_group_base, ObjectType::LightFixture, n.light_fixtures)
            };
            taken.push((n.light_fixtures.0.to_owned(), count));
        }
        if layer.has(Category::LightVolumes) {
            let count = self.read_light_volumes(layer, n.light_volumes);
            taken.push((n.light_volumes.0.to_owned(), count));
        }
        if layer.has(Category::Decals) {
            let count = self.read_decals(layer, n.decals);
            taken.push((n.decals.0.to_owned(), count));
        }
        if layer.has(Category::CutsceneFlags) {
            let (flags, _) = decode_block::<ScenarioCutsceneFlag>(layer.root, n.cutscene_flags, game);
            taken.push((n.cutscene_flags.to_owned(), flags.len()));
            self.model.cutscene_flags.extend(flags.iter().map(|f| CutsceneFlag {
                name: f.name.as_ref().map(|s| s.0.clone()).or_else(|| f.name_halo1_halo2.clone()).unwrap_or_default(),
                position: f.position,
                facing: f
                    .facing_halo4_halo2amp
                    .or_else(|| f.facing.map(|a| RealEulerAngles3d { yaw: a.yaw, pitch: a.pitch, roll: 0.0 }))
                    .unwrap_or_default(),
            }));
        }
        if layer.has(Category::ClusterData) {
            let count = self.read_cluster_data(layer);
            taken.push((n.cluster_data.to_owned(), count));
        }
        if layer.has(Category::Skies) {
            let count = crate::scenario::scenario_sky::read_skies(layer.root, game, &mut self.model.skies, &|i| layer.name(i));
            taken.push(("skies".into(), count));
        }
        if layer.has(Category::Cubemaps) {
            let (cubemaps, _) = decode_block::<ScenarioCubemapInfo>(layer.root, "cubemaps", game);
            taken.push(("cubemaps".into(), cubemaps.len()));
            for c in &cubemaps {
                let manual_bsps = match (c.manual_bsp_flags_haloreach, &c.manual_bsp_flags) {
                    (Some(b), _) => layer.bsp_mask(b),
                    (None, Some(m)) => self.manual_bsps_from_references(m),
                    (None, None) => BspMask::EMPTY,
                };
                self.model.cubemaps.push(ScenarioCubemap {
                    position: c.cubemap_position,
                    reference_points: c.reference_points.iter().flatten().map(|p| p.reference_point).collect(),
                    name: c.name.as_ref().map(|s| s.0.clone()).unwrap_or_default(),
                    manual_bsps,
                });
            }
        }
        if layer.has(Category::Decorators) {
            let count = self.read_decorators(layer);
            taken.push(("decorators".into(), count));
        }

        if let PlacementSource::Merged(i) = layer.source
            && let Some(source) = self.model.merges.sources.get_mut(i as usize)
        {
            source.blocks.extend(taken.into_iter().filter(|(_, n)| *n > 0));
        }
    }

    fn read_placements<T: PlacementElement>(&mut self, layer: &Layer<'_>, device_group_base: u16, kind: ObjectType, (block, palette): (&str, &str)) -> usize {
        let game = self.game;
        let (elements, _) = decode_block::<T>(layer.root, block, game);
        if elements.is_empty() {
            return 0;
        }
        let (palette, _) = decode_block::<ScenarioObjectPaletteEntry>(layer.root, palette, game);
        let palette: Vec<Option<TagReference>> = palette.iter().map(|e| tag_ref(&e.name)).collect();
        let rebase = |g: Option<u32>| g.and_then(|g| u16::try_from(g).ok()).and_then(|g| g.checked_add(device_group_base));
        let out = self.by_type.entry(kind).or_default();
        for (i, e) in elements.iter().enumerate() {
            let raw = e.raw(game);
            let origin_bsp = layer.bsp(raw.origin_bsp).unwrap_or_else(|()| {
                self.model.merges.unmapped_bsp_indices += 1;
                None
            });
            let manual_bsps = match &raw.manual_bsp_refs {
                Some(refs) => refs_to_mask(refs, &self.bsp_paths),
                None => layer.bsp_mask(raw.manual_bsps),
            };
            out.push(Placement {
                kind,
                definition: raw.palette.and_then(|p| palette.get(p as usize).cloned().flatten()),
                name: layer.name(raw.name),
                position: raw.position,
                rotation: raw.rotation,
                scale: raw.scale,
                flags: raw.flags,
                stored_can_attach: layer.bsp_mask(raw.can_attach),
                manual_bsps,
                origin_bsp,
                unique_id: raw.unique_id,
                source: layer.source,
                editor_folder: layer.folder(raw.editor_folder),
                parent: raw.parent.and_then(|(n, parent_marker, connection_marker)| {
                    Some(ParentRef { name: layer.name(Some(n))?, parent_marker, connection_marker })
                }),
                variant: raw.variant,
                change_colors: raw.change_colors,
                device: raw.device.map(|d| DeviceData { power_group: rebase(d.power_group), position_group: rebase(d.position_group), ..d.flags }),
                multiplayer: raw.multiplayer,
                id_source: raw.id_source,
                bsp_policy: raw.bsp_policy,
                block_index: i as u32,
                bounds: None,
            });
        }
        elements.len()
    }

    fn read_light_volumes(&mut self, layer: &Layer<'_>, (block, palette): (&str, &str)) -> usize {
        let (elements, _) = decode_block::<ScenarioCreature9>(layer.root, block, self.game);
        let (palette, _) = decode_block::<ScenarioObjectPaletteEntry>(layer.root, palette, self.game);
        let stored = layer.root.field_path(block).and_then(|f| f.as_block());
        for (i, e) in elements.iter().enumerate() {
            let raw = e.raw(self.game);
            let element = stored.as_ref().and_then(|b| b.element(i));
            let lightmaps_only = element
                .as_ref()
                .and_then(|el| el.field_path("light data/lightmap type"))
                .and_then(|f| f.enum_option().map(|o| blam_tags::option_display_name(o).eq_ignore_ascii_case("lightmaps only")))
                .unwrap_or(false);
            self.model.light_volumes.push(LightPlacement {
                definition: raw.palette.and_then(|p| palette.get(p as usize)).and_then(|e| tag_ref(&e.name)),
                name: layer.name(raw.name),
                position: raw.position,
                rotation: raw.rotation,
                flags: raw.flags,
                lightmaps_only,
                target_point: element.as_ref().and_then(|el| el.descend("light data")).map(|data| data.read_point3d("target point")),
                custom_geometry: element.as_ref().and_then(custom_geometry),
            });
        }
        elements.len()
    }

    fn read_decals(&mut self, layer: &Layer<'_>, (block, palette): (&str, &str)) -> usize {
        let (decals, _) = decode_block::<GenDecal>(layer.root, block, self.game);
        let (palette, _) = decode_block::<ScenarioDecalPaletteEntry>(layer.root, palette, self.game);
        for d in &decals {
            let index = d.palette_index.and_then(|i| i.index).or(d.decal_type.and_then(|i| i.index));
            let manual_bsps = match (d.manual_bsp_flags_haloreach, &d.manual_bsp_flags) {
                (Some(b), _) => layer.bsp_mask(b),
                (None, Some(m)) => self.manual_bsps_from_references(m),
                (None, None) => BspMask::EMPTY,
            };
            self.model.decals.push(ScenarioDecal {
                definition: index.and_then(|i| palette.get(i as usize)).and_then(|e| tag_ref(&e.reference)),
                position: d.position,
                rotation: d.rotation,
                yaw_pitch: d.yaw_127_127.zip(d.pitch_127_127),
                scale: (d.scale_x.unwrap_or(1.0), d.scale_y.or(d.scale_x).unwrap_or(1.0)),
                manual_bsps,
            });
        }
        decals.len()
    }

    fn read_cluster_data(&mut self, layer: &Layer<'_>) -> usize {
        let game = self.game;
        let n = layer.names;
        // The three palettes are appended; cluster indices into them rebased.
        let weather_base = self.model.weather_palette.len() as u16;
        let atmosphere_base = self.model.atmosphere_palette.len() as u16;
        let camera_fx_base = self.model.camera_fx_palette.len() as u16;
        let (weather, _) = decode_block::<ScenarioWeatherPaletteEntry>(layer.root, "weather palette", game);
        self.model.weather_palette.extend(weather.iter().map(|w| {
            w.weather_system
                .as_ref()
                .and_then(tag_ref)
                .or_else(|| w.rain.as_ref().and_then(tag_ref))
                .or_else(|| w.particle_system.as_ref().and_then(tag_ref))
                .unwrap_or_default()
        }));
        let (atmosphere, _) = decode_block::<StructureAtmospherePaletteEntry>(layer.root, n.atmosphere_palette, game);
        self.model.atmosphere_palette.extend(atmosphere.iter().map(|a| a.atmosphere.as_ref().and_then(tag_ref).unwrap_or_default()));
        let (camera_fx, _) = decode_block::<ScenarioCameraFxPaletteEntry>(layer.root, "camera fx palette", game);
        self.model.camera_fx_palette.extend(camera_fx.iter().map(|c| tag_ref(&c.cluster_camera_fx_tag).unwrap_or_default()));

        let block_len = |names: &[&str]| names.iter().find_map(|n| layer.root.field(n).and_then(|f| f.as_block()).map(|b| b.len() as u16)).unwrap_or(0);
        let [acoustics_base, background_base, environment_base] = self.sound_palette_counts;
        self.sound_palette_counts = [
            acoustics_base + block_len(&["acoustics palette", "background sound palette"]),
            background_base + block_len(&["OLD background sound palette"]),
            environment_base + block_len(&["sound environment palette"]),
        ];
        let (data, _) = decode_block::<GenClusterData>(layer.root, n.cluster_data, game);
        let rebase = |i: Option<u32>, base: u16| i.and_then(|i| u16::try_from(i).ok()).and_then(|i| i.checked_add(base));
        for d in &data {
            self.model.cluster_data.push(ScenarioClusterData {
                bsp: tag_ref(&d.bsp_reference),
                bsp_checksum: d.bsp_checksum,
                centroids: d.cluster_centroids.iter().map(|c| c.centroid).collect(),
                default_acoustic_palette: rebase(d.default_acoustic_palette.as_ref().and_then(|i| i.index), acoustics_base),
                atmosphere: d.atmospheric_block.iter().flatten().map(|a| rebase(a.r#type.index, atmosphere_base)).collect(),
                camera_fx: d.camera_fx_block.iter().flatten().map(|a| rebase(a.r#type.index, camera_fx_base)).collect(),
                weather: d.weather_block.iter().map(|a| rebase(a.r#type.index, weather_base)).collect(),
                acoustics: d.acoustics.iter().map(|a| rebase(a.r#type.index, acoustics_base)).collect(),
                background_sounds: d.background_sounds.iter().flatten().map(|a| rebase(a.r#type.index, background_base)).collect(),
                sound_environments: d.sound_environments.iter().flatten().map(|a| rebase(a.r#type.index, environment_base)).collect(),
            });
        }
        data.len()
    }

    fn read_decorators(&mut self, layer: &Layer<'_>) -> usize {
        let game = self.game;
        if game == GameId::Halo2 {
            let (palette, _) = decode_block::<ScenarioDecoratorSetPaletteEntryBlockStruct>(layer.root, "decorator palette", game);
            self.model.decorators.extend(palette.iter().map(|p| DecoratorSet { set: tag_ref(&p.decorator_set), placements: 0 }));
            return palette.len();
        }
        if self.model.family == GameFamily::Halo3 {
            let Some(mapping) = self.model.merges.decorator_layers.iter().find(|l| l.source == layer.source) else { return 0 };
            let Some(sets) = layer.root.field_path("decorators[0]/sets").and_then(|f| f.as_block()) else { return 0 };
            let mut count = 0;
            for (set, &index) in sets.iter().zip(&mapping.set_indices) {
                let Some(index) = index else { continue };
                if index == self.model.decorators.len() {
                    let set = crate::scenario::scenario_resources::decorator_set_reference(set);
                    self.model.decorators.push(DecoratorSet { set, placements: 0 });
                }
                let n = set.field("placements").and_then(|f| f.as_block()).map_or(0, |b| b.len());
                self.model.decorators[index].placements += n;
                count += n;
            }
            return count;
        }
        let (decorators, _) = decode_block::<ScenarioNewDecoratorDefinition>(layer.root, "decorators", game);
        let mut count = 0;
        for d in &decorators {
            for set in d.sets.iter().flatten() {
                let set_ref = tag_ref(&set.decorator_set);
                count += set.placements.len();
                match self.model.decorators.iter_mut().find(|s| s.set.is_some() && s.set == set_ref) {
                    Some(s) => s.placements += set.placements.len(),
                    None => self.model.decorators.push(DecoratorSet { set: set_ref, placements: set.placements.len() }),
                }
            }
        }
        count
    }

    /// Halo 4: `manual bsp flags` rebuilt from its `references block`, a bit
    /// per structure BSP the references name (`ManualBspReferenceFlags::
    /// BuildFlagsFromReferences` X `0x833B4F70`).
    fn manual_bsps_from_references(&self, m: &ManualBspFlagsReferences) -> BspMask {
        let refs: Vec<String> = m.references_block.iter().filter_map(|r| tag_ref(&r.structure_design)).map(|r| r.path).collect();
        refs_to_mask(&refs, &self.bsp_paths)
    }

    fn finish(&mut self) {
        self.order_cluster_data();
        // Placements in the family's creation order.
        for kind in ObjectType::creation_order(self.model.game) {
            if let Some(list) = self.by_type.remove(&kind) {
                self.model.placements.extend(list);
            }
        }
        // A type the family has no slot for (none expected) goes last.
        let mut rest: Vec<_> = self.by_type.drain().collect();
        rest.sort_by_key(|(k, _)| *k as u8);
        for (_, list) in rest {
            self.model.placements.extend(list);
        }
        // Each name's first placement.
        for (i, p) in self.model.placements.iter().enumerate() {
            if let Some(n) = p.name
                && let Some(name) = self.model.object_names.get_mut(n as usize)
                && name.placement.is_none()
            {
                name.placement = Some(i as u32);
            }
        }
    }
}

impl Builder {
    /// `scenario cluster data[i]` belongs to structure BSP `i`. H3 Sapien
    /// 0x1403EDD80, Atlas 0x1404EBBD0, Reach 0x1401078D0, H4 0x14012DD70
    /// and H2AMP 0x140129400: first claim exact matches across the whole
    /// block by base BSP reference, then reuse unclaimed rows
    /// from its first N positions and grow or truncate to N.
    fn order_cluster_data(&mut self) {
        if matches!(self.model.family, GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4) {
            use crate::scenario::scenario_resources::same_reference;
            let bsps = &self.model.bsps;
            let mut slots = vec![None; bsps.len()];
            let mut spares = Vec::new();
            for (index, row) in std::mem::take(&mut self.model.cluster_data).into_iter().enumerate() {
                if let Some(slot) = bsps.iter().enumerate().position(|(i, b)| {
                    slots[i].is_none() && same_reference(row.bsp.as_ref(), b.structure.as_ref())
                }) {
                    slots[slot] = Some(row);
                } else if index < bsps.len() {
                    spares.push(row);
                }
            }
            let mut spares = spares.into_iter();
            self.model.cluster_data = slots.into_iter().zip(bsps).map(|(matched, bsp)| {
                if let Some(row) = matched {
                    return row;
                }
                // H3 0x1403EB6D0, ODST 0x1404E92A0, Reach 0x140103E50,
                // H4 0x1401280A0, H2AMP 0x140123730. This loose preview
                // loads the base BSP, not a local build from a seams manifest.
                // The checksum survives. The remaining acoustics (H3) or
                // weather (Reach) block is resized to zero at BSP connect.
                let mut row = spares.next().unwrap_or_default();
                row.bsp.clone_from(&bsp.structure);
                row.centroids.clear();
                row.atmosphere.clear();
                row.camera_fx.clear();
                if self.model.family != GameFamily::Halo3 {
                    row.acoustics.clear();
                } else {
                    row.background_sounds.clear();
                    row.sound_environments.clear();
                    row.weather.clear();
                }
                row
            }).collect();
            return;
        }
        if self.model.cluster_data.is_empty() || self.bsp_paths.is_empty() {
            return;
        }
        let mut data = std::mem::take(&mut self.model.cluster_data);
        let mut ordered: Vec<ScenarioClusterData> = Vec::with_capacity(data.len().max(self.bsp_paths.len()));
        for path in &self.bsp_paths {
            let at = data.iter().position(|d| d.bsp.as_ref().is_some_and(|r| r.path.eq_ignore_ascii_case(path)));
            ordered.push(at.map(|i| data.remove(i)).unwrap_or_default());
        }
        // Trailing empty slots for BSPs no element names are dropped.
        while ordered.last().is_some_and(|d| d.bsp.is_none()) {
            ordered.pop();
        }
        ordered.extend(data);
        self.model.cluster_data = ordered;
    }
}

fn refs_to_mask(refs: &[String], bsp_paths: &[String]) -> BspMask {
    let mut mask = BspMask::EMPTY;
    for r in refs {
        let r = r.to_ascii_lowercase();
        if let Some(j) = bsp_paths.iter().position(|p| *p == r) {
            mask = mask.with(j as u8);
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// Conversions

/// A generated reference as an owned [`TagReference`]; `None` for NONE.
pub(crate) fn tag_ref(r: &TagReference) -> Option<TagReference> {
    if r.is_none() || r.path.is_empty() {
        return None;
    }
    Some(r.clone())
}

fn idx16(i: Option<u32>) -> Option<u16> {
    i.and_then(|i| u16::try_from(i).ok())
}

fn object_name_string(n: &GenObjectName) -> String {
    n.name.clone().or_else(|| n.name_haloreach_halo4_halo2amp.as_ref().map(|s| s.0.clone())).unwrap_or_default()
}

fn zone_set(z: &GenZoneSet) -> ZoneSet {
    use blam_tags_definitions::cache::cache_file_builder_tag_resource_manager::CacheFileZoneSetZoneUsageFlags as F;
    let name = if z.name.0.is_empty() { z.name_string.clone().unwrap_or_default() } else { z.name.0.clone() };
    ZoneSet {
        name,
        bsps: BspMask(z.bsp_zone_flags),
        pvs_index: idx16(z.zone_set_pvs_index.index),
        debug_purposes_only: z.flags.contains(F::DebugPurposesOnly),
        internal: z.flags.contains(F::InteralZoneSet),
        begin_loading_next_level: z.flags.contains(F::BeginLoadingNextLevel),
        disable_sky_clearing: z.flags.contains(F::DisableSkyClearing),
        override_sky_clear_color: z.flags.contains(F::OverrideSkyClearColor),
        required_designer_zones: z.required_designer_zone_flags,
        forbidden_designer_zones: z.forbidden_designer_zone_flags.unwrap_or(0),
        cinematic_zones: z.cinematic_zone_flags,
    }
}

fn zone_set_pvs(p: &GenZoneSetPvs) -> ZoneSetPvs {
    let rows = |c: &[ScenarioZoneSetClusterPvs]| -> Vec<Vec<Vec<u32>>> {
        c.iter().map(|cluster| cluster.pvs.iter().map(|bsp| bsp.bit_vector.iter().map(|d| d.dword as u32).collect()).collect()).collect()
    };
    ZoneSetPvs {
        bsps: BspMask(p.structure_bsp_mask as u32),
        version: p.version,
        empty_debug_pvs: p.flags.contains(ScenarioZoneSetPvsFlags::EmptyDebugPvs),
        checksums: p.structure_bsp_import_info_checksum_block.iter().map(|c| c.bsp_checksum).collect(),
        bsp_pvs: p
            .structure_bsp_pvs
            .iter()
            .map(|b| ZoneSetBspPvs {
                cluster_pvs: rows(&b.cluster_pvs),
                cluster_pvs_doors_closed: rows(&b.cluster_pvs_doors_closed),
                attached_sky: b.cluster_attached_sky_indices.iter().flatten().map(|s| idx16(s.sky_index.index)).collect(),
                visible_sky: b.cluster_visible_sky_indices.iter().flatten().map(|s| idx16(s.sky_index.index)).collect(),
                multiple_skies_visible: b.cluster_multiple_skies_visible_bit_vector.iter().flatten().map(|v| v.bitvector as u32).collect(),
                audio_bit_vector: b.cluster_audio_bit_vector.iter().flatten().map(|v| v.bitvector as u32).collect(),
                audio_neighbors: b.cluster_audio_cluster_neighbors.iter().flatten().map(|v| v.clusters.0.clone()).collect(),
            })
            .collect(),
        portal_device_map: p
            .structure_portal_device_mapping_block
            .iter()
            .map(|m| PortalDeviceMap {
                devices: m
                    .device_to_portal_map
                    .iter()
                    .map(|d| DevicePortals {
                        unique_id: d.device_id.unique_id as u32,
                        origin_bsp: d.device_id.origin_bsp_index.index.and_then(|i| u8::try_from(i).ok()),
                        first_game_portal: d.first_game_portal_index,
                        game_portal_count: d.game_portal_index_count,
                    })
                    .collect(),
                game_portal_to_portal: m.game_portal_to_portal_map.iter().map(|g| g.portal_index).collect(),
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Placement elements

/// A placement element's fields with its layer's indices still local.
#[derive(Default)]
struct RawPlacement {
    palette: Option<u32>,
    name: Option<u32>,
    flags: PlacementFlags,
    position: RealPoint3d,
    rotation: RealEulerAngles3d,
    scale: f32,
    manual_bsps: u32,
    /// Halo 4: the BSP paths `manual bsp flags` names.
    manual_bsp_refs: Option<Vec<String>>,
    origin_bsp: Option<u32>,
    unique_id: u32,
    id_source: Option<ObjectIdSource>,
    bsp_policy: BspPolicy,
    editor_folder: Option<u32>,
    parent: Option<(u32, String, String)>,
    can_attach: u32,
    variant: Option<String>,
    change_colors: Option<[RealRgbColor; 4]>,
    device: Option<RawDevice>,
    multiplayer: Option<MultiplayerData>,
}

struct RawDevice {
    power_group: Option<u32>,
    position_group: Option<u32>,
    flags: DeviceData,
}

/// A placement block element of any type, as the generated types decode it.
trait PlacementElement: TagStructDecode {
    fn raw(&self, game: GameId) -> RawPlacement;
}

/// The Halo 2-on sub-structs a placement element holds.
#[derive(Default, Clone, Copy)]
struct Parts<'a> {
    object: Option<&'a ScenarioObjectDatumStruct>,
    permutation: Option<&'a ScenarioObjectPermutationStruct>,
    unit: Option<&'a ScenarioUnitDatum>,
    device: Option<&'a ScenarioDeviceDatum>,
    multiplayer: Option<&'a ScenarioMultiplayerObjectProperties>,
}

fn raw_from_parts<A, B>(palette: TagBlockIndex<A>, name: TagBlockIndex<B>, parts: Parts<'_>, game: GameId) -> RawPlacement {
    let mut r = RawPlacement { palette: palette.index, name: name.index, ..RawPlacement::default() };
    if let Some(o) = parts.object {
        apply_object_datum(o, &mut r);
    }
    if let Some(p) = parts.permutation {
        r.variant = Some(p.variant_name.0.clone()).filter(|v| !v.is_empty());
        let active = [ChangeColor::Primary, ChangeColor::Secondary, ChangeColor::Tertiary, ChangeColor::Quaternary];
        if active.iter().any(|c| p.active_change_colors.contains(*c)) {
            let colors = [p.primary_color, p.secondary_color, p.tertiary_color, p.quaternary_color];
            let white = RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 };
            r.change_colors = Some(std::array::from_fn(|i| if p.active_change_colors.contains(active[i]) { rgb(colors[i]) } else { white }));
        }
    }
    if let Some(u) = parts.unit {
        r.flags.dead = u.flags.contains(ScenarioUnitDatumFlags::Dead);
    }
    if let Some(d) = parts.device {
        // Halo 2 Anniversary keeps the campaign groups in its `single player`
        // fields.
        let (power, position) = if game == GameId::Halo2Amp {
            (d.power_group_single_player.and_then(|g| g.index), d.position_group_single_player.and_then(|g| g.index))
        } else {
            (d.power_group_index.and_then(|g| g.index), d.position_group_index.and_then(|g| g.index))
        };
        r.device = Some(RawDevice {
            power_group: power,
            position_group: position,
            flags: DeviceData {
                initially_open: d.flags.contains(ScenarioDeviceDatumFlags::InitiallyOpen10),
                initially_off: d.flags.contains(ScenarioDeviceDatumFlags::InitiallyOff00),
                can_change_only_once: d.flags.contains(ScenarioDeviceDatumFlags::CanChangeOnlyOnce),
                position_reversed: d.flags.contains(ScenarioDeviceDatumFlags::PositionReversed),
                not_usable_from_any_side: d.flags.contains(ScenarioDeviceDatumFlags::NotUsableFromAnySide),
                closes_without_power: d.flags.contains(ScenarioDeviceDatumFlags::ClosesWithoutPower),
                ..DeviceData::default()
            },
        });
    }
    if let Some(m) = parts.multiplayer {
        r.multiplayer = Some(multiplayer(m));
    }
    r
}

fn apply_object_datum(o: &ScenarioObjectDatumStruct, r: &mut RawPlacement) {
    let f = &o.placement_flags;
    r.flags.not_automatically = f.contains(GenPlacementFlags::NotAutomatically);
    r.flags.startup = f.contains(GenPlacementFlags::Startup);
    r.flags.never_placed = f.contains(GenPlacementFlags::NeverPlaced);
    r.flags.pvs_bound = f.contains(GenPlacementFlags::PvsBound);
    r.flags.create_at_rest = f.contains(GenPlacementFlags::CreateAtRest);
    r.flags.lock_type_to_env_object = f.contains(GenPlacementFlags::LockTypeToEnvObject);
    r.flags.lock_transform_to_env_object = f.contains(GenPlacementFlags::LockTransformToEnvObject);
    r.flags.lock_name_to_env_object = f.contains(GenPlacementFlags::LockNameToEnvObject);
    r.flags.store_orientations = f.contains(GenPlacementFlags::StoreOrientations);
    r.flags.attach_physically = f.contains(GenPlacementFlags::AttachPhysically);
    r.flags.render_as_default_in_vision_mode = f.contains(GenPlacementFlags::RenderAsDefaultInVisionMode);
    r.position = o.position;
    r.rotation = o.rotation;
    r.scale = o.scale;
    r.manual_bsps = o.manual_bsp_flags.unwrap_or(0);
    if let Some(m) = &o.manual_bsp_flags_halo4_halo2amp {
        r.manual_bsp_refs = Some(m.references_block.iter().filter_map(|x| tag_ref(&x.structure_design)).map(|x| x.path).collect());
    }
    r.unique_id = o.object_id.unique_id as u32;
    r.origin_bsp = o.object_id.origin_bsp_index.index;
    r.id_source = o.object_id.source.get().map(id_source);
    r.bsp_policy = bsp_policy(o.bsp_policy.get());
    r.editor_folder = o.editor_folder.and_then(|f| f.index).or(o.unnamed_2.and_then(|f| f.index));
    r.parent = o
        .parent_id
        .as_ref()
        .and_then(|p| Some((p.parent_object_name_index.index?, p.parent_marker_name.0.clone(), p.child_marker_name.0.clone())));
    r.can_attach = o.can_attach_to_bsp_flags.unwrap_or(0);
}

fn id_source(s: ScenarioObjectIdStructSource) -> ObjectIdSource {
    match s {
        ScenarioObjectIdStructSource::Structure => ObjectIdSource::Structure,
        ScenarioObjectIdStructSource::Editor => ObjectIdSource::Editor,
        ScenarioObjectIdStructSource::Dynamic => ObjectIdSource::Dynamic,
        ScenarioObjectIdStructSource::Legacy => ObjectIdSource::Legacy,
        ScenarioObjectIdStructSource::Sky => ObjectIdSource::Sky,
        ScenarioObjectIdStructSource::Parent => ObjectIdSource::Parent,
    }
}

fn bsp_policy(p: Option<ScenarioObjectDatumStructBspPolicy>) -> BspPolicy {
    match p {
        Some(ScenarioObjectDatumStructBspPolicy::AlwaysPlaced) => BspPolicy::AlwaysPlaced,
        Some(ScenarioObjectDatumStructBspPolicy::ManualBspPlacement) => BspPolicy::ManualBspPlacement,
        _ => BspPolicy::Default,
    }
}

fn rgb(c: RgbColor) -> RealRgbColor {
    // R = bits 16–23, G = 8–15, B = 0–7, × 1/255 (H3 G `0x18037867C`).
    let ch = |shift: u32| ((c.0 >> shift) & 0xFF) as f32 / 255.0;
    RealRgbColor { red: ch(16), green: ch(8), blue: ch(0) }
}

fn multiplayer(m: &ScenarioMultiplayerObjectProperties) -> MultiplayerData {
    MultiplayerData {
        symmetry: match m.game_engine_symmetric_placement.get() {
            Some(GenSymmetry::Symmetric) => Symmetry::Symmetric,
            Some(GenSymmetry::Asymmetric) => Symmetry::Asymmetric,
            _ => Symmetry::Ignore,
        },
        engines: m.game_engine_placement_flags.iter().filter_map(engine_of).collect(),
        default_engines: Vec::new(),
        not_initially_placed: m.spawn_flags.contains(GenSpawnFlags::NotInitiallyPlaced),
        hide_unless_megalo_required: m.spawn_flags.contains(GenSpawnFlags::HideUnlessMegaloRequired),
        is_shortcut_object: m.spawn_flags.contains(GenSpawnFlags::IsShortcutObject),
        megalo_labels: [&m.megalo_label, &m.megalo_label_2, &m.megalo_label_3, &m.megalo_label_4]
            .into_iter()
            .flatten()
            .filter(|l| !l.is_empty())
            .cloned()
            .collect(),
    }
}

fn engine_of(e: GenEngine) -> Option<GameEngine> {
    Some(match e {
        GenEngine::Ctf => GameEngine::Ctf,
        GenEngine::Slayer => GameEngine::Slayer,
        GenEngine::Oddball => GameEngine::Oddball,
        GenEngine::King => GameEngine::King,
        GenEngine::Juggernaut => GameEngine::Juggernaut,
        GenEngine::Territories => GameEngine::Territories,
        GenEngine::Assault => GameEngine::Assault,
        GenEngine::Vip => GameEngine::Vip,
        GenEngine::Infection => GameEngine::Infection,
        GenEngine::Sandbox => GameEngine::Forge,
        GenEngine::Megalogamengine => GameEngine::Megalo,
        GenEngine::Campaign => GameEngine::Campaign,
        GenEngine::Survival | GenEngine::Firefight => GameEngine::Firefight,
        _ => return None,
    })
}

/// Halo CE's flat head: `type`, `name`, `not placed`, `desired permutation`,
/// `position`, `rotation`.
fn raw_ce<A, B, S: FlagStorage>(
    palette: TagBlockIndex<A>,
    name: TagBlockIndex<B>,
    not_placed: Option<&TagFlags<ScenarioCreatureNotPlaced, S>>,
    permutation: Option<i16>,
    position: Option<RealPoint3d>,
    rotation: Option<RealEulerAngles3d>,
) -> RawPlacement {
    RawPlacement {
        palette: palette.index,
        name: name.index,
        flags: PlacementFlags {
            not_automatically: not_placed.is_some_and(|f| f.contains(ScenarioCreatureNotPlaced::Automatically)),
            ..PlacementFlags::default()
        },
        position: position.unwrap_or_default(),
        rotation: rotation.unwrap_or_default(),
        variant: permutation.filter(|p| *p != 0).map(|p| p.to_string()),
        ..RawPlacement::default()
    }
}

fn ce_device<A, B, S: FlagStorage>(
    power: Option<TagBlockIndex<A>>,
    position: Option<TagBlockIndex<B>>,
    flags: Option<&TagFlags<ScenarioMachineBlockFlags, S>>,
) -> RawDevice {
    let has = |f: ScenarioMachineBlockFlags| flags.is_some_and(|x| x.contains(f));
    RawDevice {
        power_group: power.and_then(|g| g.index),
        position_group: position.and_then(|g| g.index),
        flags: DeviceData {
            initially_open: has(ScenarioMachineBlockFlags::InitiallyOpen10),
            initially_off: has(ScenarioMachineBlockFlags::InitiallyOff00),
            can_change_only_once: has(ScenarioMachineBlockFlags::CanChangeOnlyOnce),
            position_reversed: has(ScenarioMachineBlockFlags::PositionReversed),
            not_usable_from_any_side: has(ScenarioMachineBlockFlags::NotUsableFromAnySide),
            ..DeviceData::default()
        },
    }
}

impl PlacementElement for ScenarioCreature {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            return raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
        }
        let mut r = raw_from_parts(
            self.r#type,
            self.name,
            Parts { object: self.object_data.as_ref(), permutation: self.permutation_data.as_ref(), multiplayer: self.multiplayer_data.as_ref(), ..Parts::default() },
            game,
        );
        // Halo 2 scenery: `valid multiplayer games`; none or all = every game
        // (H2 M `0x8E5620`).
        if let Some(games) = self.scenery_data.as_ref().and_then(|s| s.valid_multiplayer_games) {
            use ScenarioSceneryDatumValidMultiplayerGames as V;
            let map = [
                (V::Ctf, GameEngine::Ctf),
                (V::Slayer, GameEngine::Slayer),
                (V::Oddball, GameEngine::Oddball),
                (V::King, GameEngine::King),
                (V::Juggernaut, GameEngine::Juggernaut),
                (V::Territories, GameEngine::Territories),
                (V::Assault, GameEngine::Assault),
                (V::Medic, GameEngine::Medic),
                (V::Vip, GameEngine::Vip),
                (V::Infection, GameEngine::Infection),
                (V::Headhunter, GameEngine::Headhunter),
            ];
            let engines: Vec<GameEngine> = map.iter().filter(|(v, _)| games.contains(*v)).map(|(_, e)| *e).collect();
            if !engines.is_empty() && engines.len() < map.len() {
                r.multiplayer.get_or_insert_with(MultiplayerData::default).engines = engines;
            }
        }
        r
    }
}

impl PlacementElement for ScenarioCreature2 {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            let mut r = raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
            r.flags.dead = self.flags.is_some_and(|f| f.contains(ScenarioCreature2Flags::Dead));
            return r;
        }
        raw_from_parts(
            self.r#type,
            self.name,
            Parts {
                object: self.object_data.as_ref(),
                permutation: self.permutation_data.as_ref(),
                unit: self.unit_data.as_ref(),
                multiplayer: self.multiplayer_data.as_ref(),
                ..Parts::default()
            },
            game,
        )
    }
}

impl PlacementElement for ScenarioCreature3 {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            let mut r = raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
            r.flags.dead = self.flags.is_some_and(|f| f.contains(ScenarioCreature2Flags::Dead));
            // Multiplayer vehicles (CE MCC `0x7FF070`, `0x7FF250`).
            if let Some(s) = &self.multiplayer_spawn_flags {
                let allowed = [
                    (CeVehicleSpawn::SlayerAllowed, GameEngine::Slayer),
                    (CeVehicleSpawn::CtfAllowed, GameEngine::Ctf),
                    (CeVehicleSpawn::KingAllowed, GameEngine::King),
                    (CeVehicleSpawn::OddballAllowed, GameEngine::Oddball),
                ];
                let default = [
                    (CeVehicleSpawn::SlayerDefault, GameEngine::Slayer),
                    (CeVehicleSpawn::CtfDefault, GameEngine::Ctf),
                    (CeVehicleSpawn::KingDefault, GameEngine::King),
                    (CeVehicleSpawn::OddballDefault, GameEngine::Oddball),
                ];
                r.multiplayer = Some(MultiplayerData {
                    engines: allowed.iter().filter(|(f, _)| s.contains(*f)).map(|(_, e)| *e).collect(),
                    default_engines: default.iter().filter(|(f, _)| s.contains(*f)).map(|(_, e)| *e).collect(),
                    ..MultiplayerData::default()
                });
            }
            return r;
        }
        raw_from_parts(
            self.r#type,
            self.name,
            Parts {
                object: self.object_data.as_ref(),
                permutation: self.permutation_data.as_ref(),
                unit: self.unit_data.as_ref(),
                multiplayer: self.multiplayer_data.as_ref(),
                ..Parts::default()
            },
            game,
        )
    }
}

impl PlacementElement for ScenarioCreature4 {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            return raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
        }
        raw_from_parts(self.r#type, self.name, Parts { object: self.object_data.as_ref(), multiplayer: self.multiplayer_data.as_ref(), ..Parts::default() }, game)
    }
}

impl PlacementElement for ScenarioCreature5 {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            return raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
        }
        raw_from_parts(
            self.r#type,
            self.name,
            Parts { object: self.object_data.as_ref(), permutation: self.permutation_data.as_ref(), multiplayer: self.multiplayer_data.as_ref(), ..Parts::default() },
            game,
        )
    }
}

impl PlacementElement for ScenarioCreature6 {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            return raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
        }
        raw_from_parts(self.r#type, self.name, Parts { object: self.object_data.as_ref(), ..Parts::default() }, game)
    }
}

impl PlacementElement for ScenarioMachineBlock {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            let mut r = raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
            r.device = Some(ce_device(self.power_group, self.position_group, self.flags.as_ref()));
            return r;
        }
        raw_from_parts(
            self.r#type,
            self.name,
            Parts {
                object: self.object_data.as_ref(),
                permutation: self.permutation_data.as_ref(),
                device: self.device_data.as_ref(),
                multiplayer: self.multiplayer_data.as_ref(),
                ..Parts::default()
            },
            game,
        )
    }
}

impl PlacementElement for ScenarioControlBlock {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            let mut r = raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
            r.device = Some(ce_device(self.power_group, self.position_group, self.flags.as_ref()));
            return r;
        }
        raw_from_parts(
            self.r#type,
            self.name,
            Parts {
                object: self.object_data.as_ref(),
                permutation: self.permutation_data.as_ref(),
                device: self.device_data.as_ref(),
                multiplayer: self.multiplayer_data.as_ref(),
                ..Parts::default()
            },
            game,
        )
    }
}

impl PlacementElement for ScenarioLightFixtureBlockStruct {
    fn raw(&self, game: GameId) -> RawPlacement {
        if game == GameId::HaloCe {
            let mut r = raw_ce(self.r#type, self.name, self.not_placed.as_ref(), self.desired_permutation, self.position, self.rotation);
            r.device = Some(ce_device(self.power_group, self.position_group, self.flags.as_ref()));
            return r;
        }
        raw_from_parts(self.r#type, self.name, Parts { object: self.object_data.as_ref(), device: self.device_data.as_ref(), ..Parts::default() }, game)
    }
}

impl PlacementElement for H2ResourceLightFixture {
    fn raw(&self, _game: GameId) -> RawPlacement {
        // Halo 2's devices resource carries its own copies of the object and
        // device structs (`scenario_object_datum_struct_2`).
        let o = &self.object_data;
        let d = &self.device_data;
        let mut r = RawPlacement { palette: self.r#type.index, name: self.name.index, ..RawPlacement::default() };
        r.flags.not_automatically = o.placement_flags.contains(GenPlacementFlags::NotAutomatically);
        r.flags.never_placed = o.placement_flags.contains(GenPlacementFlags::NeverPlaced);
        r.position = o.position;
        r.rotation = o.rotation;
        r.scale = o.scale;
        r.manual_bsps = o.manual_bsp_flags;
        r.unique_id = o.object_id.unique_id as u32;
        r.origin_bsp = o.object_id.origin_bsp_index.index;
        r.bsp_policy = bsp_policy(o.bsp_policy.get());
        r.editor_folder = o.unnamed_2.index;
        r.device = Some(RawDevice {
            power_group: d.power_group.index,
            position_group: d.position_group.index,
            flags: DeviceData {
                initially_open: d.flags.contains(ScenarioDeviceStruct2Flags::InitiallyOpen10),
                initially_off: d.flags.contains(ScenarioDeviceStruct2Flags::InitiallyOff00),
                can_change_only_once: d.flags.contains(ScenarioDeviceStruct2Flags::CanChangeOnlyOnce),
                position_reversed: d.flags.contains(ScenarioDeviceStruct2Flags::PositionReversed),
                not_usable_from_any_side: d.flags.contains(ScenarioDeviceStruct2Flags::NotUsableFromAnySide),
                ..DeviceData::default()
            },
        });
        r
    }
}

impl PlacementElement for ScenarioTerminal {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(self.r#type, self.name, Parts { object: Some(&self.object), permutation: Some(&self.permutation), device: Some(&self.device), ..Parts::default() }, game)
    }
}

impl PlacementElement for ScenarioArgDeviceBlock {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(
            self.r#type,
            self.name,
            Parts { object: Some(&self.object_data), permutation: Some(&self.permutation_data), device: Some(&self.device_data), ..Parts::default() },
            game,
        )
    }
}

impl PlacementElement for ScenarioDispenserBlock {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(
            self.r#type,
            self.name,
            Parts {
                object: Some(&self.object_data),
                permutation: Some(&self.permutation_data),
                device: Some(&self.device_data),
                multiplayer: Some(&self.multiplayer_data),
                ..Parts::default()
            },
            game,
        )
    }
}

impl PlacementElement for ScenarioCreature7 {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(
            self.r#type,
            self.name,
            Parts { object: Some(&self.object_data), permutation: Some(&self.permutation_data), unit: Some(&self.unit_data), ..Parts::default() },
            game,
        )
    }
}

impl PlacementElement for ScenarioCreature8 {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(self.r#type, self.name, Parts { object: Some(&self.object_data), multiplayer: self.multiplayer_data.as_ref(), ..Parts::default() }, game)
    }
}

impl PlacementElement for ScenarioSpawnerBlock {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(self.r#type, self.name, Parts { object: Some(&self.object_data), permutation: Some(&self.permutation_data), ..Parts::default() }, game)
    }
}

impl PlacementElement for ScenarioCrate {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(
            self.r#type,
            self.name,
            Parts { object: Some(&self.object), permutation: Some(&self.permutation), multiplayer: self.multiplayer.as_ref(), ..Parts::default() },
            game,
        )
    }
}

impl PlacementElement for ScenarioCreature10 {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(self.r#type, self.name, Parts { object: Some(&self.object_data), ..Parts::default() }, game)
    }
}

impl PlacementElement for ScenarioCreature9 {
    fn raw(&self, game: GameId) -> RawPlacement {
        raw_from_parts(self.r#type, self.name, Parts { object: Some(&self.object_data), device: Some(&self.device_data), ..Parts::default() }, game)
    }
}

// A model is built on a worker and handed back.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<ScenarioModel>();
};

/// The scenario's `structure bsps` block as backslash reference paths, in tag
/// order. Elements whose reference is empty stay in the list as `None` so the
/// panel's indices line up with the tag's.
pub fn scenario_bsp_paths(scenario: &blam_tags::TagFile) -> Vec<Option<String>> {
    let root = scenario.root();
    let Some(block) = root
        .field_path("structure bsps")
        .and_then(|field| field.as_block())
    else {
        return Vec::new();
    };
    (0..block.len())
        .map(|index| {
            block
                .element(index)
                .and_then(|element| blam_tags::paths::tag_ref_path(&element, "structure bsp"))
        })
        .collect()
}

/// Rename every region and batch of a loaded model to one region — the shape the
/// scenario composite wants, where each BSP is a single toggle.
pub fn rebrand_model_region(
    preview: &mut crate::models::models::LoadedRenderModel,
    region_name: &str,
) {
    for batch in &mut preview.batches {
        region_name.clone_into(&mut batch.region_name);
        "default".clone_into(&mut batch.permutation_name);
    }
    preview.regions = vec![crate::models::render_model_markers::RenderModelPreviewRegion {
        name: region_name.to_owned(),
        permutations: vec!["default".to_owned()],
    }];
}

/// The leaf name a BSP toggle shows: the last path segment of its reference.
pub fn bsp_display_name(reference: &str) -> String {
    Some(reference.rsplit_once('\\').map_or(reference, |(_, name)| name))
        .filter(|leaf| !leaf.is_empty())
        .unwrap_or(reference)
        .to_owned()
}

/// The region BSP `index` of `bsps` lands in: its leaf name, or its whole
/// reference when another BSP of the scenario shares that leaf, so two
/// same-named BSPs in different folders stay two toggles.
pub fn bsp_region_name(bsps: &[Option<String>], index: usize) -> String {
    let Some(Some(reference)) = bsps.get(index) else {
        return String::new();
    };
    let leaf = bsp_display_name(reference);
    let shared = bsps.iter().enumerate().any(|(other, path)| {
        other != index
            && path
                .as_deref()
                .is_some_and(|path| bsp_display_name(path).eq_ignore_ascii_case(&leaf))
    });
    if shared { reference.clone() } else { leaf }
}


/// A scenario opened on its own, at `path`: a composite of the structure
/// BSPs in `selection` (indices into its `structure bsps`), each loaded
/// render-only through `loader` and landing as one region, so the region
/// list doubles as the per-BSP toggle. Nothing loads until something is
/// selected: a campaign scenario's full BSP set is far too much to parse
/// unasked. One BSP that will not read is noted, and the rest still show.
pub fn scenario_object(
    tag: &blam_tags::TagFile,
    path: &str,
    loader: Option<&crate::tag_files::tag_loader::TagLoader>,
    selection: &[usize],
) -> Result<crate::models::models::LoadedObject, String> {
    use crate::geometry::derived_geometry::structure_bsp_geometry;
    use crate::tag_files::object_load::load_guard::feature;
    let bsps = scenario_bsp_paths(tag);
    if bsps.is_empty() {
        return Err("This scenario lists no structure BSPs.".to_owned());
    }
    let mut model = crate::models::models::LoadedRenderModel::default();
    let mut notes = Vec::new();
    if !selection.is_empty() {
        let Some(loader) = loader else {
            return Err("Scenario preview requires a loaded source.".to_owned());
        };
        model.bounds_min = [f32::INFINITY; 3];
        model.bounds_max = [f32::NEG_INFINITY; 3];
        for &index in selection {
            let Some(Some(reference)) = bsps.get(index) else {
                continue;
            };
            let read = || {
                let tag = loader
                    .load_once(reference, "scenario_structure_bsp", *b"sbsp")
                    .map_err(|error| format!("Could not load {reference}: {error}"))?;
                // Render only: no other layer is decoded, so none can fail.
                structure_bsp_geometry(&tag, true, &mut Vec::new()).map_err(|error| format!("{reference}: {error}"))
            };
            match feature(&mut notes, reference, || Some(read())) {
                Some(Ok(mut bsp)) => {
                    rebrand_model_region(&mut bsp, &bsp_region_name(&bsps, index));
                    crate::models::render_models_merge::merge_model_append(&mut model, &bsp);
                }
                Some(Err(error)) => notes.push(error),
                None => {}
            }
        }
        crate::models::render_models::zero_unreached_bounds(&mut model);
    }
    let mut object = crate::models::models::LoadedObject::new(path.to_owned(), model, Vec::new());
    object.scenario_bsps = bsps;
    object.notes = notes;
    Ok(object)
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;
    use blam_tags::test_kits::{definitions_root, kit_tags};

    use super::*;
    use crate::tag_files::BackendTags;

    /// Halo CE loads a level as Sapien opens it: the parent's placements only.
    /// The control merges a10's children (x10's `pelican_astral`, x20's
    /// `halo` ring), which the tag build's merge would place in the level.
    #[test]
    fn halo1_level_leaves_child_scenarios_unmerged() {
        let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else { return };
        let k = BackendTags::kit_folder(GameId::HaloCe, tags, definitions_root());
        let path = "levels\\a10\\a10";
        let places = |m: &ScenarioModel, tag: &str| m.placements.iter().any(|p| p.definition.as_ref().is_some_and(|d| d.path == tag));
        let (pelican, ring) = ("vehicles\\pelican\\pelican_astral", "scenery\\halo\\halo");

        let level = scenario_load(&k, path).expect("a10");
        assert!(level.merges.sources.is_empty(), "{:?}", level.merges.sources.iter().map(|s| &s.path).collect::<Vec<_>>());
        assert!(level.placements.iter().all(|p| p.source == PlacementSource::Scenario));
        assert!(!places(&level, pelican) && !places(&level, ring));

        let merged = scenario_load_with(&k, path, true).expect("a10 merged");
        assert_eq!(merged.merges.sources.len(), 4);
        assert!(places(&merged, pelican) && places(&merged, ring));
        assert_eq!(merged.placements.iter().filter(|p| p.source == PlacementSource::Scenario).count(), level.placements.len());
    }
}
