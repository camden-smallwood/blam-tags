//! The scenario model: everything a level needs of the scenario tag and of
//! the tags laid over it, merged as the game has it after its load step (Ares
//! `scenario/scenario.cpp`). Owned, `Send`, and without a tag inside.
//!
//! # How a merge is modelled
//!
//! The engine merges tag blocks in memory and rewrites indices through remap
//! tables. Here every tag of the scenario (the scenario itself, a resource, a
//! layer of one BSP, a child scenario: [`ScenarioLayers`]) is read once, with
//! maps from its own numbers for object names, editor folders and structure
//! BSPs into the merged ones ([`ScenarioLayer`]). Palettes stay per layer
//! ([`ObjectPalettes`]) and a placement carries the resolved [`TagReference`]
//! beside its number. Numbers into appended blocks (device groups, cluster
//! palettes) are moved by the elements merged before the layer.
//!
//! - **Names and folders:** a resource's are joined to the equal ones and the
//!   others appended; a child scenario's are all appended.
//! - **Structure BSPs** of a resource go through its `structure references`; a
//!   child's own are appended, and one without any counts the scenario's.
//! - **A name that is taken:** the second placement with it is not created
//!   (Halo 3 0x1409506E0); [`ObjectName::placement`] is the first.
//! - **Decorator sets** come from the primary; a layer of one BSP can only add
//!   placements to them (Halo 3 0x140418E40, ODST 0x1404EC650).
//!
//! # How an edit is read
//!
//! A placement keeps its [`PlacementSlot`] for as long as the level is open:
//! a deleted row stays as [`Placement::gone`], a new one gets a new slot. So
//! whatever is kept by slot (objects, sounds, a selection) stays right over
//! any edit. `ScenarioModel::updated` finds what an edit changed by the
//! `BlockPrints` of the changed tag and reads only that again.
//!
//! Halo CE's children are not merged, as in Sapien: its scenario postprocess
//! (CE MCC Sapien `0x53F2B0`, the `scnr` group's postprocess proc) fills the
//! object names, the AI conversations and the BSP switch volumes but never
//! calls the merge the tag build runs (`scenario_merge_child_scenarios`, CE
//! MCC tag_test `0x8733D0`), so Sapien shows the parent's own placements only.

use std::collections::HashMap;
use std::hash::Hasher;
use std::sync::Arc;

use blam_tags::fast_hash::{IntHasher, IntMap};
use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealQuaternion, RealRgbColor, RealVector3d, RgbColor};
use blam_tags::{
    ChangedParts, ReadPlan, Reads, TagBlock, TagChange, TagField, TagFieldData, TagFieldType, TagKey, TagReferenceData, TagStruct, TagVersion, Want,
};
use blam_tags_definitions::runtime::TagReference;

use crate::ai::ai_flocks::FlockInstance;
use crate::decorators::decorators_halo2::Halo2Decorators;
use crate::devices::devices::MachineLock;
use crate::game::game_rules::GameRules;
use crate::geometry::derived_geometry::structure_bsp_geometry;
use crate::models::models::{LoadedObject, LoadedRenderModel, RenderModelBatch};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::render_models::PlainMesh;
use crate::objects::object_placement::{GameEngine, ObjectType};
use crate::scenario::level_digest::{DigestRow, LevelDigest, Part, same_flocks};
use crate::scenario::level_edit::{PlacedChange, PlacedKind};
use crate::scenario::scenario_ai_shapes::AiShapes;
use crate::scenario::scenario_constants::{BspIndex, BspMask, FIRST_COPIED_ROW, PlacementSlot};
use crate::scenario::scenario_layers::{BlockNames, Category, LayerKind, OpenLayer, ScenarioLayers, reference, same_reference};
use crate::scenario::scenario_pvs::ZoneSetPvs;
use crate::scenario::scenario_rules::{LayerRule, ScaleEdit, ScenarioRules};
use crate::scenario::scenario_settings::ScenarioSettings;
use crate::scenario::scenario_sky::{ScenarioSky, read_skies};
use crate::scenario::scenario_structure_objects_halo2::{
    Halo2EnvironmentObject, read_environment_objects_halo2, scenario_structure_objects_sync_halo2,
};
use crate::scenario::scenario_subjects::{NameField, SubjectBlock, SubjectBlockId, SubjectOrientation, SubjectTable, rows_for};
use crate::scenario::structure_meta_halo4::{StructureMetaMerge, structure_meta_merge_halo4};
use crate::sound::structure_sound::{ScenarioAcoustics, SoundPlacement};
use crate::structures::structure_cluster_palettes::{ScenarioPalettes, halo2_structure_checksum};
use crate::tag_files::{TagLoadError, Tags};

/// Which tag an element came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum PlacementSource {
    /// The scenario tag's own block.
    #[default]
    Scenario,
    /// A resource or a child scenario: `Merged(i)` is
    /// [`ScenarioModel::layers`]`[i + 1]`.
    Merged(u16),
}

impl PlacementSource {
    pub fn is_scenario(self) -> bool {
        matches!(self, PlacementSource::Scenario)
    }

    /// Its place in [`ScenarioModel::layers`].
    pub fn layer(self) -> usize {
        match self {
            PlacementSource::Scenario => 0,
            PlacementSource::Merged(i) => usize::from(i) + 1,
        }
    }
}

/// One tag of the scenario as it was read, without the tag.
#[derive(Debug, Clone)]
pub struct ScenarioLayer {
    pub source: PlacementSource,
    pub key: TagKey,
    pub version: TagVersion,
    pub kind: LayerKind,
    pub categories: Arc<[Category]>,
    /// The layer's own name numbers to the merged ones. The scenario's are
    /// the identity.
    pub names: Arc<[Option<u16>]>,
    pub folders: Arc<[Option<u16>]>,
    /// `None`: the layer lists no BSPs of its own, neither a resource's
    /// `structure references` (Reach writes that block empty) nor a child's
    /// `structure bsps`: its BSP numbers are the scenario's.
    pub bsps: Option<Arc<[Option<BspIndex>]>>,
    pub(crate) prints: Arc<BlockPrints>,
}

impl ScenarioLayer {
    /// A merged name's number in this layer; `None`: the layer has no such
    /// name yet, an edit appends it.
    pub fn own_name(&self, merged: u16) -> Option<u16> {
        own_number(&self.names, merged)
    }

    pub fn own_folder(&self, merged: u16) -> Option<u16> {
        own_number(&self.folders, merged)
    }

    pub fn own_bsp(&self, merged: BspIndex) -> Option<BspIndex> {
        match &self.bsps {
            None => Some(merged),
            Some(map) => map.iter().position(|to| *to == Some(merged)).and_then(|own| BspIndex::try_from(own).ok()),
        }
    }
}

fn own_number(map: &[Option<u16>], merged: u16) -> Option<u16> {
    map.iter().position(|to| *to == Some(merged)).and_then(|own| u16::try_from(own).ok())
}

/// Everything the scenario says, merged, as the game has it after its load
/// step. A clone costs about 25 counts.
#[derive(Debug, Clone)]
pub struct ScenarioModel {
    pub game: GameId,
    pub family: GameFamily,
    /// The scenario's tag path.
    pub path: String,
    /// The scenario first, then what is laid over it, in merge order. Never
    /// empty.
    pub layers: Arc<Vec<ScenarioLayer>>,
    pub merges: Arc<MergeLog>,
    /// The scenario's own fields.
    pub settings: Arc<ScenarioSettings>,
    /// Path, lightmap reference, default sky, cubemap bitmaps, wind, default
    /// instance fade.
    pub bsps: Arc<Vec<ScenarioBsp>>,
    /// Name, BSP mask, PVS index, flags (by option name). As stored: run
    /// [`crate::scenario::scenario_zone_sets::scenario_postprocess_zone_sets`]
    /// for the list an editor or a cache build works with.
    pub zone_sets: Arc<Vec<ZoneSet>>,
    /// Checksums, version, audio arrays, attached and visible sky, portal to
    /// device map.
    pub zone_set_pvs: Arc<Vec<Arc<ZoneSetPvs>>>,
    pub skies: Arc<Vec<ScenarioSky>>,
    /// Every placed object, tagged by [`ObjectType`].
    pub placements: Placements,
    pub palettes: Arc<ObjectPalettes>,
    pub object_names: Arc<Vec<ObjectName>>,
    pub device_groups: Arc<Vec<DeviceGroup>>,
    /// `editor folders`, merged as the object names are.
    pub editor_folders: Arc<Vec<EditorFolder>>,
    pub decals: Arc<Vec<ScenarioDecal>>,
    /// The decal palettes of the layers one after the other.
    pub decal_palette: Arc<Vec<Option<TagReference>>>,
    /// The merged sets, in the order the bake numbers them. Their placements
    /// are read by the bake and not kept.
    pub decorators: Arc<Vec<DecoratorSetEntry>>,
    /// Halo 2's finished decorator cache cells, from their owning layer.
    pub halo2_decorators: Option<Arc<Halo2Decorators>>,
    pub light_volumes: Arc<Vec<LightPlacement>>,
    pub cubemaps: Arc<Vec<ScenarioCubemap>>,
    pub cluster_data: Arc<Vec<ScenarioClusterData>>,
    /// What [`Self::cluster_data`] numbers.
    pub cluster_palettes: Arc<ScenarioPalettes>,
    /// `audio_cluster*` naming, for PVS repair.
    pub cutscene_flags: Arc<Vec<CutsceneFlag>>,
    /// `detail object collection palette`.
    pub detail_objects: Arc<Vec<Option<TagReference>>>,
    /// Everything that can be selected.
    pub subjects: Arc<SubjectTable>,
    pub ai: Arc<AiShapes>,
    pub flocks: Arc<Vec<FlockInstance>>,
    pub acoustics: Arc<ScenarioAcoustics>,
    /// Halo 4 and Halo 2 Anniversary: what the merge of the BSPs' `structure
    /// metadata` added beside placements, names and cutscene flags (attached
    /// effects, lens flares, light cones, airprobes).
    pub structure_meta: Option<Arc<StructureMetaMerge>>,
    /// What the level reads of the parts it takes in once, as they were
    /// read: an edit loads the level again only where a row changed.
    pub level_digest: LevelDigest,
}

/// Where a player starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerStart {
    pub position: [f32; 3],
    /// Radians.
    pub yaw: f32,
}

/// Placements in slots. There is no `iter()`: who loops says whether deleted
/// rows count.
#[derive(Debug, Clone, Default)]
pub struct Placements {
    /// By [`PlacementSlot`]; a deleted row stays.
    rows: Arc<Vec<Arc<Placement>>>,
    /// The rows in the game's creation order: every living one, and those that
    /// went since it was made.
    order: Arc<[PlacementSlot]>,
    /// The object types in the order the game creates them.
    kinds: Arc<[ObjectType]>,
}

impl Placements {
    /// `rows` in the order given, which is the creation order.
    pub fn new(rows: Vec<Placement>) -> Self {
        let mut kinds: Vec<ObjectType> = Vec::new();
        for row in &rows {
            if !kinds.contains(&row.kind) {
                kinds.push(row.kind);
            }
        }
        Self::in_order(rows, kinds)
    }

    /// `rows` in creation order, of a game that creates types as `kinds`.
    fn in_order(rows: Vec<Placement>, kinds: Vec<ObjectType>) -> Self {
        let order = (0..).zip(&rows).filter(|(_, row)| !row.gone).map(|(slot, _)| PlacementSlot(slot)).collect();
        Self { rows: Arc::new(rows.into_iter().map(Arc::new).collect()), order, kinds: kinds.into() }
    }

    /// `rows` in any order: type by type, layer by layer, each in block order.
    /// The rows no block holds come last of their type, as [`Self::push`] put
    /// them.
    fn in_blocks(rows: Vec<Arc<Placement>>, kinds: Arc<[ObjectType]>) -> Self {
        let mut placements = Self { rows: Arc::new(rows), order: Arc::default(), kinds };
        let mut order: Vec<PlacementSlot> = (0..).map(PlacementSlot).zip(placements.rows.iter()).filter(|(_, row)| !row.gone).map(|(slot, _)| slot).collect();
        order.sort_by_key(|slot| {
            let row = &placements.rows[slot.at()];
            let in_block = (row.block_index < FIRST_COPIED_ROW).then_some((row.source, row.block_index));
            (placements.rank(row.kind), in_block.is_none(), in_block)
        });
        placements.order = order.into();
        placements
    }

    /// Every row that exists, in the game's creation order: type by type,
    /// each in block order.
    pub fn living(&self) -> impl Iterator<Item = (PlacementSlot, &Arc<Placement>)> {
        self.order.iter().map(|&slot| (slot, &self.rows[slot.at()])).filter(|(_, row)| !row.gone)
    }

    /// Slots, those of deleted rows too: the length of a table by slot.
    pub fn slots(&self) -> usize {
        self.rows.len()
    }

    pub fn living_count(&self) -> usize {
        self.living().count()
    }

    /// Also a deleted row: ask [`Placement::gone`].
    pub fn get(&self, slot: usize) -> Option<&Arc<Placement>> {
        self.rows.get(slot)
    }

    /// The living row that stands at `block_index` of `source`'s block of
    /// `kind`.
    pub fn at(&self, source: PlacementSource, kind: ObjectType, block_index: usize) -> Option<PlacementSlot> {
        let wanted = u32::try_from(block_index).ok()?;
        self.living().find(|(_, row)| row.block_index == wanted && row.kind == kind && row.source == source).map(|(slot, _)| slot)
    }

    /// The row in `slot`, which must exist. Its type stays, by which it stands
    /// in the creation order.
    pub(crate) fn edit(&mut self, slot: PlacementSlot) -> &mut Placement {
        Arc::make_mut(&mut Arc::make_mut(&mut self.rows)[slot.at()])
    }

    /// A new row in a new slot, created after every other of its type.
    pub(crate) fn push(&mut self, row: Placement) -> PlacementSlot {
        let slot = PlacementSlot(self.rows.len() as u32);
        let mine = self.rank(row.kind);
        let place = self.order.iter().rposition(|other| self.rank(self.rows[other.at()].kind) <= mine).map_or(0, |last| last + 1);
        let mut order = self.order.to_vec();
        order.insert(place, slot);
        self.order = order.into();
        Arc::make_mut(&mut self.rows).push(Arc::new(row));
        slot
    }

    /// The place of `kind` in the creation order; a type the game has no
    /// place for comes last.
    fn rank(&self, kind: ObjectType) -> usize {
        self.kinds.iter().position(|known| *known == kind).unwrap_or(self.kinds.len())
    }
}

impl std::ops::Index<usize> for Placements {
    type Output = Placement;

    fn index(&self, slot: usize) -> &Placement {
        &self.rows[slot]
    }
}

impl std::ops::Index<PlacementSlot> for Placements {
    type Output = Placement;

    fn index(&self, slot: PlacementSlot) -> &Placement {
        &self.rows[slot.at()]
    }
}

/// The object palettes of every layer: a placement's number counts in the
/// palette beside its own block, never in a merged one.
#[derive(Debug, Clone, Default)]
pub struct ObjectPalettes {
    /// Sorted by layer, then by type.
    rows: Vec<PaletteRow>,
}

#[derive(Debug, Clone, PartialEq)]
struct PaletteRow {
    source: PlacementSource,
    kind: ObjectType,
    entries: Vec<Option<TagReference>>,
}

impl ObjectPalettes {
    /// Empty where the layer has no such palette.
    pub fn get(&self, source: PlacementSource, kind: ObjectType) -> &[Option<TagReference>] {
        match self.place(source, kind) {
            Ok(at) => &self.rows[at].entries,
            Err(_) => &[],
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (PlacementSource, ObjectType, &[Option<TagReference>])> {
        self.rows.iter().map(|row| (row.source, row.kind, row.entries.as_slice()))
    }

    fn place(&self, source: PlacementSource, kind: ObjectType) -> Result<usize, usize> {
        self.rows.binary_search_by_key(&(source, kind), |row| (row.source, row.kind))
    }

    fn set(&mut self, source: PlacementSource, kind: ObjectType, entries: Vec<Option<TagReference>>) {
        match self.place(source, kind) {
            Ok(at) => self.rows[at].entries = entries,
            Err(at) => self.rows.insert(at, PaletteRow { source, kind, entries }),
        }
    }
}

/// One of the scenario's structure BSPs. A field its game does not have is
/// the default.
#[derive(Debug, Clone)]
pub struct ScenarioBsp {
    pub structure: Option<TagReference>,
    /// Halo 2's `structure lightmap`; later games find their lightmap through
    /// [`ScenarioSettings::lightmap`].
    pub lightmap: Option<TagReference>,
    /// `default sky`, a [`ScenarioModel::skies`] index (Halo 3 on).
    pub default_sky: Option<u16>,
    /// `flags`: `default sky enabled`.
    pub default_sky_enabled: bool,
    pub flags: ScenarioBspFlags,
    /// `cloned bsp flags` (Halo 3 on).
    pub cloned: BspMask,
    /// `custom gravity scale` (Reach on), as stored; it counts only with its
    /// flag.
    pub gravity_scale: f32,
    /// `cubemap bitmap group reference` (Halo 3, ODST, Reach) or
    /// `bsp specific cubemap` (Halo 4, Halo 2 Anniversary).
    pub cubemap_bitmaps: Option<TagReference>,
    /// `bsp specific cubemap` alone (Halo 4, Halo 2 Anniversary).
    pub cubemap: Option<TagReference>,
    pub wind: Option<TagReference>,
    /// `authored light probe` (Halo 4, Halo 2 Anniversary).
    pub authored_light_probe: Option<TagReference>,
    pub vehicle_authored_light_probe: Option<TagReference>,
    /// `max shadow count scale` (Halo 4, Halo 2 Anniversary); 1 where the tag
    /// stores 0.
    pub max_shadow_count_scale: f32,
    /// `decorator sunlight minimum` (Halo 4, Halo 2 Anniversary).
    pub decorator_sunlight_minimum: f32,
    /// `floating shadow settings` (Halo 4, Halo 2 Anniversary).
    pub floating_shadows: FloatingShadowSettings,
    /// `default instance fade start / end pixels` (Halo 3, ODST, Reach).
    pub default_instance_fade: Option<(i16, i16)>,
    /// `structure lighting_info` (Halo 3, ODST, Reach).
    pub lighting_info: Option<TagReference>,
    /// `structure metadata` (Halo 4, Halo 2 Anniversary).
    pub structure_metadata: Option<TagReference>,
}

impl Default for ScenarioBsp {
    fn default() -> Self {
        Self {
            structure: None,
            lightmap: None,
            default_sky: None,
            default_sky_enabled: false,
            flags: ScenarioBspFlags::default(),
            cloned: BspMask::EMPTY,
            gravity_scale: 0.0,
            cubemap_bitmaps: None,
            cubemap: None,
            wind: None,
            authored_light_probe: None,
            vehicle_authored_light_probe: None,
            max_shadow_count_scale: 1.0,
            decorator_sunlight_minimum: 0.0,
            floating_shadows: FloatingShadowSettings::default(),
            default_instance_fade: None,
            lighting_info: None,
            structure_metadata: None,
        }
    }
}

/// A BSP row's `flags`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScenarioBspFlags {
    /// Reach on: `no pathfinding`, which it was renamed to.
    pub no_ai_attachment: bool,
    pub do_not_desaturate_decorators: bool,
    /// Object shadows are blobs.
    pub make_all_shadows_blob: bool,
    pub custom_gravity_scale: bool,
}

/// `floating shadow settings`, by which the sun's shadow follows the camera
/// (0x1404DFB20, 0x1404E05B0).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FloatingShadowSettings {
    pub cascades: u8,
    /// The number of the option: 8, 12 or 6 taps.
    pub quality: u8,
    /// The number of the option: 512 or 800 texels.
    pub resolution: u8,
    /// `static shadow sharpening`.
    pub sharpening: f32,
    pub frustums: [FloatingShadowCascade; 4],
}

/// One of the `frustums`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FloatingShadowCascade {
    pub half_width: f32,
    pub length: f32,
    pub offset: f32,
    pub bias: f32,
    pub filter_width: f32,
    /// `sun direction offset`.
    pub sun_offset: f32,
}

/// One zone set.
#[derive(Debug, Clone, Default)]
pub struct ZoneSet {
    pub name: String,
    /// `bsp zone flags`.
    pub bsps: BspMask,
    /// `structure design zone flags` (Reach on): a bit per row of
    /// [`ScenarioSettings::structure_designs`].
    pub designs: u32,
    /// `pvs index`.
    pub pvs_index: Option<u16>,
    /// `audibility index` (Halo 3 on).
    pub audibility: Option<u16>,
    /// Flag `debug purposes only` (0x2).
    pub debug_purposes_only: bool,
    /// Flag `interal zone set` (0x4): a set the postprocess generated.
    pub internal: bool,
    /// Flag `begin loading next level`.
    pub begin_loading_next_level: bool,
    /// Flag `disable sky clearing` (Halo 4, Halo 2 Anniversary).
    pub disable_sky_clearing: bool,
    /// Flag `override sky clear color` (Halo 4, Halo 2 Anniversary).
    pub override_sky_clear_color: bool,
    /// Raw `sky clear color` override. MCC applies gamma 2.2 before clearing the lit target.
    pub clear_color: Option<[f32; 3]>,
    pub required_designer_zones: u32,
    pub forbidden_designer_zones: u32,
    pub cinematic_zones: u32,
}

/// A placed object of any type.
#[derive(Debug, Clone)]
pub struct Placement {
    pub kind: ObjectType,
    pub definition: Option<TagReference>,
    /// The element's `type`: a number in its layer's palette
    /// ([`ObjectPalettes`]).
    pub palette: Option<u16>,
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
    /// `editing bound to bsp` (ODST), in the merged scenario's BSP order: the
    /// layer the element is saved to.
    pub editing_bsp: Option<BspIndex>,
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
    /// `node orientations` (Halo 3 on).
    pub stored_pose: Option<Arc<StoredPose>>,
    /// `light airprobe name` (Halo 3 on).
    pub light_airprobe: Option<String>,
    /// `Lightmapping policy` (scenery, Halo 2 on).
    pub lightmap_policy: Option<ScenarioLightmapPolicy>,
    /// `Light Channels` (Halo 4, Halo 2 Anniversary); else every bit.
    pub light_channels: u32,
    /// Sound scenery's volume and distances.
    pub sound: Option<SoundPlacement>,
    /// The placement's index in its own block, as stored.
    pub block_index: u32,
    /// The definition's bounding sphere (offset from the placement origin in
    /// object space, radius before scale), when a caller has read it; the
    /// BSP tests then use it as the tools do.
    pub bounds: Option<(RealPoint3d, f32)>,
    /// Deleted since the level was opened. The row keeps what it was, so an
    /// undo is known by it.
    pub gone: bool,
}

impl Placement {
    /// The scale the engine applies: a stored 0 or less is 1.0 (H2 M
    /// `0x8E6D80`, H3 G `0x18037867C`).
    pub fn scale_or_one(&self) -> f32 {
        if self.scale > 0.0 { self.scale } else { 1.0 }
    }

    /// Same content by bits, whatever the row number, the bounds or the
    /// attach mask.
    pub fn same_content(&self, other: &Placement) -> bool {
        self.stands_as(other) && self.scale.to_bits() == other.scale.to_bits() && self.looks_like(other) && self.same_data(other)
    }

    /// The same position and rotation.
    fn stands_as(&self, other: &Placement) -> bool {
        self.position.to_array().map(f32::to_bits) == other.position.to_array().map(f32::to_bits) && angle_bits(self.rotation) == angle_bits(other.rotation)
    }

    /// What a picture does not show: names, folders, the layer a row is
    /// saved to.
    fn same_data(&self, other: &Placement) -> bool {
        self.name == other.name && self.editor_folder == other.editor_folder && self.editing_bsp == other.editing_bsp && self.source == other.source
    }

    /// Whatever else makes the object.
    fn looks_like(&self, other: &Placement) -> bool {
        self.why_rebuilt(other, self.parent == other.parent, self.device == other.device).is_none()
    }

    /// The first thing that differs and needs the object made anew. Parent and
    /// device are told: their numbers can move without a change of either.
    fn why_rebuilt(&self, other: &Placement, same_parent: bool, same_device: bool) -> Option<&'static str> {
        let color_bits = |p: &Placement| p.change_colors.map(|colors| colors.map(|c| [c.red, c.green, c.blue].map(f32::to_bits)));
        let differs = [
            (self.kind != other.kind, "type"),
            (self.palette != other.palette || self.definition != other.definition, "definition"),
            (self.unique_id != other.unique_id, "unique id"),
            (self.flags != other.flags, "flags"),
            (self.variant != other.variant, "variant"),
            (color_bits(self) != color_bits(other), "change colors"),
            (!same_parent, "parent"),
            (!same_device, "device"),
            (self.multiplayer != other.multiplayer, "multiplayer"),
            (self.origin_bsp != other.origin_bsp || self.manual_bsps != other.manual_bsps || self.bsp_policy != other.bsp_policy || self.id_source != other.id_source, "bsp placement"),
            (self.stored_pose != other.stored_pose, "node orientations"),
            (self.light_airprobe != other.light_airprobe, "light airprobe"),
            (self.lightmap_policy != other.lightmap_policy, "lightmapping policy"),
            (self.light_channels != other.light_channels, "light channels"),
            (self.sound != other.sound, "sound"),
        ];
        differs.into_iter().find(|(differs, _)| *differs).map(|(_, what)| what)
    }
}

fn angle_bits(angles: RealEulerAngles3d) -> [u32; 3] {
    [angles.yaw, angles.pitch, angles.roll].map(f32::to_bits)
}

/// `node orientations`: the pose Sapien saved with a placement, the turned
/// and the moved nodes only. It stands for a model of [`Self::node_count`]
/// nodes and for no other.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredPose {
    /// Node and its rotation, by node number.
    pub nodes: Vec<(u16, RealQuaternion)>,
    /// Node and its place in the parent's space, by node number.
    pub translations: Vec<(u16, RealVector3d)>,
    pub node_count: u16,
}

impl StoredPose {
    /// Of an element's `node orientations`: one bit per node for a rotation,
    /// one for a translation after them, low bit first, then node by node
    /// the numbers of what its bits name. `None`: nothing stored, or fewer
    /// numbers than the bits ask for.
    fn read(orientations: TagField<'_>) -> Option<Self> {
        let row = orientations.as_block()?.element(0)?;
        let node_count = u16::try_from(row.int("node count")).ok().filter(|count| *count > 0)?;
        let bits: Vec<u8> = row.elements("bit vector").iter().map(|byte| byte.int("data") as u8).collect();
        let is_set = |bit: usize| bits.get(bit / 8).is_some_and(|byte| byte & (1 << (bit % 8)) != 0);
        let mut numbers = row.elements("orientations").into_iter().map(|number| number.int("number") as f32 / f32::from(i16::MAX));
        let mut pose = Self { nodes: Vec::new(), translations: Vec::new(), node_count };
        for node in 0..node_count {
            if is_set(usize::from(node)) {
                pose.nodes.push((node, RealQuaternion { i: numbers.next()?, j: numbers.next()?, k: numbers.next()?, w: numbers.next()? }));
            }
            if is_set(usize::from(node_count) + usize::from(node)) {
                let mut next = || numbers.next().map(|number| number * TRANSLATION_RANGE);
                pose.translations.push((node, RealVector3d { i: next()?, j: next()?, k: next()? }));
            }
        }
        Some(pose)
    }
}

/// The translation a stored number of 32767 stands for.
const TRANSLATION_RANGE: f32 = 15.0;

/// `Lightmapping policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioLightmapPolicy {
    TagDefault,
    Dynamic,
    PerVertex,
    PerPixel,
    Other,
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
    /// Vehicles and other units (Halo 2 on), else `None`: one bit under two
    /// opposite names. Halo 2, Halo 3 and ODST call it `closed`: set is
    /// `Some(false)`, clear `Some(true)`. From Reach on it is `opened`: set is
    /// `Some(true)`, clear `Some(false)`. What a vehicle does with it is its
    /// game's rule.
    pub stands_open: Option<bool>,
    pub create_at_rest: bool,
    pub lock_type_to_env_object: bool,
    pub lock_transform_to_env_object: bool,
    pub lock_name_to_env_object: bool,
    pub store_orientations: bool,
    pub attach_physically: bool,
    /// ODST's `render as default in vision mode`.
    pub render_as_default_in_vision_mode: bool,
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParentRef {
    /// The parent's [`ScenarioModel::object_names`] index (a sky's name
    /// counts: H3 `020_base` parents `ark_closed_base` to `main_sky`).
    pub name: u16,
    pub parent_marker: String,
    pub connection_marker: String,
}

/// A device placement's power, position and group.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceData {
    /// A [`ScenarioModel::device_groups`] index.
    pub power_group: Option<u16>,
    pub position_group: Option<u16>,
    pub initially_open: bool,
    pub initially_off: bool,
    pub can_change_only_once: bool,
    pub position_reversed: bool,
    pub not_usable_from_any_side: bool,
    /// Halo 3 on.
    pub closes_without_power: bool,
    /// Of a machine's own flags.
    pub machine_lock: MachineLock,
}

/// A placement's multiplayer properties.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectName {
    pub name: String,
    /// The slot of a living row of [`ScenarioModel::placements`].
    pub placement: Option<u32>,
}

/// A device group.
#[derive(Debug, Clone, Default, PartialEq)]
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

/// One decorator set (Halo 3 on), or one entry of Halo 2's decorator palette
/// (whose placements are baked in cache blocks).
#[derive(Debug, Clone, Default)]
pub struct DecoratorSetEntry {
    pub set: Option<TagReference>,
    /// Its placements, those of every layer.
    pub count: usize,
    /// The layer that brings the set in, and its place there.
    pub source: PlacementSource,
    pub block_index: u16,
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
    pub data: LightData,
    pub device: Option<DeviceData>,
}

/// A light volume's `light data`, as stored.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightData {
    /// The shape below replaces the light tag's.
    pub custom_geometry: bool,
    pub cinematic_only: bool,
    /// `lightmap type` is `lightmaps only`, read by option name. Halo 2's
    /// `light_new_from_scenario` (MCC `halo2_tag_test.exe` M `0x8EB8E0`)
    /// compares the short at placement +64 with 3 and creates no light for it
    /// outside game modes 4 and 5 (`sub_8EDE70`) unless the tag names a `lens
    /// flare`.
    pub lightmap_only: bool,
    /// Not a sphere: Halo 2's `orthogonal`, `projective` and `pyramid`, later
    /// `frustum`.
    pub frustum: bool,
    /// `target point`, which the light aims at.
    pub target: [f32; 3],
    pub width: f32,
    pub height_scale: f32,
    /// Radians; 0 for Halo 2's `orthogonal`, whatever the field holds.
    pub field_of_view: f32,
    pub falloff_distance: f32,
    pub cutoff_distance: f32,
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
    /// Halo 2 measures the row against the BSP at the row's original index,
    /// independently of which BSP the row names (0x4BC710).
    pub(crate) halo2_stale: Option<bool>,
    /// Reach and Halo 4: the row's acoustic fallback, rebased with the
    /// palette. It can survive a BSP reassignment that clears the centroids.
    pub default_acoustic_palette: Option<u16>,
    /// Per cluster: a [`ScenarioPalettes::atmosphere`] index; Halo 2's
    /// `atmospheric fog properties` number [`ScenarioPalettes::fog`].
    pub atmosphere: Vec<Option<u16>>,
    /// Per cluster: a [`ScenarioPalettes::camera_fx`] index.
    pub camera_fx: Vec<Option<u16>>,
    /// Per cluster: a [`ScenarioPalettes::weather`] index (Halo 2), or one of
    /// the later games' `weather palette`.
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EditorFolder {
    pub name: String,
    pub parent: Option<u16>,
}

/// What the merge could not carry over. What came from which tag is in
/// [`ScenarioModel::layers`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MergeLog {
    pub notes: Vec<String>,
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

/// What [`ScenarioModel::updated`] found.
#[derive(Debug, Clone, Default)]
pub(crate) struct ModelChange {
    pub parts: ScenarioParts,
    /// Each slot once, the placements of a changed palette entry included.
    pub placements: Vec<PlacedChange>,
    /// Why the level can't take the change in place. The model given with it
    /// is then the one before.
    pub reload: Option<String>,
}

/// Parts of a [`ScenarioModel`]. Scripts, dialogue and everything no part
/// names never change a level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScenarioParts(u32);

impl ScenarioParts {
    pub const NONE: Self = Self(0);
    pub const SETTINGS: Self = Self(1);
    pub const BSPS: Self = Self(1 << 1);
    pub const ZONE_SETS: Self = Self(1 << 2);
    pub const PVS: Self = Self(1 << 3);
    pub const SKIES: Self = Self(1 << 4);
    pub const PLACEMENTS: Self = Self(1 << 5);
    pub const PALETTES: Self = Self(1 << 6);
    pub const NAMES: Self = Self(1 << 7);
    pub const FOLDERS: Self = Self(1 << 8);
    pub const DEVICE_GROUPS: Self = Self(1 << 9);
    pub const DECALS: Self = Self(1 << 10);
    pub const DECORATORS: Self = Self(1 << 11);
    pub const LIGHTS: Self = Self(1 << 12);
    pub const CUBEMAPS: Self = Self(1 << 13);
    pub const CLUSTER_DATA: Self = Self(1 << 14);
    pub const CLUSTER_PALETTES: Self = Self(1 << 15);
    pub const FLAGS: Self = Self(1 << 16);
    pub const SUBJECTS: Self = Self(1 << 17);
    pub const AI: Self = Self(1 << 18);
    pub const ACOUSTICS: Self = Self(1 << 19);
    pub const FLOCKS: Self = Self(1 << 20);
    pub const META: Self = Self(1 << 21);
    /// Card rows read on demand from the current layer documents.
    pub const EDITOR_LISTS: Self = Self(1 << 22);
    /// A part the level reads once changed only where the level does not
    /// read it ([`LevelDigest`]): a name, a value whose flag is off, the
    /// letter case of a reference. The picture is the same.
    pub const UNSEEN: Self = Self(1 << 23);

    pub const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether it has one of the parts of `any_of`.
    pub const fn has(self, any_of: Self) -> bool {
        self.0 & any_of.0 != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

// ---------------------------------------------------------------------------
// Prints

/// What one tag of the scenario held when it was read, as hashes: one per
/// element of each block over its raw bytes and strings, before any load
/// step. Kept in place of the tag: two states of a block are told apart
/// without either of them.
#[derive(Debug, Clone, Default)]
pub(crate) struct BlockPrints {
    /// The root's own fields.
    fields: u64,
    /// In the order of the root's fields, without [`UNREAD_BLOCKS`].
    blocks: Vec<BlockPrint>,
}

#[derive(Debug, Clone)]
struct BlockPrint {
    name: Arc<str>,
    whole: u64,
    rows: Arc<[u64]>,
}

/// Blocks nothing of a level is made from: scripts, dialogue, titles and
/// what only a tool counts.
const UNREAD_BLOCKS: &[&str] = &[
    "budget references",
    "campaign metagame",
    "campaign players",
    "cutscene titles",
    "effect GPU data",
    "functions",
    "garbage collection",
    "globals",
    "hs syntax datums",
    "hs unit seats",
    "manual script file references",
    "mission dialogue",
    "model references",
    "predicted resources",
    "references",
    "script data",
    "scripts",
    "shared references",
    "simulation definition table",
    "soundSubtitles",
    "source files",
    "zone debugger",
];

type PriorBlockPrints<'a> = (&'a BlockPrints, &'a dyn Fn(&str) -> bool);

impl BlockPrints {
    /// `before`: what the same tag held before a change, and whether the
    /// change reaches a block. Only those blocks are hashed again.
    fn read(root: TagStruct<'_>, before: Option<PriorBlockPrints<'_>>) -> Self {
        let mut walk = PrintWalk::default();
        let mut out = Self::default();
        let mut own = IntHasher::default();
        hash_bytes(&mut own, root.raw());
        for field in root.fields() {
            if field.field_type() != TagFieldType::Block {
                walk.field(&mut own, field);
                continue;
            }
            let name = field.clean_name();
            if UNREAD_BLOCKS.contains(&&*name) {
                continue;
            }
            if let Some((before, reached)) = before
                && !reached(&name)
                && let Some(same) = before.block(&name)
            {
                out.blocks.push(same.clone());
                continue;
            }
            let Some(block) = field.as_block() else { continue };
            let rows = walk.block(block);
            let mut whole = IntHasher::default();
            whole.write_usize(rows.len());
            rows.iter().for_each(|row| whole.write_u64(*row));
            out.blocks.push(BlockPrint { name: Arc::from(&*name), whole: whole.finish(), rows });
        }
        out.fields = own.finish();
        out
    }

    fn block(&self, name: &str) -> Option<&BlockPrint> {
        self.blocks.iter().find(|block| &*block.name == name)
    }

    /// The prints of a block's elements; empty where there is no block.
    fn rows(&self, name: &str) -> &[u64] {
        self.block(name).map_or(&[], |block| &block.rows)
    }

    /// The blocks that differ. A block that is not there equals an empty one.
    fn changed(&self, before: &BlockPrints) -> Vec<Arc<str>> {
        let differs = |a: &BlockPrints, b: &BlockPrint| a.block(&b.name).map_or(!b.rows.is_empty(), |other| other.whole != b.whole);
        let gone = before.blocks.iter().filter(|block| self.block(&block.name).is_none() && !block.rows.is_empty());
        self.blocks.iter().filter(|block| differs(before, block)).chain(gone).map(|block| Arc::clone(&block.name)).collect()
    }
}

/// Hashes elements with everything under them.
#[derive(Default)]
struct PrintWalk {
    /// By struct of the layout: the fields whose value is not, or not all, in
    /// the element's own bytes.
    fields_outside: IntMap<(usize, u32), Arc<[usize]>>,
}

impl PrintWalk {
    fn block(&mut self, block: TagBlock<'_>) -> Arc<[u64]> {
        block.iter().map(|element| self.print(element)).collect()
    }

    fn print(&mut self, element: TagStruct<'_>) -> u64 {
        let mut hash = IntHasher::default();
        self.element(&mut hash, element);
        hash.finish()
    }

    fn element(&mut self, hash: &mut IntHasher, element: TagStruct<'_>) {
        hash_bytes(hash, element.raw());
        self.outside(hash, element);
    }

    fn outside(&mut self, hash: &mut IntHasher, holder: TagStruct<'_>) {
        let look_up = || holder.fields().filter(|field| is_outside(field.field_type())).map(|field| field.field_index()).collect();
        let fields = Arc::clone(self.fields_outside.entry(holder.layout_key()).or_insert_with(look_up));
        for &index in fields.iter() {
            if let Some(field) = holder.field_by_index(index) {
                self.field(hash, field);
            }
        }
    }

    /// What a field holds beside its own bytes; nothing for a plain one.
    fn field(&mut self, hash: &mut IntHasher, field: TagField<'_>) {
        if let Some(inner) = field.as_struct() {
            // Its own bytes are the holder's.
            self.outside(hash, inner);
        } else if let Some(array) = field.as_array() {
            array.iter().for_each(|inner| self.outside(hash, inner));
        } else if let Some(block) = field.as_block() {
            hash.write_usize(block.len());
            block.iter().for_each(|element| self.element(hash, element));
        } else if let Some(bytes) = field.as_data() {
            hash_bytes(hash, bytes);
        } else if is_outside(field.field_type()) {
            match field.value() {
                Some(TagFieldData::StringId(text) | TagFieldData::OldStringId(text)) => hash_bytes(hash, text.string.as_bytes()),
                Some(TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((group, name)) })) => {
                    hash.write_u32(group);
                    hash_bytes(hash, name.as_bytes());
                }
                _ => hash.write_u64(0),
            }
        }
    }
}

fn is_outside(field_type: TagFieldType) -> bool {
    matches!(
        field_type,
        TagFieldType::Struct | TagFieldType::Array | TagFieldType::Block | TagFieldType::Data | TagFieldType::StringId | TagFieldType::OldStringId | TagFieldType::TagReference
    )
}

/// Eight bytes a step, as [`IntHasher`] itself takes one.
fn hash_bytes(hash: &mut IntHasher, bytes: &[u8]) {
    hash.write_usize(bytes.len());
    let (words, remainder) = bytes.as_chunks::<8>();
    let rest = remainder.iter().fold(0, |word, byte| (word << 8) | u64::from(*byte));
    for word in words {
        hash.write_u64(u64::from_le_bytes(*word));
    }
    hash.write_u64(rest);
}

/// One row of a placement block, as [`match_rows`] tells rows apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowKey {
    print: u64,
    unique_id: u32,
}

/// Which old row each row of a changed block is; `None`: a new one. An old
/// row that no new one takes is gone.
///
/// Rows are equal by print from both ends of the block. Between them a row
/// is the old one with its `unique id`, so a moved row stays itself; then,
/// in a block as long as before, the one at its place (the id itself was
/// edited). Halo CE's rows have no ids: there an equal print comes first.
fn match_rows(old: &[RowKey], new: &[RowKey], unique_ids: bool) -> Vec<Option<usize>> {
    let shorter = old.len().min(new.len());
    let start = old.iter().zip(new).take_while(|(old, new)| old.print == new.print).count();
    let end = old.iter().rev().zip(new.iter().rev()).take(shorter - start).take_while(|(old, new)| old.print == new.print).count();
    let mut found = vec![None; new.len()];
    for (row, found) in found.iter_mut().enumerate().take(start) {
        *found = Some(row);
    }
    for row in 1..=end {
        found[new.len() - row] = Some(old.len() - row);
    }
    let name = |key: &RowKey| if unique_ids { u64::from(key.unique_id) } else { key.print };
    // The rows of one name, the last on top is the first in the block.
    let mut waiting: HashMap<u64, Vec<usize>> = HashMap::new();
    for row in (start..old.len() - end).rev() {
        waiting.entry(name(&old[row])).or_default().push(row);
    }
    let mut free = vec![false; old.len()];
    free[start..old.len() - end].fill(true);
    let middle = start..new.len() - end;
    for row in middle.clone() {
        if let Some(was) = waiting.get_mut(&name(&new[row])).and_then(Vec::pop) {
            found[row] = Some(was);
            free[was] = false;
        }
    }
    if old.len() == new.len() {
        for row in middle {
            if found[row].is_none() && free[row] {
                found[row] = Some(row);
            }
        }
    }
    found
}

// ---------------------------------------------------------------------------
// The placement blocks

/// Where the rows of one object type stand: block and palette, as the
/// scenario spells them and as a resource does.
struct PlacedBlock {
    kind: ObjectType,
    scenario: [&'static str; 2],
    resource: [&'static str; 2],
}

const PLACED_BLOCKS: &[PlacedBlock] = &[
    PlacedBlock { kind: ObjectType::Scenery, scenario: ["scenery", "scenery palette"], resource: ["scenerys", "scenery palette"] },
    PlacedBlock { kind: ObjectType::Crate, scenario: ["crates", "crate palette"], resource: ["crates", "crate palette"] },
    PlacedBlock { kind: ObjectType::Biped, scenario: ["bipeds", "biped palette"], resource: ["bipeds", "biped palette"] },
    PlacedBlock { kind: ObjectType::Vehicle, scenario: ["vehicles", "vehicle palette"], resource: ["vehicles", "vehicle palette"] },
    PlacedBlock { kind: ObjectType::Equipment, scenario: ["equipment", "equipment palette"], resource: ["equipments", "equipment palette"] },
    PlacedBlock { kind: ObjectType::Weapon, scenario: ["weapons", "weapon palette"], resource: ["weapons", "weapon palette"] },
    PlacedBlock { kind: ObjectType::SoundScenery, scenario: ["sound scenery", "sound scenery palette"], resource: ["sound_scenerys", "sound_scenery palette"] },
    PlacedBlock { kind: ObjectType::Machine, scenario: ["machines", "machine palette"], resource: ["machines", "machine palette"] },
    PlacedBlock { kind: ObjectType::Terminal, scenario: ["terminals", "terminal palette"], resource: ["terminals", "terminal palette"] },
    PlacedBlock { kind: ObjectType::ArgDevice, scenario: ["arg devices", "arg device palette"], resource: ["arg devices", "arg device palette"] },
    PlacedBlock { kind: ObjectType::Control, scenario: ["controls", "control palette"], resource: ["controls", "control palette"] },
    PlacedBlock { kind: ObjectType::LightFixture, scenario: ["light fixtures", "light fixtures palette"], resource: ["light fixtures", "light fixture palette"] },
    PlacedBlock { kind: ObjectType::EffectScenery, scenario: ["effect scenery", "effect scenery palette"], resource: ["effect_scenerys", "effect_scenery palette"] },
    PlacedBlock { kind: ObjectType::Creature, scenario: ["creatures", "creature palette"], resource: ["creatures", "creature palette"] },
    // No resource holds these.
    PlacedBlock { kind: ObjectType::Giant, scenario: ["giants", "giant palette"], resource: ["giants", "giant palette"] },
    PlacedBlock { kind: ObjectType::Dispenser, scenario: ["dispensers", "dispenser palette"], resource: ["dispensers", "dispenser palette"] },
    PlacedBlock { kind: ObjectType::Spawner, scenario: ["spawners", "spawner palette"], resource: ["spawners", "spawner palette"] },
];

impl PlacedBlock {
    /// Block and palette in a tag of this kind.
    fn names(&self, layer: LayerKind) -> [&'static str; 2] {
        spelled(layer, self.scenario, self.resource)
    }

    fn category(&self) -> Category {
        Category::of_object(self.kind)
    }
}

/// A scenario and its children spell their blocks alike; a resource and its
/// layers per BSP have names of their own.
fn spelled<T>(layer: LayerKind, scenario: T, resource: T) -> T {
    match layer {
        LayerKind::Scenario | LayerKind::Child => scenario,
        LayerKind::Resource | LayerKind::BspLayer(_) => resource,
    }
}

const LIGHT_VOLUME_BLOCKS: [[&str; 2]; 2] = [["light volumes", "light volumes palette"], ["lights", "light palette"]];
const DECAL_BLOCKS: [[&str; 2]; 2] = [["decals", "decal palette"], ["decals", "palette"]];
const CLUSTER_DATA_BLOCKS: [&str; 2] = ["scenario cluster data", "cluster data"];
const CUTSCENE_FLAG_BLOCKS: [&str; 2] = ["cutscene flags", "flags"];

/// The fields of a placement under the numbers a [`ReadPlan`] keeps them by.
/// Halo CE's elements are flat (`Own..`); from Halo 2 on they are made of
/// shared structs.
macro_rules! placement_fields {
    ($($place:ident: $name:literal,)*) => {
        #[derive(Debug, Clone, Copy)]
        enum Place { $($place,)* }

        struct PlacementFields;

        impl Reads for PlacementFields {
            const FIELDS: &'static [Want] = &[$(Want::new($name),)*];
        }
    };
}

placement_fields! {
    Type: "type",
    Name: "name",
    OwnNotPlaced: "not placed",
    OwnPermutation: "desired permutation",
    OwnPosition: "position",
    OwnRotation: "rotation",
    OwnFlags: "flags",
    OwnSpawnFlags: "multiplayer spawn flags",
    OwnPowerGroup: "power group",
    OwnPositionGroup: "position group",
    Object: "object data",
    Flags: "object data/placement flags",
    Position: "object data/position",
    Rotation: "object data/rotation",
    Scale: "object data/scale",
    Pose: "object data/node orientations",
    ManualBsps: "object data/manual bsp flags",
    ManualReferences: "object data/manual bsp flags/references block",
    Airprobe: "object data/light airprobe name",
    UniqueId: "object data/object id/unique id",
    OriginBsp: "object data/object id/origin bsp index",
    IdSource: "object data/object id/source",
    BspPolicy: "object data/bsp policy",
    EditingBsp: "object data/editing bound to bsp",
    Folder: "object data/editor folder",
    Parent: "object data/parent id/parent object",
    ParentMarker: "object data/parent id/parent marker",
    ConnectionMarker: "object data/parent id/connection marker",
    CanAttach: "object data/can attach to bsp flags",
    LightChannels: "object data/Light Channels",
    Variant: "permutation data/variant name",
    ActiveColors: "permutation data/active change colors",
    PrimaryColor: "permutation data/primary color",
    SecondaryColor: "permutation data/secondary color",
    TertiaryColor: "permutation data/tertiary color",
    QuaternaryColor: "permutation data/quaternary color",
    UnitFlags: "unit data/flags",
    PowerGroup: "device data/power group",
    PositionGroup: "device data/position group",
    PowerGroupSinglePlayer: "device data/power group (Single Player)",
    PositionGroupSinglePlayer: "device data/position group (Single Player)",
    DeviceFlags: "device data/flags",
    MachineFlags: "machine data/flags",
    LightmapPolicy: "scenery data/Lightmapping policy",
    ValidGames: "scenery data/valid multiplayer games",
    Multiplayer: "multiplayer data",
    Symmetry: "multiplayer data/game engine symmetric placement",
    Engines: "multiplayer data/game engine flags",
    SpawnFlags: "multiplayer data/spawn flags",
    MegaloLabel1: "multiplayer data/megalo label",
    MegaloLabel2: "multiplayer data/megalo label 2",
    MegaloLabel3: "multiplayer data/megalo label 3",
    MegaloLabel4: "multiplayer data/megalo label 4",
    LightType: "light data/type",
    LightFlags: "light data/flags",
    LightmapType: "light data/lightmap type",
    LightTarget: "light data/target point",
    LightWidth: "light data/width",
    LightHeightScale: "light data/height scale",
    LightFieldOfView: "light data/field of view",
    LightFalloff: "light data/falloff distance",
    LightCutoff: "light data/cutoff distance",
}

/// One element through its block's plan: no name is looked up per row.
#[derive(Clone, Copy)]
struct Row<'a, 'p> {
    element: TagStruct<'a>,
    plan: &'p ReadPlan,
}

impl<'a> Row<'a, '_> {
    fn field(&self, place: Place) -> Option<TagField<'a>> {
        self.element.planned(self.plan, place as usize)
    }

    /// The first of the fields that the element has.
    fn first(&self, places: &[Place]) -> Option<TagField<'a>> {
        places.iter().find_map(|place| self.field(*place))
    }

    /// An integer, a block index or the bits of a block flags field.
    fn number(&self, place: Place) -> Option<i128> {
        self.field(place)?.value()?.int_any()
    }

    /// A block index of the element's own tag; NONE is `None`.
    fn index(&self, place: Place) -> Option<u32> {
        u32::try_from(self.number(place)?).ok()
    }

    fn real(&self, place: Place) -> Option<f32> {
        match self.field(place)?.value()? {
            TagFieldData::Real(value) | TagFieldData::Angle(value) | TagFieldData::RealFraction(value) | TagFieldData::RealSlider(value) => Some(value),
            _ => None,
        }
    }

    /// `None` for an empty one.
    fn text(&self, place: Place) -> Option<String> {
        match self.field(place)?.value()? {
            TagFieldData::String(text) | TagFieldData::LongString(text) => Some(text),
            TagFieldData::StringId(text) | TagFieldData::OldStringId(text) => Some(text.string),
            _ => None,
        }
        .filter(|text| !text.is_empty())
    }

    fn point(&self, places: &[Place]) -> RealPoint3d {
        match self.first(places).and_then(|field| field.value()) {
            Some(TagFieldData::RealPoint3d(point)) => point,
            _ => RealPoint3d::default(),
        }
    }

    fn angles(&self, places: &[Place]) -> RealEulerAngles3d {
        match self.first(places).and_then(|field| field.value()) {
            Some(TagFieldData::RealEulerAngles3d(angles)) => angles,
            _ => RealEulerAngles3d::default(),
        }
    }

    fn color(&self, place: Place) -> RealRgbColor {
        match self.field(place).and_then(|field| field.value()) {
            Some(TagFieldData::RgbColor(color)) => rgb(color),
            _ => RealRgbColor::default(),
        }
    }
}

/// Options of a flags field by name. Their bits are looked up once for a
/// block, and again only where a row stores another version of the field.
struct Bits<const N: usize> {
    names: [&'static str; N],
    field: Option<(usize, usize)>,
    bits: [Option<u32>; N],
}

impl<const N: usize> Bits<N> {
    const fn new(names: [&'static str; N]) -> Self {
        Self { names, field: None, bits: [None; N] }
    }

    fn look_up(&mut self, field: TagField<'_>) {
        if self.field != Some(field.layout_key()) {
            self.field = Some(field.layout_key());
            self.bits = self.names.map(|name| field.option_index(name));
        }
    }

    /// Which are set. An option the field has not is not.
    fn read(&mut self, field: Option<TagField<'_>>) -> [bool; N] {
        self.read_known(field).map(|set| set == Some(true))
    }

    /// The same; `None` for an option the field has not.
    fn read_known(&mut self, field: Option<TagField<'_>>) -> [Option<bool>; N] {
        let Some(field) = field else { return [None; N] };
        self.look_up(field);
        let stored = field.flag_bits().unwrap_or(0);
        self.bits.map(|bit| bit.map(|bit| stored.checked_shr(bit).is_some_and(|bits| bits & 1 != 0)))
    }
}

/// The options of an enum field by name, looked up as [`Bits`] are.
struct Choice<T: 'static> {
    options: &'static [(&'static str, T)],
    field: Option<(usize, usize)>,
    numbers: Vec<(i64, T)>,
}

impl<T: Copy> Choice<T> {
    const fn new(options: &'static [(&'static str, T)]) -> Self {
        Self { options, field: None, numbers: Vec::new() }
    }

    /// `None` without the field, and for a number that none of the options
    /// has.
    fn read(&mut self, field: Option<TagField<'_>>) -> Option<T> {
        let field = field?;
        if self.field != Some(field.layout_key()) {
            self.field = Some(field.layout_key());
            self.numbers = self.options.iter().filter_map(|(name, value)| Some((i64::from(field.option_index(name)?), *value))).collect();
        }
        let stored = field.enum_index()?;
        self.numbers.iter().find(|(number, _)| *number == stored).map(|(_, value)| *value)
    }
}

const ID_SOURCES: &[(&str, ObjectIdSource)] = &[
    ("structure", ObjectIdSource::Structure),
    ("editor", ObjectIdSource::Editor),
    ("dynamic", ObjectIdSource::Dynamic),
    ("legacy", ObjectIdSource::Legacy),
    ("sky", ObjectIdSource::Sky),
    ("parent", ObjectIdSource::Parent),
];

const BSP_POLICIES: &[(&str, BspPolicy)] =
    &[("default", BspPolicy::Default), ("always placed", BspPolicy::AlwaysPlaced), ("manual bsp placement", BspPolicy::ManualBspPlacement)];

/// The lower-case ones are of Halo 2's older versions of the struct.
const LIGHTMAP_POLICIES: &[(&str, ScenarioLightmapPolicy)] = &[
    ("Tag Default", ScenarioLightmapPolicy::TagDefault),
    ("Dynamic", ScenarioLightmapPolicy::Dynamic),
    ("dynamic", ScenarioLightmapPolicy::Dynamic),
    ("Per-Vertex", ScenarioLightmapPolicy::PerVertex),
    ("per-vertex", ScenarioLightmapPolicy::PerVertex),
    ("per-pixel", ScenarioLightmapPolicy::PerPixel),
];

const SYMMETRIES: &[(&str, Symmetry)] = &[("ignore", Symmetry::Ignore), ("symmetric", Symmetry::Symmetric), ("asymmetric", Symmetry::Asymmetric)];

/// `game engine flags`: Halo 3's and ODST's, then those of Reach on. ODST's
/// and Halo 3's `target training` is no engine of a level.
const ENGINES: [(&str, GameEngine); 14] = [
    ("ctf", GameEngine::Ctf),
    ("slayer", GameEngine::Slayer),
    ("oddball", GameEngine::Oddball),
    ("king", GameEngine::King),
    ("juggernaut", GameEngine::Juggernaut),
    ("territories", GameEngine::Territories),
    ("assault", GameEngine::Assault),
    ("vip", GameEngine::Vip),
    ("infection", GameEngine::Infection),
    ("sandbox", GameEngine::Forge),
    ("megalogamengine", GameEngine::Megalo),
    ("campaign", GameEngine::Campaign),
    ("survival", GameEngine::Firefight),
    ("firefight", GameEngine::Firefight),
];

/// Halo 2 scenery's `valid multiplayer games`.
const VALID_GAMES: [(&str, GameEngine); 11] = [
    ("ctf", GameEngine::Ctf),
    ("slayer", GameEngine::Slayer),
    ("oddball", GameEngine::Oddball),
    ("king", GameEngine::King),
    ("juggernaut", GameEngine::Juggernaut),
    ("territories", GameEngine::Territories),
    ("assault", GameEngine::Assault),
    ("medic", GameEngine::Medic),
    ("vip", GameEngine::Vip),
    ("infection", GameEngine::Infection),
    ("headhunter", GameEngine::Headhunter),
];

/// Halo CE's `multiplayer spawn flags` of a vehicle (CE MCC `0x7FF070`,
/// `0x7FF250`).
const VEHICLE_ALLOWED: [(&str, GameEngine); 4] =
    [("slayer allowed", GameEngine::Slayer), ("ctf allowed", GameEngine::Ctf), ("king allowed", GameEngine::King), ("oddball allowed", GameEngine::Oddball)];
const VEHICLE_DEFAULT: [(&str, GameEngine); 4] =
    [("slayer default", GameEngine::Slayer), ("ctf default", GameEngine::Ctf), ("king default", GameEngine::King), ("oddball default", GameEngine::Oddball)];

/// The names of a table of engines.
const fn engine_names<const N: usize>(engines: &[(&'static str, GameEngine); N]) -> [&'static str; N] {
    let mut names = [""; N];
    let mut at = 0;
    while at < N {
        names[at] = engines[at].0;
        at += 1;
    }
    names
}

fn engines_set<const N: usize>(engines: &[(&'static str, GameEngine); N], set: [bool; N]) -> Vec<GameEngine> {
    engines.iter().zip(set).filter(|(_, set)| *set).map(|((_, engine), _)| *engine).collect()
}

/// Reads the rows of one block of one layer into the merged scenario's
/// numbers.
struct RowReader<'a> {
    source: PlacementSource,
    maps: &'a LayerMaps,
    bsps: &'a [ScenarioBsp],
    plan: Arc<ReadPlan>,
    placement_flags: Bits<11>,
    not_placed: Bits<1>,
    dead: Bits<1>,
    unit_flags: Bits<3>,
    device_flags: Bits<6>,
    machine_flags: Bits<5>,
    active_colors: Bits<4>,
    engines: Bits<14>,
    valid_games: Bits<11>,
    vehicle_allowed: Bits<4>,
    vehicle_default: Bits<4>,
    spawn_flags: Bits<3>,
    id_sources: Choice<ObjectIdSource>,
    bsp_policies: Choice<BspPolicy>,
    lightmap_policies: Choice<ScenarioLightmapPolicy>,
    symmetries: Choice<Symmetry>,
    /// Halo 2: the field without a name that holds the editor folder, by
    /// struct of the layout.
    folder: Option<((usize, u32), Option<usize>)>,
    /// Origin BSPs that the layer's `structure references` do not lead to.
    lost_bsps: usize,
}

impl<'a> RowReader<'a> {
    fn new(source: PlacementSource, maps: &'a LayerMaps, bsps: &'a [ScenarioBsp], block: TagBlock<'_>) -> Self {
        Self {
            source,
            maps,
            bsps,
            plan: block.plan::<PlacementFields>(),
            placement_flags: Bits::new([
                "not automatically",
                "startup",
                "never placed",
                "pvs bound",
                "create at rest",
                "lock type to env. object",
                "lock transform to env. object",
                "lock name to env. object",
                "store orientations",
                "attach physically",
                "render as default in vision mode",
            ]),
            not_placed: Bits::new(["automatically"]),
            dead: Bits::new(["dead"]),
            unit_flags: Bits::new(["dead", "closed", "opened"]),
            device_flags: Bits::new([
                "initially open (1.0)",
                "initially off (0.0)",
                "can change only once",
                "position reversed",
                "not usable from any side",
                "closes without power",
            ]),
            machine_flags: Bits::new([
                "never appears locked",
                "does not operate automatically",
                "one-sided",
                "one-sided for player",
                "ignores player",
            ]),
            active_colors: Bits::new(["primary", "secondary", "tertiary", "quaternary"]),
            engines: Bits::new(engine_names(&ENGINES)),
            valid_games: Bits::new(engine_names(&VALID_GAMES)),
            vehicle_allowed: Bits::new(engine_names(&VEHICLE_ALLOWED)),
            vehicle_default: Bits::new(engine_names(&VEHICLE_DEFAULT)),
            spawn_flags: Bits::new(["not initially placed", "hide unless megalo required", "is shortcut object"]),
            id_sources: Choice::new(ID_SOURCES),
            bsp_policies: Choice::new(BSP_POLICIES),
            lightmap_policies: Choice::new(LIGHTMAP_POLICIES),
            symmetries: Choice::new(SYMMETRIES),
            folder: None,
            lost_bsps: 0,
        }
    }

    fn placement(&mut self, kind: ObjectType, palette: &[Option<TagReference>], element: TagStruct<'_>, block_index: u32) -> Placement {
        let plan = Arc::clone(&self.plan);
        let row = Row { element, plan: &plan };
        let entry = row.index(Place::Type);
        let origin = row.index(Place::OriginBsp);
        let origin_bsp = self.maps.bsp(origin);
        if origin.is_some() && origin_bsp.is_none() {
            self.lost_bsps += 1;
        }
        let flags = self.flags(row);
        // Scenario object-data postprocess discards this block unless the
        // placement opts in. Match the option name across flag layouts.
        let stored_pose = if flags.store_orientations {
            row.field(Place::Pose).and_then(StoredPose::read).map(Arc::new)
        } else {
            None
        };
        Placement {
            kind,
            definition: palette_entry(palette, entry),
            palette: short(entry),
            name: self.maps.name(row.index(Place::Name)),
            position: row.point(&[Place::Position, Place::OwnPosition]),
            rotation: row.angles(&[Place::Rotation, Place::OwnRotation]),
            scale: row.real(Place::Scale).unwrap_or(0.0),
            flags,
            stored_can_attach: self.maps.mask(row.number(Place::CanAttach)),
            manual_bsps: self.manual_bsps(row),
            origin_bsp,
            editing_bsp: self.maps.bsp(row.index(Place::EditingBsp)),
            unique_id: row.number(Place::UniqueId).unwrap_or(0) as u32,
            source: self.source,
            editor_folder: self.folder(row),
            parent: self.maps.name(row.index(Place::Parent)).map(|name| ParentRef {
                name,
                parent_marker: row.text(Place::ParentMarker).unwrap_or_default(),
                connection_marker: row.text(Place::ConnectionMarker).unwrap_or_default(),
            }),
            variant: row.text(Place::Variant).or_else(|| row.number(Place::OwnPermutation).filter(|number| *number != 0).map(|number| number.to_string())),
            change_colors: self.change_colors(row),
            device: self.device(row),
            multiplayer: self.multiplayer(row),
            id_source: self.id_sources.read(row.field(Place::IdSource)),
            bsp_policy: self.bsp_policies.read(row.field(Place::BspPolicy)).unwrap_or_default(),
            stored_pose,
            light_airprobe: row.text(Place::Airprobe),
            lightmap_policy: row.field(Place::LightmapPolicy).map(|field| self.lightmap_policies.read(Some(field)).unwrap_or(ScenarioLightmapPolicy::Other)),
            light_channels: row.field(Place::LightChannels).and_then(|field| field.flag_bits()).map_or(u32::MAX, |bits| bits as u32),
            sound: if kind == ObjectType::SoundScenery { SoundPlacement::read(&element) } else { None },
            block_index,
            bounds: None,
            gone: false,
        }
    }

    fn light(&mut self, palette: &[Option<TagReference>], element: TagStruct<'_>) -> LightPlacement {
        let plan = Arc::clone(&self.plan);
        let row = Row { element, plan: &plan };
        let real = |place: Place| row.real(place).unwrap_or(0.0);
        let shape = row.field(Place::LightType);
        let is_shape = |option: &str| shape.is_some_and(|field| field.enum_is(option));
        let has = |option: &str| row.field(Place::LightFlags).and_then(|field| field.flag(option)).is_some_and(|flag| flag.is_set());
        LightPlacement {
            definition: palette_entry(palette, row.index(Place::Type)),
            name: self.maps.name(row.index(Place::Name)),
            position: row.point(&[Place::Position]),
            rotation: row.angles(&[Place::Rotation]),
            flags: self.flags(row),
            data: LightData {
                custom_geometry: has("custom geometry"),
                cinematic_only: has("cinematic_only"),
                lightmap_only: row.field(Place::LightmapType).is_some_and(|field| field.enum_is("lightmaps only")),
                frustum: shape.is_some() && !is_shape("sphere"),
                target: row.point(&[Place::LightTarget]).to_array(),
                width: real(Place::LightWidth),
                height_scale: row.real(Place::LightHeightScale).unwrap_or(1.0),
                field_of_view: if is_shape("orthogonal") { 0.0 } else { real(Place::LightFieldOfView) },
                falloff_distance: real(Place::LightFalloff),
                cutoff_distance: real(Place::LightCutoff),
            },
            device: self.device(row),
        }
    }

    fn flags(&mut self, row: Row<'_, '_>) -> PlacementFlags {
        let [
            not_automatically,
            startup,
            never_placed,
            pvs_bound,
            create_at_rest,
            lock_type_to_env_object,
            lock_transform_to_env_object,
            lock_name_to_env_object,
            store_orientations,
            attach_physically,
            render_as_default_in_vision_mode,
        ] = self.placement_flags.read(row.field(Place::Flags));
        let [not_placed] = self.not_placed.read(row.field(Place::OwnNotPlaced));
        let [own_dead] = self.dead.read(row.field(Place::OwnFlags));
        let [dead, closed, opened] = self.unit_flags.read_known(row.field(Place::UnitFlags));
        PlacementFlags {
            not_automatically: not_automatically || not_placed,
            startup,
            never_placed,
            pvs_bound,
            dead: own_dead || dead == Some(true),
            stands_open: closed.map(|closed| !closed).or(opened),
            create_at_rest,
            lock_type_to_env_object,
            lock_transform_to_env_object,
            lock_name_to_env_object,
            store_orientations,
            attach_physically,
            render_as_default_in_vision_mode,
        }
    }

    /// Halo 4 and Halo 2 Anniversary name the BSPs: a bit per BSP that a
    /// reference leads to (`ManualBspReferenceFlags::BuildFlagsFromReferences`,
    /// H4 X `0x833B4F70`).
    fn manual_bsps(&self, row: Row<'_, '_>) -> BspMask {
        match row.field(Place::ManualReferences).and_then(|field| field.as_block()) {
            Some(references) => named_bsps(references, self.bsps),
            None => self.maps.mask(row.number(Place::ManualBsps)),
        }
    }

    fn folder(&mut self, row: Row<'_, '_>) -> Option<u16> {
        if let Some(own) = row.index(Place::Folder) {
            return self.maps.folder(Some(own));
        }
        if row.field(Place::Folder).is_some() {
            return None;
        }
        // Halo 2: the last block index of the struct, which has no name.
        let object = row.field(Place::Object)?.as_struct()?;
        let field = match self.folder {
            Some((layout, field)) if layout == object.layout_key() => field,
            _ => {
                let nameless = |field: &TagField<'_>| field.field_type() == TagFieldType::ShortBlockIndex && field.clean_name().is_empty();
                let field = object.fields().filter(nameless).last().map(|field| field.field_index());
                self.folder = Some((object.layout_key(), field));
                field
            }
        }?;
        let own = object.field_by_index(field)?.value()?.block_index()?;
        self.maps.folder(u32::try_from(own).ok())
    }

    /// White where the color's bit is clear.
    fn change_colors(&mut self, row: Row<'_, '_>) -> Option<[RealRgbColor; 4]> {
        let active = self.active_colors.read(row.field(Place::ActiveColors));
        if !active.contains(&true) {
            return None;
        }
        let places = [Place::PrimaryColor, Place::SecondaryColor, Place::TertiaryColor, Place::QuaternaryColor];
        let white = RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 };
        Some(std::array::from_fn(|at| if active[at] { row.color(places[at]) } else { white }))
    }

    /// Halo 2 Anniversary keeps the campaign groups in its `single player`
    /// fields.
    fn device(&mut self, row: Row<'_, '_>) -> Option<DeviceData> {
        let power = row.first(&[Place::PowerGroup, Place::PowerGroupSinglePlayer, Place::OwnPowerGroup]);
        let position = row.first(&[Place::PositionGroup, Place::PositionGroupSinglePlayer, Place::OwnPositionGroup]);
        let is_device = power.is_some() || position.is_some() || row.field(Place::DeviceFlags).is_some();
        if !is_device {
            return None;
        }
        let merged = |field: Option<TagField<'_>>| self.maps.device_group(field?.value()?.block_index()?);
        let (power_group, position_group) = (merged(power), merged(position));
        let [initially_open, initially_off, can_change_only_once, position_reversed, not_usable_from_any_side, closes_without_power] =
            self.device_flags.read(row.first(&[Place::DeviceFlags, Place::OwnFlags]));
        let [never_locked, own_locks @ ..] = self.machine_flags.read(row.field(Place::MachineFlags));
        let machine_lock = match own_locks.contains(&true) {
            _ if never_locked => MachineLock::Never,
            true => MachineLock::Always,
            false => MachineLock::ByPower,
        };
        Some(DeviceData {
            power_group,
            position_group,
            initially_open,
            initially_off,
            can_change_only_once,
            position_reversed,
            not_usable_from_any_side,
            closes_without_power,
            machine_lock,
        })
    }

    fn multiplayer(&mut self, row: Row<'_, '_>) -> Option<MultiplayerData> {
        if let Some(spawn) = row.field(Place::OwnSpawnFlags) {
            return Some(MultiplayerData {
                engines: engines_set(&VEHICLE_ALLOWED, self.vehicle_allowed.read(Some(spawn))),
                default_engines: engines_set(&VEHICLE_DEFAULT, self.vehicle_default.read(Some(spawn))),
                ..MultiplayerData::default()
            });
        }
        // Halo 2 scenery: none or all = every game (H2 M `0x8E5620`).
        let valid = engines_set(&VALID_GAMES, self.valid_games.read(row.field(Place::ValidGames)));
        if !valid.is_empty() && valid.len() < VALID_GAMES.len() {
            return Some(MultiplayerData { engines: valid, ..MultiplayerData::default() });
        }
        row.field(Place::Multiplayer)?;
        let [not_initially_placed, hide_unless_megalo_required, is_shortcut_object] = self.spawn_flags.read(row.field(Place::SpawnFlags));
        Some(MultiplayerData {
            symmetry: self.symmetries.read(row.field(Place::Symmetry)).unwrap_or_default(),
            engines: engines_set(&ENGINES, self.engines.read(row.field(Place::Engines))),
            default_engines: Vec::new(),
            not_initially_placed,
            hide_unless_megalo_required,
            is_shortcut_object,
            megalo_labels: [Place::MegaloLabel1, Place::MegaloLabel2, Place::MegaloLabel3, Place::MegaloLabel4].into_iter().filter_map(|place| row.text(place)).collect(),
        })
    }
}

fn rgb(c: RgbColor) -> RealRgbColor {
    // R = bits 16–23, G = 8–15, B = 0–7, × 1/255 (H3 G `0x18037867C`).
    let ch = |shift: u32| ((c.0 >> shift) & 0xFF) as f32 / 255.0;
    RealRgbColor { red: ch(16), green: ch(8), blue: ch(0) }
}

fn short(index: Option<u32>) -> Option<u16> {
    index.and_then(|index| u16::try_from(index).ok())
}

fn palette_entry(palette: &[Option<TagReference>], index: Option<u32>) -> Option<TagReference> {
    palette.get(index? as usize).cloned().flatten()
}

/// The unique id of every element of a placement block; 0 where it has none.
fn unique_ids(block: TagBlock<'_>) -> Vec<u32> {
    let plan = block.plan::<PlacementFields>();
    block.iter().map(|element| Row { element, plan: &plan }.number(Place::UniqueId).unwrap_or(0) as u32).collect()
}

/// A bit per BSP that a `references block` names in its `structure design`
/// field (Halo 4, Halo 2 Anniversary).
fn named_bsps(references: TagBlock<'_>, bsps: &[ScenarioBsp]) -> BspMask {
    let named = references.iter().filter_map(|row| reference(row, "structure design"));
    named.filter_map(|named| bsp_named(bsps, &named)).fold(BspMask::EMPTY, BspMask::with)
}

fn bsp_named(bsps: &[ScenarioBsp], structure: &TagReference) -> Option<BspIndex> {
    let at = bsps.iter().position(|bsp| same_reference(bsp.structure.as_ref(), Some(structure)))?;
    BspIndex::try_from(at).ok()
}

// ---------------------------------------------------------------------------
// The lists the layers share

/// One layer's own numbers as merged ones.
#[derive(Debug, Clone, PartialEq)]
struct LayerMaps {
    names: Arc<[Option<u16>]>,
    folders: Arc<[Option<u16>]>,
    /// `None`: the scenario's own numbers.
    bsps: Option<Arc<[Option<BspIndex>]>>,
    /// The device groups of the layers before it.
    device_groups: u16,
}

impl LayerMaps {
    fn name(&self, own: Option<u32>) -> Option<u16> {
        self.names.get(own? as usize).copied().flatten()
    }

    fn folder(&self, own: Option<u32>) -> Option<u16> {
        self.folders.get(own? as usize).copied().flatten()
    }

    fn bsp(&self, own: Option<u32>) -> Option<BspIndex> {
        match &self.bsps {
            None => BspIndex::try_from(own?).ok(),
            Some(map) => map.get(own? as usize).copied().flatten(),
        }
    }

    /// Block flags over the structure BSPs, bit by bit through the same map.
    fn mask(&self, own: Option<i128>) -> BspMask {
        let own = BspMask(own.unwrap_or(0) as u32);
        match &self.bsps {
            None => own,
            Some(_) => own.iter().filter_map(|bsp| self.bsp(Some(u32::from(bsp)))).fold(BspMask::EMPTY, BspMask::with),
        }
    }

    fn device_group(&self, own: i64) -> Option<u16> {
        u16::try_from(own).ok()?.checked_add(self.device_groups)
    }
}

/// Object names, editor folders and device groups of every layer in one list
/// each, with each layer's way into them.
struct SharedLists {
    names: Vec<ObjectName>,
    folders: Vec<EditorFolder>,
    device_groups: Vec<DeviceGroup>,
    /// By [`PlacementSource::layer`].
    maps: Vec<LayerMaps>,
}

impl SharedLists {
    fn read(layers: &ScenarioLayers, bsps: &[ScenarioBsp]) -> Self {
        let mut out = Self { names: Vec::new(), folders: Vec::new(), device_groups: Vec::new(), maps: Vec::new() };
        let (mut known_names, mut known_folders) = (HashMap::new(), HashMap::new());
        let mut bsps_before = 0;
        for layer in layers.all() {
            let names = object_names(layer, layers.game());
            let own_names = join(&mut known_names, layer, names_block(layer), out.names.len(), names.iter().cloned());
            append(&own_names, &mut out.names, |own| ObjectName { name: names[own].0.clone(), placement: None });

            let folders = layer.tag.root().elements(BlockNames::SCENARIO.folders);
            let texts = folders.iter().map(|folder| (folder.string_id("name").to_owned(), None));
            let own_folders = join(&mut known_folders, layer, BlockNames::SCENARIO.folders, out.folders.len(), texts);
            append(&own_folders, &mut out.folders, |own| EditorFolder {
                name: folders[own].string_id("name").to_owned(),
                parent: folders[own].index("parent folder").and_then(|parent| own_folders.get(parent).copied().flatten()),
            });

            let device_groups = u16::try_from(out.device_groups.len()).unwrap_or(u16::MAX);
            if layer.categories.contains(&Category::Devices) {
                let groups = elements(layer, "device groups", out.device_groups.len());
                out.device_groups.extend(groups.iter().map(|group| DeviceGroup {
                    name: group.string_id("name").to_owned(),
                    initial_value: group.real("initial value"),
                    can_change_only_once: group.has_flag("flags", "can change only once"),
                }));
            }
            let own_bsps = bsp_map(layer, layers.game(), bsps, bsps_before);
            bsps_before += bsps_of(layer, bsps_before).len();
            out.maps.push(LayerMaps { names: own_names.into(), folders: own_folders.into(), bsps: own_bsps, device_groups });
        }
        out
    }
}

/// The first merged number of each text, letter case aside. Asked by key
/// only.
type KnownTexts = HashMap<(String, Option<i64>), usize>;

/// One layer's texts as merged numbers, where `taken` are in the list so far.
/// A resource's text joins the equal one (`scenario_resource_copy_fields`
/// field type 6: H2 M `0x4BD9C0`, comparators `0x4BC210` for names, Halo 2's
/// by name and type, and `0x4BC230` for folders; ODST M `0x1404F07A0`); every
/// other is appended, and every one of the scenario and of a child is.
fn join(known: &mut KnownTexts, layer: &OpenLayer, block: &str, taken: usize, texts: impl Iterator<Item = (String, Option<i64>)>) -> Vec<Option<u16>> {
    let joins = spelled(layer.kind, false, true);
    let room = room(layer, block, taken);
    let mut appended = 0;
    let number = |(text, kind): (String, Option<i64>)| {
        let key = (text.to_ascii_lowercase(), kind);
        if joins && let Some(&at) = known.get(&key) {
            return u16::try_from(at).ok();
        }
        if appended == room {
            return None;
        }
        let at = taken + appended;
        appended += 1;
        known.entry(key).or_insert(at);
        u16::try_from(at).ok()
    };
    texts.map(number).collect()
}

/// Appends what [`join`] gave a number behind the list.
fn append<T>(own_numbers: &[Option<u16>], list: &mut Vec<T>, element: impl Fn(usize) -> T) {
    for (own, at) in own_numbers.iter().enumerate() {
        if *at == u16::try_from(list.len()).ok() {
            list.push(element(own));
        }
    }
}

/// The object names of a layer; Halo 2's with their type, a block index
/// without a name.
fn object_names(layer: &OpenLayer, game: GameId) -> Vec<(String, Option<i64>)> {
    let rows = layer.tag.root().elements(names_block(layer));
    let nameless = |field: &TagField<'_>| field.field_type() == TagFieldType::CustomShortBlockIndex && field.clean_name().is_empty();
    let kind = if game == GameId::Halo2 { rows.first().and_then(|row| row.fields().find(nameless)).map(|field| field.field_index()) } else { None };
    rows.iter().map(|row| (row.string_id("name").to_owned(), kind.and_then(|field| row.field_by_index(field)?.value()?.block_index()))).collect()
}

/// The resources of placed objects call their names `names`, those of
/// trigger volumes and skies `object names`.
fn names_block(layer: &OpenLayer) -> &'static str {
    let [scenario, resource] = [BlockNames::SCENARIO.object_names, BlockNames::RESOURCE.object_names];
    let own = spelled(layer.kind, scenario, resource);
    if layer.tag.root().field(own).is_some() { own } else { scenario }
}

/// The `structure bsps` a scenario or a child brings, behind the `taken` ones
/// before it.
fn bsps_of(layer: &OpenLayer, taken: usize) -> Vec<TagStruct<'_>> {
    if spelled(layer.kind, true, false) { elements(layer, BSP_BLOCK, taken) } else { Vec::new() }
}

/// A resource counts the BSPs by its `structure references`. A child's own
/// `structure bsps` are appended behind the `taken` ones, a BSP listed twice
/// too, and its numbers go with them; one that lists none keeps its numbers,
/// for the merge has no row to map them by (Halo 4 Sapien 0x1408E2740,
/// 0x1408E3760).
fn bsp_map(layer: &OpenLayer, game: GameId, bsps: &[ScenarioBsp], taken: usize) -> Option<Arc<[Option<BspIndex>]>> {
    match layer.kind {
        LayerKind::Scenario => return None,
        LayerKind::Child => {
            let own = bsps_of(layer, taken).len();
            return (own > 0).then(|| (taken..taken + own).map(|merged| BspIndex::try_from(merged).ok()).collect());
        }
        LayerKind::Resource | LayerKind::BspLayer(_) => {}
    }
    let references = layer.tag.root().field(BlockNames::RESOURCE.structure_bsps?)?.as_block()?;
    // Reach MCC 0x14010AE80 (360 0x832E8B78) skips the type-4 fixup only in
    // this case. An empty map otherwise clears visited indices and flags,
    // including on H2, H3 and ODST.
    if game == GameId::HaloReach && !bsps.is_empty() && references.is_empty() {
        return None;
    }
    Some(references.iter().map(|row| bsp_named(bsps, &reference(row, "structure bsp")?)).collect())
}

/// How many elements a layer may still append to a list of `taken`.
fn room(layer: &OpenLayer, block: &str, taken: usize) -> usize {
    layer.tag.root().field(block).and_then(|field| field.as_block()).map_or(usize::MAX, |block| most_of(layer, block).saturating_sub(taken))
}

/// How long the merged list of `block` may get. The blocks of child scenarios
/// are appended up to the block's maximum, what is over it is left out (H4 S
/// `0x1408E2740`). A resource's stand in the place of the scenario's.
fn most_of(layer: &OpenLayer, block: TagBlock<'_>) -> usize {
    match (layer.kind, block.definition().max_count()) {
        (LayerKind::Scenario | LayerKind::Resource | LayerKind::BspLayer(_), _) | (LayerKind::Child, 0) => usize::MAX,
        (LayerKind::Child, most) => most as usize,
    }
}

/// The elements of a layer's block that go behind the `taken` ones before.
fn elements<'a>(layer: &'a OpenLayer, block: &str, taken: usize) -> Vec<TagStruct<'a>> {
    let mut rows = layer.tag.root().elements(block);
    rows.truncate(room(layer, block, taken));
    rows
}

/// What [`most_of`] leaves out, a note for each block of each child.
fn left_out(layers: &ScenarioLayers) -> Vec<String> {
    let mut notes = Vec::new();
    let mut lengths: HashMap<String, usize> = HashMap::new();
    for layer in layers.all() {
        for block in layer.tag.root().fields().filter(|field| field.field_type() == TagFieldType::Block) {
            let name = block.clean_name();
            let Some(block) = block.as_block() else { continue };
            // A block of one element is merged in place, field by field.
            if UNREAD_BLOCKS.contains(&&*name) || block.definition().max_count() == 1 {
                continue;
            }
            let taken = lengths.entry(name.to_string()).or_default();
            let fits = block.len().min(most_of(layer, block).saturating_sub(*taken));
            *taken += fits;
            if fits < block.len() {
                notes.push(format!("{}: {} of its `{name}` are over the block's maximum and left out", layer.tag.key().name.as_str(), block.len() - fits));
            }
        }
    }
    notes
}

// ---------------------------------------------------------------------------
// The other lists

/// The BSPs of the scenario, then those its children bring.
fn read_bsps(layers: &ScenarioLayers) -> Vec<ScenarioBsp> {
    let game = layers.game();
    let read = |row: TagStruct<'_>| {
        let own = |name: &str| reference(row, name);
        let flags = row.field("flags");
        // Asked with every name the games have for it: one a game does not
        // have is not set.
        let has = |names: &[&str]| flags.is_some_and(|flags| names.iter().filter_map(|name| flags.flag(name)).any(|flag| flag.is_set()));
        let fade = |name: &str| row.field(name).map(|_| row.int(name) as i16);
        let structure = own("structure bsp");
        // Reach looks at the first populated BSP reference set, not the
        // first populated lighting-info reference (0x14042E7E0).
        let local = (game == GameId::HaloReach && structure.is_none()).then(|| own("local structure bsp")).flatten();
        let lighting_info = if local.is_some() { own("local structure lighting_info") } else { own("structure lighting_info") };
        ScenarioBsp {
            structure: structure.or(local),
            lightmap: own("structure lightmap"),
            default_sky: row.index("default sky").and_then(|sky| u16::try_from(sky).ok()),
            default_sky_enabled: has(&["default sky enabled"]),
            flags: ScenarioBspFlags {
                no_ai_attachment: has(&["no AI attachment", "no pathfinding"]),
                do_not_desaturate_decorators: has(&["do not desaturate decorators"]),
                make_all_shadows_blob: has(&["make all shadows blob"]),
                custom_gravity_scale: has(&["custom gravity scale"]),
            },
            cloned: BspMask(row.int("cloned bsp flags") as u32),
            gravity_scale: row.real("custom gravity scale"),
            cubemap_bitmaps: own("cubemap bitmap group reference").or_else(|| own("bsp specific cubemap")),
            cubemap: own("bsp specific cubemap"),
            wind: own("wind"),
            authored_light_probe: own("authored light probe"),
            vehicle_authored_light_probe: own("vehicle authored light probe"),
            max_shadow_count_scale: Some(row.real("max shadow count scale")).filter(|scale| *scale != 0.0).unwrap_or(1.0),
            decorator_sunlight_minimum: row.real("decorator sunlight minimum"),
            floating_shadows: row.descend("floating shadow settings").map(FloatingShadowSettings::read).unwrap_or_default(),
            default_instance_fade: fade("default instance fade start pixels").zip(fade("default instance fade end pixels")),
            lighting_info,
            structure_metadata: own("structure metadata"),
        }
    };
    let (mut bsps, mut skies) = (Vec::new(), 0_usize);
    for layer in layers.all() {
        let taken = bsps.len();
        bsps.extend(bsps_of(layer, taken).into_iter().map(read).map(|bsp| ScenarioBsp {
            // What a row says of BSPs and skies counts those of its own tag.
            cloned: BspMask(bsp.cloned.0.checked_shl(taken as u32).unwrap_or(0)),
            default_sky: bsp.default_sky.and_then(|sky| sky.checked_add(u16::try_from(skies).ok()?)),
            ..bsp
        }));
        if spelled(layer.kind, true, false) {
            skies += elements(layer, "skies", skies).len();
        }
    }
    bsps
}

const BSP_BLOCK: &str = "structure bsps";

impl FloatingShadowSettings {
    fn read(settings: TagStruct<'_>) -> Self {
        let mut frustums = [FloatingShadowCascade::default(); 4];
        for (frustum, row) in frustums.iter_mut().zip(settings.elements("frustums")) {
            *frustum = FloatingShadowCascade {
                half_width: row.real("cascade half-width"),
                length: row.real("cascade length"),
                offset: row.real("cascade offset"),
                bias: row.real("bias"),
                filter_width: row.real("filter width"),
                sun_offset: row.real("sun direction offset"),
            };
        }
        let number = |name: &str| u8::try_from(settings.int(name)).unwrap_or(0);
        Self { cascades: number("number of cascades"), quality: number("quality"), resolution: number("resolution"), sharpening: settings.real("static shadow sharpening"), frustums }
    }
}

impl ScenarioBsp {
    /// The tags the row names, and what else the BSP is loaded by.
    fn references(&self) -> [&Option<TagReference>; 9] {
        [
            &self.structure,
            &self.lightmap,
            &self.cubemap_bitmaps,
            &self.cubemap,
            &self.wind,
            &self.authored_light_probe,
            &self.vehicle_authored_light_probe,
            &self.lighting_info,
            &self.structure_metadata,
        ]
    }
}

fn read_zone_sets(root: TagStruct<'_>, game: GameId) -> Vec<ZoneSet> {
    // Only what the game has is asked for.
    let clears = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    let read = |row: TagStruct<'_>| {
        let mask = |name: &str| row.int(name) as u32;
        let flag = |name: &str| row.has_flag("flags", name);
        let index = |name: &str| row.index(name).and_then(|index| u16::try_from(index).ok());
        let override_sky_clear_color = clears && flag("override sky clear color");
        let name = row.string_id("name");
        ZoneSet {
            name: if name.is_empty() { row.string_id("name string") } else { name }.to_owned(),
            bsps: BspMask(mask("bsp zone flags")),
            designs: mask("structure design zone flags"),
            pvs_index: index("pvs index"),
            audibility: index("audibility index"),
            debug_purposes_only: flag("debug purposes only"),
            // The option's name is spelled so in every game.
            internal: flag("interal zone set"),
            begin_loading_next_level: flag("begin loading next level"),
            disable_sky_clearing: clears && flag("disable sky clearing"),
            override_sky_clear_color,
            clear_color: override_sky_clear_color.then(|| row.rgb("sky clear color")),
            required_designer_zones: mask("required designer zones"),
            forbidden_designer_zones: mask("forbidden designer zones"),
            cinematic_zones: mask("cinematic zones"),
        }
    };
    root.elements(ZONE_SET_BLOCK).into_iter().map(read).collect()
}

const ZONE_SET_BLOCK: &str = "zone sets";

/// A palette's entries: the tags its field `name` names.
fn read_palette(layer: &OpenLayer, block: &str, name: &str) -> Vec<Option<TagReference>> {
    layer.tag.root().elements(block).into_iter().map(|row| reference(row, name)).collect()
}

fn read_sky_list(layers: &ScenarioLayers, maps: &[LayerMaps]) -> Vec<ScenarioSky> {
    let mut skies = Vec::new();
    for (layer, maps) in layers.all().iter().zip(maps).filter(|(layer, _)| layer.categories.contains(&Category::Skies)) {
        let before = skies.len();
        read_skies(layer.tag.root(), layers.game(), &mut skies, &|own| maps.name(own));
        if layer.kind == LayerKind::Child {
            for sky in &mut skies[before..] {
                sky.active_on_bsps = maps.mask(Some(i128::from(sky.active_on_bsps.0)));
            }
        }
    }
    skies
}

fn read_light_volumes(layers: &ScenarioLayers, maps: &[LayerMaps], bsps: &[ScenarioBsp]) -> Vec<LightPlacement> {
    let mut lights = Vec::new();
    for (layer, maps) in layers.all().iter().zip(maps).filter(|(layer, _)| layer.categories.contains(&Category::LightVolumes)) {
        let [block, palette] = spelled(layer.kind, LIGHT_VOLUME_BLOCKS[0], LIGHT_VOLUME_BLOCKS[1]);
        let Some(block) = layer.tag.root().field(block).and_then(|field| field.as_block()) else { continue };
        let palette = read_palette(layer, palette, "name");
        let mut reader = RowReader::new(layer.source, maps, bsps, block);
        lights.extend(block.iter().map(|element| reader.light(&palette, element)));
    }
    lights
}

/// The decals, and the palettes of the layers one after the other.
fn read_decals(layers: &ScenarioLayers, maps: &[LayerMaps], bsps: &[ScenarioBsp]) -> (Vec<ScenarioDecal>, Vec<Option<TagReference>>) {
    let (mut decals, mut palettes) = (Vec::new(), Vec::new());
    for (layer, maps) in layers.all().iter().zip(maps).filter(|(layer, _)| layer.categories.contains(&Category::Decals)) {
        let [block, palette] = spelled(layer.kind, DECAL_BLOCKS[0], DECAL_BLOCKS[1]);
        let palette = read_palette(layer, palette, "reference");
        let read = |row: TagStruct<'_>| {
            let entry = row.index("decal palette index").or_else(|| row.index("decal type"));
            let quarter = |name: &str| row.field(name).map(|_| row.int(name) as i8);
            let scale = |name: &str| row.field(name).map(|_| row.real(name));
            let scale_x = scale("scale x").or_else(|| scale("scale"));
            ScenarioDecal {
                definition: entry.and_then(|entry| palette.get(entry).cloned().flatten()),
                position: row.read_point3d("position"),
                rotation: row.field("rotation").map(|_| row.read_quat("rotation")),
                yaw_pitch: quarter("yaw").zip(quarter("pitch")),
                scale: (scale_x.unwrap_or(1.0), scale("scale y").or(scale_x).unwrap_or(1.0)),
                manual_bsps: read_manual_bsps(row, maps, bsps),
            }
        };
        decals.extend(elements(layer, block, decals.len()).into_iter().map(read));
        palettes.extend(palette);
    }
    (decals, palettes)
}

fn read_cubemaps(layers: &ScenarioLayers, maps: &[LayerMaps], bsps: &[ScenarioBsp]) -> Vec<ScenarioCubemap> {
    let mut cubemaps = Vec::new();
    for (layer, maps) in layers.all().iter().zip(maps).filter(|(layer, _)| layer.categories.contains(&Category::Cubemaps)) {
        cubemaps.extend(elements(layer, CUBEMAP_BLOCK, cubemaps.len()).into_iter().map(|row| ScenarioCubemap {
            position: row.read_point3d("cubemap position"),
            reference_points: row.elements("reference points").iter().map(|point| point.read_point3d("reference point")).collect(),
            name: row.string_id("name").to_owned(),
            manual_bsps: read_manual_bsps(row, maps, bsps),
        }));
    }
    cubemaps
}

const CUBEMAP_BLOCK: &str = "cubemaps";

/// `manual bsp flags` of a decal or a cube map: Reach's are block flags,
/// Halo 4's name the BSPs.
fn read_manual_bsps(row: TagStruct<'_>, maps: &LayerMaps, bsps: &[ScenarioBsp]) -> BspMask {
    let Some(flags) = row.field("manual bsp flags") else { return BspMask::EMPTY };
    match flags.as_struct() {
        Some(named) => named.field("references block").and_then(|field| field.as_block()).map_or(BspMask::EMPTY, |references| named_bsps(references, bsps)),
        None => maps.mask(flags.value().and_then(|value| value.int_any())),
    }
}

fn read_cutscene_flags(layers: &ScenarioLayers) -> Vec<CutsceneFlag> {
    let mut flags = Vec::new();
    for layer in layers.sources(Category::CutsceneFlags) {
        let block = spelled(layer.kind, CUTSCENE_FLAG_BLOCKS[0], CUTSCENE_FLAG_BLOCKS[1]);
        flags.extend(elements(layer, block, flags.len()).into_iter().map(|row| CutsceneFlag {
            name: row.string_id("name").to_owned(),
            position: row.read_point3d("position"),
            facing: match row.field("facing").and_then(|field| field.value()) {
                Some(TagFieldData::RealEulerAngles3d(facing)) => facing,
                Some(TagFieldData::RealEulerAngles2d(facing)) => RealEulerAngles3d { yaw: facing.yaw, pitch: facing.pitch, roll: 0.0 },
                _ => RealEulerAngles3d::default(),
            },
        }));
    }
    flags
}

/// The merged decorator sets. An element is a set of its own in Reach and
/// Halo 4. In Halo 3 and ODST the scenario's are too, but a resource's equal
/// ones are one, and only the primary may introduce sets: what a layer of one
/// BSP plants goes to them (H3 Sapien 0x140418E40, Atlas 0x1404EC650). The
/// primary resource's sets go one by one into the scenario's: each is looked
/// for among those already there (0x140418F82), its plants appended to the
/// first equal one (0x140418FCD), and only one not found is added
/// (0x140418F95), so a primary's later duplicate joins its first.
fn read_decorators(layers: &ScenarioLayers) -> Vec<DecoratorSetEntry> {
    let game = layers.game();
    let mut sets: Vec<DecoratorSetEntry> = Vec::new();
    for layer in layers.sources(Category::Decorators) {
        let root = layer.tag.root();
        // Halo 2's plants stand in cache blocks under a palette.
        let path = if game == GameId::Halo2 { "decorator palette" } else { "decorators[0]/sets" };
        let Some(block) = root.field_path(path).and_then(|field| field.as_block()) else { continue };
        let joins = match layer.kind {
            LayerKind::BspLayer(_) => true,
            LayerKind::Resource => matches!(game, GameId::Halo3 | GameId::Halo3Odst),
            LayerKind::Scenario | LayerKind::Child => false,
        };
        let fits = most_of(layer, block).saturating_sub(sets.len());
        for (index, element) in block.iter().enumerate().take(fits) {
            let set = reference(element, "decorator set");
            let count = element.field("placements").and_then(|field| field.as_block()).map_or(0, |plants| plants.len());
            let known = if joins { sets.iter().position(|known| same_reference(known.set.as_ref(), set.as_ref())) } else { None };
            match known {
                Some(at) => sets[at].count += count,
                None if matches!(layer.kind, LayerKind::BspLayer(_)) => {}
                None => sets.push(DecoratorSetEntry { set, count, source: layer.source, block_index: index as u16 }),
            }
        }
    }
    sets
}

fn read_halo2_decorators(layers: &ScenarioLayers) -> Option<Arc<Halo2Decorators>> {
    let layer = layers.sources(Category::Decorators).next()?;
    let block = spelled(layer.kind, "decorators", "decorator");
    Halo2Decorators::read(&layer.tag.root(), block, "decorator palette", layer.tag.key().name.as_str()).map(Arc::new)
}

type Halo2EnvironmentObjects = HashMap<BspIndex, Vec<Halo2EnvironmentObject>>;

/// `scenario cluster data` with the palettes it numbers, and what of it is
/// for each BSP. A full scenario load also takes the environment objects from
/// each successful Halo 2 skim: classic BSP skims read the whole file.
fn read_cluster_data(
    layers: &ScenarioLayers,
    bsps: &[ScenarioBsp],
    tags: &Tags,
    mut environment_objects: Option<&mut Halo2EnvironmentObjects>,
) -> (Vec<ScenarioClusterData>, ScenarioPalettes) {
    let (mut rows, mut palettes) = (Vec::new(), ScenarioPalettes::default());
    let mut sounds = [0_u16; 3];
    for layer in layers.sources(Category::ClusterData) {
        let root = layer.tag.root();
        let bases = palettes.append(&root, layers.game());
        let [acoustics, backgrounds, environments] = sounds;
        let length = |names: &[&str]| names.iter().find_map(|name| root.field(name)?.as_block()).map_or(0, |block| block.len() as u16);
        sounds = [
            acoustics.saturating_add(length(&["acoustics palette", "background sound palette"])),
            backgrounds.saturating_add(length(&["OLD background sound palette"])),
            environments.saturating_add(length(&["sound environment palette"])),
        ];
        let block = spelled(layer.kind, CLUSTER_DATA_BLOCKS[0], CLUSTER_DATA_BLOCKS[1]);
        rows.extend(elements(layer, block, rows.len()).into_iter().map(|row| {
            let moved = |own: Option<usize>, base: u16| own.and_then(|own| u16::try_from(own).ok()).and_then(|own| own.checked_add(base));
            let clusters = |block: &str, base: u16| -> Vec<Option<u16>> { row.elements(block).iter().map(|cluster| moved(cluster.index("type"), base)).collect() };
            // Halo 2 has names of its own for two of them.
            let either = |names: [&str; 2], base: u16| clusters(if row.field(names[0]).is_some() { names[0] } else { names[1] }, base);
            ScenarioClusterData {
                bsp: reference(row, "bsp"),
                bsp_checksum: row.int("bsp checksum") as i32,
                centroids: row.elements("cluster centroids").iter().map(|cluster| cluster.read_point3d("centroid")).collect(),
                halo2_stale: None,
                default_acoustic_palette: moved(row.index("default acoustic palette"), acoustics),
                atmosphere: either(["atmospheric properties", "atmospheric fog properties"], bases.atmosphere),
                camera_fx: clusters("camera fx properties", bases.camera_fx),
                weather: clusters("weather properties", bases.weather),
                acoustics: either(["acoustics", "background sounds"], acoustics),
                background_sounds: clusters("OLD background sounds", backgrounds),
                sound_environments: clusters("sound environments", environments),
            }
        }));
    }
    if layers.game() == GameId::Halo2 {
        // BSP fog planes index the root scenario's planar palette. The
        // cluster-data resource only replaces the atmospheric palette.
        palettes.planar_fog = layers.scenario().tag.root().elements("planar fog palette").into_iter().map(|row| reference(row, "planar fog")).collect();
        for (index, row) in rows.iter_mut().enumerate() {
            let measured = bsps.get(index).and_then(|bsp| bsp.structure.as_ref()).and_then(|tag| tags.noted(tags.skim(tag)));
            row.halo2_stale = Some(measured.is_some_and(|tag| {
                let root = tag.root();
                if let Some(objects) = environment_objects.as_deref_mut()
                    && let Ok(index) = BspIndex::try_from(index)
                {
                    objects.insert(index, read_environment_objects_halo2(&root));
                }
                let clusters = root.field("clusters").and_then(|field| field.as_block()).map_or(0, |block| block.len());
                row.bsp_checksum != halo2_structure_checksum(&root) || row.centroids.len() != clusters
            }));
        }
    }
    (order_cluster_data(rows, bsps, layers.game()), palettes)
}

/// `scenario cluster data[i]` belongs to structure BSP `i`. H3 Sapien
/// 0x1403EDD80, Atlas 0x1404EBBD0, Reach 0x1401078D0, H4 0x14012DD70
/// and H2AMP 0x140129400: first claim exact matches across the whole
/// block by base BSP reference, then reuse unclaimed rows
/// from its first N positions and grow or truncate to N.
fn order_cluster_data(rows: Vec<ScenarioClusterData>, bsps: &[ScenarioBsp], game: GameId) -> Vec<ScenarioClusterData> {
    let family = match game.family() {
        Some(family @ (GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4)) => family,
        Some(GameFamily::Halo1 | GameFamily::Halo2) | None => return rows,
    };
    let mut slots = vec![None; bsps.len()];
    let mut spares = Vec::new();
    for (index, row) in rows.into_iter().enumerate() {
        let claimed = |(at, bsp): (usize, &ScenarioBsp)| slots[at].is_none() && same_reference(row.bsp.as_ref(), bsp.structure.as_ref());
        if let Some(slot) = bsps.iter().enumerate().position(claimed) {
            slots[slot] = Some(row);
        } else if index < bsps.len() {
            spares.push(row);
        }
    }
    let mut spares = spares.into_iter();
    let row_of = |(matched, bsp): (Option<ScenarioClusterData>, &ScenarioBsp)| {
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
        if family != GameFamily::Halo3 {
            row.acoustics.clear();
        } else {
            row.background_sounds.clear();
            row.sound_environments.clear();
            row.weather.clear();
        }
        row
    };
    slots.into_iter().zip(bsps).map(row_of).collect()
}

// ---------------------------------------------------------------------------
// The placements of every layer

/// The object types in the order the game creates them; one it has no place
/// for comes last.
fn kinds_in_order(game: GameId) -> Vec<ObjectType> {
    let mut kinds = ObjectType::creation_order(game);
    for placed in PLACED_BLOCKS {
        if !kinds.contains(&placed.kind) {
            kinds.push(placed.kind);
        }
    }
    kinds
}

/// Every placement of the layers with the palettes, in creation order.
fn read_placements(layers: &ScenarioLayers, maps: &[LayerMaps], bsps: &[ScenarioBsp], notes: &mut Vec<String>) -> (Placements, ObjectPalettes) {
    let (mut rows, mut palettes) = (Vec::new(), ObjectPalettes::default());
    let kinds = kinds_in_order(layers.game());
    for placed in kinds.iter().filter_map(|kind| PLACED_BLOCKS.iter().find(|placed| placed.kind == *kind)) {
        let first = rows.len();
        for (layer, maps) in layers.all().iter().zip(maps).filter(|(layer, _)| layer.categories.contains(&placed.category())) {
            let [block_name, palette_name] = placed.names(layer.kind);
            let palette = read_palette(layer, palette_name, "name");
            if let Some(block) = layer.tag.root().field(block_name).and_then(|field| field.as_block()) {
                let fits = room(layer, block_name, rows.len() - first);
                let mut reader = RowReader::new(layer.source, maps, bsps, block);
                rows.extend((0..).zip(block.iter()).take(fits).map(|(index, element)| reader.placement(placed.kind, &palette, element, index)));
                if reader.lost_bsps > 0 {
                    notes.push(format!("{}: {} of its `{block_name}` have an origin BSP that is none of the scenario's", layer.tag.key().name.as_str(), reader.lost_bsps));
                }
            }
            if !palette.is_empty() {
                palettes.set(layer.source, placed.kind, palette);
            }
        }
    }
    (Placements::in_order(rows, kinds), palettes)
}

// ---------------------------------------------------------------------------
// The model

/// A cancelled job sees tags as missing, so nothing it read may be kept.
fn still_wanted(tags: &Tags) -> Result<(), ScenarioError> {
    if tags.is_cancelled() { Err(ScenarioError::Tag(TagLoadError::Cancelled)) } else { Ok(()) }
}

fn layer_records(layers: &ScenarioLayers, maps: Vec<LayerMaps>, prints: Vec<Arc<BlockPrints>>) -> Vec<ScenarioLayer> {
    let record = |((layer, maps), prints): ((&OpenLayer, LayerMaps), Arc<BlockPrints>)| ScenarioLayer {
        source: layer.source,
        key: layer.tag.key().clone(),
        version: layer.tag.version().clone(),
        kind: layer.kind,
        categories: layer.categories.as_slice().into(),
        names: maps.names,
        folders: maps.folders,
        bsps: maps.bsps,
        prints,
    };
    layers.all().iter().zip(maps).zip(prints).map(record).collect()
}

fn read_ai(layers: &ScenarioLayers, tags: &Tags) -> AiShapes {
    let mut shapes = AiShapes::read(layers);
    shapes.add_pathfinding_hints(tags, layers.scenario().tag.root());
    shapes
}

impl ScenarioModel {
    /// The scenario with everything laid over it. Runs on a worker: it opens
    /// every tag of the scenario, and in Halo 2 each BSP's, in Halo 4 each
    /// BSP's `structure metadata`.
    pub fn load(tags: &Tags, scenario: &str) -> Result<Self, ScenarioError> {
        let layers = ScenarioLayers::open(tags, scenario)?;
        let game = layers.game();
        let family = game.family().ok_or(ScenarioError::UnsupportedGame(game))?;
        let root = layers.scenario().tag.root();
        let mut prints = Vec::with_capacity(layers.all().len());
        for layer in layers.all() {
            still_wanted(tags)?;
            // As stored: a load step may have filled fields of the other.
            prints.push(Arc::new(BlockPrints::read(tags.raw(layer.tag.key())?.root(), None)));
        }

        let bsps = read_bsps(&layers);
        let lists = SharedLists::read(&layers, &bsps);
        let mut notes = left_out(&layers);
        let (placements, palettes) = read_placements(&layers, &lists.maps, &bsps, &mut notes);
        still_wanted(tags)?;
        let (decals, decal_palette) = read_decals(&layers, &lists.maps, &bsps);
        let mut environment_objects = Halo2EnvironmentObjects::new();
        let (cluster_data, cluster_palettes) = read_cluster_data(&layers, &bsps, tags, Some(&mut environment_objects));
        let mut model = ScenarioModel {
            game,
            family,
            path: scenario.to_owned(),
            merges: Arc::new(MergeLog { notes }),
            settings: Arc::new(ScenarioSettings::read(&layers, tags)),
            zone_sets: Arc::new(read_zone_sets(root, game)),
            zone_set_pvs: Arc::new(ZoneSetPvs::read(&root, game)),
            skies: Arc::new(read_sky_list(&layers, &lists.maps)),
            placements,
            palettes: Arc::new(palettes),
            object_names: Arc::new(lists.names),
            device_groups: Arc::new(lists.device_groups),
            editor_folders: Arc::new(lists.folders),
            decals: Arc::new(decals),
            decal_palette: Arc::new(decal_palette),
            decorators: Arc::new(read_decorators(&layers)),
            halo2_decorators: if game == GameId::Halo2 { read_halo2_decorators(&layers) } else { None },
            light_volumes: Arc::new(read_light_volumes(&layers, &lists.maps, &bsps)),
            cubemaps: Arc::new(read_cubemaps(&layers, &lists.maps, &bsps)),
            cluster_data: Arc::new(cluster_data),
            cluster_palettes: Arc::new(cluster_palettes),
            cutscene_flags: Arc::new(read_cutscene_flags(&layers)),
            detail_objects: Arc::new(read_palette(layers.scenario(), DETAIL_OBJECT_BLOCK, "name")),
            subjects: Arc::new(SubjectTable::read(&layers, None)),
            ai: Arc::new(read_ai(&layers, tags)),
            flocks: Arc::new(FlockInstance::read(&layers, tags)),
            acoustics: Arc::new(ScenarioAcoustics::read(&layers, tags)),
            structure_meta: None,
            level_digest: LevelDigest::default(),
            layers: Arc::new(layer_records(&layers, lists.maps, prints)),
            bsps: Arc::new(bsps),
        };
        // Before the passes below and the level's attach change any part.
        model.level_digest = LevelDigest::read(&model, &layers);
        still_wanted(tags)?;

        // What the games copy into the scenario from the BSPs' own tags.
        match family {
            GameFamily::Halo2 => model.sync_environment_objects(tags, environment_objects),
            GameFamily::Halo4 => model.structure_meta = Some(Arc::new(structure_meta_merge_halo4(tags, &mut model))),
            GameFamily::Halo1 | GameFamily::Halo3 | GameFamily::Reach => {}
        }
        model.find_named_placements();
        still_wanted(tags)?;
        Ok(model)
    }

    /// Halo 2: what each BSP's environment objects make of the scenario's
    /// placements. Again over a model that has it, it changes nothing.
    fn sync_environment_objects(&mut self, tags: &Tags, mut environment_objects: Halo2EnvironmentObjects) {
        let bsps = Arc::clone(&self.bsps);
        for (index, bsp) in bsps.iter().enumerate() {
            let Ok(index) = BspIndex::try_from(index) else { break };
            let objects = match environment_objects.remove(&index) {
                Some(objects) => objects,
                // No cluster row, or its skim failed. Keep the usual read and
                // error handling for the environment-object pass.
                None => {
                    let Some(structure) = bsp.structure.as_ref().and_then(|structure| tags.noted(tags.skim(structure))) else { continue };
                    read_environment_objects_halo2(&structure.root())
                }
            };
            scenario_structure_objects_sync_halo2(self, index, &objects);
        }
    }

    /// Fills [`ObjectName::placement`]: the first living row of the name. A
    /// second one is not created (Halo 3 0x1409506E0).
    fn find_named_placements(&mut self) {
        let mut found: Vec<Option<u32>> = vec![None; self.object_names.len()];
        for (slot, row) in self.placements.living() {
            if let Some(first) = row.name.and_then(|name| found.get_mut(usize::from(name)))
                && first.is_none()
            {
                *first = Some(slot.0);
            }
        }
        if self.object_names.iter().zip(&found).any(|(name, found)| name.placement != *found) {
            for (name, found) in Arc::make_mut(&mut self.object_names).iter_mut().zip(found) {
                name.placement = found;
            }
        }
    }

    /// The scenario's for a layer that is not there.
    pub fn layer(&self, source: PlacementSource) -> &ScenarioLayer {
        self.layers.get(source.layer()).unwrap_or_else(|| &self.layers[0])
    }

    pub fn layer_of(&self, tag: &TagKey) -> Option<&ScenarioLayer> {
        self.layers.iter().find(|layer| layer.key == *tag)
    }

    /// The tag a new element of `category` is written to. `bsp`: the
    /// element's `editing bound to bsp`, which picks the layer of that BSP in
    /// Halo 3 and ODST. `active`: the picked layer, which counts in Halo 4 and
    /// Halo 2 Anniversary alone. A kind whose named resource could not be read
    /// has no owner: the scenario is given, whose `categories` lack the kind.
    pub fn owner(&self, category: Category, bsp: Option<BspIndex>, active: PlacementSource) -> &ScenarioLayer {
        let holds = |layer: &&ScenarioLayer| layer.categories.contains(&category);
        let primary = || self.layers.iter().filter(holds).find(|layer| !matches!(layer.kind, LayerKind::BspLayer(_)));
        let found = match GameRules::of(Some(self.game)).scenario.layers {
            LayerRule::Children => self.layers.get(active.layer()),
            LayerRule::ResourcesAndBspLayers => {
                let of_bsp = bsp.filter(|_| category.is_split_by_bsp()).map(LayerKind::BspLayer);
                of_bsp.and_then(|kind| self.layers.iter().filter(holds).find(|layer| layer.kind == kind)).or_else(primary)
            }
            LayerRule::Alone | LayerRule::Resources => primary(),
        };
        found.unwrap_or_else(|| &self.layers[0])
    }

    /// The scenario and its layers: the documents an edit may need.
    pub fn tags(&self) -> impl Iterator<Item = &TagKey> {
        self.layers.iter().map(|layer| &layer.key)
    }

    /// The first `player starting locations` element.
    pub fn first_start(&self) -> Option<PlayerStart> {
        let start = self.subjects.block(SubjectBlockId::PlayerStartingLocation)?.elements.first()?;
        let yaw = match start.orientation {
            SubjectOrientation::Euler(angles) => angles.yaw,
            SubjectOrientation::None | SubjectOrientation::Quaternion(_) | SubjectOrientation::Basis { .. } | SubjectOrientation::DecalYawPitch { .. } => 0.0,
        };
        Some(PlayerStart { position: start.position.to_array(), yaw })
    }

    /// The BSP's `default sky`. Reach keeps the number's low byte and counts
    /// it round the skies, NONE too, so every BSP has one there (0x140B65910,
    /// 0x140B7BD50).
    pub fn sky_of_bsp(&self, bsp: BspIndex) -> Option<&ScenarioSky> {
        let sky = self.bsps.get(usize::from(bsp)).and_then(|row| row.default_sky);
        let index = match self.game {
            GameId::HaloReach => usize::from(sky.unwrap_or(u16::MAX) & 0xFF).checked_rem(self.skies.len())?,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
                usize::from(sky?)
            }
        };
        self.skies.get(index)
    }
}

const DETAIL_OBJECT_BLOCK: &str = "detail object collection palette";

// ---------------------------------------------------------------------------
// An edit

/// The blocks each part a level reads once for all its places is read from:
/// a change of one reads the part again, and the level is loaded again where
/// its [`LevelDigest`] row changed. The settings are read again at every edit.
fn digest_blocks(row: DigestRow) -> &'static [&'static str] {
    match row {
        DigestRow::Skies => &["skies"],
        DigestRow::Lights => &["light volumes", "light volumes palette", "lights", "light palette"],
        DigestRow::Decals => &["decals", "decal palette", "palette"],
        DigestRow::Cubemaps => &[CUBEMAP_BLOCK],
        DigestRow::ClusterPalettes => &["atmosphere", "atmosphere palette", "camera fx palette", "weather palette", "atmospheric fog palette", "planar fog palette"],
        // Halo 4's volumes count past the `atmosphere` rows of the layers
        // before.
        DigestRow::Dumplings => &["atmosphere dumplings", "weather dumplings", "atmosphere"],
        DigestRow::DetailObjects => &[DETAIL_OBJECT_BLOCK],
        DigestRow::ChocolateMountain => &["chocalate mountains", ZONE_SET_BLOCK],
        DigestRow::Settings => &[],
    }
}

const NAME_BLOCKS: &[&str] = &["object names", "names"];

const DECORATOR_BLOCKS: &[&str] = &["decorators", "decorator", "decorator palette"];

/// What [`AiShapes`] is read from.
const AI_BLOCKS: &[&str] = &["zones", "ai pathfinding data", "ai user hint data", "squad patrols"];

const FLOCK_BLOCKS: &[&str] = &["flocks", "flock palette", "creature palette"];

/// The palettes the sound numbers of the cluster data count in.
const CLUSTER_SOUND_BLOCKS: &[&str] = &["acoustics palette", "background sound palette", "OLD background sound palette", "sound environment palette"];

/// What [`ScenarioAcoustics`] is read from beside the cluster data and its
/// palettes.
const ACOUSTIC_BLOCKS: &[&str] = &["acoustic sectors", "acoustic transitions", ZONE_SET_BLOCK, PVS_BLOCK, "zone set audibility"];

const PVS_BLOCK: &str = "zone set pvs";

/// The kind a block belongs to, where the tag that owns the kind decides
/// whether it counts. The scenario's own copy of a resource's block is stale:
/// an edit of it changes no level.
fn category_of(block: &str) -> Option<Category> {
    match block {
        "skies" => Some(Category::Skies),
        "light volumes" | "light volumes palette" | "lights" | "light palette" => Some(Category::LightVolumes),
        "decals" | "decal palette" | "palette" => Some(Category::Decals),
        "cubemaps" => Some(Category::Cubemaps),
        "decorators" | "decorator" | "decorator palette" => Some(Category::Decorators),
        "cutscene flags" | "flags" => Some(Category::CutsceneFlags),
        "device groups" => Some(Category::Devices),
        "atmosphere dumplings" | "weather dumplings" => Some(Category::Dumplings),
        "planar fog palette" => Some(Category::Scenario),
        "scenario cluster data" | "cluster data" | "atmosphere" | "atmosphere palette" | "camera fx palette" | "weather palette" | "atmospheric fog palette" => Some(Category::ClusterData),
        other => PLACED_BLOCKS.iter().find(|placed| placed.scenario.contains(&other) || placed.resource.contains(&other)).map(PlacedBlock::category),
    }
}

/// What an edit changed in each layer.
struct LayerEdits {
    prints: Vec<Arc<BlockPrints>>,
    /// The blocks that differ.
    changed: Vec<Vec<Arc<str>>>,
    /// A field of a layer's root that is no block differs.
    fields: bool,
}

impl LayerEdits {
    fn find(model: &ScenarioModel, layers: &ScenarioLayers, tags: &Tags, changes: &[TagChange]) -> Result<Self, ScenarioError> {
        let mut out = Self { prints: Vec::new(), changed: Vec::new(), fields: false };
        for (known, layer) in model.layers.iter().zip(layers.all()) {
            if known.version.same(layer.tag.version()) {
                out.prints.push(Arc::clone(&known.prints));
                out.changed.push(Vec::new());
                continue;
            }
            still_wanted(tags)?;
            let parts = parts_between(known, layer.tag.version(), changes);
            let reached = |block: &str| parts.as_ref().is_none_or(|parts| parts.iter().any(|parts| parts.touches_name(block)));
            let prints = BlockPrints::read(tags.raw(layer.tag.key())?.root(), Some((&*known.prints, &reached)));
            let mut changed = prints.changed(&known.prints);
            changed.retain(|block| category_of(block).is_none_or(|category| layer.categories.contains(&category)));
            out.fields |= prints.fields != known.prints.fields;
            out.prints.push(Arc::new(prints));
            out.changed.push(changed);
        }
        Ok(out)
    }

    fn has(&self, layer: usize, block: &str) -> bool {
        self.changed[layer].iter().any(|changed| &**changed == block)
    }

    fn any(&self, blocks: &[&str]) -> bool {
        self.changed.iter().flatten().any(|changed| blocks.contains(&&**changed))
    }
}

/// What the changes of a layer's tag say of the way from the version it was
/// read at to `seen`. `None`: they leave a gap, so anything may differ.
fn parts_between<'a>(layer: &ScenarioLayer, seen: &TagVersion, changes: &'a [TagChange]) -> Option<Vec<&'a ChangedParts>> {
    let mut at = &layer.version;
    let mut parts = Vec::new();
    for change in changes.iter().filter(|change| change.tag == layer.key) {
        if !change.from.same(at) {
            return None;
        }
        at = &change.to;
        parts.push(&change.parts);
    }
    at.same(seen).then_some(parts)
}

/// Object names before and after an edit.
struct NameMoves {
    /// How many of the old ones the layers gave; behind them stand those a
    /// load made ([`structure_meta_merge_halo4`]).
    merged: usize,
    old: Arc<Vec<ObjectName>>,
    new: Arc<Vec<ObjectName>>,
    new_merged: usize,
}

impl NameMoves {
    /// The new number of an old name, by its text; `None`: it is gone.
    fn moved(&self, old: u16) -> Option<u16> {
        let at = usize::from(old);
        if at >= self.merged {
            return u16::try_from(at - self.merged + self.new_merged).ok();
        }
        let text = &self.old.get(at)?.name;
        let is_it = |name: &ObjectName| name.name.eq_ignore_ascii_case(text);
        if self.new.get(at).is_some_and(is_it) {
            return Some(old);
        }
        self.new[..self.new_merged].iter().position(is_it).and_then(|at| u16::try_from(at).ok())
    }
}

/// `new` in place of `held` if it differs from it.
fn replace<T: PartialEq>(held: &mut Arc<T>, new: T) -> bool {
    let differs = **held != new;
    if differs {
        *held = Arc::new(new);
    }
    differs
}

/// Whether two states of a list hold the same. `Debug` writes every field,
/// and a float so that no other one reads the same.
fn same_text<T: std::fmt::Debug + ?Sized>(one: &T, other: &T) -> bool {
    format!("{one:?}") == format!("{other:?}")
}

/// `new`, where it was read again, in place of `held` if it differs from it.
fn renew<T: std::fmt::Debug>(held: &mut Arc<T>, new: Option<T>) -> bool {
    match new {
        Some(new) if !same_text(&**held, &new) => {
            *held = Arc::new(new);
            true
        }
        Some(_) | None => false,
    }
}

impl ScenarioModel {
    /// The model after `changes`. Parts that did not change are the same
    /// `Arc`, and every placement keeps its slot. `changes` may be of any
    /// tag; those of others than the scenario's tell nothing here. With
    /// [`ModelChange::reload`] the model is this one as it is: the level reads
    /// all of it again. The zone sets come as stored whenever a BSP row, a
    /// zone set or a stored PVS changed, so the postprocess has to run again.
    pub(crate) fn updated(&self, tags: &Tags, changes: &[TagChange]) -> Result<(Self, ModelChange), ScenarioError> {
        let told: Vec<&TagChange> = changes.iter().filter(|change| self.is_read_from(tags, &change.tag)).collect();
        if told.is_empty() {
            return Ok((self.clone(), ModelChange::default()));
        }
        let of_metadata = |change: &&TagChange| change.parts != ChangedParts::Nothing && self.is_structure_metadata(tags, &change.tag);
        if told.iter().any(of_metadata) {
            return Ok(self.reloaded(ScenarioParts::META, "the structure metadata changed"));
        }
        let layers = ScenarioLayers::open(tags, &self.path)?;
        let same_layer = |(known, layer): (&ScenarioLayer, &OpenLayer)| known.key == *layer.tag.key() && known.kind == layer.kind && known.categories[..] == layer.categories[..];
        if self.layers.len() != layers.all().len() || !self.layers.iter().zip(layers.all()).all(same_layer) {
            return Ok(self.reloaded(ScenarioParts::NONE, "a resource or a child scenario came or went"));
        }

        let edits = LayerEdits::find(self, &layers, tags, changes)?;
        if self.game == GameId::Halo2 && edits.any(DECORATOR_BLOCKS) {
            return Ok(self.reloaded(ScenarioParts::DECORATORS, "the decorator cache changed"));
        }

        let mut after = self.clone();
        let mut parts = ScenarioParts::NONE;
        let root = layers.scenario().tag.root();
        if edits.any(&[BSP_BLOCK]) {
            let bsps = read_bsps(&layers);
            if bsps.len() != self.bsps.len() || bsps.iter().zip(self.bsps.iter()).any(|(new, old)| {
                new.references().into_iter().zip(old.references()).any(|(new, old)| !same_reference(new.as_ref(), old.as_ref()))
            }) {
                return Ok(self.reloaded(ScenarioParts::BSPS, "a tag of a BSP changed"));
            }
            // The decorator bake reads which BSPs hold copies of another's
            // plants (`decorator_bake`), and only a load bakes every set.
            if tags.rules().decorators.placed && bsps.iter().zip(self.bsps.iter()).any(|(new, old)| new.cloned != old.cloned) {
                return Ok(self.reloaded(ScenarioParts::DECORATORS, "the BSPs that share decorators changed"));
            }
            if !same_text(&bsps, &*self.bsps) {
                after.bsps = Arc::new(bsps);
                parts = parts.or(ScenarioParts::BSPS);
            }
        }
        if edits.any(&[ZONE_SET_BLOCK]) {
            parts = parts.or(ScenarioParts::ZONE_SETS);
        }
        if edits.any(&[PVS_BLOCK]) {
            after.zone_set_pvs = Arc::new(ZoneSetPvs::read(&root, self.game));
            parts = parts.or(ScenarioParts::PVS);
        }
        if parts.has(ScenarioParts::BSPS.or(ScenarioParts::ZONE_SETS).or(ScenarioParts::PVS)) {
            after.zone_sets = Arc::new(read_zone_sets(root, self.game));
        }

        let lists = SharedLists::read(&layers, &after.bsps);
        // A resource's `structure references` say which BSPs its numbers mean:
        // the placements of such a layer are read again below, its decals and
        // cube maps here. Nothing else is read through them.
        let other_bsps = self.layers.iter().zip(&lists.maps).any(|(layer, maps)| layer.bsps != maps.bsps);

        // What the level reads once for all its places, read again where an
        // edit reached its blocks; the settings at every edit (the
        // `scenario_interpolator` tag and `structure designs` are in them).
        // The level is loaded again only where it reads something else now
        // (Halo 3 and ODST light objects by the mountain their zone set picks,
        // which only the load reads: a row of its own). A file changed on disk
        // names no field: every block that differs is read again.
        let by_bsp = |row: DigestRow| matches!(row, DigestRow::Decals | DigestRow::Cubemaps);
        let again = |row: DigestRow| row == DigestRow::Settings || edits.any(digest_blocks(row)) || other_bsps && by_bsp(row);
        let mut digest = self.level_digest;
        let settings = ScenarioSettings::read(&layers, tags);
        let mut skies = again(DigestRow::Skies).then(|| read_sky_list(&layers, &lists.maps));
        let lights = again(DigestRow::Lights).then(|| read_light_volumes(&layers, &lists.maps, &after.bsps));
        let decals = again(DigestRow::Decals).then(|| read_decals(&layers, &lists.maps, &after.bsps));
        let cubemaps = again(DigestRow::Cubemaps).then(|| read_cubemaps(&layers, &lists.maps, &after.bsps));
        let palettes = again(DigestRow::ClusterPalettes).then(|| read_cluster_data(&layers, &after.bsps, tags, None).1);
        let detail_objects = again(DigestRow::DetailObjects).then(|| read_palette(layers.scenario(), DETAIL_OBJECT_BLOCK, "name"));
        digest.note(self.game, &Part::Settings(&settings));
        if let Some(skies) = &skies {
            digest.note(self.game, &Part::Skies(skies));
        }
        if let Some(lights) = &lights {
            digest.note(self.game, &Part::Lights(lights));
        }
        if let Some((decals, _)) = &decals {
            digest.note(self.game, &Part::Decals(decals));
        }
        if let Some(cubemaps) = &cubemaps {
            digest.note(self.game, &Part::Cubemaps(cubemaps));
        }
        if let Some(palettes) = &palettes {
            digest.note(self.game, &Part::Palettes(palettes));
        }
        if let Some(detail_objects) = &detail_objects {
            digest.note(self.game, &Part::DetailObjects(detail_objects));
        }
        digest.read_tags(&layers, again);
        if let Some(row) = self.level_digest.change(&digest) {
            return Ok(self.reloaded(row.part(), row.why()));
        }
        // Only what the level does not read changed (a name, a value whose
        // flag is off, the letter case of a reference): the model holds it as
        // it is now. The detail objects are references alone, so only their
        // letter case can differ.
        after.level_digest = digest;
        if let Some(skies) = &mut skies {
            for (sky, held) in skies.iter_mut().zip(self.skies.iter()) {
                // Worked out from the clusters since it was read.
                sky.active_on_bsps = held.active_on_bsps;
            }
        }
        let mut unseen = renew(&mut after.settings, Some(settings));
        unseen |= renew(&mut after.skies, skies);
        unseen |= renew(&mut after.light_volumes, lights);
        if let Some((decals, palette)) = decals {
            unseen |= renew(&mut after.decals, Some(decals));
            unseen |= renew(&mut after.decal_palette, Some(palette));
        }
        unseen |= renew(&mut after.cubemaps, cubemaps);
        unseen |= renew(&mut after.cluster_palettes, palettes);
        if unseen {
            parts = parts.or(ScenarioParts::UNSEEN);
        }

        let Some(names) = self.names_after(lists.names) else {
            return Ok(self.reloaded(ScenarioParts::NAMES, "a name the structure metadata brings was given or taken"));
        };
        let same_names = Arc::ptr_eq(&names.old, &names.new);
        if !same_names {
            after.object_names = Arc::clone(&names.new);
            parts = parts.or(ScenarioParts::NAMES);
        }
        if replace(&mut after.editor_folders, lists.folders) {
            parts = parts.or(ScenarioParts::FOLDERS);
        }
        let same_groups = !replace(&mut after.device_groups, lists.device_groups);
        if !same_groups {
            parts = parts.or(ScenarioParts::DEVICE_GROUPS);
        }
        let other_maps: Vec<bool> = lists.maps.iter().enumerate().map(|(layer, maps)| self.maps_of(layer) != *maps).collect();
        if !same_names || !same_groups || other_maps.contains(&true) {
            // Their blocks are the same: only numbers into the lists moved,
            // or what a light's device group says.
            let lights = read_light_volumes(&layers, &lists.maps, &after.bsps);
            if !self.light_volumes.iter().zip(&lights).all(|(old, new)| self.is_same_device(old.device.as_ref(), &after, new.device.as_ref())) {
                return Ok(self.reloaded(ScenarioParts::LIGHTS, "the device group of a light volume changed"));
            }
            // The rows as they number now, for the next edit to tell by.
            after.level_digest.note(self.game, &Part::Lights(&lights));
            after.light_volumes = Arc::new(lights);
            let mut skies = read_sky_list(&layers, &lists.maps);
            after.level_digest.note(self.game, &Part::Skies(&skies));
            for (sky, held) in skies.iter_mut().zip(self.skies.iter()) {
                // Worked out from the clusters since it was read.
                sky.active_on_bsps = held.active_on_bsps;
            }
            replace(&mut after.skies, skies);
        }

        if edits.any(&CLUSTER_DATA_BLOCKS) || edits.any(CLUSTER_SOUND_BLOCKS) {
            let (cluster_data, _) = read_cluster_data(&layers, &after.bsps, tags, None);
            if !same_text(&cluster_data, &*self.cluster_data) {
                after.cluster_data = Arc::new(cluster_data);
                parts = parts.or(ScenarioParts::CLUSTER_DATA);
            }
        }
        if edits.any(&CUTSCENE_FLAG_BLOCKS) {
            let mut flags = read_cutscene_flags(&layers);
            let made = self.structure_meta.as_ref().map_or(0, |meta| meta.flags_added);
            let first_made = self.cutscene_flags.len().saturating_sub(made);
            if made > 0 && flags.len() != first_made {
                // What hangs at them names them by number.
                return Ok(self.reloaded(ScenarioParts::FLAGS, "a cutscene flag stands before those of the structure metadata"));
            }
            flags.extend_from_slice(&self.cutscene_flags[first_made..]);
            after.cutscene_flags = Arc::new(flags);
            parts = parts.or(ScenarioParts::FLAGS);
        }
        if edits.any(DECORATOR_BLOCKS) {
            after.decorators = Arc::new(read_decorators(&layers));
            parts = parts.or(ScenarioParts::DECORATORS);
        }

        still_wanted(tags)?;
        let rules = tags.rules().scenario;
        let found = after.update_placements(self, &layers, &lists.maps, &edits, &other_maps, &names, rules);
        parts = parts.or(found.parts);
        if other_bsps {
            // The rows hold the stored flags again, also where nothing else of
            // them differs: the attach pass has to run over them.
            parts = parts.or(ScenarioParts::PLACEMENTS);
        }
        let made_again = found.structure_rows || (!same_names && self.placements.living().any(|(_, row)| row.id_source == Some(ObjectIdSource::Structure)));
        if self.game == GameId::Halo2 && made_again {
            after.sync_environment_objects(tags, Halo2EnvironmentObjects::new());
        }
        after.find_named_placements();
        let placements = self.changed_placements(&after, rules.scale, same_names && same_groups);
        if !placements.is_empty() {
            parts = parts.or(ScenarioParts::PLACEMENTS);
        }

        let subject_changed = |id: SubjectBlockId| rows_for(self.game).any(|row| row.id == id && is_subject_changed(row, &edits));
        if rows_for(self.game).any(|row| is_subject_changed(row, &edits)) {
            after.subjects = Arc::new(SubjectTable::read(&layers, Some((&*self.subjects, &subject_changed))));
            parts = parts.or(ScenarioParts::SUBJECTS);
        }
        let of_hints = |change: &&TagChange| tags.group_name(change.tag.group).is_some_and(|group| &*group == PATHFINDING_GROUP);
        if edits.fields || edits.any(AI_BLOCKS) || told.iter().any(of_hints) {
            after.ai = Arc::new(read_ai(&layers, tags));
            parts = parts.or(ScenarioParts::AI);
        }
        if edits.any(FLOCK_BLOCKS) {
            let flocks = FlockInstance::read(&layers, tags);
            // A flock's name places no boid.
            let seen = !same_flocks(&after.flocks, &flocks);
            if replace(&mut after.flocks, flocks) {
                parts = parts.or(if seen { ScenarioParts::FLOCKS } else { ScenarioParts::UNSEEN });
            }
        }
        let heard = edits.fields || edits.any(ACOUSTIC_BLOCKS) || edits.any(CLUSTER_SOUND_BLOCKS) || edits.any(&CLUSTER_DATA_BLOCKS);
        if heard && replace(&mut after.acoustics, ScenarioAcoustics::read(&layers, tags)) {
            parts = parts.or(ScenarioParts::ACOUSTICS);
        }
        if edits.any(&["cinematics", "ai objectives", "squads", "scripting data", "thespian"]) {
            parts = parts.or(ScenarioParts::EDITOR_LISTS);
        }
        after.layers = Arc::new(layer_records(&layers, lists.maps, edits.prints));
        still_wanted(tags)?;
        Ok((after, ModelChange { parts, placements, reload: None }))
    }

    fn reloaded(&self, parts: ScenarioParts, why: &str) -> (Self, ModelChange) {
        (self.clone(), ModelChange { parts, placements: Vec::new(), reload: Some(why.to_owned()) })
    }

    /// Whether something here may be made from `tag`: one of the layers, a
    /// resource or child that could not be read before, or a tag the
    /// scenario's own parts are read from.
    fn is_read_from(&self, tags: &Tags, tag: &TagKey) -> bool {
        let group = tags.group_name(tag.group);
        let of_scenario = |group: &str| group == "scenario" || group == "scenario_interpolator" || group == PATHFINDING_GROUP || group.starts_with("scenario_") && group.ends_with("_resource");
        self.layer_of(tag).is_some() || group.is_some_and(|group| of_scenario(&group)) || self.is_structure_metadata(tags, tag)
    }

    fn is_structure_metadata(&self, tags: &Tags, tag: &TagKey) -> bool {
        self.bsps.iter().filter_map(|bsp| bsp.structure_metadata.as_ref()).any(|metadata| tags.key(metadata).is_ok_and(|key| key == *tag))
    }

    /// The maps the layer was read with.
    fn maps_of(&self, layer: usize) -> LayerMaps {
        let ScenarioLayer { names, folders, bsps, .. } = &self.layers[layer];
        let device_groups = u16::try_from(self.device_groups_before(layer)).unwrap_or(u16::MAX);
        LayerMaps { names: Arc::clone(names), folders: Arc::clone(folders), bsps: bsps.clone(), device_groups }
    }

    /// How many device groups the layers before this one have.
    fn device_groups_before(&self, layer: usize) -> usize {
        self.layers[..layer].iter().filter(|layer| layer.categories.contains(&Category::Devices)).map(|layer| layer.prints.rows("device groups").len()).sum()
    }

    /// The object names after an edit, those the structure metadata brought
    /// behind the merged ones again. `None`: a merged name is now one of
    /// those, or may be one that kept another out.
    fn names_after(&self, merged: Vec<ObjectName>) -> Option<NameMoves> {
        let (made, kept_out) = self.structure_meta.as_ref().map_or((0, 0), |meta| (meta.names_added, meta.duplicate_names));
        let (old_merged, old_made) = self.object_names.split_at(self.object_names.len().saturating_sub(made));
        let new_merged = merged.len();
        let same = old_merged.len() == new_merged && old_merged.iter().zip(&merged).all(|(old, new)| old.name == new.name);
        let new = if same {
            Arc::clone(&self.object_names)
        } else {
            let has = |names: &[ObjectName], text: &str| names.iter().any(|name| name.name.eq_ignore_ascii_case(text));
            let clashes = old_made.iter().any(|name| has(&merged, &name.name)) || kept_out > 0 && old_merged.iter().any(|name| !has(&merged, &name.name));
            if clashes {
                return None;
            }
            Arc::new(merged.into_iter().chain(old_made.iter().cloned()).collect())
        };
        Some(NameMoves { merged: old_merged.len(), old: Arc::clone(&self.object_names), new, new_merged })
    }

    /// Whether two states of a device are the same: its own values, its groups
    /// and what they say. Where a layer got more groups or fewer, those behind
    /// have other numbers, and only what they say can be compared.
    fn is_same_device(&self, own: Option<&DeviceData>, after: &ScenarioModel, new: Option<&DeviceData>) -> bool {
        let moved = self.device_groups.len() != after.device_groups.len();
        let group = |model: &ScenarioModel, group: Option<u16>| group.map(|group| model.device_groups.get(usize::from(group)).cloned());
        let same_group = |old: Option<u16>, now: Option<u16>| (moved || old == now) && group(self, old) == group(after, now);
        match (own, new) {
            (None, None) => true,
            (Some(own), Some(new)) => {
                let values = |device: &DeviceData| DeviceData { power_group: None, position_group: None, ..device.clone() };
                values(own) == values(new) && same_group(own.power_group, new.power_group) && same_group(own.position_group, new.position_group)
            }
            (Some(_), None) | (None, Some(_)) => false,
        }
    }
}

const PATHFINDING_GROUP: &str = "pathfinding";

/// Whether an edit reached what a row of the subject table is read from: its
/// block, its palette or the object names, in any tag.
fn is_subject_changed(row: &SubjectBlock, edits: &LayerEdits) -> bool {
    let first = |path: &'static str| path.split('/').next().unwrap_or(path);
    let block = row.block.first().copied().map(first);
    let palette = row.palette.map(|palette| first(palette.block));
    let resource = row.resource.map(|resource| first(resource.block));
    let resource_palette = row.resource.and_then(|resource| resource.palette).map(first);
    let named = matches!(row.name, Some(NameField::ObjectName(_)));
    [block, palette, resource, resource_palette].into_iter().flatten().any(|block| edits.any(&[block])) || named && edits.any(NAME_BLOCKS)
}

/// What [`ScenarioModel::update_placements`] did beside the rows.
#[derive(Default)]
struct UpdatedRows {
    parts: ScenarioParts,
    /// A row that stands for one of a BSP's own objects was read again, or is
    /// gone.
    structure_rows: bool,
}

impl ScenarioModel {
    /// Reads the changed placement blocks again, `self` being a copy of
    /// `before` with the new lists. A row keeps its slot ([`match_rows`]); one
    /// that comes back takes the slot it had.
    #[allow(clippy::too_many_arguments)]
    fn update_placements(
        &mut self,
        before: &ScenarioModel,
        layers: &ScenarioLayers,
        maps: &[LayerMaps],
        edits: &LayerEdits,
        other_maps: &[bool],
        names: &NameMoves,
        rules: &ScenarioRules,
    ) -> UpdatedRows {
        let mut out = UpdatedRows::default();
        let mut rows: Vec<Arc<Placement>> = before.placements.rows.to_vec();
        let mut touched = false;
        if !Arc::ptr_eq(&names.old, &names.new) {
            // No layer holds these any more, or never did.
            for row in rows.iter_mut().filter(|row| row.gone || row.block_index >= FIRST_COPIED_ROW) {
                let row = Arc::make_mut(row);
                row.name = row.name.and_then(|name| names.moved(name));
                row.parent = row.parent.take().and_then(|parent| Some(ParentRef { name: names.moved(parent.name)?, ..parent }));
            }
            touched = true;
        }

        for placed in PLACED_BLOCKS {
            let mut taken = 0;
            for (at, layer) in layers.all().iter().enumerate().filter(|(_, layer)| layer.categories.contains(&placed.category())) {
                let [block_name, palette_name] = placed.names(layer.kind);
                let prints = edits.prints[at].rows(block_name);
                let fits = prints.len().min(room(layer, block_name, taken));
                taken += fits;
                let palette_changed = edits.has(at, palette_name);
                if !(palette_changed || other_maps[at] || edits.has(at, block_name)) {
                    continue;
                }
                touched = true;
                let palette = read_palette(layer, palette_name, "name");
                if palette_changed {
                    Arc::make_mut(&mut self.palettes).set(layer.source, placed.kind, palette.clone());
                    out.parts = out.parts.or(ScenarioParts::PALETTES);
                }

                // The old rows, by their number in the block.
                let old_prints = before.layers[at].prints.rows(block_name);
                let mut slots: Vec<Option<PlacementSlot>> = vec![None; old_prints.len()];
                let own = |row: &Placement| row.source == layer.source && row.kind == placed.kind && row.block_index < FIRST_COPIED_ROW;
                for (slot, row) in before.placements.living().filter(|(_, row)| own(row)) {
                    if let Some(place) = slots.get_mut(row.block_index as usize) {
                        *place = Some(slot);
                    }
                }
                let old_key = |(slot, print): (&Option<PlacementSlot>, &u64)| RowKey { print: *print, unique_id: slot.map_or(0, |slot| before.placements[slot].unique_id) };
                let old: Vec<RowKey> = slots.iter().zip(old_prints).map(old_key).collect();
                let block = layer.tag.root().field(block_name).and_then(|field| field.as_block());
                let ids = block.map(unique_ids).unwrap_or_default();
                let new: Vec<RowKey> = prints[..fits].iter().zip(ids).map(|(print, unique_id)| RowKey { print: *print, unique_id }).collect();
                let found = match_rows(&old, &new, rules.unique_ids);

                let mut left: Vec<Option<PlacementSlot>> = slots.clone();
                let mut unplaced: Vec<Placement> = Vec::new();
                let mut reader = block.map(|block| RowReader::new(layer.source, &maps[at], &self.bsps, block));
                for (index, was) in found.iter().enumerate() {
                    let block_index = index as u32;
                    let slot = was.and_then(|was| slots[was]);
                    let is_kept = !palette_changed && !other_maps[at] && was.is_some_and(|was| old[was].print == new[index].print);
                    if let Some(slot) = slot.filter(|_| is_kept) {
                        if rows[slot.at()].block_index != block_index {
                            Arc::make_mut(&mut rows[slot.at()]).block_index = block_index;
                        }
                    } else {
                        let element = block.and_then(|block| block.element(index));
                        let Some((reader, element)) = reader.as_mut().zip(element) else { continue };
                        let mut row = reader.placement(placed.kind, &palette, element, block_index);
                        // The metadata's own copies stand in its place.
                        if before.is_replaced_by_metadata(&row) {
                            continue;
                        }
                        out.structure_rows |= row.id_source == Some(ObjectIdSource::Structure);
                        let Some(slot) = slot else {
                            unplaced.push(row);
                            continue;
                        };
                        let held = &mut rows[slot.at()];
                        if held.definition == row.definition {
                            row.bounds = held.bounds;
                        }
                        *held = Arc::new(row);
                    }
                    if let Some(was) = *was {
                        left[was] = None;
                    }
                }
                for slot in left.into_iter().flatten() {
                    let row = Arc::make_mut(&mut rows[slot.at()]);
                    row.gone = true;
                    out.structure_rows |= row.id_source == Some(ObjectIdSource::Structure);
                }
                for mut row in unplaced {
                    // What an undo brings back is in the slot it had.
                    match rows.iter().position(|held| held.gone && held.same_content(&row)) {
                        Some(slot) => {
                            row.bounds = rows[slot].bounds;
                            rows[slot] = Arc::new(row);
                        }
                        None => rows.push(Arc::new(row)),
                    }
                }
            }
        }
        if touched {
            self.placements = Placements::in_blocks(rows, Arc::clone(&before.placements.kinds));
        }
        out
    }

    /// Halo 4: the merge of a BSP's `structure metadata` deletes the rows that
    /// an earlier one left in the scenario.
    fn is_replaced_by_metadata(&self, row: &Placement) -> bool {
        let has_metadata = |bsp: BspIndex| self.bsps.get(usize::from(bsp)).is_some_and(|bsp| bsp.structure_metadata.is_some());
        self.structure_meta.is_some() && row.id_source == Some(ObjectIdSource::Structure) && row.origin_bsp.is_some_and(has_metadata)
    }

    /// What an edit did to each placement, once per slot. `same_lists`: the
    /// object names and the device groups are the same.
    fn changed_placements(&self, after: &ScenarioModel, scale: ScaleEdit, same_lists: bool) -> Vec<PlacedChange> {
        let mut changes = Vec::new();
        for (slot, now) in (0..).map(PlacementSlot).zip(after.placements.rows.iter()) {
            let was = self.placements.get(slot.at()).filter(|row| !row.gone);
            let kind = match (was, now.gone) {
                (None, true) => None,
                (None, false) => Some(PlacedKind::Added),
                (Some(_), true) => Some(PlacedKind::Gone),
                (Some(was), false) if same_lists && Arc::ptr_eq(was, now) => None,
                (Some(was), false) => self.placed_kind(was, after, now, scale),
            };
            changes.extend(kind.map(|kind| PlacedChange { slot, kind }));
        }
        changes
    }

    /// What became of a placement that still stands; `None`: nothing. Names
    /// are the same by their text, whatever their numbers.
    fn placed_kind(&self, was: &Placement, after: &ScenarioModel, now: &Placement, scale: ScaleEdit) -> Option<PlacedKind> {
        let text = |model: &ScenarioModel, name: u16| model.object_names.get(usize::from(name)).map(|name| name.name.clone());
        let parent = |model: &ScenarioModel, row: &Placement| {
            row.parent.as_ref().map(|parent| (text(model, parent.name), parent.parent_marker.clone(), parent.connection_marker.clone()))
        };
        let same_parent = parent(self, was) == parent(after, now);
        let same_device = self.is_same_device(was.device.as_ref(), after, now.device.as_ref());
        if let Some(why) = was.why_rebuilt(now, same_parent, same_device) {
            return Some(PlacedKind::Rebuilt(why));
        }
        if was.scale_or_one() != now.scale_or_one() {
            match scale {
                ScaleEdit::None => {}
                ScaleEdit::Rebuild => return Some(PlacedKind::Rebuilt("scale")),
                ScaleEdit::Transform => return Some(PlacedKind::Scaled),
            }
        }
        if !was.stands_as(now) {
            return Some(PlacedKind::Moved);
        }
        let same_name = was.name.map(|name| text(self, name)) == now.name.map(|name| text(after, name));
        let same = same_name && was.block_index == now.block_index && was.editor_folder == now.editor_folder && was.editing_bsp == now.editing_bsp && was.scale.to_bits() == now.scale.to_bits();
        (!same).then_some(PlacedKind::Data)
    }
}

// A model is built on a worker and handed back.
const _: fn() = || {
    fn send<T: Send + Sync>() {}
    send::<ScenarioModel>();
};

// ---------------------------------------------------------------------------
// A scenario opened alone

/// Rename every region and batch of a loaded model to one region — the shape the
/// scenario composite wants, where each BSP is a single toggle.
pub fn rebrand_model_region(
    preview: &mut LoadedRenderModel,
    region_name: &str,
) {
    for batch in &mut preview.batches {
        region_name.clone_into(&mut batch.region_name);
        "default".clone_into(&mut batch.permutation_name);
    }
    preview.regions = vec![RenderModelPreviewRegion {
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

/// A scenario opened on its own: a composite of the structure BSPs in
/// `selection` (indices into [`ScenarioModel::bsps`]), each loaded
/// render-only and landing as one region, so the region list doubles as the
/// per-BSP toggle. Nothing loads until something is selected: a campaign
/// scenario's full BSP set is far too much to parse unasked. One BSP that
/// will not read is noted, and the rest still show.
pub fn scenario_object(tags: &Tags, scenario: &ScenarioModel, selection: &[usize]) -> Result<LoadedObject, String> {
    if scenario.bsps.is_empty() {
        return Err("This scenario lists no structure BSPs.".to_owned());
    }
    let paths: Vec<Option<String>> = scenario.bsps.iter().map(|bsp| bsp.structure.as_ref().map(|structure| structure.path.clone())).collect();
    let whole = LoadedRenderModel { game: Some(scenario.game), generation: Some(scenario.game.generation()), ..LoadedRenderModel::default() };
    let mut whole = PlainMesh::new(whole);
    for &index in selection {
        let Some(structure) = scenario.bsps.get(index).and_then(|bsp| bsp.structure.as_ref()) else { continue };
        // Render only: no other layer is decoded, so none can fail.
        match structure_bsp_geometry(structure, true, tags) {
            Ok(mut bsp) => {
                rebrand_model_region(&mut bsp, &bsp_region_name(&paths, index));
                if !append_bsp(&mut whole, bsp) {
                    tags.note(format!("{}: it no longer fits beside the BSPs before it", structure.path));
                }
            }
            Err(error) => tags.note(format!("{}: {error}", structure.path)),
        }
    }
    Ok(LoadedObject::of_mesh(&scenario.layers[0].key, whole.finish()))
}

/// Appends a plain BSP mesh. `structure_bsp_geometry` has already baked its
/// instance placements into the vertices. `false`: its vertices or materials
/// no longer fit their numbers, and nothing was added.
fn append_bsp(whole: &mut PlainMesh, bsp: LoadedRenderModel) -> bool {
    let materials = whole.model.materials.len();
    let Some(first_material) = u16::try_from(materials + bsp.materials.len()).ok().and(u16::try_from(materials).ok()) else { return false };
    let Some(base) = whole.push_vertices(bsp.vertices.iter().copied()) else { return false };
    for batch in bsp.batches {
        let (start, count) = (batch.index_start as usize, batch.index_count as usize);
        let indices = bsp.indices.get(start..start.saturating_add(count)).unwrap_or_default();
        let material_index = batch.material_index.saturating_add(first_material);
        whole.push_batch(base, indices.as_chunks::<3>().0.iter().copied(), RenderModelBatch { material_index, ..batch });
    }
    whole.model.materials.extend(bsp.materials);
    whole.model.errors.extend(bsp.errors);
    whole.model.error_sources.extend(bsp.error_sources);
    whole.model.regions.extend(bsp.regions);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::kit;

    #[test]
    fn placement_keeps_node_orientations_only_when_the_flag_is_set() {
        use blam_tags::TagFile;
        use blam_tags::test_kits::definition;

        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let path = definition(&format!("{}/scenario.json", game.as_str()));
            let mut tag = TagFile::new(&path).expect("scenario layout");
            let add = |tag: &mut TagFile, path: &str| {
                let mut root = tag.root_mut();
                root.field_path_mut(path).expect("field").as_block_mut().expect("block").add_element();
            };
            let set = |tag: &mut TagFile, path: &str, value: TagFieldData| {
                tag.root_mut().field_path_mut(path).expect("field").set(value).expect("value");
            };
            add(&mut tag, "scenery");
            add(&mut tag, "scenery[0]/object data/node orientations");
            let pose = "scenery[0]/object data/node orientations[0]";
            set(&mut tag, &format!("{pose}/node count"), TagFieldData::ShortInteger(1));
            add(&mut tag, &format!("{pose}/bit vector"));
            let bit = match game {
                GameId::Halo4 | GameId::Halo2Amp => TagFieldData::ByteInteger(1),
                GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => TagFieldData::CharInteger(1),
                GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => unreachable!(),
            };
            set(&mut tag, &format!("{pose}/bit vector[0]/data"), bit);
            for _ in 0..4 {
                add(&mut tag, &format!("{pose}/orientations"));
            }
            set(&mut tag, &format!("{pose}/orientations[3]/number"), TagFieldData::ShortInteger(i16::MAX));

            let maps = LayerMaps { names: Arc::default(), folders: Arc::default(), bsps: None, device_groups: 0 };
            for keep in [false, true] {
                {
                    let mut root = tag.root_mut();
                    let mut field = root.field_path_mut("scenery[0]/object data").expect("object data");
                    let mut object = field.as_struct_mut().expect("object data struct");
                    assert_eq!(object.set_flags("placement flags", &["store orientations"], keep), 1, "{game:?}");
                }
                let block = tag.root().field("scenery").and_then(|field| field.as_block()).expect("scenery");
                let mut reader = RowReader::new(PlacementSource::Scenario, &maps, &[], block);
                let placement = reader.placement(ObjectType::Scenery, &[], block.element(0).expect("scenery row"), 0);
                assert_eq!(placement.flags.store_orientations, keep, "{game:?}");
                let w = placement.stored_pose.as_ref().and_then(|pose| pose.nodes.first()).map(|(_, rotation)| rotation.w);
                assert_eq!(w, keep.then_some(1.0), "{game:?}");
                assert_eq!(placement.stored_pose.is_some(), keep, "{game:?}");
            }
        }
    }

    /// The game's walk of `node orientations`: node by node, a set rotation
    /// bit takes four numbers and a set translation bit three, rotations over
    /// 32767, translations times 15 over it. The control: a clear bit takes
    /// nothing (node 0's rotation, node 1's translation), and numbers that run
    /// short read nothing. (Ported from Baboon `next/games/halo3/objects.rs`.)
    #[test]
    fn stored_orientations_decode_as_the_game_walks_them() {
        use blam_tags::TagFile;
        use blam_tags::test_kits::definition;

        let read = |numbers: &[i16]| -> Option<StoredPose> {
            let mut tag = TagFile::new(definition(&format!("{}/scenario.json", GameId::Halo3.as_str()))).expect("scenario layout");
            let add = |tag: &mut TagFile, path: &str| {
                tag.root_mut().field_path_mut(path).expect("field").as_block_mut().expect("block").add_element();
            };
            let set = |tag: &mut TagFile, path: &str, value: TagFieldData| {
                tag.root_mut().field_path_mut(path).expect("field").set(value).expect("value");
            };
            add(&mut tag, "scenery");
            add(&mut tag, "scenery[0]/object data/node orientations");
            let pose = "scenery[0]/object data/node orientations[0]";
            set(&mut tag, &format!("{pose}/node count"), TagFieldData::ShortInteger(2));
            add(&mut tag, &format!("{pose}/bit vector"));
            // Node 1's rotation (bit 1) and node 0's translation (bit 2, past the two rotation bits).
            set(&mut tag, &format!("{pose}/bit vector[0]/data"), TagFieldData::CharInteger(0b0110));
            for (at, number) in numbers.iter().enumerate() {
                add(&mut tag, &format!("{pose}/orientations"));
                set(&mut tag, &format!("{pose}/orientations[{at}]/number"), TagFieldData::ShortInteger(*number));
            }
            let root = tag.root();
            StoredPose::read(root.field_path("scenery[0]/object data/node orientations").expect("node orientations"))
        };
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
        let numbers = [32767, 0, -32767, 0, 0, 23170, 23170];
        let pose = read(&numbers).expect("reads");
        assert_eq!(pose.node_count, 2);
        assert_eq!(pose.nodes.len(), 1, "node 0 keeps its default rotation: {pose:?}");
        assert_eq!(pose.translations.len(), 1, "node 1 keeps its default translation: {pose:?}");
        let (node, t) = pose.translations[0];
        assert!(node == 0 && near([t.i, t.j, t.k], [15.0, 0.0, -15.0]), "{t:?}");
        let (node, q) = pose.nodes[0];
        let half = std::f32::consts::FRAC_1_SQRT_2;
        assert!(node == 1 && near([q.i, q.j, q.k], [0.0, 0.0, half]) && (q.w - half).abs() < 1e-3, "{q:?}");
        assert_eq!(read(&numbers[..6]), None, "the numbers run short");
    }

    fn row(kind: ObjectType, block_index: u32) -> Placement {
        Placement {
            kind,
            definition: None,
            palette: None,
            name: None,
            position: RealPoint3d::default(),
            rotation: RealEulerAngles3d::default(),
            scale: 0.0,
            flags: PlacementFlags::default(),
            stored_can_attach: BspMask::EMPTY,
            manual_bsps: BspMask::EMPTY,
            origin_bsp: None,
            editing_bsp: None,
            unique_id: block_index,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: None,
            bsp_policy: BspPolicy::Default,
            stored_pose: None,
            light_airprobe: None,
            lightmap_policy: None,
            light_channels: u32::MAX,
            sound: None,
            block_index,
            bounds: None,
            gone: false,
        }
    }

    fn keys(rows: &[(u64, u32)]) -> Vec<RowKey> {
        rows.iter().map(|&(print, unique_id)| RowKey { print, unique_id }).collect()
    }

    /// Halo CE loads a level as Sapien opens it: the parent's placements only.
    /// The tag build's merge of a10's children would place x10's
    /// `pelican_astral` and x20's `halo` ring in the level.
    #[test]
    fn halo1_level_leaves_child_scenarios_unmerged() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let level = ScenarioModel::load(&kit.tags(), "levels\\a10\\a10").expect("a10");
        let places = |tag: &str| level.placements.living().any(|(_, row)| row.definition.as_ref().is_some_and(|definition| definition.path == tag));
        assert_eq!(level.layers.len(), 1);
        assert!(level.placements.living_count() > 0);
        assert!(level.placements.living().all(|(_, row)| row.source == PlacementSource::Scenario));
        assert!(!places("vehicles\\pelican\\pelican_astral") && !places("scenery\\halo\\halo"));
    }

    #[test]
    fn a_row_is_known_by_its_id_wherever_it_moves() {
        let old = keys(&[(10, 1), (20, 2), (30, 3)]);
        // Deleted from the middle, and a new one at the end.
        assert_eq!(match_rows(&old, &keys(&[(10, 1), (30, 3), (40, 4)]), true), [Some(0), Some(2), None]);
        // Reordered, and one of them edited as well.
        assert_eq!(match_rows(&old, &keys(&[(31, 3), (10, 1), (20, 2)]), true), [Some(2), Some(0), Some(1)]);
        // Its id itself was edited: it is the one at its place.
        assert_eq!(match_rows(&old, &keys(&[(10, 1), (21, 9), (30, 3)]), true), [Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn a_row_without_an_id_is_known_by_its_content() {
        let old = keys(&[(10, 0), (20, 0), (30, 0)]);
        assert_eq!(match_rows(&old, &keys(&[(30, 0), (10, 0), (20, 0)]), false), [Some(2), Some(0), Some(1)]);
        assert_eq!(match_rows(&old, &keys(&[(10, 0), (25, 0), (30, 0)]), false), [Some(0), Some(1), Some(2)]);
    }

    /// Whatever has a slot keeps it, and every type stays together.
    #[test]
    fn pushed_and_deleted_rows_keep_the_creation_order() {
        let (scenery, crates) = (ObjectType::Scenery, ObjectType::Crate);
        let mut placements = Placements::new(vec![row(scenery, 0), row(scenery, 1), row(crates, 0)]);
        assert_eq!(placements.push(row(scenery, FIRST_COPIED_ROW)), PlacementSlot(3));
        placements.edit(PlacementSlot(0)).gone = true;
        let slots = |placements: &Placements| placements.living().map(|(slot, _)| slot.0).collect::<Vec<_>>();
        assert_eq!(slots(&placements), [1, 3, 2]);
        assert_eq!((placements.living_count(), placements.slots()), (3, 4));
        // The same from the rows alone, as an edit leaves them.
        let again = Placements::in_blocks(placements.rows.to_vec(), Arc::clone(&placements.kinds));
        assert_eq!(slots(&again), [1, 3, 2]);
    }

    /// An edit writes a layer's own numbers, not the merged ones.
    #[test]
    fn a_layer_finds_its_own_numbers() {
        assert_eq!(own_number(&[Some(4), None, Some(7)], 7), Some(2));
        assert_eq!(own_number(&[Some(4), None, Some(7)], 5), None);
    }

    /// H3 Sapien 0x1403EDD80: a row goes to the BSP it names, and one that
    /// names none is used for a BSP without a row, emptied.
    #[test]
    fn cluster_data_stands_by_bsp() {
        let tag = |path: &str| Some(TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: path.to_owned() });
        let bsp = |path: &str| ScenarioBsp { structure: tag(path), ..ScenarioBsp::default() };
        let data = |path: &str| ScenarioClusterData { bsp: tag(path), centroids: vec![RealPoint3d::default()], ..ScenarioClusterData::default() };
        let ordered = order_cluster_data(vec![data("gone"), data("a")], &[bsp("a"), bsp("b")], GameId::Halo3);
        let found: Vec<_> = ordered.iter().map(|row| (row.bsp.clone(), row.centroids.len())).collect();
        assert_eq!(found, [(tag("a"), 1), (tag("b"), 0)]);
    }

    #[test]
    fn halo2_shares_the_cluster_skim_with_environment_objects() {
        use blam_tags::TagFile;
        use blam_tags::test_kits::definition;
        use crate::tag_files::test_kits::documents;

        let tag = |name| TagFile::new(definition(&format!("halo2_mcc/{name}.json"))).expect("tag layout");
        let add = |tag: &mut TagFile, path: &str| {
            tag.root_mut().field_path_mut(path).expect(path).as_block_mut().expect("block").add_element()
        };
        let set = |tag: &mut TagFile, path: &str, value| {
            tag.root_mut().field_path_mut(path).expect(path).set(value).expect("field value");
        };
        let mut scenario = tag("scenario");
        for path in ["measured", "missing_bsp", "without_cluster_row"] {
            let index = add(&mut scenario, "structure bsps");
            let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"sbsp"), path.to_owned())) };
            set(&mut scenario, &format!("structure bsps[{index}]/structure bsp"), TagFieldData::TagReference(reference));
        }
        add(&mut scenario, "scenario cluster data");
        add(&mut scenario, "scenario cluster data");

        let structure = |id| {
            let mut bsp = tag("scenario_structure_bsp");
            add(&mut bsp, "clusters");
            add(&mut bsp, "environment objects");
            set(&mut bsp, "environment objects[0]/unique id", TagFieldData::LongInteger(id));
            set(&mut bsp, "environment objects[0]/exported object type", TagFieldData::Tag(u32::from_be_bytes(*b"scen")));
            bsp
        };
        let kit = documents(GameId::Halo2, vec![
            (b"scnr", "map", scenario),
            (b"sbsp", "measured", structure(10)),
            (b"sbsp", "without_cluster_row", structure(20)),
        ]);
        let tags = kit.tags_with_load_stats();
        let model = ScenarioModel::load(&tags, "map").expect("scenario loads even with a missing BSP");

        let stale: Vec<_> = model.cluster_data.iter().map(|row| row.halo2_stale).collect();
        assert_eq!(stale, [Some(true), Some(false)]);
        let objects: Vec<_> = model.placements.living().map(|(_, row)| (row.origin_bsp, row.unique_id)).collect();
        assert_eq!(objects, [(Some(0), 10), (Some(2), 20)]);
        assert!(tags.report().notes().iter().any(|note| note.contains("missing_bsp")));
        assert_eq!(tags.load_stats().unwrap().skim_requests, 4, "one shared skim, two failed requests, and one environment-only skim");
    }

    /// Which field of a placement makes the object anew, which only moves it,
    /// which changes what the picture does not show, and what the load
    /// computes (attach flags, bounds, row number), which is no change at all.
    #[test]
    fn each_placement_change_is_classified_by_what_it_changes() {
        let loaded = row(ObjectType::Scenery, 0);
        let changed = |edit: fn(&mut Placement)| {
            let mut now = loaded.clone();
            edit(&mut now);
            now
        };
        let rebuilt = |now: &Placement| loaded.why_rebuilt(now, loaded.parent == now.parent, loaded.device == now.device);
        assert_eq!(rebuilt(&loaded), None);
        assert!(loaded.same_content(&loaded));

        type Edit = fn(&mut Placement);
        let rebuilds: [(Edit, &str); 8] = [
            (|p| p.kind = ObjectType::Crate, "type"),
            (|p| p.definition = Some(TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "other".to_owned() }), "definition"),
            (|p| p.palette = Some(1), "definition"),
            (|p| p.unique_id = 8, "unique id"),
            (|p| p.flags.dead = true, "flags"),
            (|p| p.variant = Some("blue".to_owned()), "variant"),
            (|p| p.change_colors = Some([RealRgbColor { red: 1.0, green: 0.0, blue: 0.0 }; 4]), "change colors"),
            (|p| p.parent = Some(ParentRef { name: 1, ..Default::default() }), "parent"),
        ];
        for (edit, why) in rebuilds {
            assert_eq!(rebuilt(&changed(edit)), Some(why));
        }
        // A rebuild wins over a move made with it.
        let both = changed(|p| {
            p.position.x = 9.0;
            p.variant = Some("blue".to_owned());
        });
        assert_eq!(rebuilt(&both), Some("variant"));

        // Moved or turned: the same object, standing elsewhere.
        for edit in [(|p: &mut Placement| p.position.x += 2.0) as fn(&mut Placement), |p| p.rotation.yaw = 1.0] {
            let now = changed(edit);
            assert_eq!(rebuilt(&now), None);
            assert!(!loaded.stands_as(&now) && !loaded.same_content(&now));
        }
        // Scaled: neither rebuilt nor moved; what it is, is the game's scale rule.
        let scaled = changed(|p| p.scale = 2.0);
        assert!(rebuilt(&scaled).is_none() && loaded.stands_as(&scaled) && !loaded.same_content(&scaled));

        // Name and folder: the object stands as it was.
        for edit in [(|p: &mut Placement| p.name = Some(4)) as fn(&mut Placement), |p| p.editor_folder = Some(1)] {
            let now = changed(edit);
            assert!(rebuilt(&now).is_none() && loaded.stands_as(&now));
            assert!(!loaded.same_content(&now), "control: the data differs");
        }

        // What the load computes is no change.
        for edit in [
            (|p: &mut Placement| p.stored_can_attach = BspMask(3)) as fn(&mut Placement),
            |p| p.bounds = Some((RealPoint3d::default(), 2.0)),
            |p| p.block_index = 5,
        ] {
            assert!(loaded.same_content(&changed(edit)));
        }
    }

    type DocumentEdit = fn(&mut blam_tags::TagFile);

    /// An empty tag of `group` as `game` lays it out.
    fn empty_tag(game: GameId, group: &str) -> blam_tags::TagFile {
        let path = blam_tags::test_kits::definition(&format!("{}/{group}.json", game.as_str()));
        blam_tags::TagFile::new(&path).unwrap_or_else(|error| panic!("{group}: {error:?}"))
    }

    fn add_row(tag: &mut blam_tags::TagFile, path: &str) {
        tag.root_mut().field_path_mut(path).expect(path).as_block_mut().expect(path).add_element();
    }

    fn set_value(tag: &mut blam_tags::TagFile, path: &str, value: TagFieldData) {
        tag.root_mut().field_path_mut(path).expect(path).set(value).expect(path);
    }

    fn get_value(tag: &blam_tags::TagFile, path: &str) -> TagFieldData {
        tag.root().field_path(path).and_then(|field| field.value()).expect(path)
    }

    fn set_flag(tag: &mut blam_tags::TagFile, path: &str, option: &str, on: bool) {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).expect(path);
        field.flag_mut(option).unwrap_or_else(|| panic!("{path} has no {option}")).set(on).expect(path);
    }

    /// The string id at `path`, another name.
    fn rename(tag: &mut blam_tags::TagFile, path: &str) {
        let renamed = match get_value(tag, path) {
            TagFieldData::StringId(mut name) => {
                name.string.push_str("edited");
                TagFieldData::StringId(name)
            }
            TagFieldData::OldStringId(mut name) => {
                name.string.push_str("edited");
                TagFieldData::OldStringId(name)
            }
            other => panic!("{path} is no string id: {other:?}"),
        };
        set_value(tag, path, renamed);
    }

    /// The scenario of `documents` (the first) read from them alone, then
    /// `edit` made to document `which`: why the level is loaded again, if it is.
    fn reload_after(game: GameId, documents: Vec<([u8; 4], &'static str, blam_tags::TagFile)>, which: usize, edit: DocumentEdit) -> Option<String> {
        reload_after_change(game, documents, which, edit, false)
    }

    /// [`reload_after`], `on_disk`: the file changed on disk, which names no
    /// field.
    fn reload_after_change(
        game: GameId, documents: Vec<([u8; 4], &'static str, blam_tags::TagFile)>, which: usize, edit: DocumentEdit, on_disk: bool,
    ) -> Option<String> {
        change_after(game, documents, which, edit, on_disk).reload
    }

    /// What [`ScenarioModel::updated`] makes of the edit of [`reload_after_change`].
    fn change_after(
        game: GameId, mut documents: Vec<([u8; 4], &'static str, blam_tags::TagFile)>, which: usize, edit: DocumentEdit, on_disk: bool,
    ) -> ModelChange {
        use crate::tag_files::test_kits::{documents_in, open_document};
        let open = blam_tags::OpenTags::default();
        let kit = documents_in(game, &open);
        for (group, name, tag) in &documents {
            open_document(&kit, &open, *group, name, tag.clone());
        }
        let scenario = documents[0].1;
        let model = ScenarioModel::load(&kit.tags(), scenario).unwrap_or_else(|error| panic!("{}: {error:?}", game.as_str()));
        let (group, name, tag) = &mut documents[which];
        let key = kit.tags().key((&*group, *name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let before = kit.tags().raw(&key).unwrap_or_else(|error| panic!("{name}: {error}"));
        edit(tag);
        let parts = if on_disk { ChangedParts::Whole } else { ChangedParts::between(&before.tag, tag, 256) };
        open_document(&kit, &open, *group, name, tag.clone());
        let to = kit.tags().raw(&key).unwrap_or_else(|error| panic!("{name}: {error}")).version;
        let change = TagChange { tag: key, from: before.version, to, parts, cause: blam_tags::ChangeCause::Edit, settled: true };
        let (_, found) = model.updated(&kit.tags(), &[change]).unwrap_or_else(|error| panic!("{}: {error:?}", game.as_str()));
        found
    }

    /// A block the level reads once for all its places (sky, lights, decals,
    /// a palette of the clusters, cube maps, detail objects) or a BSP's tag:
    /// an edit of it loads the level again, in every game that has it. A
    /// start location does not (the control).
    #[test]
    fn an_edit_the_level_shows_reloads_it_in_every_game() {
        const ALL: &[GameId] = &[GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        const HALO2_ON: &[GameId] = &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        const GEN3: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        const LIGHT_VOLUMES: &[GameId] = &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];
        let nothing: DocumentEdit = |_| {};
        let cases: &[(&[GameId], DocumentEdit, DocumentEdit, Option<&str>)] = &[
            (ALL, nothing, |t| add_row(t, "skies"), Some("the skies changed")),
            (ALL, nothing, |t| add_row(t, "decals"), Some("the decals changed")),
            (&[GameId::HaloCe], nothing, |t| add_row(t, DETAIL_OBJECT_BLOCK), Some("the detail object palette changed")),
            (LIGHT_VOLUMES, nothing, |t| add_row(t, "light volumes"), Some("the light volumes changed")),
            (HALO2_ON, nothing, |t| add_row(t, "weather palette"), Some("a palette of the clusters changed")),
            (GEN3, nothing, |t| add_row(t, "camera fx palette"), Some("a palette of the clusters changed")),
            (GEN3, nothing, |t| add_row(t, CUBEMAP_BLOCK), Some("the cube maps changed")),
            (&[GameId::Halo2], nothing, |t| add_row(t, "decorators"), Some("the decorator cache changed")),
            (ALL, |t| add_row(t, BSP_BLOCK), |t| {
                let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"sbsp"), "edited".to_owned())) };
                set_value(t, "structure bsps[0]/structure bsp", TagFieldData::TagReference(reference));
            }, Some("a tag of a BSP changed")),
            (ALL, nothing, |t| add_row(t, "player starting locations"), None),
            // A value its flag lets the level read.
            (GEN3, |t| {
                add_row(t, "camera fx palette");
                set_flag(t, "camera fx palette[0]/flags", "force exposure", true);
            }, |t| set_value(t, "camera fx palette[0]/forced exposure", TagFieldData::Real(3.0)), Some("a palette of the clusters changed")),
            // Read of the tags beside the model (`structure_runtime_decals_halo4`).
            (&[GameId::Halo4, GameId::Halo2Amp], |t| add_row(t, "decals"), |t| {
                let angle = match get_value(t, "decals[0]/cull angle") {
                    TagFieldData::Angle(_) => TagFieldData::Angle(0.5),
                    _ => TagFieldData::Real(0.5),
                };
                set_value(t, "decals[0]/cull angle", angle);
            }, Some("the decals changed")),
            (&[GameId::Halo3], |t| add_row(t, BSP_BLOCK), |t| {
                let flags = get_value(t, "structure bsps[0]/cloned bsp flags").with_int(1).expect("flags");
                set_value(t, "structure bsps[0]/cloned bsp flags", flags);
            }, Some("the BSPs that share decorators changed")),
        ];
        for &(games, start, edit, why) in cases {
            for &game in games {
                let mut scenario = empty_tag(game, "scenario");
                start(&mut scenario);
                assert_eq!(reload_after(game, vec![(*b"scnr", "map", scenario.clone())], 0, nothing), None, "{}: read again", game.as_str());
                assert_eq!(reload_after(game, vec![(*b"scnr", "map", scenario)], 0, edit).as_deref(), why, "{}", game.as_str());
            }
        }
    }

    /// Halo 3 and ODST light objects by their zone set's chocolate mountain: a
    /// change of the mountain a zone set picks loads the level again, also
    /// when the file changed on disk and names no field.
    #[test]
    fn a_chocolate_mountain_changed_on_disk_reloads_the_level() {
        let edit: DocumentEdit = |t| {
            let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"chmt"), "edited".to_owned())) };
            set_value(t, "chocalate mountains[0]/chocalate mountain", TagFieldData::TagReference(reference));
        };
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let mut scenario = empty_tag(game, "scenario");
            add_row(&mut scenario, "chocalate mountains");
            add_row(&mut scenario, "zone sets");
            let first = get_value(&scenario, "zone sets[0]/chocalate mountain override").with_int(0).expect("a block index");
            set_value(&mut scenario, "zone sets[0]/chocalate mountain override", first);
            for on_disk in [false, true] {
                let why = reload_after_change(game, vec![(*b"scnr", "map", scenario.clone())], 0, edit, on_disk);
                assert_eq!(why.as_deref(), Some("the zone set's chocolate mountain changed"), "{} on disk: {on_disk}", game.as_str());
            }
            let nothing: DocumentEdit = |_| {};
            assert_eq!(reload_after_change(game, vec![(*b"scnr", "map", scenario)], 0, nothing, true), None, "{}: the same content", game.as_str());
        }
    }

    /// An edit of what the level does not read (a name, a value whose flag is
    /// off, a reference's letter case, a palette row nothing uses) loads
    /// nothing again and takes no part the level edit loads again for
    /// (`level_edit::LOADED_ONCE`).
    #[test]
    fn an_edit_the_level_does_not_show_reloads_nothing() {
        const ALL: &[GameId] = &[GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        const GEN3: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        const HALO3: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst];
        const HALO4: &[GameId] = &[GameId::Halo4, GameId::Halo2Amp];
        const GEN3_BEFORE_4: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];
        const LOADS: ScenarioParts = ScenarioParts::SETTINGS
            .or(ScenarioParts::SKIES)
            .or(ScenarioParts::LIGHTS)
            .or(ScenarioParts::DECALS)
            .or(ScenarioParts::CUBEMAPS)
            .or(ScenarioParts::CLUSTER_PALETTES)
            .or(ScenarioParts::META)
            .or(ScenarioParts::FLOCKS);
        let cases: &[(&str, &[GameId], DocumentEdit, DocumentEdit)] = &[
            ("a start location", ALL, |t| add_row(t, "player starting locations"), |t| {
                set_value(t, "player starting locations[0]/position", TagFieldData::RealPoint3d(RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }));
            }),
            ("a reference's letter case", GEN3, |t| {
                let named = |group: &[u8; 4]| TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*group), r"levels\sky".to_owned())) });
                set_value(t, "camera effects", named(b"cfxs"));
                set_value(t, "global screen effect", named(b"efsc"));
            }, |t| {
                let named = |group: &[u8; 4]| TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*group), r"Levels\Sky".to_owned())) });
                set_value(t, "camera effects", named(b"cfxs"));
                set_value(t, "global screen effect", named(b"efsc"));
            }),
            ("a fog palette's name", &[GameId::Halo2], |t| add_row(t, "atmospheric fog palette"), |t| rename(t, "atmospheric fog palette[0]/name")),
            ("a camera fx palette's name", GEN3, |t| add_row(t, "camera fx palette"), |t| rename(t, "camera fx palette[0]/name")),
            ("an exposure with its flag clear", GEN3, |t| add_row(t, "camera fx palette"), |t| {
                set_value(t, "camera fx palette[0]/forced exposure", TagFieldData::Real(3.0));
            }),
            ("a bloom override no game reads", GEN3, |t| add_row(t, "camera fx palette"), |t| {
                set_flag(t, "camera fx palette[0]/flags", "override bloom intensity", true);
            }),
            ("a mountain no zone set picks", HALO3, |t| {
                add_row(t, "zone sets");
                add_row(t, "chocalate mountains");
            }, |t| {
                let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"chmt"), "edited".to_owned())) };
                set_value(t, "chocalate mountains[0]/chocalate mountain", TagFieldData::TagReference(reference));
            }),
            ("a flock's name", GEN3_BEFORE_4, |t| add_row(t, "flocks"), |t| rename(t, "flocks[0]/flock name")),
            ("the bucket of a decal nothing places", HALO4, |t| add_row(t, "decal palette"), |t| {
                let size = get_value(t, "decal palette[0]/max static bucket size").with_int(64).expect("a number");
                set_value(t, "decal palette[0]/max static bucket size", size);
            }),
        ];
        for &(name, games, start, edit) in cases {
            for &game in games {
                let mut scenario = empty_tag(game, "scenario");
                start(&mut scenario);
                let found = change_after(game, vec![(*b"scnr", "map", scenario)], 0, edit, false);
                assert_eq!(found.reload, None, "{}: {name}", game.as_str());
                assert!(!found.parts.has(LOADS), "{}: {name}: {:?}", game.as_str(), found.parts);
            }
        }
    }

    /// A resource's `structure references` give its rows other BSPs. The rows
    /// follow and the level stays; a row added behind the others moves nothing.
    #[test]
    fn a_resource_that_lists_other_bsps_moves_only_its_rows() {
        const SPLIT: &str = "scenario resources[0]/new split resources";
        let game = GameId::HaloReach;
        let bsp = |name: &str| TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"sbsp"), name.to_owned())) });
        let mut scenario = empty_tag(game, "scenario");
        for (index, name) in ["b0", "b1"].into_iter().enumerate() {
            add_row(&mut scenario, BSP_BLOCK);
            set_value(&mut scenario, &format!("{BSP_BLOCK}[{index}]/structure bsp"), bsp(name));
        }
        add_row(&mut scenario, "scenario resources");
        add_row(&mut scenario, SPLIT);
        let named = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"*cen"), "sceneries".to_owned())) };
        set_value(&mut scenario, &format!("{SPLIT}[0]/scenery resource"), TagFieldData::TagReference(named));
        let mut resource = empty_tag(game, "scenario_scenery_resource");
        add_row(&mut resource, "structure references");
        set_value(&mut resource, "structure references[0]/structure bsp", bsp("b0"));
        add_row(&mut resource, "scenerys");
        let origin = "scenerys[0]/object data/object id/origin bsp index";
        let first = get_value(&resource, origin).with_int(0).expect("a block index");
        set_value(&mut resource, origin, first);

        let documents = || vec![(*b"scnr", "map", scenario.clone()), (*b"*cen", "sceneries", resource.clone())];
        let moved = change_after(game, documents(), 1, |t| {
            let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"sbsp"), "b1".to_owned())) };
            set_value(t, "structure references[0]/structure bsp", TagFieldData::TagReference(reference));
        }, false);
        assert_eq!(moved.reload, None);
        assert_eq!(moved.placements, [PlacedChange { slot: PlacementSlot(0), kind: PlacedKind::Rebuilt("bsp placement") }]);
        let appended = change_after(game, documents(), 1, |t| add_row(t, "structure references"), false);
        assert_eq!((appended.reload, appended.placements), (None, Vec::new()));
        assert!(appended.parts.has(ScenarioParts::PLACEMENTS), "the attach pass runs over the rows read again");
    }

    /// Reach's dumplings come from the resource the scenario names: an edit
    /// there loads the level again, one of the scenario's stale copy does not.
    #[test]
    fn reach_dumplings_follow_the_resource_that_replaces_them() {
        const SPLIT: &str = "scenario resources[0]/new split resources";
        let game = GameId::HaloReach;
        let mut scenario = empty_tag(game, "scenario");
        add_row(&mut scenario, "scenario resources");
        add_row(&mut scenario, SPLIT);
        add_row(&mut scenario, "atmosphere dumplings");
        let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"dmp*"), "dumplings".to_owned())) };
        set_value(&mut scenario, &format!("{SPLIT}[0]/dumpling reference resource"), TagFieldData::TagReference(reference));
        let mut resource = empty_tag(game, "scenario_dumplings_resource");
        add_row(&mut resource, "atmosphere dumplings");
        let documents = || vec![(*b"scnr", "map", scenario.clone()), (*b"dmp*", "dumplings", resource.clone())];
        let higher: DocumentEdit = |t| set_value(t, "atmosphere dumplings[0]/dumpling/height", TagFieldData::Real(2.0));
        assert_eq!(reload_after(game, documents(), 0, higher), None, "the scenario's own copy");
        assert_eq!(reload_after(game, documents(), 1, higher).as_deref(), Some("a palette of the clusters changed"), "the resource's");
    }
}
