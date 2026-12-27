//! The loaded level: the active BSPs with their collision, portals and
//! lightmaps, the objects created for them, and what the renderer, the app and
//! the sound read of them (Ares `scenario/scenario_zone_state.cpp`).
//!
//! [`LoadedLevel::load`] does what Sapien does when it opens a scenario:
//!
//! 1. the scenario with its resources or children merged, its zone sets run
//!    through the editor's postprocess, and Sapien's first selection (zone set
//!    0; Halo CE and Halo 2 BSP 0);
//! 2. each active BSP, side by side: its structure (Halo 4 and Halo 2
//!    Anniversary: with its prefabs), the lightmap that belongs to it, its drawn
//!    meshes, its lighting info and its instance imposters;
//! 3. the zone set's PVS, made again where it is stale, and the portal graph;
//! 4. the placements' bounding spheres, the tools' attach pass and the objects
//!    Sapien creates; then the doors these leave closed;
//! 5. the assembly, the objects' models and the water, side by side; the flocks;
//!    last the light samples, which need all of it.
//!
//! [`Level::load`] stops after the fourth step without the doors.
//!
//! A BSP's part of step 2 knows only the scenario and its own tags. Runtime
//! collision reads the raw structure, but loose Halo 3-era geometry can read
//! its own ranges without keeping the raw structure alive. This step never
//! sees a [`Level`].
//!
//! A load that is given the level on show takes over the scenario and every BSP
//! whose tags are still the same versions (`BspKey`).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use blam_tags::game::GameId;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d};
use blam_tags::paths::strip_extension_ignore_ascii_case;
use blam_tags::tag_files::TagFileName;
use blam_tags::{TagKey, TagLoadError, TagReadList, TagVersion};
use blam_tags_definitions::runtime::TagReference;

use crate::ai::ai_flocks::place_flocks;
use crate::cubemaps::cubemap::level_cubemaps;
use crate::geometry::geometry_definitions::{GeometrySource, LevelGeometry, level_geometry};
use crate::geometry::water::{WaterPart, reach_lightmap_water};
use crate::objects::object_definitions::ObjectDefinition;
use crate::objects::object_placement::{
    CreatedObject, CreationOptions, LevelObjects, MadeObject, ObjectInputs, ObjectType, level_objects, object_placement_attach, objects_create_from_scenario,
};
use crate::physics::collisions::{BspCollision, LeafLocator, LevelCollision};
use crate::physics::havok_environment_halo4::HavokGroupFilter;
use crate::physics::water_physics::{WaterRules, WaterVolumes};
use crate::render::rasterizer_performance_throttles::{LevelThrottles, PerformanceThrottles};
use crate::render::render_objects_static_lighting::ObjectLighter;
use crate::scenario::level_media::LevelMedia;
use crate::scenario::level_wind::LevelWind;
use crate::scenario::par_map::par_map;
use crate::scenario::scenario::{PlayerStart, ScenarioError, ScenarioModel};
use crate::scenario::scenario_constants::{BspIndex, BspMask, PlacementSlot};
use crate::scenario::scenario_layers::ScenarioLayers;
use crate::scenario::scenario_level_assembly::LevelAssembly;
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapValidity, lightmap_bsp_validity};
use crate::scenario::scenario_lightmap_reach::{ReachBspLightingCache, UberLightBsps};
use crate::scenario::scenario_pvs::scenario_zone_set_pvs_repair;
use crate::scenario::scenario_rules::PlacementBounds;
use crate::scenario::scenario_sky::ScenarioSky;
use crate::scenario::scenario_zone_sets::{BspSelection, ZoneSetMode, active_bsps, sapien_initial_selection, scenario_postprocess_zone_sets};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_instance_groups_halo4::{InstanceGroups, structure_instance_groups_build_halo4};
use crate::structures::structure_instance_imposters_reach::BspInstanceImposters;
use crate::structures::structure_lighting_info_halo4::Halo4LightingInfo;
use crate::structures::structure_lighting_info_reach::StructureLightingInfo;
use crate::structures::structure_prefabs_halo4::{StructurePrefabReport, structure_prefab_merge_halo4_with_dependencies};
use crate::structures::structure_seams::SeamMap;
use crate::structures::structures::{StructureBspModel, StructureError, remap_surfaces};
use crate::tag_files::Tags;
use crate::visibility::structure_visibility::{StructureVisibility, portal_graph};
use crate::visibility::visibility_collection::PortalGraph;
use crate::visibility::visibility_doors_level::{LevelDoors, level_doors};

/// The simulation side of a level. Everything is shared: a clone is a dozen
/// counts.
#[derive(Clone)]
pub struct Level {
    pub scenario: Arc<ScenarioModel>,
    /// What the load selected: Sapien's first selection unless another was
    /// asked for.
    pub selection: BspSelection,
    pub active: BspMask,
    pub creation: CreationOptions,
    /// The active BSPs, ascending. One whose tag cannot be read is missing.
    pub bsps: Vec<Arc<LoadedBsp>>,
    pub collision: Arc<LevelCollision>,
    pub portals: Arc<PortalGraph>,
    pub seams: Arc<SeamMap>,
    /// The creation order of the load, then what edits added. An index is never
    /// reused or moved: `ObjectOrigin::Placed::created`. An object an edit took
    /// away stays in its place with `gone` set.
    pub objects: Arc<Vec<CreatedObject>>,
    pub wind: Arc<LevelWind>,
    pub media: Arc<LevelMedia>,
    /// ODST: the startup objects that Sapien left where they stood when an edit
    /// moved their row out of the BSPs (`0x1409FC4B0`), by slot, with that
    /// place. Sapien never loads the level again for an edit, so a reload puts
    /// them there again.
    pub odst_kept: Arc<BTreeMap<PlacementSlot, KeptPlace>>,
}

/// Where an object stands whose row says otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeptPlace {
    pub position: RealPoint3d,
    pub rotation: RealEulerAngles3d,
    pub scale: f32,
}

impl KeptPlace {
    pub fn of(row: &crate::scenario::scenario::Placement) -> Self {
        Self { position: row.position, rotation: row.rotation, scale: row.scale }
    }
}

impl Level {
    /// The level without what is drawn or heard of it, for tests and for tools
    /// that only ask where things are.
    pub fn load(tags: &Tags, inputs: &LevelInputs<'_>) -> Result<Self, LevelError> {
        Ok(read_level(tags, inputs, &mut Clock::start(), false)?.level)
    }

    /// The active BSP `index`.
    pub fn bsp(&self, index: BspIndex) -> Option<&Arc<LoadedBsp>> {
        self.bsps.iter().find(|bsp| bsp.index == index)
    }

    /// The cluster of the leaf that holds `point`, of the lowest active BSP
    /// that has one.
    pub fn cluster_at(&self, point: [f32; 3]) -> Option<ClusterReference> {
        let [x, y, z] = point;
        LeafLocator::cluster_at(&*self.collision, self.active, RealPoint3d { x, y, z })
    }
}

/// One BSP with its lightmap. The next load takes it over when its `BspKey`
/// is the same.
#[derive(Clone)]
pub struct LoadedBsp {
    pub index: BspIndex,
    pub(crate) key: BspKey,
    pub structure: Arc<StructureBspModel>,
    /// The drawn meshes, in shared buffers: the same that the scene, the light
    /// samplers and picking hold. Nothing else keeps vertices.
    pub geometry: LevelGeometry,
    /// Halo CE's of the BSP itself, Halo 2's of its row, later the scenario's
    /// `Lbsp`, when it is valid for this structure.
    pub lightmap: Option<Arc<LightmapBsp>>,
    /// The cached tag form when this level renumbers the lightmap's IDs.
    /// The runtime cache checks its bitmap dependencies on a zone switch.
    unmapped_lightmap: Option<Arc<LightmapBsp>>,
    pub lightmap_validity: Option<LightmapValidity>,
    /// Finished water from the selected loose Reach lightmap, when read
    /// successfully with its geometry. The skim is released before this BSP.
    reach_water: Option<Box<[WaterPart]>>,
    /// Built from this BSP's selected, remapped lightmap and instance count.
    /// Unchanged BSPs carry it across zone handoffs.
    pub(crate) reach_lighting: Option<Arc<ReachBspLightingCache>>,
    /// Halo 4 and Halo 2 Anniversary: what the prefab merge did. `structure`
    /// already holds the merged instances, meshes and materials.
    pub prefabs: Option<Arc<StructurePrefabReport>>,
    /// Halo 4 and Halo 2 Anniversary: made over the merged instances, for the
    /// loose tag's own are stale; without a merge, and in Reach, the stored
    /// ones (`structure.instance_groups`).
    pub instance_groups: Option<Arc<InstanceGroups>>,
    pub lighting_info: BspLightingInfo,
    pub imposters: Option<Arc<BspInstanceImposters>>,
}

impl LoadedBsp {
    pub(crate) fn reach_water(&self, scenario: &ScenarioModel, tags: &Tags) -> Option<&[WaterPart]> {
        let water = self.reach_water.as_deref()?;
        let lightmap = self.key.lightmap.as_ref()?;
        (lightmap.store == tags.kit().store().id() && self.key.is_current(scenario, tags)).then_some(water)
    }
}

/// The finished `scenario_structure_lighting_info` of a BSP.
#[derive(Clone, Default)]
pub enum BspLightingInfo {
    #[default]
    None,
    Reach(Arc<StructureLightingInfo>),
    Halo4(Arc<Halo4LightingInfo>),
}

impl BspLightingInfo {
    /// Whether both are one and the same form.
    fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::Reach(own), Self::Reach(others)) => Arc::ptr_eq(own, others),
            (Self::Halo4(own), Self::Halo4(others)) => Arc::ptr_eq(own, others),
            (Self::None | Self::Reach(_) | Self::Halo4(_), _) => false,
        }
    }
}

/// What a [`LoadedBsp`] was made from. The same key, the same content: the
/// versions of the `sbsp`, of its lightmap, lighting info and imposters and of
/// the prefab tags and BSPs the merge consulted, the BSP's index and the game.
#[derive(Clone, Debug)]
pub(crate) struct BspKey {
    game: GameId,
    index: BspIndex,
    /// What the scenario names: the structure, its lighting info, Halo 2's
    /// lightmap, the scenario's lightmap.
    named: [Option<TagReference>; 4],
    /// The tag of [`LoadedBsp::lightmap`].
    lightmap: Option<TagKey>,
    tags: Vec<(TagReference, TagVersion)>,
}

/// By [`TagVersion::same`]: a file whose disk did not answer is equal to
/// nothing, itself included, and its BSP is read again.
impl PartialEq for BspKey {
    fn eq(&self, other: &Self) -> bool {
        self.game == other.game
            && self.index == other.index
            && self.named == other.named
            && self.lightmap == other.lightmap
            && self.tags.len() == other.tags.len()
            && self.tags.iter().zip(&other.tags).all(|((tag, version), (other_tag, other_version))| tag == other_tag && version.same(other_version))
    }
}

impl BspKey {
    fn of(scenario: &ScenarioModel, index: BspIndex, lightmap: Option<TagKey>, made_from: Vec<TagReference>, tags: &Tags) -> Self {
        let row = scenario.bsps.get(usize::from(index));
        let named = [
            row.and_then(|row| row.structure.clone()),
            row.and_then(|row| row.lighting_info.clone()),
            row.and_then(|row| row.lightmap.clone()),
            scenario.settings.lightmap.clone(),
        ];
        let versioned = |tag: TagReference| {
            let version = version_of(tags, &tag);
            (tag, version)
        };
        let tags = made_from.into_iter().map(versioned).collect();
        Self { game: scenario.game, index, named, lightmap, tags }
    }

    /// Whether this job would read the same BSP again. All its tags are in the
    /// job's read list afterwards.
    fn is_current(&self, scenario: &ScenarioModel, tags: &Tags) -> bool {
        let made_from = self.tags.iter().map(|(tag, _)| tag.clone()).collect();
        *self == Self::of(scenario, self.index, self.lightmap.clone(), made_from, tags)
    }
}

/// The version this job sees of `tag`. Noted like a load, nothing is parsed.
fn version_of(tags: &Tags, tag: &TagReference) -> TagVersion {
    let named = tag.group.and_then(|group| Some((group, tags.group_name(group)?)));
    let Some((group, group_name)) = named else { return TagVersion::Missing };
    // Some old tags write a name with its extension.
    let name = strip_extension_ignore_ascii_case(&tag.path, &group_name);
    tags.view().version(&TagFileName::new(group, &*group_name, name.replace('/', "\\")))
}

/// Why a level could not be loaded.
#[derive(Debug, Clone)]
pub enum LevelError {
    Scenario(ScenarioError),
    Structure(StructureError),
    /// The job was cancelled: give up quietly.
    Cancelled,
}

impl std::fmt::Display for LevelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LevelError::Scenario(ScenarioError::Tag(error)) => write!(formatter, "{error}"),
            LevelError::Scenario(ScenarioError::UnsupportedGame(game)) => write!(formatter, "levels of {} are not read", game.as_str()),
            LevelError::Structure(error) => write!(formatter, "{error}"),
            LevelError::Cancelled => formatter.write_str("cancelled"),
        }
    }
}

impl std::error::Error for LevelError {}

impl From<ScenarioError> for LevelError {
    fn from(error: ScenarioError) -> Self {
        match error {
            ScenarioError::Tag(TagLoadError::Cancelled) => LevelError::Cancelled,
            error => LevelError::Scenario(error),
        }
    }
}

impl From<StructureError> for LevelError {
    fn from(error: StructureError) -> Self {
        match error {
            StructureError::Tag(TagLoadError::Cancelled) => LevelError::Cancelled,
            error => LevelError::Structure(error),
        }
    }
}

/// Asked between the steps of a load.
pub(super) fn go_on(tags: &Tags) -> Result<(), LevelError> {
    if tags.is_cancelled() { Err(LevelError::Cancelled) } else { Ok(()) }
}

/// Everything a level gives the renderer, the app and the sound.
#[derive(Clone)]
pub struct LoadedLevel {
    pub level: Level,
    pub assembly: Arc<LevelAssembly>,
    pub objects: Arc<LevelObjects>,
    pub water: Arc<WaterVolumes>,
    pub lighter: Arc<ObjectLighter>,
    pub throttles: Arc<LevelThrottles>,
    /// `None`: no machine blocks a portal in this level.
    pub doors: Option<Arc<LevelDoors>>,
    /// Where the camera starts: the first player start. Without one the
    /// renderer takes a place from the bounds.
    pub start: Option<PlayerStart>,
    /// `(step, milliseconds)` in load order.
    pub steps: Arc<Vec<(&'static str, f64)>>,
    pub(super) read: Arc<ScenarioRead>,
}

impl std::ops::Deref for LoadedLevel {
    type Target = Level;

    fn deref(&self) -> &Level {
        &self.level
    }
}

// A level is built on a worker, handed back and shared.
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<Level>();
    shared::<LoadedLevel>();
};

/// What the next load needs to take the scenario over.
pub(super) struct ScenarioRead {
    /// The skies as the tag stores them. The attach pass writes the active BSPs
    /// into them, and from Reach on it leaves a sky alone that has some: with
    /// another zone set it has to begin from these.
    pub(super) stored_skies: Arc<Vec<ScenarioSky>>,
    /// Every tag the scenario model was made from, at the version read.
    pub(super) tags: TagReadList,
}

pub struct LevelInputs<'a> {
    pub scenario: &'a str,
    /// `None`: [`sapien_initial_selection`].
    pub selection: Option<BspSelection>,
    pub creation: CreationOptions,
    /// The level on show, for a switch or a reload: the scenario model and
    /// every BSP whose tags are the same are taken over.
    pub previous: Option<&'a LoadedLevel>,
    pub threads: usize,
}

/// How long each step took.
struct Clock {
    since: Instant,
    steps: Vec<(&'static str, f64)>,
}

impl Clock {
    fn start() -> Self {
        Self { since: Instant::now(), steps: Vec::new() }
    }

    fn step(&mut self, name: &'static str) {
        self.steps.push((name, self.since.elapsed().as_secs_f64() * 1000.0));
        self.since = Instant::now();
    }
}

/// Creatures of a flock are placed by the level's own random numbers: the same
/// each time it is opened.
const FLOCK_SEED: u64 = 0;

/// The three large steps that need the finished [`Level`] and not each other.
#[derive(Clone, Copy)]
enum Step {
    Assembly,
    Objects,
    Water,
}

enum StepDone {
    Assembly(Result<Arc<LevelAssembly>, LevelError>),
    Objects(LevelObjects),
    Water(Arc<WaterVolumes>),
}

impl LoadedLevel {
    pub fn load(tags: &Tags, inputs: &LevelInputs<'_>) -> Result<Self, LevelError> {
        let mut clock = Clock::start();
        // The scenario's tags are read for the model and again for the
        // decorators' placements, which the model does not keep. Held here, they
        // are parsed once.
        let decorated = tags.rules().scenario.steps.decorators;
        let layers = if decorated { Some(ScenarioLayers::open(tags, inputs.scenario)?) } else { None };
        let ReadLevel { level, read, definitions } = read_level(tags, inputs, &mut clock, true)?;

        let scenario = tags.tag((b"scnr", inputs.scenario)).map_err(ScenarioError::Tag)?;
        let throttles = PerformanceThrottles::level(tags, &scenario);
        drop(scenario);
        let doors = doors_of(&level, tags);
        let cubemaps = level_cubemaps(&level, tags);
        clock.step("doors and cube maps");
        go_on(tags)?;

        let threads = inputs.threads;
        let steps = [Step::Assembly, Step::Objects, Step::Water];
        let done = par_map(&steps, threads, |step| match step {
            Step::Assembly => StepDone::Assembly(LevelAssembly::build(&level, &cubemaps, &throttles, tags, threads).map(Arc::new)),
            Step::Objects => {
                let inputs = ObjectInputs { cubemaps: &cubemaps, held_weapons: true };
                StepDone::Objects(level_objects(&level, &inputs, tags))
            }
            Step::Water => StepDone::Water(Arc::new(WaterVolumes::read(&level, WaterRules::of(tags.game()), tags))),
        });
        drop(layers);
        drop(definitions);
        go_on(tags)?;
        let (mut assembly, mut objects, mut water) = (None, None, None);
        for step in done {
            match step {
                StepDone::Assembly(made) => assembly = Some(made?),
                StepDone::Objects(made) => objects = Some(made),
                StepDone::Water(made) => water = Some(made),
            }
        }
        // Each step gave its own.
        let (Some(assembly), Some(mut objects), Some(water)) = (assembly, objects, water) else { return Err(LevelError::Cancelled) };
        clock.step("assembly, objects, water");

        let flocks = place_flocks(&level, &objects, FLOCK_SEED);
        if !flocks.is_empty() {
            let creatures: Vec<MadeObject> = flocks
                .into_iter()
                .map(|creature| MadeObject { definition: creature.definition, variant: creature.variant, transform: creature.transform })
                .collect();
            objects.add_made(&creatures, Some((&level, &cubemaps)), tags);
        }
        clock.step("flocks");
        go_on(tags)?;

        let lighter = ObjectLighter::new(&level, Arc::clone(&level.collision), tags);
        clock.step("light samples");
        go_on(tags)?;

        let start = level.scenario.first_start();
        let mut steps = clock.steps;
        steps.extend(assembly.steps.iter().copied());
        Ok(Self {
            level,
            assembly,
            objects: Arc::new(objects),
            water,
            lighter: Arc::new(lighter),
            throttles: Arc::new(throttles),
            doors,
            start,
            steps: Arc::new(steps),
            read,
        })
    }
}

/// The doors of the still view, `None` when no machine owns a portal: then
/// every portal is as the graph has it.
pub(super) fn doors_of(level: &Level, tags: &Tags) -> Option<Arc<LevelDoors>> {
    let doors = level_doors(level, tags);
    for warning in &doors.warnings {
        tags.note(warning.as_str());
    }
    (doors.owned > 0).then(|| Arc::new(doors))
}

/// A [`Level`] and what its load still holds.
struct ReadLevel {
    level: Level,
    read: Arc<ScenarioRead>,
    /// The forms of the placed objects' definitions, asked for their bounds:
    /// held until the objects are built, which ask for the same ones.
    definitions: Vec<Arc<ObjectDefinition>>,
}

fn read_level(tags: &Tags, inputs: &LevelInputs<'_>, clock: &mut Clock, assemble_water: bool) -> Result<ReadLevel, LevelError> {
    // 1. The scenario and the selection.
    let (mut scenario, read) = read_scenario(tags, inputs)?;
    let selection = inputs.selection.unwrap_or_else(|| sapien_initial_selection(&scenario));
    let active = active_bsps(&scenario, selection);
    clock.step("scenario");
    go_on(tags)?;

    // 2. The active BSPs. Read the shared scenario lightmap only if a BSP needs
    // building; each job reads only its own BSP and the referenced lightmap.
    let lightmap_sets = OnceLock::new();
    let indices: Vec<BspIndex> = active.iter().collect();
    let read_bsps = par_map(&indices, inputs.threads, |index| read_bsp(tags, &scenario, *index, inputs.previous, &lightmap_sets, assemble_water));
    let mut bsps = Vec::with_capacity(indices.len());
    let mut collision = LevelCollision::default();
    for bsp in read_bsps {
        let Some((bsp, bsp_collision, _prefab_forms)) = bsp? else { continue };
        collision.insert(bsp.index, bsp_collision);
        bsps.push(bsp);
    }
    if merges_prefabs(scenario.game) {
        collision.havok_filter = havok_group_filter(tags);
        for (index, bsp) in &collision.bsps {
            if let Some(error) = &bsp.instances.havok_error {
                tags.note(format!("bsp {index}: {error}"));
            }
        }
    }
    clock.step("bsps");
    go_on(tags)?;

    // 3. The portal graph.
    let portals = read_portals(tags, &scenario, selection, &bsps, &collision);
    // Every BSP, also those taken over: their seams were open or closed by the
    // level before's BSPs.
    for bsp in &bsps {
        collision.connect_seams(bsp.index, &bsp.structure.collision_materials, &portals.seams);
    }
    clock.step("portals");
    go_on(tags)?;

    // 4. The placements and the objects.
    let slots: Vec<PlacementSlot> = scenario.placements.living().map(|(slot, _)| slot).collect();
    let definitions = read_placement_bounds(tags, &mut scenario, &slots, inputs.threads);
    go_on(tags)?;
    object_placement_attach(&mut scenario, active, &cluster_skies(&bsps), &collision);
    // ODST carries over what Sapien kept through the edits since the level was
    // opened: the reload is the editor's, not the game's.
    let carried = inputs.previous.and_then(|previous| {
        crate::scenario::level_edit::odst_carried(&previous.level, &scenario, selection, active, &bsps, &inputs.creation)
    });
    let (objects, odst_kept) = match carried {
        Some((objects, kept)) => {
            if !kept.is_empty() {
                for (slot, place) in &kept {
                    let row = scenario.placements.edit(*slot);
                    (row.position, row.rotation, row.scale) = (place.position, place.rotation, place.scale);
                }
                object_placement_attach(&mut scenario, active, &cluster_skies(&bsps), &collision);
            }
            (objects, kept)
        }
        None => (objects_create_from_scenario(&scenario, active, &inputs.creation, &collision), BTreeMap::new()),
    };
    let wind = LevelWind::read(&scenario, &bsps, tags);
    let media = LevelMedia::read(&scenario, &bsps, tags);
    clock.step("placements");
    go_on(tags)?;

    let level = Level {
        scenario: Arc::new(scenario),
        selection,
        active,
        creation: inputs.creation.clone(),
        bsps,
        collision: Arc::new(collision),
        seams: Arc::new(portals.seams.clone()),
        portals: Arc::new(portals),
        objects: Arc::new(objects),
        wind: Arc::new(wind),
        media: Arc::new(media),
        odst_kept: Arc::new(odst_kept),
    };
    Ok(ReadLevel { level, read, definitions })
}

/// The scenario model with its zone sets as the editor has them: the one on
/// show while none of its tags has changed, else read.
fn read_scenario(tags: &Tags, inputs: &LevelInputs<'_>) -> Result<(ScenarioModel, Arc<ScenarioRead>), LevelError> {
    if let Some(previous) = inputs.previous
        && let Ok(asked) = tags.key((b"scnr", inputs.scenario))
        && previous.level.scenario.layers.first().is_some_and(|scenario| scenario.key == asked)
        && are_current(&previous.read.tags, tags)
    {
        let mut scenario = ScenarioModel::clone(&previous.level.scenario);
        scenario.skies = Arc::clone(&previous.read.stored_skies);
        return Ok((scenario, Arc::clone(&previous.read)));
    }
    let mut scenario = ScenarioModel::load(tags, inputs.scenario)?;
    let read = ScenarioRead { stored_skies: Arc::clone(&scenario.skies), tags: tags.view().read_list() };
    scenario_postprocess_zone_sets(&mut scenario, ZoneSetMode::Editor);
    Ok((scenario, Arc::new(read)))
}

/// Whether this job sees every tag of `read` as it was read. If so they are in
/// its read list afterwards.
fn are_current(read: &TagReadList, tags: &Tags) -> bool {
    // A key has its name in lower case, which a disk that tells letter cases
    // apart may not know. The store is asked first, so that such a name is
    // never what the job itself holds the tag for: missing.
    let named = |(tag, version): (&TagKey, &TagVersion)| {
        let group_name = tags.group_name(tag.group)?;
        let name = TagFileName::new(tag.group, &*group_name, tag.name.as_str());
        tags.view().store().version(&name).same(version).then_some(name)
    };
    let Some(names) = read.iter().map(named).collect::<Option<Vec<TagFileName>>>() else { return false };
    !names.is_empty() && names.iter().zip(read.iter()).all(|(name, (_, version))| tags.view().version(name).same(version))
}

/// Whether a game's structures are put together with prefabs, which also
/// brings Havok shapes the rays meet.
fn merges_prefabs(game: GameId) -> bool {
    match game {
        GameId::Halo4 | GameId::Halo2Amp => true,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    }
}

/// Halo 4's Havok group filter: the globals' `havok collision filter` tag
/// (what `sub_1406D55B0` in Sapien reads through the global `hcfd` tag).
fn havok_group_filter(tags: &Tags) -> Option<HavokGroupFilter> {
    let globals = match tags.tag(("globals", r"globals\globals")) {
        Ok(globals) => globals,
        Err(TagLoadError::Cancelled) => return None,
        Err(error) => {
            tags.note(format!("{error} (no Havok collision filter: Halo 4 rays meet the structure BSP)"));
            return None;
        }
    };
    let Some(filter) = globals.root().reference("havok collision filter") else {
        tags.note("globals: no havok collision filter (Halo 4 rays meet the structure BSP)");
        return None;
    };
    let filter = tags.noted(tags.tag(filter))?;
    HavokGroupFilter::from_tag(filter.root())
}

// ---------------------------------------------------------------------------
// One BSP

/// A BSP, its collision, and prefab forms shared by the BSP jobs until they join.
type ReadBsp = (Arc<LoadedBsp>, Arc<BspCollision>, Vec<Arc<StructureBspModel>>);

/// One active BSP: the one on show while its tags are the same, else read.
/// `None`, with a note: the scenario names none, or its tag cannot be read.
fn read_bsp(
    tags: &Tags,
    scenario: &ScenarioModel,
    index: BspIndex,
    previous: Option<&LoadedLevel>,
    sets: &OnceLock<Option<LightmapSets>>,
    assemble_water: bool,
) -> Result<Option<ReadBsp>, LevelError> {
    go_on(tags)?;
    let Some(named) = scenario.bsps.get(usize::from(index)).and_then(|row| row.structure.as_ref()) else { return Ok(None) };
    if let Some(same) = previous.and_then(|previous| taken_over(tags, scenario, index, previous)) {
        return Ok(Some(same));
    }
    // CE and Halo 2 use the full BSP again for their meshes or lightmap.
    // Packed sources may have to reconstruct the whole tag even for a skim.
    // Loose later games draw from the lightmap or skim mesh ranges: the
    // structure reader can release its raw tag as soon as collision is built.
    let range_geometry = matches!(scenario.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp);
    let held = if range_geometry && !matches!(version_of(tags, named), TagVersion::Packed(_)) {
        None
    } else {
        tags.raw(named).ok()
    };
    let (form, sbsp) = match tags.runtime::<StructureBspModel>(named, &()).and_then(|form| Ok((form, tags.key(named)?))) {
        Ok(read) => read,
        Err(TagLoadError::Cancelled) => return Err(LevelError::Cancelled),
        Err(error) => {
            tags.note(format!("bsp {index}: {error}"));
            return Ok(None);
        }
    };
    let mut structure = Arc::unwrap_or_clone(form);
    structure.bsp_index = Some(index);

    // The prefabs first: the instance groups go over every instance, as the
    // sbsp's load makes them (M 0x14015AD40), and the lightmap is checked
    // against the merged counts.
    let mut collision = Arc::clone(&structure.parts.collision);
    let mut instance_groups = structure.instance_groups.clone();
    let mut prefabs = None;
    let mut prefab_dependencies = Vec::new();
    if merges_prefabs(scenario.game)
        && let Some((mut merged, merge)) =
            structure_prefab_merge_halo4_with_dependencies(tags, &structure, &collision, Some(&mut prefab_dependencies))
    {
        for warning in &merge.warnings {
            tags.note(format!("bsp {index} prefabs: {warning}"));
        }
        if merge.ran {
            instance_groups = Some(Arc::new(structure_instance_groups_build_halo4(&mut merged, &merge)));
        }
        collision = Arc::new(collision.with_prefab_havok(&merge, tags));
        structure = merged;
        prefabs = Some(merge);
    }
    go_on(tags)?;

    let sets = sets.get_or_init(|| lightmap_sets(tags, scenario)).as_ref();
    // Share only the first per-pixel candidate while assembling this BSP.
    // H3/ODST still check the BSP field and can pick a different tag or
    // fall back to per-vertex: a different key bypasses this one-entry slot.
    let shared = sets
        .filter(|_| range_geometry)
        .and_then(|sets| sets.per_pixel.get(usize::from(index)))
        .and_then(Option::as_ref);
    let mut assemble = |tags: &Tags| -> Result<_, LevelError> {
        let lightmap = choose_lightmap(tags, scenario, &structure, index, sets);
        if let Some((_, lightmap, validity)) = &lightmap
            && validity.per_pixel_valid(scenario.game)
        {
            // Rays meet the drawn triangles, and those are the lightmap's.
            remap_surfaces(&mut structure, lightmap);
        }
        go_on(tags)?;
        let drawn = lightmap.as_ref().map(|(tag, _, validity)| (tag, validity));
        let geometry = level_geometry(tags, &sbsp, &structure, drawn, prefabs.as_ref())?;
        let water = if assemble_water
            && scenario.game == GameId::HaloReach
            && geometry.source == GeometrySource::LightmapCopy
            && let Some(reference) = shared
            && let Some((key, ..)) = &lightmap
            && tags.key(reference).is_ok_and(|named| &named == key)
            && matches!(version_of(tags, reference), version @ TagVersion::File(_) if version.is_known())
        {
            go_on(tags)?;
            // The later uber-light remap changes only subpart light IDs.
            reach_lightmap_water(tags, reference, index, &structure, &geometry)
        } else {
            None
        };
        Ok((lightmap, geometry, water))
    };
    let (lightmap, mut geometry, reach_water) = match shared {
        Some(tag) => tags.with_shared_skim(tag, assemble),
        None => assemble(tags),
    }?;
    drop(held);
    go_on(tags)?;

    let (prefabs, prefab_forms) = match prefabs {
        Some(merge) => {
            let (report, forms) = merge.into_report();
            (Some(Arc::new(report)), forms)
        }
        None => (None, Vec::new()),
    };
    let lighting_info = lighting_info_of(tags, scenario, index, &structure);
    let mut made_from = vec![named.clone()];
    made_from.extend(lightmap_tags(tags, scenario, index, lightmap.as_ref().map(|(tag, form, _)| (tag, form.as_ref())), sets));
    made_from.extend(lighting_info_tag(scenario, index, &structure).cloned());
    made_from.extend(structure.instance_imposters.clone());
    made_from.extend(prefab_dependencies);
    let (lightmap_tag, lightmap, lightmap_validity, unmapped_lightmap) = match lightmap {
        Some((tag, lightmap, validity)) => {
            if let Some(map) = sets.and_then(|sets| sets.uber_light_bsps) {
                if geometry.source != GeometrySource::Structure {
                    geometry.drawn = Arc::new(map.geometry(&geometry.drawn));
                }
                (Some(tag), Some(Arc::new(map.lightmap(&lightmap))), Some(validity), Some(lightmap))
            } else {
                (Some(tag), Some(lightmap), Some(validity), None)
            }
        }
        None => (None, None, None, None),
    };
    let mut bsp = LoadedBsp {
        index,
        key: BspKey::of(scenario, index, lightmap_tag, made_from, tags),
        structure: Arc::new(structure),
        geometry,
        lightmap,
        unmapped_lightmap,
        lightmap_validity,
        reach_water,
        reach_lighting: (scenario.game == GameId::HaloReach).then(Arc::default),
        prefabs,
        instance_groups,
        lighting_info,
        imposters: None,
    };
    bsp.imposters = BspInstanceImposters::read(&bsp, tags).map(Arc::new);
    Ok(Some((Arc::new(bsp), collision, prefab_forms)))
}

/// The BSP `index` of the level on show, while this job would read the same
/// again.
fn taken_over(tags: &Tags, scenario: &ScenarioModel, index: BspIndex, previous: &LoadedLevel) -> Option<ReadBsp> {
    let bsp = previous.level.bsp(index)?;
    let collision = previous.level.collision.bsp(index)?;
    if !bsp.key.is_current(scenario, tags) {
        return None;
    }
    // These two are made from more tags than the key names (the sizes of the
    // lightmap's bitmaps): their table knows whether they still hold.
    let lightmap = match (&bsp.key.lightmap, bsp.unmapped_lightmap.as_ref().or(bsp.lightmap.as_ref())) {
        (Some(key), Some(held)) => {
            // By the spelling it was read under: a key's is folded.
            let named = bsp.key.tags.iter().map(|(tag, _)| tag).find(|tag| tags.key(*tag).is_ok_and(|own| own == *key));
            named.is_some_and(|tag| tags.runtime::<LightmapBsp>(tag, &()).is_ok_and(|now| Arc::ptr_eq(&now, held)))
        }
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    };
    let same = lightmap && lighting_info_of(tags, scenario, index, &bsp.structure).is(&bsp.lighting_info);
    same.then(|| (Arc::clone(bsp), Arc::clone(collision), Vec::new()))
}

/// The tag of a BSP's lighting info: the scenario's row names it. Without one
/// Halo 4 and Halo 2 Anniversary take the BSP's own, Reach none.
fn lighting_info_tag<'a>(scenario: &'a ScenarioModel, index: BspIndex, structure: &'a StructureBspModel) -> Option<&'a TagReference> {
    let row = scenario.bsps.get(usize::from(index)).and_then(|row| row.lighting_info.as_ref());
    match scenario.game {
        GameId::HaloReach => row,
        GameId::Halo4 | GameId::Halo2Amp => row.or(structure.lighting_info.as_ref()),
        // Halo 3 and ODST name one too: nothing of it is drawn.
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    }
}

fn lighting_info_of(tags: &Tags, scenario: &ScenarioModel, index: BspIndex, structure: &StructureBspModel) -> BspLightingInfo {
    let Some(tag) = lighting_info_tag(scenario, index, structure) else { return BspLightingInfo::None };
    if merges_prefabs(scenario.game) {
        tags.noted(tags.runtime::<Halo4LightingInfo>(tag, &())).map_or(BspLightingInfo::None, BspLightingInfo::Halo4)
    } else {
        tags.noted(tags.runtime::<StructureLightingInfo>(tag, &())).map_or(BspLightingInfo::None, BspLightingInfo::Reach)
    }
}

// ---------------------------------------------------------------------------
// Which lightmap

/// The `Lbsp` references of the scenario's lightmap, by position.
struct LightmapSets {
    /// Halo 3 and ODST `per-pxiel lightmap BSPs` (the layout's spelling);
    /// Reach on `lightmap BSP references`.
    per_pixel: Vec<Option<TagReference>>,
    /// Halo 3 and ODST `per-vertex lightmap BSPs`.
    per_vertex: Vec<Option<TagReference>>,
    uber_light_bsps: Option<UberLightBsps>,
}

fn lightmap_sets(tags: &Tags, scenario: &ScenarioModel) -> Option<LightmapSets> {
    if matches!(scenario.game, GameId::HaloCe | GameId::Halo2) {
        return None;
    }
    let tag = tags.noted(tags.tag(scenario.settings.lightmap.as_ref()?))?;
    let root = tag.root();
    let list = |block: &str| -> Vec<Option<TagReference>> {
        let rows = root.elements(block);
        let named = rows.iter().map(|row| row.reference("lightmap bsp data reference"));
        named.map(|at| at.map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })).collect()
    };
    Some(match scenario.game {
        GameId::HaloCe | GameId::Halo2 => return None,
        GameId::Halo3 | GameId::Halo3Odst => LightmapSets {
            per_pixel: list("per-pxiel lightmap BSPs"),
            per_vertex: list("per-vertex lightmap BSPs"),
            uber_light_bsps: None,
        },
        GameId::HaloReach => LightmapSets {
            per_pixel: list("lightmap BSP references"),
            per_vertex: Vec::new(),
            uber_light_bsps: UberLightBsps::read(&root),
        },
        GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            LightmapSets { per_pixel: list("lightmap BSP references"), per_vertex: Vec::new(), uber_light_bsps: None }
        }
    })
}

/// The lightmap of an active BSP, checked once against its structure (with the
/// prefabs in it). Halo CE's is in the BSP itself and Halo 2's is named by the
/// BSP's row: they stand whatever the check says. Later games take the `Lbsp`
/// of the scenario's lightmap by the game's `LightmapRule`, and none that is
/// not valid.
pub(crate) fn lightmap_for_bsp(
    tags: &Tags,
    scenario: &ScenarioModel,
    structure: &StructureBspModel,
    bsp: BspIndex,
) -> Option<(TagKey, Arc<LightmapBsp>, LightmapValidity)> {
    choose_lightmap(tags, scenario, structure, bsp, lightmap_sets(tags, scenario).as_ref())
}

fn choose_lightmap(
    tags: &Tags,
    scenario: &ScenarioModel,
    structure: &StructureBspModel,
    bsp: BspIndex,
    sets: Option<&LightmapSets>,
) -> Option<(TagKey, Arc<LightmapBsp>, LightmapValidity)> {
    let row = scenario.bsps.get(usize::from(bsp))?;
    let checked = |(tag, lightmap): (TagKey, Arc<LightmapBsp>)| {
        let validity = lightmap_bsp_validity(structure, &lightmap);
        (tag, lightmap, validity)
    };
    match scenario.game {
        GameId::HaloCe => lightmap_form(tags, row.structure.as_ref()?).map(checked),
        GameId::Halo2 => lightmap_form(tags, row.lightmap.as_ref()?).map(checked),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            let rule = tags.rules().scenario.lightmap;
            let sets = sets?;
            let fits = |set: &[Option<TagReference>]| {
                let found = lightmap_in(tags, set, bsp, rule.by_bsp_field).map(checked);
                found.filter(|(.., validity)| validity.any_valid(scenario.game))
            };
            fits(&sets.per_pixel).or_else(|| if rule.falls_back_to_per_vertex { fits(&sets.per_vertex) } else { None })
        }
    }
}

fn lightmap_form(tags: &Tags, tag: &TagReference) -> Option<(TagKey, Arc<LightmapBsp>)> {
    let key = tags.noted(tags.key(tag))?;
    Some((key, tags.noted(tags.runtime::<LightmapBsp>(tag, &()))?))
}

/// The `Lbsp` of `bsp` in one set: the one at the BSP's position. With
/// `by_bsp_field` that one must name the BSP in its `bsp reference index`; when
/// it does not, the first of the set that does is taken.
fn lightmap_in(tags: &Tags, set: &[Option<TagReference>], bsp: BspIndex, by_bsp_field: bool) -> Option<(TagKey, Arc<LightmapBsp>)> {
    let position = usize::from(bsp);
    let names_it = |lightmap: &LightmapBsp| i32::from(lightmap.bsp_reference_index) == i32::from(bsp);
    let own = set.get(position).and_then(Option::as_ref).and_then(|tag| lightmap_form(tags, tag));
    if !by_bsp_field {
        return own;
    }
    if own.as_ref().is_some_and(|(_, lightmap)| names_it(lightmap)) {
        return own;
    }
    let others = set.iter().enumerate().filter(|(at, _)| *at != position).filter_map(|(_, tag)| tag.as_ref());
    let named = others.filter_map(|tag| lightmap_form(tags, tag)).find(|(_, lightmap)| names_it(lightmap));
    if named.is_some() {
        return named;
    }
    if own.is_some() {
        tags.note(format!("bsp {bsp}: its lightmap names another bsp reference index"));
    }
    own
}

/// The tags on which the answer of [`lightmap_for_bsp`] rests. When it is not
/// the `Lbsp` at the BSP's position, each one of the sets had its part in it.
fn lightmap_tags(
    tags: &Tags,
    scenario: &ScenarioModel,
    bsp: BspIndex,
    picked: Option<(&TagKey, &LightmapBsp)>,
    sets: Option<&LightmapSets>,
) -> Vec<TagReference> {
    match scenario.game {
        GameId::HaloCe => Vec::new(),
        GameId::Halo2 => scenario.bsps.get(usize::from(bsp)).and_then(|row| row.lightmap.clone()).into_iter().collect(),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            let mut out: Vec<TagReference> = scenario.settings.lightmap.clone().into_iter().collect();
            let Some(sets) = sets else { return out };
            let own = sets.per_pixel.get(usize::from(bsp)).and_then(Option::as_ref);
            let rule = tags.rules().scenario.lightmap;
            if !rule.by_bsp_field && !rule.falls_back_to_per_vertex {
                out.extend(own.cloned());
            } else if let Some(own) = own.filter(|own| {
                picked.is_some_and(|(key, lightmap)| {
                    (!rule.by_bsp_field || i32::from(lightmap.bsp_reference_index) == i32::from(bsp))
                        && tags.key(*own).is_ok_and(|named| named == *key)
                })
            }) {
                out.push(own.clone());
            } else {
                out.extend(sets.per_pixel.iter().chain(&sets.per_vertex).flatten().cloned());
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// The level around the BSPs

/// The portals of the active BSPs joined. From Halo 3 on with the zone set's
/// PVS, which is brought up to date first: the graph takes its skies, audio
/// clusters and door portals from it.
pub(super) fn read_portals(tags: &Tags, scenario: &ScenarioModel, selection: BspSelection, bsps: &[Arc<LoadedBsp>], collision: &LevelCollision) -> PortalGraph {
    let parts: Vec<(BspIndex, &StructureVisibility)> = bsps.iter().map(|bsp| (bsp.index, &*bsp.structure.parts.visibility)).collect();
    let seams = scenario.settings.structure_seams.as_ref().and_then(|tag| tags.noted(tags.tag(tag)));
    let pvs = match selection {
        BspSelection::ZoneSet(zone_set) => scenario_zone_set_pvs_repair(scenario, zone_set, &parts, seams.as_deref(), collision),
        BspSelection::SingleBsp(_) => None,
    };
    portal_graph(tags.rules().visibility, &parts, pvs.as_ref(), seams.as_deref())
}

/// Each active BSP's `scenario sky index` by cluster, for the attach pass.
pub(super) fn cluster_skies(bsps: &[Arc<LoadedBsp>]) -> Vec<(BspIndex, Vec<Option<i16>>)> {
    bsps.iter().map(|bsp| (bsp.index, bsp.structure.clusters.iter().map(|cluster| cluster.sky).collect())).collect()
}

/// Writes the bounding sphere of its definition into each placement of `slots`
/// that the game's attach pass asks for one (T 0x140D23F40). Halo CE tests only
/// scenery and light fixtures by it (S 0x7FE5D0), Halo 2 none. A definition
/// that cannot be read leaves the position alone; the objects' own load notes
/// it. Gives the definitions back, for whoever needs them next.
pub(super) fn read_placement_bounds(tags: &Tags, scenario: &mut ScenarioModel, slots: &[PlacementSlot], threads: usize) -> Vec<Arc<ObjectDefinition>> {
    let asks = |kind: ObjectType| match tags.rules().scenario.bounds {
        PlacementBounds::None => false,
        PlacementBounds::Halo1Statics => matches!(kind, ObjectType::Scenery | ObjectType::LightFixture),
        PlacementBounds::ModelObjectData | PlacementBounds::ModelSphere => true,
    };
    // Each definition once, however often it is placed.
    let mut numbers: HashMap<TagKey, usize> = HashMap::new();
    let mut definitions: Vec<TagReference> = Vec::new();
    let mut asked: Vec<(PlacementSlot, usize)> = Vec::new();
    for &slot in slots {
        let placement = &scenario.placements[slot];
        let Some(definition) = placement.definition.as_ref().filter(|_| asks(placement.kind)) else { continue };
        let Ok(key) = tags.key(definition) else { continue };
        let number = *numbers.entry(key).or_insert_with(|| {
            // Asked for by the scenario's spelling: a key's is folded.
            definitions.push(definition.clone());
            definitions.len() - 1
        });
        asked.push((slot, number));
    }
    let read = par_map(&definitions, threads, |definition| tags.runtime::<ObjectDefinition>(definition, &()).ok());
    for (slot, number) in asked {
        let bounds = read[number].as_ref().map(|definition| {
            let [x, y, z] = definition.bounds.center;
            (RealPoint3d { x, y, z }, definition.bounds.radius)
        });
        // A row that has it already stays shared with the level before.
        if scenario.placements[slot].bounds != bounds {
            scenario.placements.edit(slot).bounds = bounds;
        }
    }
    read.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use blam_tags::tag_files::tag_files_sync::TagFileStamp;
    use blam_tags::{OpenTags, TagFieldData, TagFile};

    use super::*;
    use crate::scenario::scenario::ScenarioBsp;
    use crate::tag_files::test_kits::{definitions_root, documents_in, kit, open_document};

    fn key(index: BspIndex, version: TagVersion) -> BspKey {
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: r"levels\a\a".into() };
        BspKey { game: GameId::HaloReach, index, named: [Some(tag.clone()), None, None, None], lightmap: None, tags: vec![(tag, version)] }
    }

    #[test]
    fn a_bsp_is_the_same_while_its_tags_are() {
        let edited = |revision| TagVersion::Document { id: 7, revision };
        assert_eq!(key(1, edited(2)), key(1, edited(2)));
        assert_ne!(key(1, edited(2)), key(1, edited(3)), "another state of an open document");
        assert_ne!(key(1, edited(2)), key(2, edited(2)), "another row of the scenario");
        // A tag that was missing and appears is a change like any other.
        assert_eq!(key(1, TagVersion::Missing), key(1, TagVersion::Missing));
        assert_ne!(key(1, TagVersion::Missing), key(1, edited(2)));
        let unknown = key(1, TagVersion::File(TagFileStamp::unknown()));
        assert_ne!(unknown, unknown.clone(), "a disk that did not answer says nothing");
    }

    #[test]
    fn prefab_dependencies_survive_publication_even_when_missing() {
        use blam_tags::TagReferenceData;
        use crate::structures::structure_prefabs_halo4::PrefabReferenceOutcome;

        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo4, &open);
        let tag = |file| TagFile::new(definitions_root().join("halo4_mcc").join(file)).unwrap();
        let named = |group: &[u8; 4], name: &str| {
            TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*group), name.into())) })
        };
        let bsp = |prefab: &str| {
            let mut bsp = tag("scenario_structure_bsp.json");
            let mut root = bsp.root_mut();
            let mut flags = root.field_mut("flags").unwrap();
            flags.set(flags.as_ref().value().unwrap().with_int(1).unwrap()).unwrap();
            root.field_mut("external references").unwrap().as_block_mut().unwrap().add_element();
            root.field_path_mut("external references[0]/prefab reference").unwrap().set(named(b"prfb", prefab)).unwrap();
            bsp
        };
        let prefab = |body: &str| {
            let mut prefab = tag("prefab.json");
            prefab.root_mut().field_mut("bsp reference").unwrap().set(named(b"sbsp", body)).unwrap();
            prefab
        };
        open_document(&kit, &open, *b"scnr", "map", tag("scenario.json"));
        open_document(&kit, &open, *b"sbsp", "structure", bsp("outer"));
        open_document(&kit, &open, *b"prfb", "outer", prefab("outer body"));
        open_document(&kit, &open, *b"sbsp", "outer body", bsp("nested"));
        let mut scenario = ScenarioModel::load(&kit.tags(), "map").unwrap();
        let structure = TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: "structure".into() };
        Arc::make_mut(&mut scenario.bsps).push(ScenarioBsp { structure: Some(structure), ..Default::default() });
        let read = || read_bsp(&kit.tags(), &scenario, 0, None, &OnceLock::new(), false).unwrap().unwrap().0;

        let missing_prefab = read();
        let report = missing_prefab.prefabs.as_ref().unwrap();
        assert_eq!(report.references[1].outcome, PrefabReferenceOutcome::NoPrefab);
        assert!(missing_prefab.key.is_current(&scenario, &kit.tags()));
        open_document(&kit, &open, *b"prfb", "nested", prefab("nested body"));
        assert!(!missing_prefab.key.is_current(&scenario, &kit.tags()));

        let missing_body = read();
        assert_eq!(missing_body.prefabs.as_ref().unwrap().references[1].outcome, PrefabReferenceOutcome::NoBsp);
        assert!(missing_body.key.is_current(&scenario, &kit.tags()));
        open_document(&kit, &open, *b"sbsp", "nested body", tag("scenario_structure_bsp.json"));
        assert!(!missing_body.key.is_current(&scenario, &kit.tags()));

        let merged = read();
        assert_eq!(merged.prefabs.as_ref().unwrap().prefab_bsps.len(), 2);
        assert!(merged.key.is_current(&scenario, &kit.tags()));
        open_document(&kit, &open, *b"prfb", "outer", prefab("nested body"));
        assert!(!merged.key.is_current(&scenario, &kit.tags()), "retargeting just the outer prefab must rebuild the BSP");
    }

    #[test]
    fn a_later_bsp_uses_the_jobs_edit_without_an_eager_raw_read() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        let tag = |kind| TagFile::new(definitions_root().join("halo3_mcc").join(kind)).unwrap();
        let bsp = |checksum| {
            let mut bsp = tag("scenario_structure_bsp.json");
            let mut root = bsp.root_mut();
            let mut field = root.field_mut("import info checksum").unwrap();
            let original: TagFieldData = field.as_ref().value().unwrap();
            field.set(original.with_int(checksum).unwrap()).unwrap();
            bsp
        };
        open_document(&kit, &open, *b"scnr", "map", tag("scenario.json"));
        open_document(&kit, &open, *b"sbsp", "structure", bsp(12));
        let mut scenario = ScenarioModel::load(&kit.tags(), "map").unwrap();
        let structure = TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: "structure".into() };
        Arc::make_mut(&mut scenario.bsps).push(ScenarioBsp { structure: Some(structure), ..Default::default() });
        let before_edit = kit.tags_with_load_stats();
        open_document(&kit, &open, *b"sbsp", "structure", bsp(34));
        let after_edit = kit.tags_with_load_stats();

        let load = |tags| read_bsp(tags, &scenario, 0, None, &OnceLock::new(), false).unwrap().unwrap().0;
        let old = load(&before_edit);
        let new = load(&after_edit);
        assert_eq!(old.structure.import_checksum, 12);
        assert_eq!(new.structure.import_checksum, 34);
        assert_ne!(old.key, new.key);
        for job in [&before_edit, &after_edit] {
            let stats = job.load_stats().unwrap();
            assert_eq!(stats.raw_requests, 1, "collision reads the only whole tag");
            assert_eq!(stats.skim_requests, 1, "geometry uses the same snapshot");
        }

        let cancelled = kit.tags_with_load_stats();
        cancelled.view().cancel();
        assert!(matches!(read_bsp(&cancelled, &scenario, 0, None, &OnceLock::new(), false), Err(LevelError::Cancelled)));
        assert_eq!(cancelled.load_stats().unwrap(), Default::default());
    }

    #[test]
    fn an_unchanged_bsp_is_shared_during_a_selection_handoff() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let inputs = LevelInputs {
            scenario: r"levels\multi\guardian\guardian",
            selection: None,
            creation: CreationOptions::default(),
            previous: None,
            threads: 1,
        };
        let old = LoadedLevel::load(&kit.tags(), &inputs).unwrap();
        let old_bsp = old.bsps.first().expect("the original selection has a BSP");
        let new = LoadedLevel::load(
            &kit.tags(),
            &LevelInputs { previous: Some(&old), selection: Some(BspSelection::SingleBsp(old_bsp.index)), ..inputs },
        )
        .unwrap();
        let index = old_bsp.index;
        assert!(Arc::ptr_eq(old_bsp, new.bsp(index).unwrap()));
        assert!(Arc::ptr_eq(old.collision.bsp(index).unwrap(), new.collision.bsp(index).unwrap()));
    }
}
