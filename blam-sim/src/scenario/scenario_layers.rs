//! The scenario and the tags laid over it: Halo 2's, Halo 3's, ODST's and
//! Reach's resources (Ares `scenario/scenario_resource_definitions.h`) and
//! Halo 4's and Halo 2 Anniversary's child scenarios. This is the one place
//! that opens them; every reader of the scenario takes its elements from
//! [`ScenarioLayers::sources`].
//!
//! Sapien holds one merged scenario while a level is open and splits it
//! again when it saves. How it merges, per family:
//!
//! - **Halo 2** `scenario_resources_merge` (0x5EC200, game M 0x4BD0E0): for
//!   each of the 16 types of its table (0xF25808) that has a reference, the
//!   scenario's own block is emptied and the resource's copied in. `**ia` is
//!   the exception: there may be several, the first replaces, others append
//!   (0x5ECC80).
//! - **Halo 3** (0x14041AC50) and **ODST** (0x1404801F0): the same for the
//!   19 types of `new split resources`, and after a type's primary resource
//!   its layers, one per structure BSP.
//! - **Reach** (0x14047E600): 21 types, without layers per BSP.
//! - **Halo 4** (0x1404B44A0) and **Halo 2 Anniversary** (0x1404B2600): the
//!   child scenarios, each followed by its own children. No resources.
//!
//! Only the first element of `scenario resources` and of `new split
//! resources` counts (Reach 0x1403CD700). The scenario's own copy of a block
//! that a named resource owns is stale: nothing in Sapien reads it, so a
//! resource that cannot be read leaves its kind empty here.

use std::collections::{BTreeMap, HashSet};

use blam_tags::game::GameId;
use blam_tags::{TagKey, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::{PlacementSource, ScenarioError};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_rules::{LayerRule, ScenarioRules};
use crate::scenario::scenario_subjects::SubjectBlockId;
use crate::tag_files::{LoadedTag, TagLoadError, Tags};

// ---------------------------------------------------------------------------
// Kinds of blocks

/// Kinds of blocks that one resource type holds, and what the games split
/// them by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Category {
    Scenery,
    Crates,
    Bipeds,
    Vehicles,
    Equipment,
    Weapons,
    SoundScenery,
    LightVolumes,
    Devices,
    EffectScenery,
    Creatures,
    Decals,
    Decorators,
    CutsceneFlags,
    ClusterData,
    Skies,
    Cubemaps,
    TriggerVolumes,
    Comments,
    StructureLighting,
    Cinematics,
    Performances,
    Dumplings,
    /// Halo 2 `**ia`: the first one owns, later ones are appended.
    Ai,
    /// Blocks no resource type holds.
    Scenario,
}

impl Category {
    pub const ALL: &'static [Category] = &[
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
        Category::Creatures,
        Category::Decals,
        Category::Decorators,
        Category::CutsceneFlags,
        Category::ClusterData,
        Category::Skies,
        Category::Cubemaps,
        Category::TriggerVolumes,
        Category::Comments,
        Category::StructureLighting,
        Category::Cinematics,
        Category::Performances,
        Category::Dumplings,
        Category::Ai,
        Category::Scenario,
    ];

    /// The kind that holds the placements of `kind`.
    pub fn of_object(kind: ObjectType) -> Self {
        match kind {
            ObjectType::Scenery => Category::Scenery,
            ObjectType::Crate => Category::Crates,
            ObjectType::Biped => Category::Bipeds,
            ObjectType::Vehicle => Category::Vehicles,
            ObjectType::Equipment => Category::Equipment,
            ObjectType::Weapon => Category::Weapons,
            ObjectType::SoundScenery => Category::SoundScenery,
            ObjectType::Machine | ObjectType::Control | ObjectType::Terminal | ObjectType::ArgDevice | ObjectType::LightFixture => Category::Devices,
            ObjectType::EffectScenery => Category::EffectScenery,
            ObjectType::Creature => Category::Creatures,
            // Giants, dispensers and spawners stay in the scenario; the rest
            // have no block at all.
            ObjectType::Giant | ObjectType::Dispenser | ObjectType::Spawner | ObjectType::Garbage | ObjectType::Projectile | ObjectType::Placeholder => Category::Scenario,
        }
    }

    /// The kind that holds `block`.
    pub fn of_block(block: SubjectBlockId) -> Self {
        match block {
            SubjectBlockId::Object(kind) => Category::of_object(kind),
            SubjectBlockId::LightVolume => Category::LightVolumes,
            SubjectBlockId::Decal => Category::Decals,
            SubjectBlockId::TriggerVolume | SubjectBlockId::NamedLocationVolume => Category::TriggerVolumes,
            SubjectBlockId::CutsceneFlag => Category::CutsceneFlags,
            SubjectBlockId::CutsceneCameraPoint => Category::Cinematics,
            SubjectBlockId::Comment => Category::Comments,
            SubjectBlockId::Cubemap => Category::Cubemaps,
            SubjectBlockId::DecoratorPlacement => Category::Decorators,
            // Reach's sound scenery resource holds them beside its objects.
            SubjectBlockId::AcousticSector => Category::SoundScenery,
            SubjectBlockId::AtmosphereDumpling | SubjectBlockId::WeatherDumpling => Category::Dumplings,
            SubjectBlockId::EncounterSquadStartingLocation
            | SubjectBlockId::EncounterSquadMovePosition
            | SubjectBlockId::EncounterFiringPosition
            | SubjectBlockId::EncounterPlayerStartingLocation
            | SubjectBlockId::CommandListPoint
            | SubjectBlockId::SquadStartingLocation
            | SubjectBlockId::SquadSpawnPoint
            | SubjectBlockId::SquadSpawnFormation
            | SubjectBlockId::FiringPosition
            | SubjectBlockId::ScriptPoint
            | SubjectBlockId::FlockSource
            | SubjectBlockId::FlockSink
            | SubjectBlockId::FlockDestination => Category::Ai,
            SubjectBlockId::PlayerStartingLocation
            | SubjectBlockId::NetgameFlag
            | SubjectBlockId::NetgameEquipment
            | SubjectBlockId::StaticRespawnZone
            | SubjectBlockId::StaticInitialSpawnZone
            | SubjectBlockId::Airprobe
            | SubjectBlockId::AcousticSpace => Category::Scenario,
        }
    }

    /// Halo 3 and ODST only: elements of this kind are split over the
    /// per-BSP layers by their `editing bound to bsp` (H3 0x140418B90,
    /// 0x140418C20; ODST 0x14047E0E0, 0x14047E170). Every other kind is
    /// whole in the primary; decorators have layers that only add
    /// placements to the primary's sets (H3 0x140418E40, ODST 0x1404EC650)
    /// and no such field.
    pub fn is_split_by_bsp(self) -> bool {
        matches!(self, Category::Scenery | Category::Crates | Category::Bipeds | Category::Devices | Category::Decals)
    }
}

/// What blocks of what name one resource group holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceType {
    /// The group's name (`scenario_scenery_resource`).
    pub group: &'static str,
    pub categories: &'static [Category],
}

/// Every resource type, in Halo 2's and Halo 3's order (H2 M 0xE471D0; H3
/// 0x14134C4D0), followed by the two only Reach has.
pub const RESOURCE_TYPES: &[ResourceType] = &[
    ResourceType { group: "scenario_scenery_resource", categories: &[Category::Scenery, Category::Crates] },
    ResourceType { group: "scenario_bipeds_resource", categories: &[Category::Bipeds] },
    ResourceType { group: "scenario_vehicles_resource", categories: &[Category::Vehicles] },
    ResourceType { group: "scenario_equipment_resource", categories: &[Category::Equipment] },
    ResourceType { group: "scenario_weapons_resource", categories: &[Category::Weapons] },
    ResourceType { group: "scenario_sound_scenery_resource", categories: &[Category::SoundScenery] },
    ResourceType { group: "scenario_lights_resource", categories: &[Category::LightVolumes] },
    ResourceType { group: "scenario_devices_resource", categories: &[Category::Devices] },
    ResourceType { group: "scenario_effect_scenery_resource", categories: &[Category::EffectScenery] },
    ResourceType { group: "scenario_decals_resource", categories: &[Category::Decals] },
    ResourceType { group: "scenario_cinematics_resource", categories: &[Category::CutsceneFlags, Category::Cinematics] },
    ResourceType { group: "scenario_trigger_volumes_resource", categories: &[Category::TriggerVolumes] },
    ResourceType { group: "scenario_cluster_data_resource", categories: &[Category::ClusterData] },
    ResourceType { group: "scenario_comments_resource", categories: &[Category::Comments] },
    ResourceType { group: "scenario_creature_resource", categories: &[Category::Creatures] },
    ResourceType { group: "scenario_structure_lighting_resource", categories: &[Category::StructureLighting] },
    ResourceType { group: "scenario_decorators_resource", categories: &[Category::Decorators] },
    ResourceType { group: "scenario_sky_references_resource", categories: &[Category::Skies] },
    ResourceType { group: "scenario_cubemap_resource", categories: &[Category::Cubemaps] },
    ResourceType { group: "scenario_performances_resource", categories: &[Category::Performances] },
    ResourceType { group: "scenario_dumplings_resource", categories: &[Category::Dumplings] },
];

/// Names of the shared lists of a layer.
#[derive(Debug, Clone, Copy)]
pub struct BlockNames {
    pub object_names: &'static str,
    pub folders: &'static str,
    pub structure_bsps: Option<&'static str>,
}

impl BlockNames {
    pub const SCENARIO: Self = Self { object_names: "object names", folders: "editor folders", structure_bsps: Some("structure bsps") };
    /// The resources of placed objects and lights. Those of trigger volumes
    /// and skies call their names `object names`, as the scenario does.
    pub const RESOURCE: Self = Self { object_names: "names", folders: "editor folders", structure_bsps: Some("structure references") };
}

// ---------------------------------------------------------------------------
// The open tags

/// The scenario and the tags laid over it, open for one job. Not kept: a
/// page never holds a `TagView`.
pub struct ScenarioLayers {
    game: GameId,
    rules: &'static ScenarioRules,
    /// `[0]` is the scenario; `[i + 1]` is [`PlacementSource::Merged`]`(i)`.
    layers: Vec<OpenLayer>,
}

/// One tag of the scenario.
pub struct OpenLayer {
    pub source: PlacementSource,
    pub tag: LoadedTag,
    pub kind: LayerKind,
    /// The kinds of blocks this tag gives. The scenario lacks those a named
    /// resource owns.
    pub categories: Vec<Category>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerKind {
    Scenario,
    Resource,
    BspLayer(BspIndex),
    Child,
}

impl ScenarioLayers {
    /// The scenario with everything laid over it. A resource that cannot be
    /// read is left out with a note, and its kind then has no owner (nothing
    /// is listed from the stale copy); a child that cannot be read is left
    /// out with a note.
    pub fn open(tags: &Tags, scenario: &str) -> Result<Self, ScenarioError> {
        let root = tags.tag((b"scnr", scenario)).map_err(ScenarioError::Tag)?;
        if tags.game().is_none() {
            let why = "the game of its kit is not known".into();
            return Err(ScenarioError::Tag(TagLoadError::NotUsable { file: format!("{scenario}.scenario"), why }));
        }
        let mut out = Self::alone(tags, root);
        match out.rules.layers {
            LayerRule::Alone => {}
            LayerRule::Resources | LayerRule::ResourcesAndBspLayers => out.open_resources(tags),
            LayerRule::Children => {
                let root = out.scenario().tag.clone();
                let mut seen = HashSet::from([root.key().clone()]);
                out.open_children(tags, &root, &mut seen);
            }
        }
        if tags.is_cancelled() {
            // A tag the cancel kept from loading looks like a missing one.
            return Err(ScenarioError::Tag(TagLoadError::Cancelled));
        }
        Ok(out)
    }

    /// Only the scenario itself: documents without a level, tests.
    pub fn alone(tags: &Tags, scenario: LoadedTag) -> Self {
        let root = OpenLayer { source: PlacementSource::Scenario, tag: scenario, kind: LayerKind::Scenario, categories: Category::ALL.to_vec() };
        // With no game known: one that has the plain rules too and opens no
        // level.
        let game = tags.game().unwrap_or(GameId::CampaignEvolved);
        Self { game, rules: tags.rules().scenario, layers: vec![root] }
    }

    pub fn game(&self) -> GameId {
        self.game
    }

    pub fn scenario(&self) -> &OpenLayer {
        &self.layers[0]
    }

    /// The scenario first, then the resources in their slots' order, each
    /// followed by its layers in BSP order, or the children in pre-order.
    pub fn all(&self) -> &[OpenLayer] {
        &self.layers
    }

    /// The layers that give elements of `category`, in merge order.
    pub fn sources(&self, category: Category) -> impl Iterator<Item = &OpenLayer> {
        self.layers.iter().filter(move |layer| layer.categories.contains(&category))
    }

    /// Where a new element without a BSP goes: the primary resource of its
    /// kind when the scenario names one, else the scenario. `active`: Halo 4
    /// and H2A, the picked layer; else ignored. A kind whose named resource
    /// could not be read has no owner: the scenario is given, whose
    /// `categories` lack the kind.
    pub fn owner(&self, category: Category, active: PlacementSource) -> &OpenLayer {
        let found = match self.rules.layers {
            LayerRule::Children => self.layers.get(active.layer()),
            LayerRule::Alone | LayerRule::Resources | LayerRule::ResourcesAndBspLayers => {
                self.sources(category).find(|layer| !matches!(layer.kind, LayerKind::BspLayer(_)))
            }
        };
        found.unwrap_or_else(|| self.scenario())
    }

    fn push(&mut self, tag: LoadedTag, kind: LayerKind, categories: &[Category]) {
        // The scenario is always there, so the length is at least 1.
        let Ok(index) = u16::try_from(self.layers.len() - 1) else { return };
        self.layers.push(OpenLayer { source: PlacementSource::Merged(index), tag, kind, categories: categories.to_vec() });
    }

    fn open_resources(&mut self, tags: &Tags) {
        let scenario = self.scenario().tag.clone();
        let root = scenario.root();
        // Halo 2's table is flat; its AI tags are a list of their own.
        let slots = match self.game {
            GameId::Halo2 => flat_slots(tags, root),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => split_slots(tags, root, self.game),
            GameId::HaloCe | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Vec::new(),
        };
        let bsps: Vec<Option<TagReference>> = if self.rules.layers == LayerRule::ResourcesAndBspLayers {
            root.elements("structure bsps").into_iter().map(|bsp| reference(bsp, "structure bsp")).collect()
        } else {
            Vec::new()
        };
        for slot in &slots {
            if let Some(primary) = &slot.primary {
                // Named, so the scenario's own copy is stale, whether the
                // resource loads or not.
                self.layers[0].categories.retain(|category| !slot.categories.contains(category));
                let Some(tag) = tags.noted(tags.tag(primary)) else { continue };
                self.push(tag, LayerKind::Resource, slot.categories);
            }
            // H3 0x14041BAA0 -> 0x140418D40, ODST 0x1404EFD20 -> 0x1404EC400:
            // the layer names its BSP itself, the last loaded owner wins the
            // first matching BSP. A layer of no BSP is dropped.
            let mut by_bsp = BTreeMap::new();
            for layer in &slot.bsp_layers {
                let Some(tag) = tags.noted(tags.tag(layer)) else { continue };
                let Some(bsp) = bsp_of_layer(tag.root(), &bsps) else { continue };
                by_bsp.insert(bsp, tag);
            }
            for (bsp, tag) in by_bsp {
                self.push(tag, LayerKind::BspLayer(bsp), slot.categories);
            }
        }
    }

    /// `MergeChildrenRecursive` (H4 S 0x1404B44A0): the children of
    /// `parent`, each followed by its own. A tag named again, by a second
    /// parent or by its own descendant, counts once.
    fn open_children(&mut self, tags: &Tags, parent: &LoadedTag, seen: &mut HashSet<TagKey>) {
        for child in parent.root().elements("child scenarios") {
            let Some(named) = child.reference("tag") else { continue };
            let address = (b"scnr", named.name);
            let Some(key) = tags.noted(tags.key(address)) else { continue };
            if !seen.insert(key) {
                continue;
            }
            let Some(tag) = tags.noted(tags.tag(address)) else { continue };
            self.push(tag.clone(), LayerKind::Child, Category::ALL);
            self.open_children(tags, &tag, seen);
        }
    }
}

// ---------------------------------------------------------------------------
// The scenario's references to its resources

/// One resource type as a scenario names it.
struct ResourceSlot {
    categories: &'static [Category],
    primary: Option<TagReference>,
    /// Halo 3, ODST: its layers, in the block's order.
    bsp_layers: Vec<TagReference>,
}

/// Halo 2: `scenario resources[0]`, one reference per type in `references`,
/// taken in the order of the game's table, then the `ai resources`.
fn flat_slots(tags: &Tags, root: TagStruct<'_>) -> Vec<ResourceSlot> {
    let Some(resources) = root.elements("scenario resources").into_iter().next() else { return Vec::new() };
    let mut slots: Vec<(usize, ResourceSlot)> = Vec::new();
    for named in resources.elements("references") {
        let Some(primary) = reference(named, "reference") else { continue };
        let Some(place) = primary.group.and_then(|group| resource_type(tags, group)) else {
            tags.note(format!("{}: not a scenario resource", primary.path));
            continue;
        };
        slots.push((place, ResourceSlot { categories: RESOURCE_TYPES[place].categories, primary: Some(primary), bsp_layers: Vec::new() }));
    }
    slots.sort_by_key(|(place, _)| *place);
    let ai = resources
        .elements("ai resources")
        .into_iter()
        .filter_map(|named| reference(named, "reference"))
        .map(|primary| ResourceSlot { categories: &[Category::Ai], primary: Some(primary), bsp_layers: Vec::new() });
    slots.into_iter().map(|(_, slot)| slot).chain(ai).collect()
}

/// One field of `new split resources`: the group it takes and the block of
/// its layers per BSP (Halo 3 and ODST; Reach's tags have no such block).
struct SplitSlot {
    group: [u8; 4],
    primary: &'static str,
    bsp_layers: Option<&'static str>,
}

const fn split(group: [u8; 4], primary: &'static str, bsp_layers: Option<&'static str>) -> SplitSlot {
    SplitSlot { group, primary, bsp_layers }
}

/// Halo 3's and ODST's order; the last two are Reach's alone.
const SPLIT_SLOTS: [SplitSlot; 21] = [
    split(*b"*cen", "scenery resource", Some("scenery per-bsp resources")),
    split(*b"*ipd", "biped resource", Some("biped per-bsp resources")),
    split(*b"*ehi", "vehicle resource", None),
    split(*b"*qip", "equipment resource", None),
    split(*b"*eap", "weapon resource", None),
    split(*b"*sce", "sound scenery resource", None),
    split(*b"*igh", "light resource", None),
    split(*b"dgr*", "device resource", Some("device per-bsp resources")),
    split(*b"*fsc", "effect scenery", None),
    split(*b"dec*", "decal resource", Some("decal per-bsp resources")),
    split(*b"cin*", "cutscene data resource", None),
    split(*b"trg*", "trigger volume resource", None),
    split(*b"clu*", "cluster data resource", None),
    split(*b"/**/", "comment flag resource", None),
    split(*b"*rea", "creature resource", None),
    split(*b"sslt", "structure lighting resource", None),
    split(*b"dc*s", "decorator resource", Some("decorator per-bsp resources")),
    split(*b"sky*", "sky reference resource", None),
    split(*b"cub*", "cubemap reference resource", None),
    split(*b"prf*", "performance reference resource", None),
    split(*b"dmp*", "dumpling reference resource", None),
];

/// The fields of `new split resources` in the order `game` merges them.
/// Reach (0x14010A7F0, offsets at 0x1415B2D90) takes sound scenery after
/// cluster data.
fn split_order(game: GameId) -> Vec<&'static SplitSlot> {
    let mut order: Vec<&'static SplitSlot> = SPLIT_SLOTS.iter().collect();
    if game == GameId::HaloReach {
        let place = |order: &[&SplitSlot], group: [u8; 4]| order.iter().position(|slot| slot.group == group);
        if let (Some(sound), Some(cluster)) = (place(&order, *b"*sce"), place(&order, *b"clu*")) {
            // Taking sound out moves cluster data one down, so its old place
            // is the one behind it.
            let slot = order.remove(sound);
            order.insert(cluster, slot);
        }
    }
    order
}

/// Halo 3 to Reach: `scenario resources[0]/new split resources[0]`.
fn split_slots(tags: &Tags, root: TagStruct<'_>, game: GameId) -> Vec<ResourceSlot> {
    let resources = root.elements("scenario resources").into_iter().next();
    let Some(resources) = resources.and_then(|first| first.elements("new split resources").into_iter().next()) else { return Vec::new() };
    let mut slots = Vec::new();
    for slot in split_order(game) {
        let group = u32::from_be_bytes(slot.group);
        // ODST 0x14034ED20 checks the allowed group of a slot: the fields
        // copied from the tag are the slot's, not the group's, so a tag of
        // another group would be read with the wrong layout.
        let checked = |named: TagStruct<'_>, field: &str| {
            let named = reference(named, field)?;
            if named.group == Some(group) {
                return Some(named);
            }
            let expected = tags.group_name(group);
            tags.note(format!("{}: wrong group for a scenario resource, expected {}", named.path, expected.as_deref().unwrap_or(slot.primary)));
            None
        };
        let primary = checked(resources, slot.primary);
        let bsp_layers: Vec<TagReference> = match slot.bsp_layers {
            Some(block) => resources.elements(block).into_iter().filter_map(|layer| checked(layer, "reference")).collect(),
            None => Vec::new(),
        };
        if primary.is_none() && bsp_layers.is_empty() {
            continue;
        }
        let Some(place) = resource_type(tags, group) else {
            tags.note(format!("{}: the game has no such scenario resource", slot.primary));
            continue;
        };
        slots.push(ResourceSlot { categories: RESOURCE_TYPES[place].categories, primary, bsp_layers });
    }
    slots
}

/// The place of `group` in [`RESOURCE_TYPES`].
fn resource_type(tags: &Tags, group: u32) -> Option<usize> {
    let name = tags.group_name(group)?;
    RESOURCE_TYPES.iter().position(|kind| *kind.group == *name)
}

/// The BSP that a per-BSP layer belongs to, by the reference in its own
/// `layer identifier`. This key is independent of its `structure
/// references`.
fn bsp_of_layer(layer: TagStruct<'_>, bsps: &[Option<TagReference>]) -> Option<BspIndex> {
    let identifier = layer.descend("layer identifier")?;
    identifier.field("bsp layer reference")?;
    let owner = reference(identifier, "bsp layer reference");
    let index = bsps.iter().position(|bsp| same_reference(bsp.as_ref(), owner.as_ref()))?;
    BspIndex::try_from(index).ok()
}

/// Whether two references name the same tag as the games compare them (H2
/// 0x4BC150, H3 0x140418AB0, ODST 0x1404EC100, Reach 0x1401085A0): group and
/// full name. The tag name pools fold ASCII before the comparison (ODST
/// 0x140357860), and two unset references are equal (H3 0x1403A84C0, ODST
/// 0x1405004A0).
pub(crate) fn same_reference(a: Option<&TagReference>, b: Option<&TagReference>) -> bool {
    match (a.filter(|tag| !tag.path.is_empty()), b.filter(|tag| !tag.path.is_empty())) {
        (Some(a), Some(b)) => a.group == b.group && a.path.eq_ignore_ascii_case(&b.path),
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    }
}

/// The reference field `name` of `holder`; an empty one is `None`.
pub(crate) fn reference(holder: TagStruct<'_>, name: &str) -> Option<TagReference> {
    holder.reference(name).map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_is_listed_once_and_owned_by_one_resource_at_most() {
        let listed: HashSet<Category> = Category::ALL.iter().copied().collect();
        assert_eq!(listed.len(), Category::ALL.len());
        let owned: Vec<Category> = RESOURCE_TYPES.iter().flat_map(|kind| kind.categories.iter().copied()).collect();
        let distinct: HashSet<Category> = owned.iter().copied().collect();
        assert_eq!(owned.len(), distinct.len());
        // All but the AI's list of tags and what stays in the scenario.
        assert_eq!(owned.len() + 2, Category::ALL.len());
        assert!(!distinct.contains(&Category::Ai) && !distinct.contains(&Category::Scenario));
    }

    #[test]
    fn reach_merges_sound_scenery_after_cluster_data() {
        let groups = |game| split_order(game).iter().map(|slot| slot.group).collect::<Vec<_>>();
        let halo3 = groups(GameId::Halo3);
        assert_eq!(halo3[5], *b"*sce");
        assert_eq!(halo3[12], *b"clu*");
        let reach = groups(GameId::HaloReach);
        assert_eq!(reach.len(), 21);
        assert_eq!(reach[5], *b"*igh");
        assert_eq!(reach[11..14], [*b"clu*", *b"*sce", *b"/**/"]);
    }

    #[test]
    fn references_are_compared_as_the_tag_name_pool_does() {
        let tag = |path: &str| TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: path.to_owned() };
        let (a, b) = (tag(r"levels\solo\a"), tag(r"Levels\Solo\A"));
        assert!(same_reference(Some(&a), Some(&b)));
        assert!(same_reference(None, None));
        assert!(!same_reference(Some(&a), None));
        assert!(!same_reference(Some(&a), Some(&tag(r"levels\solo\b"))));
    }
}
