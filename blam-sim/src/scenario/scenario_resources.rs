//! The scenario resource tags merged into the scenario, with index remaps
//! (Ares `scenario/scenario_resource_definitions.h`): Halo 2's 16-type table,
//! Halo 3, ODST and Reach's 19 (Reach 21) types. The resource wins; an inline
//! block counts only where the resource reference is NONE. Owned by package
//! E-A.
//!
//! The engine's merge, per family:
//!
//! - **Halo 2** `scenario_resources_merge` (M `0x4BD0E0`, S `0x5EC200`, from
//!   `scenario_postprocess` M `0x542470` on every non-editing load, game and
//!   Sapien alike): for each of the 16 types of table M `0xE471D0` whose
//!   reference is set, the scenario fields that type owns are cleared and the
//!   resource's copied in (`scenario_resource_copy_fields` M `0x4BD9C0`). Field
//!   types: blocks are replaced (1, 2); `object names` and `editor folders`
//!   are unique-appended (6: an equal name maps to the scenario's element);
//!   `structure bsps` is reference-only (5: a resource index maps to the
//!   scenario BSP of the same path, else NONE); object-id salts take the
//!   larger (0). A NONE reference logs `missing scenario resource` and leaves
//!   the inline block.
//! - **Halo 3 and ODST** T `0x140927010` / S `0x1403E8FE0` / ODST M
//!   `0x1404EEB70`: the same for the 19 types of `new split resources`, and
//!   per-BSP layer resources (`scenery`, `biped`, `device`, `decal`,
//!   `decorator per-bsp resources`) appended after the primary one (ODST M
//!   `0x1404F07A0`: placements appended, names and folders matched or
//!   appended, BSPs matched, a layer's palettes matched).
//! - **Reach** X `0x832E7BE8`, `0x832E8F38`, M `0x140109B70`, `0x14010A7F0`:
//!   21 types; a reference whose tag did not load keeps its inline blocks.
//!
//! A reference naming a tag that cannot be read is treated as NONE (its
//! inline blocks are kept) and logged in [`MergeLog::missing`].

use blam_tags::game::GameId;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use blam_tags_definitions::scenario::scenario_definitions::ScenarioStructureBspReference;
use blam_tags_definitions::scenario::scenario_resource_definitions::ScenarioResourcesDefinition;

use crate::scenario::scenario::{BlockNames, Category, Layer, MergeLog, MergeSource, PlacementSource, bsp_map_by_path, tag_ref};
use crate::tag_files::{BackendTags, decode_block};

/// One resource type: its group and the scenario blocks it owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceType {
    /// The group's name (`scenario_scenery_resource`).
    pub group: &'static str,
    pub(crate) categories: &'static [Category],
}

/// Every resource type, in the engine's table order (H2 M `0xE471D0`; H3 T
/// `0x141638B30`; Reach M `0x141E1E7D0`). Groups a family lacks are never
/// referenced by its tags.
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
    ResourceType { group: "scenario_cinematics_resource", categories: &[Category::CutsceneFlags] },
    ResourceType { group: "scenario_trigger_volumes_resource", categories: &[] },
    ResourceType { group: "scenario_cluster_data_resource", categories: &[Category::ClusterData] },
    ResourceType { group: "scenario_comments_resource", categories: &[] },
    ResourceType { group: "scenario_creature_resource", categories: &[Category::Creatures] },
    ResourceType { group: "scenario_structure_lighting_resource", categories: &[] },
    ResourceType { group: "scenario_decorators_resource", categories: &[Category::Decorators] },
    ResourceType { group: "scenario_sky_references_resource", categories: &[Category::Skies] },
    ResourceType { group: "scenario_cubemap_resource", categories: &[Category::Cubemaps] },
    ResourceType { group: "scenario_performances_resource", categories: &[] },
    ResourceType { group: "scenario_dumplings_resource", categories: &[] },
];

/// A resource tag read for the merge.
pub struct LoadedResource {
    pub kind: ResourceType,
    /// A per-BSP layer, appended after its type's primary resource.
    pub per_bsp: bool,
    pub path: String,
    pub tag: TagFile,
    pub(crate) source: PlacementSource,
}

/// The resource references of a scenario: `(reference, per-BSP layer)`, in
/// table order, each type's per-BSP layers after its primary.
pub fn resource_references(root: TagStruct<'_>, game: GameId) -> Vec<(TagReference, bool)> {
    let (resources, _) = decode_block::<ScenarioResourcesDefinition>(root, "scenario resources", game);
    let Some(r) = resources.first() else { return Vec::new() };
    let mut refs: Vec<(TagReference, bool)> = Vec::new();
    // Halo 2: one reference per type, in `references`.
    for x in r.references.iter().flatten() {
        if let Some(t) = tag_ref(&x.reference) {
            refs.push((t, false));
        }
    }
    // Halo 3 on: `new split resources[0]`.
    if let Some(split) = r.new_split_resources.as_ref().and_then(|s| s.first()) {
        let one = |x: &TagReference| tag_ref(x).map(|t| (t, false));
        let layers = |v: &Option<Vec<blam_tags_definitions::scenario::scenario_resource_definitions::ScenarioResourceReferenceBlock>>| {
            v.iter().flatten().filter_map(|x| tag_ref(&x.reference)).map(|t| (t, true)).collect::<Vec<_>>()
        };
        refs.extend(one(&split.scenery_resource));
        refs.extend(layers(&split.scenery_per_bsp_resources));
        refs.extend(one(&split.biped_resource));
        refs.extend(layers(&split.biped_per_bsp_resources));
        refs.extend(one(&split.vehicle_resource));
        refs.extend(one(&split.equipment_resource));
        refs.extend(one(&split.weapon_resource));
        refs.extend(one(&split.sound_scenery_resource));
        refs.extend(one(&split.light_resource));
        refs.extend(one(&split.device_resource));
        refs.extend(layers(&split.device_per_bsp_resources));
        refs.extend(one(&split.effect_scenery));
        refs.extend(one(&split.decal_resource));
        refs.extend(layers(&split.decal_per_bsp_resources));
        refs.extend(one(&split.cutscene_data_resource));
        refs.extend(one(&split.trigger_volume_resource));
        refs.extend(one(&split.cluster_data_resource));
        refs.extend(one(&split.comment_flag_resource));
        refs.extend(one(&split.creature_resource));
        refs.extend(one(&split.structure_lighting_resource));
        refs.extend(one(&split.decorator_resource));
        refs.extend(layers(&split.decorator_per_bsp_resources));
        refs.extend(one(&split.sky_reference_resource));
        refs.extend(one(&split.cubemap_reference_resource));
        refs.extend(split.performance_reference_resource.as_ref().and_then(one));
        refs.extend(split.dumpling_reference_resource.as_ref().and_then(one));
    }
    // Table order (stable within a type: primary, then layers).
    refs.sort_by_key(|(t, _)| RESOURCE_TYPES.iter().position(|k| k.group == crate::tag_files::reference_group_name(t)).unwrap_or(usize::MAX));
    refs
}

/// Read every resource tag the scenario names that owns blocks this model
/// keeps. Each is logged in `merges.sources`; one that cannot be read in
/// `merges.missing`.
pub fn load_resources(p: &BackendTags, root: TagStruct<'_>, merges: &mut MergeLog) -> Vec<LoadedResource> {
    let game = p.game();
    let mut out = Vec::new();
    for (r, per_bsp) in resource_references(root, game) {
        let Some(kind) = RESOURCE_TYPES.iter().find(|k| k.group == crate::tag_files::reference_group_name(&r)).copied() else {
            merges.missing.push((crate::tag_files::reference_group_name(&r).to_owned(), r.path, "not a scenario resource group".into()));
            continue;
        };
        if kind.categories.is_empty() {
            continue; // owns nothing this model reads (trigger volumes, comments…)
        }
        match p.read_tag(kind.group, &r.path) {
            Ok(tag) => {
                let source = PlacementSource::Merged(merges.sources.len() as u16);
                merges.sources.push(MergeSource { group: kind.group.to_owned(), path: r.path.clone(), blocks: Vec::new() });
                out.push(LoadedResource { kind, per_bsp, path: r.path, tag, source });
            }
            Err(e) => merges.missing.push((crate::tag_files::reference_group_name(&r).to_owned(), r.path, e.to_string())),
        }
    }
    out
}

/// The scenario root and its resources as layers: the root keeps every
/// category no loaded primary resource owns.
pub(crate) fn layers<'a>(root: TagStruct<'a>, resources: &'a [LoadedResource], bsp_paths: &[String], game: GameId) -> Vec<Layer<'a>> {
    let owned: Vec<Category> = resources.iter().filter(|r| !r.per_bsp).flat_map(|r| r.kind.categories.iter().copied()).collect();
    let root_categories: Vec<Category> = Category::ALL.iter().copied().filter(|c| !owned.contains(c)).collect();
    let mut layers = vec![Layer::root(root, &root_categories)];
    for r in resources {
        let rroot = r.tag.root();
        let has_refs = rroot.field("structure references").is_some();
        let bsp_map = has_refs.then(|| {
            let (refs, _) = decode_block::<ScenarioStructureBspReference>(rroot, "structure references", game);
            bsp_map_by_path(&refs.iter().map(|x| tag_ref(&x.structure_bsp)).collect::<Vec<_>>(), bsp_paths)
        });
        // A per-BSP layer of a type whose primary is missing still appends.
        layers.push(Layer::new(rroot, r.source, r.kind.categories.to_vec(), BlockNames::RESOURCE, true, bsp_map));
    }
    layers
}
