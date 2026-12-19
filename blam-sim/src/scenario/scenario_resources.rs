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
//!   21 primary slots, without per-BSP layers. Sound scenery follows cluster data.
//!
//! A reference naming a tag that cannot be read is logged in [`MergeLog::missing`].
//! A missing primary keeps the inline blocks. Missing layers are skipped.

use std::collections::BTreeMap;
use blam_tags::game::GameId;
use blam_tags::{TagFieldData, TagFile, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use blam_tags_definitions::scenario::scenario_definitions::ScenarioStructureBspReference;
use blam_tags_definitions::scenario::scenario_resource_definitions::{ScenarioResourceReferenceBlock, ScenarioResourcesDefinition};

use crate::scenario::scenario::{BlockNames, Category, DecoratorLayer, Layer, MergeLog, MergeSource, PlacementSource, ScenarioBsp, tag_ref};
use crate::tag_files::{BackendTags, decode_block, reference_group_name};

/// One resource type: its group and the scenario blocks it owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceType {
    /// The group's name (`scenario_scenery_resource`).
    pub group: &'static str,
    pub(crate) categories: &'static [Category],
}

/// Every resource type, in Halo 2 / Halo 3 order (H2 M `0xE471D0`; H3 T
/// `0x141638B30`), followed by the Reach-only types. [`resource_references`]
/// visits each title's slots in its own order.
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

/// The authored references of the correct group: `(reference, per-BSP layer)`, in table order.
/// Each type's layers follow its primary in file order. Selecting the
/// layer for each BSP requires opening those tags in [`load_resources`].
pub fn resource_references(root: TagStruct<'_>, game: GameId) -> Vec<(TagReference, bool)> {
    checked_references(root, game, |_, _| {})
}

fn checked_references(root: TagStruct<'_>, game: GameId, mut reject: impl FnMut(TagReference, u32)) -> Vec<(TagReference, bool)> {
    let (resources, _) = decode_block::<ScenarioResourcesDefinition>(root, "scenario resources", game);
    let Some(r) = resources.first() else { return Vec::new() };
    let mut refs: Vec<(TagReference, bool)> = Vec::new();
    // Halo 2: one reference per type, in `references`.
    for x in r.references.iter().flatten() {
        if let Some(t) = tag_ref(&x.reference) {
            refs.push((t, false));
        }
    }
    refs.sort_by_key(|(t, _)| RESOURCE_TYPES.iter().position(|k| k.group == reference_group_name(t)).unwrap_or(usize::MAX));
    // Halo 3 on: `new split resources[0]`.
    if let Some(split) = r.new_split_resources.as_ref().and_then(|s| s.first()) {
        // Atlas 0x14034ED20 checks the primary's allowed group. The field
        // descriptors at 0x1404EEB70 always come from the declared slot.
        // Reject a malformed layer before copying a different group's layout.
        let mut slot = |group: [u8; 4], primary: &TagReference, layers: Option<&[ScenarioResourceReferenceBlock]>| {
            let expected = u32::from_be_bytes(group);
            let layers = layers.unwrap_or_default().iter().map(|l| (&l.reference, true));
            for (r, per_bsp) in std::iter::once((primary, false)).chain(layers) {
                let Some(t) = tag_ref(r) else { continue };
                if t.group == Some(expected) {
                    refs.push((t, per_bsp));
                } else {
                    reject(t, expected);
                }
            }
        };
        slot(*b"*cen", &split.scenery_resource, split.scenery_per_bsp_resources.as_deref());
        slot(*b"*ipd", &split.biped_resource, split.biped_per_bsp_resources.as_deref());
        slot(*b"*ehi", &split.vehicle_resource, None);
        slot(*b"*qip", &split.equipment_resource, None);
        slot(*b"*eap", &split.weapon_resource, None);
        if game != GameId::HaloReach {
            slot(*b"*sce", &split.sound_scenery_resource, None);
        }
        slot(*b"*igh", &split.light_resource, None);
        slot(*b"dgr*", &split.device_resource, split.device_per_bsp_resources.as_deref());
        slot(*b"*fsc", &split.effect_scenery, None);
        slot(*b"dec*", &split.decal_resource, split.decal_per_bsp_resources.as_deref());
        slot(*b"cin*", &split.cutscene_data_resource, None);
        slot(*b"trg*", &split.trigger_volume_resource, None);
        slot(*b"clu*", &split.cluster_data_resource, None);
        // Reach MCC 0x14010A7F0: 21 consecutive references, offsets
        // 0..320 at 0x1415B2D90. Sound scenery is slot 12.
        if game == GameId::HaloReach {
            slot(*b"*sce", &split.sound_scenery_resource, None);
        }
        slot(*b"/**/", &split.comment_flag_resource, None);
        slot(*b"*rea", &split.creature_resource, None);
        slot(*b"sslt", &split.structure_lighting_resource, None);
        slot(*b"dc*s", &split.decorator_resource, split.decorator_per_bsp_resources.as_deref());
        slot(*b"sky*", &split.sky_reference_resource, None);
        slot(*b"cub*", &split.cubemap_reference_resource, None);
        if let Some(r) = &split.performance_reference_resource {
            slot(*b"prf*", r, None);
        }
        if let Some(r) = &split.dumpling_reference_resource {
            slot(*b"dmp*", r, None);
        }
    }
    refs
}

// H2 0x4BC150, H3 0x140418AB0, ODST 0x1404EC100, Reach 0x1401085A0:
// group and full name. Native tag-name pools fold ASCII before comparison
// (e.g. ODST 0x140357860). A layer or decorator set can match two unset
// references (H3 0x1403A84C0, ODST 0x1405004A0).
pub(crate) fn same_reference(a: Option<&TagReference>, b: Option<&TagReference>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.group == b.group && a.path.eq_ignore_ascii_case(&b.path),
        (None, None) => true,
        _ => false,
    }
}

fn reference(data: blam_tags::TagReferenceData) -> Option<TagReference> {
    let (group, path) = data.group_tag_and_name?;
    (!path.is_empty()).then_some(TagReference { group: Some(group), path })
}

/// Read the resource types used by this model. Assign source ordinals
/// after layer selection so the model and the editable subjects agree.
pub fn load_resources(p: &BackendTags, root: TagStruct<'_>, merges: &mut MergeLog) -> Vec<LoadedResource> {
    let game = p.game();
    let refs = checked_references(root, game, |r, expected| {
        let group = blam_tags::paths::group_tag_to_extension(expected).expect("known resource group");
        merges.missing.push((reference_group_name(&r).to_owned(), r.path, format!("wrong group for split resource slot: expected {group}")));
    });
    let bsps: Vec<_> = if refs.iter().any(|(_, per_bsp)| *per_bsp) {
        decode_block::<ScenarioStructureBspReference>(root, "structure bsps", game).0.iter().map(|b| tag_ref(&b.structure_bsp)).collect()
    } else {
        Vec::new()
    };
    let mut out = Vec::new();
    for slot in refs.chunk_by(|a, b| a.0.group == b.0.group) {
        let group = reference_group_name(&slot[0].0);
        let Some(kind) = RESOURCE_TYPES.iter().find(|k| k.group == group).copied() else {
            merges.missing.extend(slot.iter().map(|(r, _)| (group.to_owned(), r.path.clone(), "not a scenario resource group".into())));
            continue;
        };
        if kind.categories.is_empty() {
            continue; // owns nothing this model reads (trigger volumes, comments…)
        }
        let start = out.len();
        let mut append = |path: &str, tag, per_bsp| {
            let source = PlacementSource::Merged(merges.sources.len() as u16);
            merges.sources.push(MergeSource { group: group.to_owned(), path: path.to_owned(), blocks: Vec::new() });
            out.push(LoadedResource { kind, per_bsp, path: path.to_owned(), tag, source });
        };
        let mut selected = BTreeMap::new();
        for (r, per_bsp) in slot {
            let tag = match p.read_tag(group, &r.path) {
                Ok(tag) => tag,
                Err(e) => {
                    merges.missing.push((group.to_owned(), r.path.clone(), e.to_string()));
                    continue;
                }
            };
            if !per_bsp {
                append(&r.path, tag, false);
                continue;
            }
            // H3 Sapien 0x14041BAA0 → 0x140418D40; Atlas 0x1404EFD20
            // → 0x1404EC400. Last loaded owner wins the first matching
            // scenario slot. This key is independent of `structure references`.
            let owner = tag.root().field_path("layer identifier/bsp layer reference").and_then(|f| f.value());
            let Some(TagFieldData::TagReference(owner)) = owner else { continue };
            let owner = reference(owner);
            if let Some(index) = bsps.iter().position(|b| same_reference(b.as_ref(), owner.as_ref())) {
                selected.insert(index, (&r.path, tag));
            }
        }
        for (path, tag) in selected.into_values() {
            append(path, tag, true);
        }
        // Keep the dependency even when projection discarded the layer.
        // A newly opened missing primary can also take over its inline block.
        for (r, _) in slot {
            if !out[start..].iter().any(|s| s.path.eq_ignore_ascii_case(&r.path))
                && !merges.unmerged_resources.iter().any(|old| same_reference(Some(old), Some(r)))
            {
                merges.unmerged_resources.push(r.clone());
            }
        }
    }
    if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
        merges.decorator_layers = decorator_layers(root, &out);
    }
    out
}

pub(crate) fn decorator_set_reference(row: TagStruct<'_>) -> Option<TagReference> {
    let TagFieldData::TagReference(data) = row.field("decorator set")?.value()? else { return None };
    reference(data)
}

// H3 Sapien 0x140418E40, Atlas 0x1404EC650: only the primary may
// introduce sets. Without it the inline sets retain their existing slots.
// Preserve source ordinals, including skipped sets, for the editor.
fn decorator_layers(root: TagStruct<'_>, resources: &[LoadedResource]) -> Vec<DecoratorLayer> {
    let decorators = resources.iter().filter(|r| r.kind.group == "scenario_decorators_resource");
    let mut names: Vec<Option<TagReference>> = Vec::new();
    let mut layers = Vec::new();
    let mut add = |tag: TagStruct<'_>, source: PlacementSource, per_bsp: bool| {
        let mut set_indices = Vec::new();
        if let Some(sets) = tag.field_path("decorators[0]/sets").and_then(|f| f.as_block()) {
            for set in sets.iter() {
                let name = decorator_set_reference(set);
                let mut index = names.iter().position(|s| same_reference(s.as_ref(), name.as_ref()));
                if source == PlacementSource::Scenario || (index.is_none() && !per_bsp) {
                    index = Some(names.len());
                    names.push(name);
                }
                set_indices.push(index);
            }
        }
        layers.push(DecoratorLayer { source, set_indices });
    };
    if !decorators.clone().any(|r| !r.per_bsp) {
        add(root, PlacementSource::Scenario, false);
    }
    for r in decorators {
        add(r.tag.root(), r.source, r.per_bsp);
    }
    layers
}

/// The scenario root and its resources as layers: the root keeps every
/// category no loaded primary resource owns.
pub(crate) fn layers<'a>(root: TagStruct<'a>, resources: &'a [LoadedResource], bsps: &[ScenarioBsp], game: GameId) -> Vec<Layer<'a>> {
    let owned: Vec<Category> = resources.iter().filter(|r| !r.per_bsp).flat_map(|r| r.kind.categories.iter().copied()).collect();
    let root_categories: Vec<Category> = Category::ALL.iter().copied().filter(|c| !owned.contains(c)).collect();
    let mut layers = vec![Layer::root(root, &root_categories)];
    for r in resources {
        let rroot = r.tag.root();
        let bsp_map = rroot.field("structure references").and_then(|field| {
            // Reach MCC 0x14010AE80 (360 0x832E8B78) skips the type-4
            // fixup only in this case. An empty map otherwise clears
            // visited indices and flags, including on H2, H3 and ODST.
            if game == GameId::HaloReach && !bsps.is_empty() && field.as_block().is_some_and(|b| b.is_empty()) {
                return None;
            }
            let (refs, _) = decode_block::<ScenarioStructureBspReference>(rroot, "structure references", game);
            Some(refs.iter().map(|r| {
                let key = &r.structure_bsp;
                if key.path.is_empty() {
                    return None;
                }
                let index = bsps.iter().position(|b| same_reference(b.structure.as_ref(), Some(key)))?;
                u8::try_from(index).ok()
            }).collect())
        });
        // A per-BSP layer of a type whose primary is missing still appends.
        layers.push(Layer::new(rroot, r.source, r.kind.categories.to_vec(), BlockNames::RESOURCE, true, bsp_map));
    }
    layers
}
