//! What an edit of the scenario does to the level on show.
//!
//! [`LoadedLevel::edited`] takes the changes of one or more documents and gives
//! the level after them, with the list of what a renderer has to touch
//! ([`ScenarioChange`]). It runs on a worker. The level before stays as it is:
//! both share everything the change did not reach.
//!
//! As in Sapien a change of a placement's row touches the object of that row
//! and what hangs on it, and no other row (H3 `0x14095F890`, called for each
//! changed row by the editor's block interface `0x1400BF620`):
//!
//! - it moves, or it is made again at the same index of [`Level::objects`]
//!   when anything else of it changed;
//! - so does another variant: Sapien looks the name up (`0x14094E5C0`,
//!   `0x14046FD20`) and, where its index is not the object's (`0x14095FBAA`),
//!   deletes the object and makes it again (`0x14095FCFE`, `0x14095FD16`). A
//!   name the model lacks is index -1 (`0x14046FE11`): the object stands
//!   without a variant, and the variant's child objects are not made
//!   (`0x14094A1A9`);
//! - a deleted row leaves its object's place empty, and a new row's object goes
//!   to the end;
//! - the objects a change of names, parents or device groups reaches are made
//!   again too.
//!
//! ODST refreshes only the edited rows, against the objects that stand at that
//! moment (`0x1409FC4B0`). What stands there is in
//! [`Level::objects`] alone, so its edits must be handed in one by one, in the
//! order they were made.
//!
//! What a level reads once for all its places (skies, fog, lights, decals,
//! another BSP) is loaded again: [`LevelUpdate::Reload`]. The load takes over
//! every part whose tags are the same.
//!
//! No light is sampled here: a renderer asks [`LoadedLevel::lighter`] for the
//! light of an object where it ends up.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{ChangedParts, TagChange, TagFieldPath, TagReadList};

use crate::decorators::decorator_bake::{BspDecoratorSet, DecoratorBlock, PlacedDecorators, decorator_set_rebake};
use crate::decorators::decorator_light::decorator_light;
use crate::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use crate::devices::devices::{device_position, placed_device_rest};
use crate::objects::object_definitions::ObjectRole;
use crate::objects::object_placement::{
    CreatedObject, LevelObjects, ObjectIndex, ObjectInputs, ObjectOrigin, ObjectType, ObjectsLevel, OdstRefreshResult, SingleObject, SingleObjectRefusal,
    object_placement_attach, objects_create_from_scenario, odst_refresh_placement, single_object,
};
use crate::scenario::scenario::{DecoratorSetEntry, PlacementSource, ScenarioClusterData, ScenarioModel, ScenarioParts};
use crate::scenario::scenario_constants::{BspIndex, BspMask, PlacementSlot};
use crate::scenario::scenario_layers::ScenarioLayers;
use crate::scenario::scenario_rules::ScaleEdit;
use crate::scenario::scenario_zone_sets::{BspSelection, ZoneSetMode, active_bsps, scenario_postprocess_zone_sets};
use crate::scenario::scenario_zone_state::{KeptPlace, Level, LevelError, LoadedLevel, ScenarioRead, cluster_skies, doors_of, go_on, read_placement_bounds, read_portals};
use crate::tag_files::Tags;

/// What one or more document changes do to a loaded level. Made on a worker by
/// [`LoadedLevel::edited`]; whoever turns it into a change of the picture still
/// has the level before.
pub struct ScenarioChange {
    /// The level after the change: `assembly.decorators` holds the sets that
    /// were baked again; `objects` and `doors` are new only where the change
    /// reaches them. With [`LevelUpdate::Reload`]: the level before.
    pub level: Arc<LoadedLevel>,
    /// By slot, each once.
    pub placements: Vec<PlacedChange>,
    pub parts: ScenarioParts,
    /// `(bsp, set)` of the merged decorator sets whose plants or definition
    /// changed, in that order. A set that has no plant left in a BSP is missing
    /// from the BSP's list in `level`.
    pub decorator_sets: Vec<(BspIndex, u16)>,
    pub update: LevelUpdate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacedChange {
    pub slot: PlacementSlot,
    pub kind: PlacedKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacedKind {
    /// Only its place: its instances move, with what hangs on it. Its rows in
    /// [`LoadedLevel::objects`] keep the place they were last made at.
    Moved,
    /// Its scale, in the games where that is part of the transform
    /// ([`ScaleEdit::Transform`]).
    Scaled,
    /// It looks different: the object and its family are made again at the same
    /// index of [`Level::objects`]. The text is for the log.
    Rebuilt(&'static str),
    /// A new row, or one that is back: its object stands in [`Level::objects`],
    /// a new one at the end, if the game creates it.
    Added,
    /// Its row was deleted, or the game does not create it any more: its
    /// objects' rows in [`LoadedLevel::objects`] are empty.
    Gone,
    /// Folder, comment, script name, its row number: the picture is the same.
    Data,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LevelUpdate {
    /// The same content: the new versions are noted, nothing else.
    Nothing,
    /// Only what cards, overlays, sound and picking read: the picture is the
    /// same.
    Data,
    Edit,
    /// The level has to be loaded again, with the one on show as
    /// `LevelInputs::previous`, which stays on show until then. The text says
    /// why.
    Reload(String),
}

/// Parts that go into the load and not into single objects.
const LOADED_ONCE: [(ScenarioParts, &str); 8] = [
    (ScenarioParts::SETTINGS, "the scenario's own fields changed"),
    (ScenarioParts::SKIES, "the skies changed"),
    (ScenarioParts::LIGHTS, "the light volumes changed"),
    (ScenarioParts::DECALS, "the decals changed"),
    (ScenarioParts::CUBEMAPS, "the cube maps changed"),
    (ScenarioParts::CLUSTER_PALETTES, "a palette of the clusters changed"),
    (ScenarioParts::META, "the structure metadata changed"),
    (ScenarioParts::FLOCKS, "the flocks changed"),
];

/// Parts the zone set's PVS and the portals are made of.
const ZONES: ScenarioParts = ScenarioParts::BSPS.or(ScenarioParts::ZONE_SETS).or(ScenarioParts::PVS);

type DecoratorUpdate = (Option<PlacedDecorators>, Vec<(BspIndex, u16)>);

impl LoadedLevel {
    /// The level after `changes`, which are all changes since this one was
    /// made. `Err`: a changed tag cannot be read, or the job was cancelled;
    /// this level stays as it is.
    pub fn edited(&self, tags: &Tags, changes: &[TagChange], threads: usize) -> Result<ScenarioChange, LevelError> {
        go_on(tags)?;
        let before = &self.level;
        let (mut scenario, found) = before.scenario.updated(tags, changes)?;
        let parts = found.parts;
        let reload = |why: String| ScenarioChange {
            level: Arc::new(self.clone()),
            placements: Vec::new(),
            parts,
            decorator_sets: Vec::new(),
            update: LevelUpdate::Reload(why),
        };
        if let Some(why) = found.reload.or_else(|| needs_load(&before.scenario, &scenario, parts)) {
            return Ok(reload(why));
        }
        // The lighter resolves named probes from the scenario it was built with.
        if found.placements.iter().any(|change| {
            let name = |model: &ScenarioModel| {
                model.placements.get(change.slot.at()).filter(|row| !row.gone).and_then(|row| row.light_airprobe.as_ref()).cloned()
            };
            name(&before.scenario) != name(&scenario)
        }) {
            return Ok(reload("a placement's light airprobe changed".to_owned()));
        }
        // Halo 3's and ODST's chocolate mountain of a zone set is a row of the
        // scenario's `LevelDigest`: `ScenarioModel::updated` asks for the load.
        let read = self.read_after(tags, &scenario);

        // The zone sets, and what is seen through their PVS.
        let zones = parts.has(ZONES);
        let mut level = before.clone();
        if zones {
            scenario_postprocess_zone_sets(&mut scenario, ZoneSetMode::Editor);
            let selection = selection_after(before.selection, &before.scenario, &scenario);
            let Some(selection) = selection.filter(|selection| active_bsps(&scenario, *selection) == before.active) else {
                return Ok(reload("the zone set has other BSPs".to_owned()));
            };
            let portals = read_portals(tags, &scenario, selection, &before.bsps, &before.collision);
            level.selection = selection;
            level.seams = Arc::new(portals.seams.clone());
            level.portals = Arc::new(portals);
            go_on(tags)?;
        }

        // The placements and which of them stand in the level.
        let mut told: BTreeMap<PlacementSlot, PlacedKind> = found.placements.iter().map(|change| (change.slot, change.kind)).collect();
        let _definitions = if !told.is_empty() || parts.has(ScenarioParts::PLACEMENTS.or(ScenarioParts::NAMES).or(ScenarioParts::DEVICE_GROUPS)) {
            let edited: Vec<PlacementSlot> = told.keys().copied().filter(|slot| !scenario.placements[*slot].gone).collect();
            // Held until the objects are made, which ask for the same forms.
            let definitions = read_placement_bounds(tags, &mut scenario, &edited, threads);
            attach(&mut scenario, before);
            let objects = match scenario.game {
                GameId::Halo3Odst => {
                    let (objects, kept) = odst_objects(before, &scenario, &told);
                    let places = kept_after(before, &told, &kept);
                    if places != *before.odst_kept {
                        level.odst_kept = Arc::new(places);
                    }
                    // Sapien left these where they were.
                    told.extend(kept.into_iter().map(|slot| (slot, PlacedKind::Data)));
                    objects
                }
                GameId::HaloCe
                | GameId::Halo2
                | GameId::Halo3
                | GameId::HaloReach
                | GameId::Halo4
                | GameId::Halo2Amp
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest => created_after(&before.objects, &objects_create_from_scenario(&scenario, before.active, &before.creation, &*before.collision)),
            };
            if objects.as_slice() != before.objects.as_slice() {
                level.objects = Arc::new(objects);
            }
            go_on(tags)?;
            definitions
        } else {
            Vec::new()
        };
        level.scenario = Arc::new(scenario);
        let mut kinds = placed_kinds(before, &level, &self.objects, &told, tags.rules().scenario.scale);

        // The objects that are made again, and the doors.
        let objects = match self.objects_after(tags, &level, &mut kinds)? {
            Ok(objects) => objects,
            Err(refusal) => return Ok(reload(refusal.to_string())),
        };
        let is_machine = |level: &Level, slot: PlacementSlot| level.scenario.placements.get(slot.at()).is_some_and(|row| row.kind == ObjectType::Machine);
        let machines = kinds.iter().any(|(slot, kind)| *kind != PlacedKind::Data && (is_machine(before, *slot) || is_machine(&level, *slot)));
        let doors = if zones || machines { doors_of(&level, tags) } else { self.doors.clone() };
        go_on(tags)?;

        // The decorators, which stand on their own.
        let (decorators, decorator_sets) = self.decorators_after(tags, &level, changes, parts)?;
        let assembly = match decorators {
            Some(decorators) => {
                let mut assembly = Arc::clone(&self.assembly);
                Arc::make_mut(&mut assembly).decorators = decorators;
                assembly
            }
            None => Arc::clone(&self.assembly),
        };

        let update = if zones || !decorator_sets.is_empty() || kinds.values().any(|kind| *kind != PlacedKind::Data) {
            LevelUpdate::Edit
        } else if !parts.is_empty() || !kinds.is_empty() || !Arc::ptr_eq(&assembly, &self.assembly) {
            LevelUpdate::Data
        } else {
            LevelUpdate::Nothing
        };
        let start = level.scenario.first_start();
        let after = LoadedLevel {
            level,
            assembly,
            objects,
            water: Arc::clone(&self.water),
            lighter: Arc::clone(&self.lighter),
            throttles: Arc::clone(&self.throttles),
            doors,
            start,
            steps: Arc::clone(&self.steps),
            read,
        };
        Ok(ScenarioChange {
            level: Arc::new(after),
            placements: kinds.into_iter().map(|(slot, kind)| PlacedChange { slot, kind }).collect(),
            parts,
            decorator_sets,
            update,
        })
    }

    /// The tags `scenario` was made from, now that `updated` has read the
    /// changed ones.
    fn read_after(&self, tags: &Tags, scenario: &ScenarioModel) -> Arc<ScenarioRead> {
        let mut read: TagReadList = self.read.tags.clone();
        read.merge(&tags.view().read_list());
        // Of a layer that was only saved nothing is read.
        for layer in scenario.layers.iter() {
            read.set(&layer.key, layer.version.clone());
        }
        Arc::new(ScenarioRead { stored_skies: Arc::clone(&self.read.stored_skies), tags: read })
    }

    /// The table of objects after the change: the families of new and changed
    /// placements made again, each at its own indices, those of deleted ones
    /// emptied. Adds to `kinds` what a move changes beside the place.
    fn objects_after(
        &self,
        tags: &Tags,
        level: &Level,
        kinds: &mut BTreeMap<PlacementSlot, PlacedKind>,
    ) -> Result<Result<Arc<LevelObjects>, SingleObjectRefusal>, LevelError> {
        let mut objects = Arc::clone(&self.objects);
        if kinds.values().all(|kind| *kind == PlacedKind::Data) {
            return Ok(Ok(objects));
        }
        let cubemaps = self.assembly.cluster_cubemaps();
        let inputs = ObjectInputs { cubemaps: &cubemaps, held_weapons: true };
        let single = |seed: &LevelObjects, slot: PlacementSlot, created: &[CreatedObject]| -> Result<SingleObject, SingleObjectRefusal> {
            single_object(ObjectsLevel { level, scenario: &level.scenario, objects: created }, &inputs, slot.0, seed, tags)
        };

        // The new ones first, in the order of their indices: each is made
        // against a table that has every object before it.
        let known = self.level.objects.len();
        let mut added: Vec<(usize, PlacementSlot)> = level
            .objects
            .iter()
            .enumerate()
            .filter(|(_, object)| !object.gone)
            .map(|(created, object)| (created, PlacementSlot(object.placement)))
            .filter(|(created, slot)| *created >= known || kinds.get(slot) == Some(&PlacedKind::Added))
            .collect();
        added.sort_unstable();
        for (created, slot) in added {
            go_on(tags)?;
            match single(&objects, slot, &level.objects[..known.max(created + 1)]) {
                Ok(made) => Arc::make_mut(&mut objects).splice(&made.objects, &made.family),
                Err(refusal) => return Ok(Err(refusal)),
            }
        }

        // Then the changed ones. An object that went leaves empty rows, and what
        // hung on it is made without it.
        let mut done: HashSet<ObjectIndex> = HashSet::new();
        for (slot, kind) in kinds.iter().filter(|(_, kind)| matches!(kind, PlacedKind::Rebuilt(_) | PlacedKind::Gone)) {
            let object = objects.of_placement(slot.0);
            // Made with the family of another one already.
            let made = object.is_some_and(|object| done.contains(&object));
            if made || (*kind == PlacedKind::Gone && object.is_none()) {
                continue;
            }
            go_on(tags)?;
            match single(&objects, *slot, &level.objects) {
                Ok(made) => {
                    Arc::make_mut(&mut objects).splice(&made.objects, &made.family);
                    done.extend(made.family);
                }
                Err(refusal) => return Ok(Err(refusal)),
            }
        }

        if colors_follow_place(level.scenario.game) {
            for (slot, kind) in kinds.iter_mut().filter(|(_, kind)| matches!(kind, PlacedKind::Moved | PlacedKind::Scaled)) {
                let Some(object) = objects.of_placement(slot.0).filter(|object| !done.contains(object)) else { continue };
                let picks = |member: &ObjectIndex| objects.definition_of(*member).is_some_and(|definition| !definition.change_colors.initial.is_empty());
                if !objects.family(object).iter().any(picks) {
                    continue;
                }
                go_on(tags)?;
                let Ok(made) = single(&objects, *slot, &level.objects) else { continue };
                let color = |table: &LevelObjects, member: ObjectIndex| table.get(member).map(|object| object.change_colors);
                if made.family.iter().any(|member| color(&made.objects, *member) != color(&objects, *member)) {
                    Arc::make_mut(&mut objects).splice(&made.objects, &made.family);
                    done.extend(made.family);
                    *kind = PlacedKind::Rebuilt("change colors");
                }
            }
        }

        // Halo 2 rolls the permutations of a refreshed object again.
        if level.scenario.game == GameId::Halo2 {
            let rolled: Vec<ObjectIndex> = refreshed_halo2(level, kinds).into_iter().filter_map(|slot| objects.of_placement(slot.0)).collect();
            if !rolled.is_empty() {
                let changed = Arc::make_mut(&mut objects).roll_again(&rolled);
                for object in changed {
                    let Some(ObjectOrigin::Placed { placement, .. }) = objects.get(object).map(|object| object.origin) else { continue };
                    let slot = PlacementSlot(placement);
                    let kind = kinds.entry(slot).or_insert(PlacedKind::Data);
                    if !matches!(kind, PlacedKind::Rebuilt(_) | PlacedKind::Added) {
                        if matches!(kind, PlacedKind::Moved | PlacedKind::Scaled) {
                            go_on(tags)?;
                            match single(&objects, slot, &level.objects) {
                                Ok(made) => Arc::make_mut(&mut objects).splice(&made.objects, &made.family),
                                Err(refusal) => return Ok(Err(refusal)),
                            }
                        }
                        *kind = PlacedKind::Rebuilt("roll");
                    }
                }
            }
        }
        Ok(Ok(objects))
    }

    /// The decorators after the change, and the `(bsp, set)` that are others
    /// now. `None`: nothing changed.
    fn decorators_after(
        &self,
        tags: &Tags,
        level: &Level,
        changes: &[TagChange],
        parts: ScenarioParts,
    ) -> Result<DecoratorUpdate, LevelError> {
        let rules = tags.rules().decorators;
        let held = &self.assembly.decorators;
        // A set's own tag, its model or its texture is none of the scenario's.
        let others = changes.iter().any(|change| change.parts != ChangedParts::Nothing && level.scenario.layer_of(&change.tag).is_none());
        if !rules.placed || held.sets.is_empty() || !(others || parts.has(ScenarioParts::DECORATORS)) {
            return Ok((None, Vec::new()));
        }
        let mut placed = held.clone();
        let mut redefined = vec![false; placed.sets.len()];
        if others {
            for (set, redefined) in placed.sets.iter_mut().zip(&mut redefined) {
                // A set that cannot be read any more is shown as it was.
                let Some(now) = set.tag.as_ref().and_then(|tag| tags.noted(tags.runtime::<DecoratorSetDefinition>(tag, &()))) else { continue };
                if !set.definition.as_ref().is_some_and(|held| Arc::ptr_eq(held, &now)) {
                    set.definition = Some(now);
                    *redefined = true;
                }
            }
        }
        let replaced = if parts.has(ScenarioParts::DECORATORS) { sets_with_other_plants(&level.scenario, changes) } else { vec![false; redefined.len()] };
        let asked: Vec<usize> = (0..redefined.len()).filter(|set| redefined[*set] || replaced.get(*set).copied().unwrap_or(false)).collect();
        if asked.is_empty() {
            return Ok((None, Vec::new()));
        }

        // Each set opens the layers for itself: held here, they are parsed once.
        let _layers = ScenarioLayers::open(tags, &level.scenario.path)?;
        let light = decorator_light(level, rules.light, tags);
        let mut changed = Vec::new();
        for bsp in &level.bsps {
            for &set in &asked {
                go_on(tags)?;
                let number = set as u16;
                let baked = decorator_set_rebake(level, &placed, bsp.index, number, light.as_deref(), tags)?;
                let Some(sets) = placed.bsps.iter_mut().find(|decorators| decorators.bsp == bsp.index).map(|decorators| &mut decorators.sets) else { continue };
                if put_set(sets, baked) || (redefined[set] && sets.iter().any(|held| held.set == number)) {
                    changed.push((bsp.index, number));
                }
            }
        }
        // A definition nothing is planted of is a change to later edits only.
        let any = !changed.is_empty() || redefined.contains(&true);
        Ok((any.then_some(placed), changed))
    }
}

/// Why the level has to be loaded again, if it has to.
fn needs_load(before: &ScenarioModel, after: &ScenarioModel, parts: ScenarioParts) -> Option<String> {
    if let Some((_, why)) = LOADED_ONCE.iter().find(|(part, _)| parts.has(*part)) {
        return Some((*why).to_owned());
    }
    if parts.has(ScenarioParts::BSPS) {
        let same = before.bsps.len() == after.bsps.len()
            && before.bsps.iter().zip(after.bsps.iter()).all(|(old, new)| {
                old.structure == new.structure
                    && old.lightmap == new.lightmap
                    && old.lighting_info == new.lighting_info
                    && old.structure_metadata == new.structure_metadata
                    && old.cubemap == new.cubemap
                    && old.wind == new.wind
                    && old.authored_light_probe == new.authored_light_probe
                    && old.vehicle_authored_light_probe == new.vehicle_authored_light_probe
            });
        if !same {
            return Some("a tag of a BSP changed".to_owned());
        }
    }
    if parts.has(ScenarioParts::CLUSTER_DATA) && !same_cluster_looks(&before.cluster_data, &after.cluster_data) {
        return Some("a cluster has another atmosphere, camera effect or weather".to_owned());
    }
    if before.detail_objects != after.detail_objects {
        return Some("the detail object palette changed".to_owned());
    }
    if parts.has(ScenarioParts::DECORATORS) {
        let others = match after.game {
            // Drawn as the tag has them, all in one.
            GameId::Halo2 => true,
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 => {
                let same = |(old, new): (&DecoratorSetEntry, &DecoratorSetEntry)| (old.source, old.block_index, &old.set) == (new.source, new.block_index, &new.set);
                before.decorators.len() != after.decorators.len() || !before.decorators.iter().zip(after.decorators.iter()).all(same)
            }
            // Nothing is planted.
            GameId::HaloCe | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
        };
        if others {
            return Some("the decorator sets changed".to_owned());
        }
    }
    None
}

/// Whether two states of the cluster data give the same picture. Their sounds
/// are heard, not drawn.
fn same_cluster_looks(before: &[ScenarioClusterData], after: &[ScenarioClusterData]) -> bool {
    before.len() == after.len()
        && before.iter().zip(after).all(|(old, new)| {
            old.bsp == new.bsp
                && old.bsp_checksum == new.bsp_checksum
                && old.centroids == new.centroids
                && old.atmosphere == new.atmosphere
                && old.camera_fx == new.camera_fx
                && old.weather == new.weather
        })
}

/// The selection on show in the scenario after an edit: the zone set or BSP of
/// that name, wherever it is now. One that was renamed keeps its place.
fn selection_after(selection: BspSelection, before: &ScenarioModel, after: &ScenarioModel) -> Option<BspSelection> {
    let name = selection.name(before)?;
    if selection.name(after) == Some(name) {
        return Some(selection);
    }
    let (count_before, count_after) = match selection {
        BspSelection::ZoneSet(_) => (before.zone_sets.len(), after.zone_sets.len()),
        BspSelection::SingleBsp(_) => (before.bsps.len(), after.bsps.len()),
    };
    let at = |index: usize| match selection {
        BspSelection::ZoneSet(_) => u16::try_from(index).ok().map(BspSelection::ZoneSet),
        BspSelection::SingleBsp(_) => u8::try_from(index).ok().map(BspSelection::SingleBsp),
    };
    let named = (0..count_after).filter_map(at).find(|other| other.name(after) == Some(name));
    named.or_else(|| (count_before == count_after).then_some(selection))
}

/// The attach pass over the edited scenario. The skies stay the ones of
/// `before` while the pass gives them nothing else.
fn attach(scenario: &mut ScenarioModel, before: &Level) {
    object_placement_attach(scenario, before.active, &cluster_skies(&before.bsps), &*before.collision);
    let old = &before.scenario.skies;
    if scenario.skies == *old {
        scenario.skies = Arc::clone(old);
    }
}

/// `before` with the objects the game creates now (`now`): a known placement
/// keeps its index, one that is not created any more is gone, one that is back
/// is there again, new ones go to the end in the order of creation.
fn created_after(before: &[CreatedObject], now: &[CreatedObject]) -> Vec<CreatedObject> {
    let index: HashMap<u32, usize> = before.iter().enumerate().map(|(index, object)| (object.placement, index)).collect();
    let mut after: Vec<CreatedObject> = before.iter().map(|object| CreatedObject { gone: true, ..*object }).collect();
    for object in now {
        match index.get(&object.placement) {
            Some(index) => after[*index] = *object,
            None => after.push(*object),
        }
    }
    after
}

/// Where the startup objects stand that Sapien left in place, after an ODST
/// refresh of the rows `told`, which left `kept` in place: a kept object stays
/// where it stood before, any other refreshed row's object stands at its row.
fn kept_after(before: &Level, told: &BTreeMap<PlacementSlot, PlacedKind>, kept: &[PlacementSlot]) -> BTreeMap<PlacementSlot, KeptPlace> {
    let mut places = (*before.odst_kept).clone();
    places.retain(|slot, _| !told.contains_key(slot) || kept.contains(slot));
    for slot in kept {
        if let Some(row) = before.scenario.placements.get(slot.at()) {
            places.entry(*slot).or_insert_with(|| KeptPlace::of(row));
        }
    }
    places
}

/// ODST: the objects of a level loaded again in place of `previous`, and where
/// the startup objects stand that Sapien left in place. Sapien never loads the
/// level again for an edit: the objects stand as the edits since the opening
/// left them, and only the rows that differ now are refreshed (`0x1409FC4B0`),
/// as an edit of them would. `None`: not ODST, or another scenario, zone set,
/// BSP or creation option, or rows were added or deleted since; then every
/// object is made from its row.
pub(super) fn odst_carried(
    previous: &Level,
    scenario: &ScenarioModel,
    selection: BspSelection,
    active: BspMask,
    bsps: &[Arc<crate::scenario::scenario_zone_state::LoadedBsp>],
    creation: &crate::objects::object_placement::CreationOptions,
) -> Option<(Vec<CreatedObject>, BTreeMap<PlacementSlot, KeptPlace>)> {
    let old = &previous.scenario;
    let same_level = scenario.game == GameId::Halo3Odst
        && old.game == GameId::Halo3Odst
        && old.path == scenario.path
        && previous.selection == selection
        && previous.active == active
        && previous.creation == *creation
        && previous.bsps.len() == bsps.len()
        && previous.bsps.iter().zip(bsps).all(|(a, b)| Arc::ptr_eq(a, b));
    if !same_level || old.placements.slots() != scenario.placements.slots() {
        return None;
    }
    let mut told = BTreeMap::new();
    for slot in (0..scenario.placements.slots() as u32).map(PlacementSlot) {
        let (was, now) = (&old.placements[slot], &scenario.placements[slot]);
        if was.gone || now.gone || was.kind != now.kind || was.source != now.source || was.block_index != now.block_index {
            return None;
        }
        if !was.same_content(now) {
            told.insert(slot, PlacedKind::Rebuilt("the level was loaded again"));
        }
    }
    let (objects, kept) = odst_objects(previous, scenario, &told);
    Some((objects, kept_after(previous, &told, &kept)))
}

/// The objects of an ODST level after one edit, and the slots of startup
/// objects that stay where they stood although their row moved out of the
/// BSPs. Only the edited rows are asked, in the order of their blocks
/// (`0x1409FC4B0`); all others stand, under the names they have.
fn odst_objects(before: &Level, scenario: &ScenarioModel, told: &BTreeMap<PlacementSlot, PlacedKind>) -> (Vec<CreatedObject>, Vec<PlacementSlot>) {
    let old = &before.scenario;
    let mut objects: Vec<CreatedObject> = before.objects.to_vec();
    let index: HashMap<u32, usize> = objects.iter().enumerate().map(|(index, object)| (object.placement, index)).collect();
    // Whose name is taken, and the BSPs a child of that name gets.
    let mut names: HashMap<u16, BspMask> = HashMap::new();
    let mut owners: HashMap<u16, u32> = HashMap::new();
    let old_name = |slot: PlacementSlot| old.placements.get(slot.at()).and_then(|row| row.name).and_then(|name| name_after(old, scenario, name));
    for object in objects.iter_mut().filter(|object| !object.gone) {
        let slot = PlacementSlot(object.placement);
        if scenario.placements[slot].gone {
            object.gone = true;
        } else if let Some(name) = old_name(slot) {
            names.entry(name).or_insert(object.bsps);
            owners.entry(name).or_insert(object.placement);
        }
    }

    let mut kept = Vec::new();
    for (slot, row) in scenario.placements.living() {
        let before_edit = old.placements.get(slot.at());
        // A row that only got another number or folder is not refreshed.
        let same = before_edit.is_some_and(|before_edit| !before_edit.gone && before_edit.same_content(row));
        if same || !told.contains_key(&slot) {
            continue;
        }
        if let Some(name) = old_name(slot).filter(|name| owners.get(name) == Some(&slot.0)) {
            names.remove(&name);
            owners.remove(&name);
        }
        let at = index.get(&slot.0).copied();
        let stands = at.is_some_and(|at| !objects[at].gone);
        let same_definition = stands && before_edit.is_some_and(|before_edit| before_edit.definition == row.definition);
        let object = match odst_refresh_placement(scenario, before, slot.0, same_definition, &names, &before.creation) {
            OdstRefreshResult::Placed(object) => Some(object),
            OdstRefreshResult::KeptStartup => {
                kept.push(slot);
                at.map(|at| objects[at])
            }
            OdstRefreshResult::Absent => None,
        };
        match (object, at) {
            (Some(object), Some(at)) => objects[at] = object,
            (Some(object), None) => objects.push(object),
            (None, Some(at)) => objects[at].gone = true,
            (None, None) => {}
        }
        if let (Some(object), Some(name)) = (object, row.name) {
            names.insert(name, object.bsps);
            owners.insert(name, slot.0);
        }
    }

    // Every device follows its group, edited or not.
    if !Arc::ptr_eq(&old.device_groups, &scenario.device_groups) {
        for object in objects.iter_mut().filter(|object| !object.gone) {
            object.device_position = device_position(scenario, &scenario.placements[object.placement as usize]);
        }
    }
    (objects, kept)
}

/// The number the object name `name` of `before` has in `after`: its own while
/// the text is the same, else the one of the first equal text.
fn name_after(before: &ScenarioModel, after: &ScenarioModel, name: u16) -> Option<u16> {
    let text = &before.object_names.get(usize::from(name))?.name;
    if after.object_names.get(usize::from(name)).is_some_and(|other| other.name == *text) {
        return Some(name);
    }
    after.object_names.iter().position(|other| other.name == *text).and_then(|index| u16::try_from(index).ok())
}

/// Which object each placement has, by slot; none for one that is gone.
fn standing(level: &Level) -> Vec<Option<CreatedObject>> {
    let mut by_slot = vec![None; level.scenario.placements.slots()];
    for object in level.objects.iter().filter(|object| !object.gone) {
        if let Some(entry) = by_slot.get_mut(object.placement as usize) {
            *entry = Some(*object);
        }
    }
    by_slot
}

/// The placement on whose object each placement's object hangs, by slot. Two
/// objects never have the same name: the second is not created.
fn parents(level: &Level, standing: &[Option<CreatedObject>]) -> Vec<Option<u32>> {
    let placements = &level.scenario.placements;
    let mut named: HashMap<u16, u32> = HashMap::new();
    for object in standing.iter().flatten() {
        if let Some(name) = placements[object.placement as usize].name {
            named.insert(name, object.placement);
        }
    }
    let parent = |object: &CreatedObject| placements[object.placement as usize].parent.as_ref().and_then(|parent| named.get(&parent.name).copied());
    standing.iter().map(|object| object.as_ref().and_then(parent)).collect()
}

/// What happens to each placement the change reaches: `told` says what differs
/// in its row, the two levels which objects stand.
fn placed_kinds(
    before: &Level,
    after: &Level,
    objects: &LevelObjects,
    told: &BTreeMap<PlacementSlot, PlacedKind>,
    scale: ScaleEdit,
) -> BTreeMap<PlacementSlot, PlacedKind> {
    if told.is_empty()
        && Arc::ptr_eq(&before.objects, &after.objects)
        && Arc::ptr_eq(&before.scenario.device_groups, &after.scenario.device_groups)
    {
        return BTreeMap::new();
    }
    let (was, is) = (standing(before), standing(after));
    let (old_parents, new_parents) = (parents(before, &was), parents(after, &is));
    let device_changed = |slot: PlacementSlot| {
        let old_row = &before.scenario.placements[slot];
        if !old_row.kind.is_device() {
            return false;
        }
        let Some(definition) = objects.of_placement(slot.0).and_then(|object| objects.definition_of(object)) else { return false };
        let ObjectRole::Device(device) = &definition.role else { return false };
        placed_device_rest(&before.scenario, old_row, device) != placed_device_rest(&after.scenario, &after.scenario.placements[slot], device)
    };
    let mut kinds = BTreeMap::new();
    for (at, now) in is.iter().enumerate() {
        let slot = PlacementSlot(at as u32);
        let told = told.get(&slot).copied();
        let kind = match (was.get(at).and_then(Option::as_ref), now) {
            (Some(_), None) => Some(PlacedKind::Gone),
            (None, Some(_)) => Some(PlacedKind::Added),
            // It was not there and is not: only a row that came or went.
            (None, None) => told.map(|told| match told {
                PlacedKind::Added | PlacedKind::Gone => told,
                PlacedKind::Moved | PlacedKind::Scaled | PlacedKind::Rebuilt(_) | PlacedKind::Data => PlacedKind::Data,
            }),
            (Some(_), Some(_)) => {
                let other_parent = old_parents.get(at).copied().flatten() != new_parents[at];
                let attached = after.scenario.placements[slot].parent.is_some();
                let told = told.map(|told| match told {
                    // The marker places it, not its row.
                    PlacedKind::Moved | PlacedKind::Scaled if attached => PlacedKind::Rebuilt("attached"),
                    PlacedKind::Scaled => match scale {
                        ScaleEdit::None => PlacedKind::Data,
                        ScaleEdit::Rebuild => PlacedKind::Rebuilt("scale"),
                        ScaleEdit::Transform => PlacedKind::Scaled,
                    },
                    PlacedKind::Added | PlacedKind::Gone => PlacedKind::Rebuilt("another row"),
                    PlacedKind::Moved | PlacedKind::Rebuilt(_) | PlacedKind::Data => told,
                });
                match told {
                    Some(PlacedKind::Rebuilt(_)) => told,
                    _ if other_parent => Some(PlacedKind::Rebuilt("parent")),
                    _ if device_changed(slot) => Some(PlacedKind::Rebuilt("device")),
                    _ => told,
                }
            }
        };
        if let Some(kind) = kind {
            kinds.insert(slot, kind);
        }
    }
    kinds
}

/// Whether an object picks its change colors by where its row puts it
/// (Halo 2 `0x9D3360`, Halo 3 `0x140954B90`, Halo 4 `0x14121B730`).
fn colors_follow_place(game: GameId) -> bool {
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => true,
        GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    }
}

/// The placements Halo 2's editor refreshes for this change
/// (`editor_scenario_object_refresh` `0x9DBA70`): the edited rows, and every
/// row of a block that got or lost one (`0x4741AE`). A new object was rolled
/// when it was made.
fn refreshed_halo2(level: &Level, kinds: &BTreeMap<PlacementSlot, PlacedKind>) -> Vec<PlacementSlot> {
    let placements = &level.scenario.placements;
    let block = |slot: PlacementSlot| (placements[slot].source, placements[slot].kind);
    let resized: HashSet<(PlacementSource, ObjectType)> =
        kinds.iter().filter(|(_, kind)| matches!(kind, PlacedKind::Added | PlacedKind::Gone)).map(|(slot, _)| block(*slot)).collect();
    let refreshed = |slot: &PlacementSlot| match kinds.get(slot) {
        Some(PlacedKind::Moved | PlacedKind::Scaled | PlacedKind::Rebuilt(_)) => true,
        Some(PlacedKind::Added | PlacedKind::Gone) => false,
        Some(PlacedKind::Data) | None => resized.contains(&block(*slot)),
    };
    level.objects.iter().filter(|object| !object.gone).map(|object| PlacementSlot(object.placement)).filter(refreshed).collect()
}

/// Which elements of a layer's `sets` a change touches.
#[derive(Debug, PartialEq)]
enum TouchedSets {
    All,
    These(Vec<usize>),
}

fn touched_sets(parts: &ChangedParts) -> TouchedSets {
    let paths = match parts {
        ChangedParts::Nothing => return TouchedSets::These(Vec::new()),
        ChangedParts::Whole => return TouchedSets::All,
        ChangedParts::Fields(paths) => paths,
    };
    let mut sets = Vec::new();
    for TagFieldPath { segments } in paths {
        if !segments.first().is_some_and(|block| block.name == "decorators") {
            continue;
        }
        match segments.get(1) {
            Some(block) if block.name == "sets" => match block.index {
                Some(index) => sets.push(index),
                None => return TouchedSets::All,
            },
            // The transform of the whole layer.
            Some(_) | None => return TouchedSets::All,
        }
    }
    TouchedSets::These(sets)
}

/// Which merged sets may have other plants after `changes`, by their index in
/// `ScenarioModel::decorators`.
fn sets_with_other_plants(scenario: &ScenarioModel, changes: &[TagChange]) -> Vec<bool> {
    let mut out = vec![false; scenario.decorators.len()];
    for change in changes {
        let Some(layer) = scenario.layer_of(&change.tag) else { continue };
        let elements = match touched_sets(&change.parts) {
            TouchedSets::All => return vec![true; out.len()],
            TouchedSets::These(elements) => elements,
        };
        for element in elements {
            let own = scenario.decorators.iter().position(|entry| entry.source == layer.source && usize::from(entry.block_index) == element);
            match own {
                Some(set) => out[set] = true,
                // An element that plants for a set of another layer.
                None => return vec![true; out.len()],
            }
        }
    }
    out
}

/// Puts a set baked again into a BSP's list, which is in the order of the sets
/// and has none without plants. Whether that changed anything.
fn put_set(sets: &mut Vec<BspDecoratorSet>, baked: BspDecoratorSet) -> bool {
    let at = sets.binary_search_by_key(&baked.set, |held| held.set);
    match (at, baked.blocks.is_empty()) {
        (Err(_), true) => false,
        (Err(at), false) => {
            sets.insert(at, baked);
            true
        }
        (Ok(at), true) => {
            sets.remove(at);
            true
        }
        (Ok(at), false) => {
            let changed = !same_plants(&sets[at], &baked);
            if changed {
                sets[at] = baked;
            }
            changed
        }
    }
}

fn same_plants(one: &BspDecoratorSet, other: &BspDecoratorSet) -> bool {
    let same_block = |(one, other): (&DecoratorBlock, &DecoratorBlock)| {
        (one.first, one.count, one.bounds_min, one.bounds_size) == (other.first, other.count, other.bounds_min, other.bounds_size)
            && one.sphere == other.sphere
            && one.mesh_starts == other.mesh_starts
            && one.clusters == other.clusters
    };
    one.instances == other.instances
        && one.lit == other.lit
        && one.dropped == other.dropped
        && one.blocks.len() == other.blocks.len()
        && one.blocks.iter().zip(&other.blocks).all(same_block)
}

#[cfg(test)]
mod tests {
    use blam_tags::math::real_math::BoundingSphere;
    use blam_tags::tag_files::tag_group_editing::delete_block_element;
    use blam_tags::{ChangeCause, OpenTags, TagFile, TagInstances, TagInstancesPolicy, TagStore};

    use super::*;
    use crate::objects::object_placement::CreationOptions;
    use crate::scenario::scenario_edit::{address_of, placement_paths, read_placement_transform, role_of, write_placement_transform};
    use crate::scenario::scenario_zone_state::LevelInputs;
    use crate::tag_files::TagKit;
    use crate::tag_files::runtime_tag::RuntimeTags;
    use crate::tag_files::test_kits::{definitions_root, kit_source, open_document};

    fn object(placement: u32, bsps: u32) -> CreatedObject {
        CreatedObject { placement, bsps: BspMask(bsps), device_position: None, gone: false }
    }

    #[test]
    fn an_object_keeps_its_index_whatever_comes_and_goes() {
        let before = [object(4, 1), object(2, 1), object(9, 1)];
        // 2 was deleted, 9 stands in another BSP, 11 and 10 are new.
        let after = created_after(&before, &[object(4, 1), object(9, 2), object(11, 1), object(10, 1)]);
        assert_eq!(after, [object(4, 1), CreatedObject { gone: true, ..object(2, 1) }, object(9, 2), object(11, 1), object(10, 1)]);
        // Undone: 2 is back at its place, the new ones leave theirs empty.
        let undone = created_after(&after, &before);
        assert_eq!(undone[..3], before);
        assert_eq!(undone.len(), 5);
        assert!(undone[3].gone && undone[4].gone);
    }

    #[test]
    fn a_change_names_the_sets_it_touches() {
        let fields = |paths: &[&str]| ChangedParts::Fields(paths.iter().map(|path| TagFieldPath::parse(path)).collect());
        assert_eq!(touched_sets(&fields(&["decorators[0]/sets[3]/placements", "scenery[1]/position"])), TouchedSets::These(vec![3]));
        assert_eq!(touched_sets(&fields(&["decorators[0]/sets"])), TouchedSets::All, "sets came, went or moved");
        assert_eq!(touched_sets(&fields(&["decorators[0]/global offset"])), TouchedSets::All, "every plant of the layer moves");
        assert_eq!(touched_sets(&ChangedParts::Whole), TouchedSets::All);
        assert_eq!(touched_sets(&ChangedParts::Nothing), TouchedSets::These(Vec::new()));
    }

    fn set(number: u16, plants: &[u8]) -> BspDecoratorSet {
        let block = DecoratorBlock {
            first: 0,
            count: (plants.len() / 16) as u16,
            bounds_min: [0.0; 3],
            bounds_size: [1.0; 3],
            sphere: BoundingSphere { center: [0.0; 3], radius: 1.0 },
            mesh_starts: Vec::new(),
            clusters: Vec::new(),
        };
        let blocks = if plants.is_empty() { Vec::new() } else { vec![block] };
        BspDecoratorSet { set: number, instances: Arc::from(plants.to_vec()), blocks, lit: 0, dropped: 0 }
    }

    #[test]
    fn a_set_baked_again_takes_the_place_of_the_old_one() {
        let mut sets = vec![set(1, &[1; 16]), set(4, &[4; 16])];
        assert!(!put_set(&mut sets, set(4, &[4; 16])), "the same plants");
        assert!(put_set(&mut sets, set(4, &[5; 32])));
        assert!(put_set(&mut sets, set(2, &[2; 16])));
        assert!(put_set(&mut sets, set(1, &[])), "its last plant went");
        assert!(!put_set(&mut sets, set(7, &[])));
        assert_eq!(sets.iter().map(|set| set.set).collect::<Vec<_>>(), [2, 4]);
    }

    /// Halo 3's guardian with its scenario edited: a moved row touches its own
    /// object, a deleted one takes no other's index, and the undo brings it
    /// back to its own.
    #[test]
    fn an_edit_reaches_its_own_row_alone() {
        let Some(source) = kit_source(GameId::Halo3) else { return };
        let path = r"levels\multi\guardian\guardian";
        const KEPT: usize = 256 << 20;
        let open = OpenTags::default();
        let store = TagStore::new(Arc::new(source), TagInstances::new(TagInstancesPolicy { kept_bytes: KEPT }), open.clone());
        let kit = TagKit::new(store, definitions_root().into(), RuntimeTags::new(KEPT));
        let inputs = LevelInputs { scenario: path, selection: None, creation: CreationOptions::default(), previous: None, threads: 0 };
        let loaded = LoadedLevel::load(&kit.tags(), &inputs).unwrap_or_else(|error| panic!("{path}: {error}"));

        // A scenery that hangs on nothing, and the tag its row is in.
        let scenario = &loaded.level.scenario;
        let is_free = |object: &CreatedObject| {
            let row = &scenario.placements[object.placement as usize];
            row.kind == ObjectType::Scenery && row.parent.is_none()
        };
        let created = loaded.level.objects.iter().position(is_free).expect("a scenery");
        let slot = PlacementSlot(loaded.level.objects[created].placement);
        let row = &scenario.placements[slot];
        let address = address_of(row, scenario).expect("an element of a tag");
        let (key, stored) = {
            let tags = kit.tags();
            let layers = ScenarioLayers::open(&tags, path).expect("the scenario");
            let key = layers.all()[row.source.layer()].tag.key().clone();
            let stored = tags.raw(&key).expect("the layer").tag;
            (key, stored)
        };
        let paths = placement_paths(stored.definitions().root_struct(), GameId::Halo3, address.kind, role_of(&address.tag).expect("a role")).expect("paths");

        let mut version = scenario.layers[row.source.layer()].version.clone();
        let mut edited = |level: &LoadedLevel, before: &TagFile, after: &TagFile| -> ScenarioChange {
            open_document(&kit, &open, key.group.to_be_bytes(), key.name.as_str(), after.clone());
            let to = kit.tags().raw(&key).expect("the document").version;
            let from = std::mem::replace(&mut version, to.clone());
            let change = TagChange { tag: key.clone(), from, to, parts: ChangedParts::between(before, after, 64), cause: ChangeCause::Edit, settled: true };
            level.edited(&kit.tags(), &[change], 0).unwrap_or_else(|error| panic!("{error}"))
        };
        let kind_of = |change: &ScenarioChange| change.placements.iter().find(|change| change.slot == slot).map(|change| change.kind);
        let is_there = |level: &LoadedLevel| level.objects.of_placement(slot.0).is_some_and(|object| level.objects.definition_of(object).is_some());

        let mut moved = TagFile::clone(&stored);
        let mut pose = read_placement_transform(moved.root(), &paths, address.index).expect("a pose");
        pose.position.z += 0.01;
        write_placement_transform(&mut moved.root_mut(), &paths, &address, &pose).expect("a new place");
        let after_move = edited(&loaded, &stored, &moved);
        assert_eq!(after_move.update, LevelUpdate::Edit);
        assert_eq!(after_move.placements.iter().map(|change| change.slot).collect::<Vec<_>>(), [slot]);
        assert_eq!(after_move.level.level.objects, loaded.level.objects);

        let mut deleted = moved.clone();
        delete_block_element(&mut deleted, paths.block, address.index as usize);
        let after_delete = edited(&after_move.level, &moved, &deleted);
        assert_eq!(kind_of(&after_delete), Some(PlacedKind::Gone));
        assert!(after_delete.placements.iter().all(|change| change.slot == slot || change.kind == PlacedKind::Data), "{:?}", after_delete.placements);
        assert!(after_delete.level.level.objects[created].gone && !is_there(&after_delete.level));

        let undone = edited(&after_delete.level, &deleted, &moved);
        assert_eq!(kind_of(&undone), Some(PlacedKind::Added));
        assert_eq!(undone.level.level.objects, loaded.level.objects);
        assert!(is_there(&undone.level));
    }
}
