use std::collections::HashMap;

use blam_tags_definitions::runtime::TagReference;

use super::{ChangeClass, attach_with_loaded_bounds, classify_placement};
use crate::objects::object_placement::{CreatedObject, CreationOptions, ObjectType, OdstRefreshResult, odst_placement_record, odst_refresh_placement};
use crate::scenario::scenario::{MergeSource, Placement, PlacementSource, ScenarioModel};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_subjects::SubjectRef;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;
use blam_tags::game::GameId;

/// The live ODST placement state an edit reload needs, independent of the
/// old scene, BSP geometry and collision.
#[derive(Debug, Clone)]
pub struct OdstPlacementRefresh {
    scenario: String,
    selection: BspSelection,
    bsps: Vec<(BspIndex, Option<TagReference>)>,
    sources: Vec<MergeSource>,
    names: Vec<String>,
    device_positions: Vec<f32>,
    placements: Vec<Placement>,
    /// An edited row can keep an earlier rendered pose.
    retained_poses: HashMap<u32, Pose>,
    objects: Vec<Option<CreatedObject>>,
    invalid_patch: bool,
}

type Pose = (blam_tags::math::RealPoint3d, blam_tags::math::RealEulerAngles3d, f32);

impl OdstPlacementRefresh {
    /// Capture the current level and, if supplied, its latest live patch.
    /// Retired IDs index placements, not the creation table or render objects.
    pub fn capture(level: &Level, patch: Option<(&[Placement], &[u32])>) -> Option<Self> {
        let model = &level.scenario;
        if model.game != GameId::Halo3Odst {
            return None;
        }
        let mut placements = model.placements.clone();
        let mut objects = objects_by_placement(level);
        let mut invalid_patch = false;
        if let Some((patched, retired)) = patch {
            invalid_patch = patched.len() != placements.len()
                || patched.iter().zip(&placements).any(|(p, old)| SubjectRef::of_placement(p) != SubjectRef::of_placement(old))
                || retired.iter().any(|&i| i as usize >= placements.len());
            if !invalid_patch {
                for &i in retired {
                    objects[i as usize] = None;
                }
                if patched.iter().zip(&placements).any(|(p, old)| classify_placement(old, p) != ChangeClass::Same) {
                    let mut attached = model.clone();
                    attached.placements = patched.to_vec();
                    attach_with_loaded_bounds(level, &mut attached);
                    for (i, object) in objects.iter_mut().enumerate() {
                        if object.is_some() && classify_placement(&placements[i], &patched[i]) != ChangeClass::Same {
                            *object = Some(odst_placement_record(&attached, level, i as u32));
                        }
                    }
                    placements = attached.placements;
                }
            }
        }
        Some(Self {
            scenario: model.path.clone(),
            selection: level.selection,
            bsps: active_structures(level),
            sources: model.merges.sources.clone(),
            names: model.object_names.iter().map(|n| n.name.clone()).collect(),
            device_positions: device_positions(model),
            placements,
            retained_poses: HashMap::new(),
            objects,
            invalid_patch,
        })
    }

    /// Seed the next edit from the composed level and the document that produced it.
    pub fn capture_document(level: &Level, document: &ScenarioModel) -> Option<Self> {
        let mut state = Self::capture(level, None)?;
        if state.scenario != document.path
            || document.game != GameId::Halo3Odst
            || state.placements.len() != document.placements.len()
            || !state.placements.iter().zip(&document.placements).all(|(live, authored)| {
                SubjectRef::of_placement(live) == SubjectRef::of_placement(authored)
            })
        {
            return None;
        }
        state.retained_poses = state.placements.iter().zip(&document.placements).enumerate()
            .filter(|(_, (live, authored))| pose(live) != pose(authored))
            .map(|(index, (live, _))| (index as u32, pose(live)))
            .collect();
        state.placements.clone_from(&document.placements);
        Some(state)
    }

    /// Apply just before the scene is assembled, after load has attached
    /// the merged rows with their current definition bounds.
    pub fn apply(&self, level: &mut Level, creation: &CreationOptions) -> Result<(), String> {
        let model = &level.scenario;
        if model.game != GameId::Halo3Odst || model.path != self.scenario || level.selection != self.selection {
            return Err("ODST placement refresh needs the same scenario and BSP selection".to_owned());
        }
        if self.invalid_patch {
            return Err("the ODST live patch does not index the captured level's placements".to_owned());
        }
        let (state, _) = self.transition(level, model, model, creation);
        for (&index, &pose) in &state.retained_poses {
            set_pose(&mut level.scenario.placements[index as usize], pose);
        }
        level.objects = state.objects.into_iter().flatten().collect();
        Ok(())
    }

    /// Evaluate an edit on the supplied attached model, keeping the authored
    /// rows as the comparison baseline for the next edit.
    pub(super) fn transition(
        &self, level: &Level, model: &ScenarioModel, authored: &ScenarioModel, creation: &CreationOptions,
    ) -> (Self, Vec<u32>) {
        let bsps = active_structures(level);
        let same_bsps = self.bsps == bsps;
        let fresh = (!same_bsps).then(|| objects_by_placement(level));
        let name_indices = name_remap(&self.names, model);
        let mut before = self.placements.clone();
        for p in &mut before {
            p.name = p.name.map(|n| remap_name(&name_indices, n));
            if let Some(parent) = &mut p.parent {
                parent.name = remap_name(&name_indices, parent.name);
            }
        }
        let matches = match_rows(&self.sources, &before, authored);
        let rows: Vec<_> = matches.iter().enumerate().map(|(i, matched)| match *matched {
            RowMatch::Previous(old) => {
                let p = &before[old];
                let changed = classify_placement(p, &authored.placements[i]) != ChangeClass::Same;
                let object = fresh.as_ref().map_or(self.objects[old], |fresh| fresh[i].filter(|_| !changed));
                Row { previous: Some(p), object, changed }
            }
            // A row without a provable predecessor gets the edit's creation
            // test. It cannot inherit a startup datum or retirement.
            RowMatch::Ambiguous | RowMatch::New => Row { previous: None, object: None, changed: true },
        }).collect();
        let device_positions = device_positions(model);
        let (objects, kept) = refresh_rows(level, model, &rows, creation, device_positions != self.device_positions);
        let mut records = vec![None; rows.len()];
        let mut retained_poses = HashMap::new();
        for object in objects {
            let index = object.placement;
            let i = index as usize;
            records[i] = Some(object);
            if let RowMatch::Previous(old) = matches[i] {
                let retained = self.retained_poses.get(&(old as u32)).copied();
                let effective = if kept.binary_search(&index).is_ok() {
                    Some(retained.unwrap_or_else(|| pose(&before[old])))
                } else if !rows[i].changed && same_bsps {
                    retained
                } else {
                    None
                };
                if let Some(effective) = effective.filter(|&p| p != pose(&authored.placements[i])) {
                    retained_poses.insert(index, effective);
                }
            }
        }
        (Self {
            scenario: self.scenario.clone(),
            selection: self.selection,
            bsps,
            sources: authored.merges.sources.clone(),
            names: authored.object_names.iter().map(|n| n.name.clone()).collect(),
            device_positions,
            placements: authored.placements.clone(),
            retained_poses,
            objects: records,
            invalid_patch: false,
        }, kept)
    }

    pub(super) fn records(&self) -> impl Iterator<Item = CreatedObject> + '_ {
        self.objects.iter().flatten().copied()
    }

    pub(super) fn order_changed(&self, document: &ScenarioModel) -> bool {
        order_changed(&self.sources, &self.placements, document)
    }

    pub(super) fn effective(&self, index: u32, placement: &Placement) -> Placement {
        let mut placement = placement.clone();
        if let Some(&pose) = self.retained_poses.get(&index) {
            set_pose(&mut placement, pose);
        }
        placement
    }
}

fn device_positions(model: &ScenarioModel) -> Vec<f32> {
    model.device_groups.iter().map(|group| group.initial_value).collect()
}

fn active_structures(level: &Level) -> Vec<(BspIndex, Option<TagReference>)> {
    level.active.iter().map(|b| (b, level.scenario.bsps.get(b as usize).and_then(|s| s.structure.clone()))).collect()
}

fn objects_by_placement(level: &Level) -> Vec<Option<CreatedObject>> {
    let mut objects = vec![None; level.scenario.placements.len()];
    for &object in &level.objects {
        objects[object.placement as usize] = Some(object);
    }
    objects
}

fn pose(p: &Placement) -> Pose {
    (p.position, p.rotation, p.scale)
}

fn set_pose(p: &mut Placement, pose: Pose) {
    (p.position, p.rotation, p.scale) = pose;
}

/// A merged name index can move even if the name in its owning tag didn't.
/// Preserve distinct indices for repeated text by mapping occurrences.
fn name_remap(old: &[String], model: &ScenarioModel) -> Vec<u16> {
    let mut names: HashMap<&str, Vec<u16>> = HashMap::new();
    for (i, name) in model.object_names.iter().enumerate().rev() {
        names.entry(name.name.as_str()).or_default().push(i as u16);
    }
    let mut old_counts = HashMap::<&str, usize>::new();
    for name in old {
        *old_counts.entry(name).or_default() += 1;
    }
    names.retain(|name, indices| old_counts.get(name) == Some(&indices.len()));
    old.iter().map(|name| names.get_mut(name.as_str()).and_then(Vec::pop).unwrap_or(u16::MAX)).collect()
}

fn remap_name(indices: &[u16], name: u16) -> u16 {
    indices.get(usize::from(name)).copied().unwrap_or(name)
}

type Block<'a> = (&'a str, &'a str, ObjectType);

fn block<'a>(sources: &'a [MergeSource], p: &Placement) -> Option<Block<'a>> {
    match p.source {
        PlacementSource::Scenario => Some(("", "", p.kind)),
        PlacementSource::Merged(i) => sources.get(usize::from(i)).map(|s| (s.group.as_str(), s.path.as_str(), p.kind)),
    }
}

fn authored_id(p: &Placement) -> Option<u32> {
    // NONE and zero (legacy/unset) are not evidence of identity.
    (!matches!(p.unique_id, 0 | u32::MAX)).then_some(p.unique_id)
}

pub(super) fn placement_order_changed(before: &ScenarioModel, after: &ScenarioModel) -> bool {
    order_changed(&before.merges.sources, &before.placements, after)
}

fn order_changed(sources: &[MergeSource], before: &[Placement], after: &ScenarioModel) -> bool {
    if before.len() != after.placements.len() || before.iter().zip(&after.placements).any(|(old, new)| {
        SubjectRef::of_placement(old) != SubjectRef::of_placement(new)
            || block(sources, old) != block(&after.merges.sources, new)
            || authored_id(old) != authored_id(new)
    }) {
        return true;
    }
    match_rows(sources, before, after).iter().enumerate().any(|(i, row)| {
        !matches!(row, RowMatch::Previous(old) if *old == i)
    })
}

#[derive(Clone, Copy)]
enum RowMatch {
    Previous(usize),
    Ambiguous,
    New,
}

fn block_rows<'a>(sources: &'a [MergeSource], placements: &[Placement]) -> HashMap<Block<'a>, Vec<usize>> {
    let mut groups = HashMap::<_, Vec<_>>::new();
    for (i, p) in placements.iter().enumerate() {
        if let Some(key) = block(sources, p) {
            groups.entry(key).or_default().push(i);
        }
    }
    groups
}

fn unique_keys<K: Eq + std::hash::Hash>(keys: impl Iterator<Item = (usize, K)>) -> HashMap<K, Option<usize>> {
    let mut result = HashMap::new();
    for (i, key) in keys {
        result.entry(key).and_modify(|slot| *slot = None).or_insert(Some(i));
    }
    result
}

fn fingerprint(p: &Placement) -> String {
    let mut p = p.clone();
    p.source = PlacementSource::Scenario;
    p.block_index = 0;
    p.stored_can_attach = Default::default();
    p.bounds = None;
    format!("{p:?}")
}

fn match_rows(sources: &[MergeSource], before: &[Placement], after: &ScenarioModel) -> Vec<RowMatch> {
    let mut result = vec![RowMatch::New; after.placements.len()];
    let old_blocks = block_rows(sources, before);
    let name_text = unique_keys(after.object_names.iter().enumerate().map(|(i, name)| (i, name.name.as_str())));
    let stable_name = |p: &Placement| {
        let name = p.name?;
        let text = &after.object_names.get(usize::from(name))?.name;
        name_text.get(text.as_str()).copied().flatten().map(|_| name)
    };
    for (block, new) in block_rows(&after.merges.sources, &after.placements) {
        let Some(old) = old_blocks.get(&block) else { continue };
        // Use order only for an entirely unchanged block. Otherwise a new
        // row in the same slot must never inherit another object's state.
        if old.len() == new.len() && old.iter().zip(&new).all(|(&a, &b)| classify_placement(&before[a], &after.placements[b]) == ChangeClass::Same) {
            for (&a, &b) in old.iter().zip(&new) {
                result[b] = RowMatch::Previous(a);
            }
            continue;
        }
        let old_ids = unique_keys(old.iter().filter_map(|&i| Some((i, authored_id(&before[i])?))));
        let new_ids = unique_keys(new.iter().filter_map(|&i| Some((i, authored_id(&after.placements[i])?))));
        let paired = |id: u32| old_ids.get(&id).copied().flatten().zip(new_ids.get(&id).copied().flatten());
        for &i in &new {
            if let Some((old, _)) = authored_id(&after.placements[i]).and_then(paired) {
                result[i] = RowMatch::Previous(old);
            }
        }
        // For unset or duplicate IDs, an exact authored value can identify
        // an unchanged row across an insertion/removal.
        let old_values = unique_keys(old.iter().filter(|&&i| authored_id(&before[i]).and_then(paired).is_none()).map(|&i| (i, fingerprint(&before[i]))));
        let new_values = unique_keys(new.iter().filter(|&&i| matches!(result[i], RowMatch::New)).map(|&i| (i, fingerprint(&after.placements[i]))));
        for (value, new) in new_values {
            if let (Some(new), Some(old)) = (new, old_values.get(&value)) {
                result[new] = old.map_or(RowMatch::Ambiguous, RowMatch::Previous);
            }
        }
        for &i in &new {
            if matches!(result[i], RowMatch::New) && old_values.contains_key(&fingerprint(&after.placements[i])) {
                result[i] = RowMatch::Ambiguous;
            }
        }
        // Names are independently authored keys, useful when the datum
        // identifiers are unset or duplicated.
        let old_names = unique_keys(old.iter().filter(|&&i| authored_id(&before[i]).and_then(paired).is_none())
            .filter_map(|&i| Some((i, stable_name(&before[i])?))));
        let new_names = unique_keys(new.iter().filter(|&&i| authored_id(&after.placements[i]).and_then(paired).is_none())
            .filter_map(|&i| Some((i, stable_name(&after.placements[i])?))));
        for &i in &new {
            if matches!(result[i], RowMatch::New | RowMatch::Ambiguous)
                && let Some(name) = stable_name(&after.placements[i])
                && let Some(Some(old)) = old_names.get(&name)
                && new_names.get(&name) == Some(&Some(i))
                && authored_id(&before[*old]) == authored_id(&after.placements[i])
            {
                result[i] = RowMatch::Previous(*old);
            }
        }
        // Infer a single in-slot field edit by elimination. If multiple
        // unkeyed rows could have exchanged identities, carry none of them.
        let same_layout = old.len() == new.len() && old.iter().zip(&new).all(|(&a, &b)| {
            before[a].unique_id == after.placements[b].unique_id
                && match result[b] {
                    RowMatch::Previous(index) => index == a,
                    _ => true,
                }
        });
        if same_layout {
            let mut unmatched = old.iter().zip(&new).filter(|&(_, &b)| !matches!(result[b], RowMatch::Previous(_)));
            if let Some((&a, &b)) = unmatched.next()
                && unmatched.next().is_none()
                && matches!(result[b], RowMatch::New)
            {
                result[b] = RowMatch::Previous(a);
            }
        }
    }
    result
}

struct Row<'a> {
    previous: Option<&'a Placement>,
    object: Option<CreatedObject>,
    changed: bool,
}

fn refresh_rows(
    level: &Level, model: &ScenarioModel, rows: &[Row<'_>], options: &CreationOptions, device_groups_changed: bool,
) -> (Vec<CreatedObject>, Vec<u32>) {
    let mut names = HashMap::new();
    let mut owners = HashMap::new();
    // Unchanged objects (including zone objects outside the BSP) already
    // exist. Seed the live names before visiting edited rows in block order.
    for ambiguous in [false, true] {
        for (i, row) in rows.iter().enumerate().filter(|(_, r)| r.previous.is_none() == ambiguous) {
            let Some(object) = row.object else { continue };
            let p = row.previous.unwrap_or(&model.placements[i]);
            if let Some(name) = p.name.filter(|&n| n != u16::MAX) {
                names.entry(name).or_insert(object.bsps);
                owners.entry(name).or_insert(i);
            }
        }
    }
    let mut objects = Vec::new();
    let mut kept = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let new = &model.placements[i];
        let old_name = row.previous.and_then(|p| p.name);
        let object = if row.changed {
            if let Some(name) = old_name.filter(|name| owners.get(name) == Some(&i)) {
                owners.remove(&name);
                names.remove(&name);
            }
            let same_definition = row.object.is_some() && row.previous.is_some_and(|p| p.definition == new.definition);
            match odst_refresh_placement(model, level, i as u32, same_definition, &names, options) {
                OdstRefreshResult::Placed(object) => Some(object),
                OdstRefreshResult::KeptStartup => {
                    kept.push(i as u32);
                    row.object
                }
                OdstRefreshResult::Absent => None,
            }
        } else {
            row.object.filter(|_| new.name.is_none_or(|name| owners.get(&name) == Some(&i)))
        };
        if let Some(mut object) = object {
            object.placement = i as u32;
            if !row.changed && device_groups_changed {
                object.device_position = crate::devices::devices::device_position(model, new);
            }
            if let Some(name) = new.name {
                names.insert(name, object.bsps);
                owners.insert(name, i);
            }
            objects.push(object);
        }
    }
    (objects, kept)
}
