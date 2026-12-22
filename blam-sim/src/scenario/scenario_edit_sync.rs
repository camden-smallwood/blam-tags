//! The document against the loaded level: what an edit changes and how the level follows it (no Ares counterpart).
//!
//! A scenario document is read as the level load reads it
//! ([`read_document_model`]) and diffed against the loaded level
//! ([`plan_sync`]): which placements patch as a transform, rebuild or retire
//! ([`PlacedChange`]), and why the level must load again otherwise. The host
//! applies the plan (Baboon's live sync, through
//! `blam_render::render::render_scene_patch`).

use std::collections::{HashMap, HashSet};

use crate::objects::object_placement::{CreatedObject, CreationOptions, object_placement_attach, objects_create_from_scenario};
use crate::scenario::scenario::{Placement, ScenarioModel, scenario_load};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_resources::same_reference;
use blam_tags::game::{GameFamily, GameId};
use crate::scenario::scenario_subjects::SubjectRef;
use crate::scenario::scenario_zone_sets::{ZoneSetMode, scenario_postprocess_zone_sets};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

mod odst;
pub use odst::OdstPlacementRefresh;

/// How a changed placement is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchKind {
    /// Position or rotation: its instances move.
    Transform,
    /// Anything that changes what is drawn: the builder builds it again.
    Rebuild,
    /// The edit leaves it on no active BSP: Sapien deletes the object
    /// ([`creation_change`]), so its instances retire.
    Retire,
}

/// One placement the document changed.
#[derive(Debug, Clone)]
pub struct PlacedChange {
    /// Its `ScenarioModel::placements` index (the loaded and the document's
    /// lists hold the same subjects in the same order).
    pub placement: u32,
    /// The document's value.
    pub document: Placement,
    pub kind: PatchKind,
}

/// The scenario as `level_load` starts from it: `scenario_load` (resources
/// or child scenarios merged) and the editor's zone-set postprocess.
pub fn read_document_model(provider: &BackendTags, scenario: &str) -> Result<ScenarioModel, String> {
    let mut model = scenario_load(provider, scenario).map_err(|error| format!("{error:?}"))?;
    scenario_postprocess_zone_sets(&mut model, ZoneSetMode::Editor);
    Ok(model)
}

/// How one placement's change shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChangeClass {
    Same,
    /// Nothing drawn changes; `name` when the object name did.
    Metadata { name: bool },
    Transform,
    /// The scale (and maybe the position or rotation), nothing else:
    /// [`scale_patches_as_a_transform`] says how it shows.
    Scale,
    /// What changed, for the log.
    Rebuild(&'static str),
    /// Why it needs a reload.
    Reload(&'static str),
}

/// A field compared by its debug text: for the engine's value types without
/// `PartialEq`.
pub fn same_debug<T: std::fmt::Debug>(a: &T, b: &T) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

/// How the change from `loaded` to `document` (one subject's two values)
/// shows. What the load computes and a document read does not (the attach
/// pass's `stored_can_attach`, the definition's `bounds`) is not compared.
pub fn classify_placement(loaded: &Placement, document: &Placement) -> ChangeClass {
    if !same_debug(&loaded.parent, &document.parent) {
        return ChangeClass::Reload("its parent changed");
    }
    let rebuild = if loaded.definition != document.definition {
        Some("type")
    } else if loaded.variant != document.variant {
        Some("variant")
    } else if loaded.change_colors != document.change_colors {
        Some("change colours")
    } else if !same_debug(&loaded.device, &document.device) {
        Some("device")
    } else if loaded.flags != document.flags {
        Some("flags")
    } else {
        None
    };
    if let Some(what) = rebuild {
        return ChangeClass::Rebuild(what);
    }
    if loaded.scale != document.scale {
        return ChangeClass::Scale;
    }
    if loaded.position != document.position || loaded.rotation != document.rotation {
        return ChangeClass::Transform;
    }
    let name = loaded.name != document.name;
    let metadata = name
        || loaded.editor_folder != document.editor_folder
        || loaded.unique_id != document.unique_id
        || loaded.origin_bsp != document.origin_bsp
        || loaded.id_source != document.id_source
        || loaded.manual_bsps != document.manual_bsps
        || loaded.bsp_policy != document.bsp_policy
        || !same_debug(&loaded.multiplayer, &document.multiplayer);
    if metadata { ChangeClass::Metadata { name } } else { ChangeClass::Same }
}

/// Whether a scale change in `family` patches as a transform: the placement
/// transform carries the scale (`placement_transform`: `frame(axes,
/// position, scale)`), so the object at its new scale is its loaded
/// instances under `T(new) ∘ T(loaded)⁻¹`, its casters, attachments and
/// children with them. Halo 3, ODST, Reach and Halo 4: their object lighting
/// is the load's sample either way (blam-sim's sampler reads the loaded
/// placement), so a rebuild would draw the same, in seconds instead of
/// microseconds. Halo 2's builder samples the object's lighting again
/// (`H2ObjectLighting`), so its scale rebuilds; Halo CE has no scale.
pub fn scale_patches_as_a_transform(family: GameFamily) -> bool {
    matches!(family, GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4)
}

/// The first thing a level load reads outside the placements that differs
/// between two models of the same scenario, by name: a field of the models,
/// or what [`crate::scenario::scenario_level_digest`] hashes of the tags.
pub fn level_data_change(loaded: &ScenarioModel, document: &ScenarioModel) -> Option<&'static str> {
    let references = [
        ("performance throttles", &loaded.performance_throttles, &document.performance_throttles),
        ("atmosphere globals", &loaded.atmosphere_globals, &document.atmosphere_globals),
        ("camera effects", &loaded.camera_effects, &document.camera_effects),
    ];
    let reference = references.iter().find(|(_, a, b)| !same_reference(a.as_ref(), b.as_ref())).map(|(name, ..)| *name);
    if reference.is_some() {
        return reference;
    }
    // Two layers can have identical counts and source-local indices. When
    // projection changes the owner, the old mesh and edit routes are stale.
    if matches!(loaded.family, GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach) {
        let (a, b) = (&loaded.merges, &document.merges);
        if a.sources.iter().map(|s| (&s.group, &s.path)).ne(b.sources.iter().map(|s| (&s.group, &s.path)))
            || a.unmerged_resources != b.unmerged_resources || a.decorator_layers != b.decorator_layers
        {
            return Some("resource layers");
        }
    }
    type Read = fn(&ScenarioModel) -> String;
    let fields: [(&'static str, Read); 18] = [
        ("BSP list", |m| format!("{:?}", m.bsps)),
        ("zone sets", |m| format!("{:?}", m.zone_sets)),
        ("zone set PVS", |m| format!("{:?}", m.zone_set_pvs)),
        ("skies", |m| format!("{:?}", m.skies)),
        ("device groups", |m| format!("{:?}", m.device_groups)),
        ("decals", |m| format!("{:?}", m.decals)),
        ("decorators", |m| format!("{:?}", m.decorators)),
        ("light volumes", |m| format!("{:?}", m.light_volumes)),
        ("cubemaps", |m| format!("{:?}", m.cubemaps)),
        ("cluster data", |m| format!("{:?}", m.cluster_data)),
        ("atmosphere palette", |m| format!("{:?}", m.atmosphere_palette)),
        ("camera fx palette", |m| format!("{:?}", m.camera_fx_palette)),
        ("weather palette", |m| format!("{:?}", m.weather_palette)),
        ("cutscene flags", |m| format!("{:?}", m.cutscene_flags)),
        ("structure seams", |m| format!("{:?}", m.structure_seams)),
        ("lightmap", |m| format!("{:?}", m.lightmap)),
        ("global lighting", |m| format!("{:?}", m.global_lighting)),
        ("structure metadata", |m| format!("{:?}", m.structure_meta)),
    ];
    let field = fields.iter().find(|(_, read)| read(loaded) != read(document)).map(|(name, _)| *name);
    field.or_else(|| loaded.level_digest.change(&document.level_digest))
}

/// What a document asks of the loaded level.
#[derive(Debug, Default)]
pub struct SyncPlan {
    /// The placements to patch or rebuild.
    pub changes: Vec<PlacedChange>,
    /// Placements whose change shows nothing.
    pub metadata: usize,
    /// Why the level must load again; `changes` are then moot.
    pub reload: Option<String>,
    /// The engine's creation over the document (the loaded set, when there
    /// are changes and no reload): what a rebuild's builder is handed.
    pub created: Vec<CreatedObject>,
    /// ODST startup placements that kept their live pose because the new
    /// one failed the editor location check. A prior in-place move can make
    /// that live pose different from the level on which this plan is based.
    pub kept_startup: Vec<u32>,
    /// The authored revision and accepted records to publish with a successful ODST patch.
    pub odst_state: Option<OdstPlacementRefresh>,
    /// Wall time per step, in order.
    pub timings: Vec<(&'static str, std::time::Duration)>,
}

/// A placement's label for a reason.
fn label_of(placements: &[Placement], i: u32) -> String {
    placements.get(i as usize).map_or_else(|| format!("placement {i}"), |p| SubjectRef::of_placement(p).label())
}

/// What `document` (a model of the scenario `level` was loaded from) asks
/// of `level`, the tab loading with `creation`.
pub fn plan_sync(level: &Level, document: &ScenarioModel, creation: &CreationOptions) -> SyncPlan {
    plan_sync_from(level, document, creation, None, None)
}

/// Plan a render patch against `level` after refreshing ODST from the
/// previous authored revision and its actual live objects.
pub fn plan_sync_from(
    level: &Level, document: &ScenarioModel, creation: &CreationOptions, previous: Option<&OdstPlacementRefresh>,
    provider: Option<&BackendTags>,
) -> SyncPlan {
    let mut plan = SyncPlan::default();
    let mut since = std::time::Instant::now();
    let mut step = |plan: &mut SyncPlan, name: &'static str| {
        plan.timings.push((name, since.elapsed()));
        since = std::time::Instant::now();
    };
    // The load ran the attach pass over its model, which fills the skies'
    // `active on bsps` from the BSPs' clusters (Halo 3); the document is
    // compared after the same pass, so only what the document says counts.
    let odst = level.scenario.game == GameId::Halo3Odst;
    let mut attached = document.clone();
    if odst {
        if let Err(why) = attach_odst_for_edit(level, &mut attached, provider) {
            plan.reload = Some(why);
            return plan;
        }
    } else {
        object_placement_attach(&mut attached, level.active, &cluster_skies_of(level), &level.collision);
    }
    step(&mut plan, "attach pass");
    let changed = level_data_change(&level.scenario, &attached);
    step(&mut plan, "level fields compared");
    if let Some(field) = changed {
        plan.reload = Some(format!("the scenario's {field} changed"));
        return plan;
    }
    let loaded = &level.scenario.placements;
    let edited = &document.placements;
    let keys = |list: &[Placement]| list.iter().map(SubjectRef::of_placement).collect::<Vec<_>>();
    let (before, after) = (keys(loaded.as_slice()), keys(edited.as_slice()));
    if before != after {
        plan.reload = Some(match (before.iter().find(|s| !after.contains(s)), after.iter().find(|s| !before.contains(s))) {
            (Some(gone), _) => format!("{} was removed", gone.label()),
            (None, Some(new)) => format!("{} was added", new.label()),
            (None, None) => "the placements were reordered".to_owned(),
        });
        return plan;
    }
    if odst && previous.map_or_else(
        || odst::placement_order_changed(&level.scenario, document),
        |previous| previous.order_changed(document),
    ) {
        plan.reload = Some("the placement identities or their order changed".to_owned());
        return plan;
    }
    if odst && level.scenario.object_names.iter().map(|n| &n.name).ne(document.object_names.iter().map(|n| &n.name)) {
        plan.reload = Some("the scenario's object names changed".to_owned());
        return plan;
    }
    if odst {
        let initial;
        let previous = match previous {
            Some(previous) => previous,
            None => {
                initial = OdstPlacementRefresh::capture(level, None).expect("ODST level");
                &initial
            }
        };
        let (state, kept) = previous.transition(level, &attached, document, creation);
        plan.created = state.records().collect();
        plan.kept_startup = kept;
        step(&mut plan, "placement refresh");
        let gone = match creation_membership(level, &plan.created) {
            Ok(gone) => gone,
            Err(why) => {
                plan.reload = Some(why);
                return plan;
            }
        };
        let parents = loaded.iter().chain(edited).any(|p| p.parent.is_some());
        for (i, loaded_row) in loaded.iter().enumerate() {
            let index = i as u32;
            let current = state.effective(index, &attached.placements[i]);
            let class = classify_placement(loaded_row, &current);
            if parents && loaded_row.name != current.name {
                plan.reload = Some(format!("{}'s name changed and objects attach by name", label_of(loaded, index)));
                return plan;
            }
            if let ChangeClass::Reload(why) = class {
                plan.reload = Some(format!("{}: {why}", label_of(loaded, index)));
                return plan;
            }
            let kind = if let Ok(pos) = plan.created.binary_search_by_key(&index, |object| object.placement) {
                let kind = match class {
                    ChangeClass::Transform | ChangeClass::Scale => Some(PatchKind::Transform),
                    ChangeClass::Rebuild(_) => Some(PatchKind::Rebuild),
                    ChangeClass::Metadata { .. } => {
                        plan.metadata += 1;
                        None
                    }
                    _ => None,
                };
                let base = level.objects.binary_search_by_key(&index, |object| object.placement).expect("membership checked");
                if plan.created[pos] != level.objects[base] && kind != Some(PatchKind::Rebuild) {
                    plan.reload = Some("an ODST object's BSP membership or device rest position changed".to_owned());
                    return plan;
                }
                kind
            } else {
                gone.binary_search(&index).is_ok().then_some(PatchKind::Retire)
            };
            if let Some(kind) = kind {
                plan.changes.push(PlacedChange { placement: index, document: current, kind });
            }
        }
        step(&mut plan, "placements classified");
        plan.odst_state = Some(state);
        return plan;
    }
    let parents = loaded.iter().chain(edited).any(|p| p.parent.is_some());
    for (i, (l, d)) in loaded.iter().zip(edited).enumerate() {
        let i = i as u32;
        match classify_placement(l, d) {
            ChangeClass::Same => {}
            ChangeClass::Metadata { name } => {
                if name && parents {
                    plan.reload = Some(format!("{}'s name changed and objects attach by name", label_of(loaded, i)));
                    return plan;
                }
                plan.metadata += 1;
            }
            ChangeClass::Transform => plan.changes.push(PlacedChange { placement: i, document: d.clone(), kind: PatchKind::Transform }),
            ChangeClass::Scale => {
                let kind = if scale_patches_as_a_transform(level.scenario.family) { PatchKind::Transform } else { PatchKind::Rebuild };
                plan.changes.push(PlacedChange { placement: i, document: d.clone(), kind });
            }
            ChangeClass::Rebuild(_) => plan.changes.push(PlacedChange { placement: i, document: d.clone(), kind: PatchKind::Rebuild }),
            ChangeClass::Reload(why) => {
                plan.reload = Some(format!("{}: {why}", label_of(loaded, i)));
                return plan;
            }
        }
    }
    step(&mut plan, "placements classified");
    if !plan.changes.is_empty() || plan.metadata > 0 {
        let created = creation_change(level, document, creation);
        step(&mut plan, "creation run again");
        match created {
            Ok((created, gone)) => {
                plan.created = created;
                // Sapien deletes an object an edit leaves on no active BSP
                // ([`creation_change`]): its instances retire.
                for placement in gone {
                    let document = edited[placement as usize].clone();
                    match plan.changes.iter_mut().find(|c| c.placement == placement) {
                        Some(change) => change.kind = PatchKind::Retire,
                        None => plan.changes.push(PlacedChange { placement, document, kind: PatchKind::Retire }),
                    }
                }
            }
            Err(why) => plan.reload = Some(why),
        }
    }
    plan
}

/// Each loaded BSP's clusters' skies, as the attach pass reads them.
fn cluster_skies_of(level: &Level) -> Vec<(BspIndex, Vec<Option<i16>>)> {
    level.bsps.iter().map(|b| (b.index, b.structure.clusters.iter().map(|c| c.sky).collect())).collect()
}

/// Which of the loaded objects survive `document` on the level's active
/// BSPs. ODST refreshes edited rows only (MCC Sapien `0x1400CD7F0` →
/// `0x1409FC4B0`); the other titles rerun their creation pass.
///
/// Sapien runs that test again on every edit of an existing object
/// (`object_new_from_scenario_editor_mcc`, MCC halo3_sapien `0x14095F890`,
/// from the scenario blocks' field-change handler `0x1400BF620`): one that
/// is no longer in an active BSP (`scenario_object_in_active_bsp_mcc`
/// `0x1409618B0`: its position, its bounding centre, its sphere against the
/// collision) is deleted, so a move that sinks a placement's origin into
/// the ground takes it away. Refused, naming the placement, when the
/// document creates an object the load did not, or another order (pick
/// ids are the creation order). The definitions' bounding spheres the load
/// read are carried over by definition. ODST needs an edit reload for a new
/// definition whose bounds are unavailable; other games use the point test.
pub fn creation_change(level: &Level, document: &ScenarioModel, creation: &CreationOptions) -> Result<(Vec<CreatedObject>, Vec<u32>), String> {
    if document.game == GameId::Halo3Odst && odst::placement_order_changed(&level.scenario, document) {
        return Err("the placement identities or their order changed".to_owned());
    }
    let mut model = document.clone();
    if model.game == GameId::Halo3Odst {
        attach_odst_for_edit(level, &mut model, None)?;
    } else {
        attach_with_loaded_bounds(level, &mut model);
    }
    let created = if let Some(previous) = OdstPlacementRefresh::capture(level, None) {
        previous.transition(level, &model, document, creation).0.records().collect()
    } else {
        objects_create_from_scenario(&model, level.active, creation, &level.collision)
    };
    let gone = creation_membership(level, &created)?;
    Ok((created, gone))
}

fn attach_odst_for_edit(level: &Level, model: &mut ScenarioModel, provider: Option<&BackendTags>) -> Result<(), String> {
    use crate::geometry::geometry_sampling::object_struct;
    use crate::scenario::scenario_zone_state::halo3_model_object_bounds;

    let mut known: HashMap<_, _> = level.scenario.placements.iter().filter_map(|p| Some((p.definition.clone()?, p.bounds))).collect();
    for placement in &mut model.placements {
        let Some(definition) = &placement.definition else { continue };
        if let Some(&bounds) = known.get(definition) {
            placement.bounds = bounds;
            continue;
        }
        let Some((provider, tag)) = provider.and_then(|provider| Some((provider, provider.read_reference_shared(definition).ok()?))) else {
            return Err(format!("{} needs its new definition's bounds", SubjectRef::of_placement(placement).label()));
        };
        let root = tag.root();
        let bounds = object_struct(root, 0).and_then(|object| {
            let radius = object.read_real("bounding radius")?;
            let bounds = (object.read_point3d("bounding offset"), radius);
            Some(if radius <= 0.0 { halo3_model_object_bounds(provider, &root).unwrap_or(bounds) } else { bounds })
        });
        placement.bounds = bounds;
        known.insert(definition.clone(), bounds);
    }
    object_placement_attach(model, level.active, &cluster_skies_of(level), &level.collision);
    Ok(())
}

fn creation_membership(level: &Level, created: &[CreatedObject]) -> Result<Vec<u32>, String> {
    let before: HashSet<_> = level.objects.iter().map(|o| o.placement).collect();
    let after: HashSet<_> = created.iter().map(|o| o.placement).collect();
    if let Some(new) = created.iter().map(|o| o.placement).find(|p| !before.contains(p)) {
        return Err(format!("{} is now created", label_of(&level.scenario.placements, new)));
    }
    let previous = level.objects.iter().map(|o| o.placement);
    if previous.clone().filter(|p| after.contains(p)).ne(created.iter().map(|o| o.placement)) {
        return Err("the objects are created in another order".to_owned());
    }
    Ok(previous.filter(|p| !after.contains(p)).collect())
}

fn attach_with_loaded_bounds(level: &Level, model: &mut ScenarioModel) {
    let bounds: HashMap<&TagReference, (blam_tags::math::RealPoint3d, f32)> =
        level.scenario.placements.iter().filter_map(|p| Some((p.definition.as_ref()?, p.bounds?))).collect();
    for p in &mut model.placements {
        p.bounds = p.definition.as_ref().and_then(|d| bounds.get(d).copied());
    }
    object_placement_attach(model, level.active, &cluster_skies_of(level), &level.collision);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_placement::ObjectType;
    use crate::scenario::scenario::{ParentRef, PlacementSource};
    use blam_tags::math::RealPoint3d;

    fn placement() -> Placement {
        Placement {
            kind: ObjectType::Scenery,
            definition: Some(TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "a".to_owned() }),
            name: Some(3),
            position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            rotation: Default::default(),
            scale: 1.0,
            flags: Default::default(),
            stored_can_attach: Default::default(),
            manual_bsps: Default::default(),
            origin_bsp: None,
            unique_id: 7,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: None,
            bsp_policy: Default::default(),
            block_index: 0,
            bounds: None,
        }
    }

    /// Each field lands in its row of the table; what the load computes
    /// (attach flags, bounds) is no change at all (the control).
    #[test]
    fn each_placement_change_is_classified_by_what_it_changes() {
        let loaded = placement();
        let with = |f: fn(&mut Placement)| {
            let mut p = loaded.clone();
            f(&mut p);
            classify_placement(&loaded, &p)
        };
        assert_eq!(classify_placement(&loaded, &loaded), ChangeClass::Same);
        assert_eq!(with(|p| p.position.x += 2.0), ChangeClass::Transform);
        assert_eq!(with(|p| p.rotation.yaw = 1.0), ChangeClass::Transform);
        assert_eq!(with(|p| p.scale = 2.0), ChangeClass::Scale);
        assert_eq!(with(|p| p.definition = None), ChangeClass::Rebuild("type"));
        assert_eq!(with(|p| p.variant = Some("blue".to_owned())), ChangeClass::Rebuild("variant"));
        assert_eq!(with(|p| p.flags.dead = true), ChangeClass::Rebuild("flags"));
        // A scale moved too is a scale; a scale with a rebuild is the rebuild.
        assert_eq!(
            with(|p| {
                p.scale = 2.0;
                p.position.x = 9.0;
            }),
            ChangeClass::Scale
        );
        assert_eq!(
            with(|p| {
                p.scale = 2.0;
                p.variant = Some("blue".to_owned());
            }),
            ChangeClass::Rebuild("variant")
        );
        assert_eq!(with(|p| p.name = Some(4)), ChangeClass::Metadata { name: true });
        assert_eq!(with(|p| p.unique_id = 8), ChangeClass::Metadata { name: false });
        assert_eq!(with(|p| p.editor_folder = Some(1)), ChangeClass::Metadata { name: false });
        assert_eq!(with(|p| p.parent = Some(ParentRef { name: 1, ..Default::default() })), ChangeClass::Reload("its parent changed"));
        assert_eq!(with(|p| p.stored_can_attach.0 = 3), ChangeClass::Same);
        assert_eq!(with(|p| p.bounds = Some((RealPoint3d::default(), 2.0))), ChangeClass::Same);
    }
}
