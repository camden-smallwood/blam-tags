//! The document against the loaded level: what an edit changes and how the level follows it (no Ares counterpart).
//!
//! A scenario document is read as the level load reads it
//! ([`read_document_model`]) and diffed against the loaded level
//! ([`plan_sync`]): which placements patch as a transform, rebuild or retire
//! ([`PlacedChange`]), and why the level must load again otherwise. The host
//! applies the plan (Baboon's live sync, through
//! `blam_render::render::render_scene_patch`).

use std::collections::HashMap;

use crate::objects::object_placement::{CreatedObject, CreationOptions, object_placement_attach, objects_create_from_scenario};
use crate::scenario::scenario::{Placement, ScenarioModel, scenario_load};
use crate::scenario::scenario_constants::BspIndex;
use blam_tags::game::GameFamily;
use crate::scenario::scenario_subjects::SubjectRef;
use crate::scenario::scenario_zone_sets::{ZoneSetMode, scenario_postprocess_zone_sets};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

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

/// The first level field outside the placements that differs between two
/// models of the same scenario, by name.
pub fn level_data_change(loaded: &ScenarioModel, document: &ScenarioModel) -> Option<&'static str> {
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
    fields.iter().find(|(_, read)| read(loaded) != read(document)).map(|(name, _)| *name)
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
    let mut plan = SyncPlan::default();
    let mut since = std::time::Instant::now();
    let mut step = |plan: &mut SyncPlan, name: &'static str| {
        plan.timings.push((name, since.elapsed()));
        since = std::time::Instant::now();
    };
    // The load ran the attach pass over its model, which fills the skies'
    // `active on bsps` from the BSPs' clusters (Halo 3); the document is
    // compared after the same pass, so only what the document says counts.
    let mut attached = document.clone();
    object_placement_attach(&mut attached, level.active, &cluster_skies_of(level), &level.collision);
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

/// The engine's creation (`object_placement_attach`, then
/// `objects_create_from_scenario`) over `document` on `level`'s BSPs and
/// collision, and the loaded objects' placements it no longer creates.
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
/// read are carried over by definition (a type no loaded placement uses has
/// none: the point test).
pub fn creation_change(level: &Level, document: &ScenarioModel, creation: &CreationOptions) -> Result<(Vec<CreatedObject>, Vec<u32>), String> {
    let bounds: HashMap<&TagReference, (blam_tags::math::RealPoint3d, f32)> =
        level.scenario.placements.iter().filter_map(|p| Some((p.definition.as_ref()?, p.bounds?))).collect();
    let mut model = document.clone();
    for p in &mut model.placements {
        p.bounds = p.definition.as_ref().and_then(|d| bounds.get(d).copied());
    }
    object_placement_attach(&mut model, level.active, &cluster_skies_of(level), &level.collision);
    let created = objects_create_from_scenario(&model, level.active, creation, &level.collision);
    let before: Vec<u32> = level.objects.iter().map(|o| o.placement).collect();
    let after: Vec<u32> = created.iter().map(|o| o.placement).collect();
    let placements = &level.scenario.placements;
    if let Some(&new) = after.iter().find(|p| !before.contains(p)) {
        return Err(format!("{} is now created", label_of(placements, new)));
    }
    let gone: Vec<u32> = before.iter().copied().filter(|p| !after.contains(p)).collect();
    let kept: Vec<u32> = before.iter().copied().filter(|p| !gone.contains(p)).collect();
    if kept != after {
        return Err("the objects are created in another order".to_owned());
    }
    Ok((created, gone))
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
