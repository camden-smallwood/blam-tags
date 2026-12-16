//! From what the scene drew to what the scenario stores: a picked object
//! instance's `PickId::object(i)` → the created object → its placement →
//! its [`SubjectRef`], and back to the scene instances that carry it (the
//! object, its attachments and children, lights, flares and shadow mirrors
//! all carry their object's pick). Built once per loaded level. 
//!
//! What `i` counts differs by game (PLAN §3.1, read from the code):
//! - Halo CE (`ce_place_level_objects`)
//!   and Halo 2 (the objects layer): the
//!   `Level::objects` index, the order `objects_create_from_scenario` made
//!   them in.
//! - Halo 3, ODST, Reach and Halo 4 (`halo3_level_objects`,
//!   `objects::object_placement`): the `Halo3LevelObjects::objects` index. That
//!   list walks `Level::objects` in order but leaves out sound scenery and
//!   objects whose placement is missing, then appends objects no placement
//!   made (a model variant's children, skies, flock boids). The index
//!   replays that rule ([`object_pick_placements`]); where the Halo 3 rig
//!   keeps the list itself (`LevelScene::halo3.rig.objects`) the list is read
//!   instead, so a variant child resolves to its root's placement.

use std::collections::HashMap;

use blam_sim::objects::object_placement::CreatedObject;
use blam_sim::scenario::scenario::Placement;
use blam_sim::scenario::scenario_constants::LevelFamily;
use blam_sim::scenario::scenario_zone_state::Level;

use blam_sim::objects::object_placement::ObjectType;
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::objects::object_placement::Halo3LevelObjects;
use crate::render::render_picking::PickHit;
use crate::render::render_structure::LevelScene;
use crate::render::render_picking::Picked as PickKind;
use blam_sim::math::bounds::Aabb;
use crate::render::render_instance::DrawableTags;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;

/// The half size of the box a placement with nothing drawn is shown and
/// band-selected by (a sound scenery, an object without a model).
pub const BARE_PLACEMENT_HALF: f32 = 0.25;

/// What an object's drawn box leaves out: the copies only the rig's and
/// Halo 4's own stages draw, which keep their object's pick.
pub const NOT_THE_OBJECT: DrawableTags = DrawableTags::RIG
    .union(DrawableTags::H4_SHADOW_MIRROR)
    .union(DrawableTags::H4_LIGHT_SHADOW_MIRROR)
    .union(DrawableTags::H4_SHADOW_BOX)
    .union(DrawableTags::H4_FORWARD_LIGHT)
    .union(DrawableTags::IMPOSTER)
    .union(DrawableTags::SKY);

/// By `PickId::object` index, the `ScenarioModel::placements` index of the
/// placement that made the object, for the objects a placement made, by
/// the family's rule (module doc). `created` is `Level::objects`.
pub fn object_pick_placements(family: LevelFamily, created: &[CreatedObject], placements: &[Placement]) -> Vec<Option<u32>> {
    match family {
        LevelFamily::Halo1 | LevelFamily::Halo2 => created.iter().map(|o| Some(o.placement)).collect(),
        LevelFamily::Halo3 | LevelFamily::Reach | LevelFamily::Halo4 => created
            .iter()
            .filter(|o| placements.get(o.placement as usize).is_some_and(|p| p.kind != ObjectType::SoundScenery))
            .map(|o| Some(o.placement))
            .collect(),
    }
}

/// [`object_pick_placements`] read from the Halo 3 family's own list: each
/// object's placement, or its root's for an object no placement made (a
/// variant child); `None` for a sky or a boid.
pub fn halo3_list_placements(objects: &Halo3LevelObjects, created: &[CreatedObject]) -> Vec<Option<u32>> {
    objects
        .objects
        .iter()
        .map(|o| {
            let made = if o.created != u32::MAX { o.created } else { objects.objects.get(o.root as usize)?.created };
            created.get(made as usize).map(|c| c.placement)
        })
        .collect()
}

/// Pick to subject, subject to placement and instances.
#[derive(Debug, Clone, Default)]
pub struct PlacementIndex {
    /// By `PickId::object` index.
    by_object: Vec<Option<SubjectRef>>,
    /// The created placements, in creation order.
    order: Vec<SubjectRef>,
    /// Subject → its `ScenarioModel::placements` index.
    placements: HashMap<SubjectRef, u32>,
    /// Subject → its stored position.
    positions: HashMap<SubjectRef, [f32; 3]>,
    /// Subject → the scene instances carrying its pick.
    instances: HashMap<SubjectRef, Vec<u32>>,
}

impl PlacementIndex {
    /// The index of `level` as `scene` drew it.
    pub fn build(level: &Level, scene: &LevelScene) -> Self {
        let m = &level.scenario;
        let rig_list = scene.halo3.as_ref().and_then(|h| h.rig.as_ref()).map(|rig| &rig.objects);
        let by_placement = match rig_list {
            Some(list) => halo3_list_placements(list, &level.objects),
            None => object_pick_placements(m.family, &level.objects, &m.placements),
        };
        Self::from_parts(&level.objects, &m.placements, &by_placement, &scene.scene)
    }

    /// The index from its parts: `created` (`Level::objects`), the
    /// placements, each object pick's placement index, and the scene.
    pub fn from_parts(created: &[CreatedObject], placements: &[Placement], by_placement: &[Option<u32>], scene: &Scene) -> Self {
        let mut index = Self::default();
        for object in created {
            let Some(p) = placements.get(object.placement as usize) else { continue };
            let subject = SubjectRef::of_placement(p);
            if index.placements.insert(subject, object.placement).is_none() {
                index.order.push(subject);
                index.positions.insert(subject, p.position.to_array());
            }
        }
        index.by_object = by_placement
            .iter()
            .map(|&p| p.and_then(|p| placements.get(p as usize)).map(SubjectRef::of_placement).filter(|s| index.placements.contains_key(s)))
            .collect();
        for (i, instance) in scene.instances.iter().enumerate() {
            if let Some(subject) = index.subject_of_pick(instance.pick) {
                index.instances.entry(subject).or_default().push(i as u32);
            }
        }
        index
    }

    /// The subject an instance's pick names; `None` for anything but a
    /// placed object (structure, a sky, a boid, a decal...).
    pub fn subject_of_pick(&self, pick: PickId) -> Option<SubjectRef> {
        match pick.decode() {
            PickKind::Object(i) => self.by_object.get(i as usize).copied().flatten(),
            _ => None,
        }
    }

    /// The subject scene instance `instance` belongs to.
    pub fn subject_of_instance(&self, scene: &LevelScene, instance: u32) -> Option<SubjectRef> {
        scene.scene.instances.get(instance as usize).and_then(|i| self.subject_of_pick(i.pick))
    }

    /// The subject a mesh hit names (a structure hit names none).
    pub fn subject_of_hit(&self, scene: &LevelScene, hit: &PickHit) -> Option<SubjectRef> {
        self.subject_of_instance(scene, hit.instance)
    }

    /// Its `ScenarioModel::placements` index.
    pub fn placement_of(&self, subject: &SubjectRef) -> Option<u32> {
        self.placements.get(subject).copied()
    }

    /// Its stored position.
    pub fn position_of(&self, subject: &SubjectRef) -> Option<[f32; 3]> {
        self.positions.get(subject).copied()
    }

    /// The scene instances carrying its pick (shadow mirrors included).
    pub fn instances_of(&self, subject: &SubjectRef) -> &[u32] {
        self.instances.get(subject).map_or(&[], Vec::as_slice)
    }

    /// The world box of what is drawn of it: its object instances' mesh
    /// bounds placed (the rig's and Halo 4's copies left out); a small box at
    /// its position when nothing of it is drawn; `None` for a subject that is
    /// not a created placement.
    pub fn world_box(&self, scene: &Scene, subject: &SubjectRef) -> Option<Aabb> {
        let position = self.position_of(subject)?;
        let drawn = self
            .instances_of(subject)
            .iter()
            .filter_map(|&i| scene.instances.get(i as usize))
            .filter(|i| i.tags.intersects(DrawableTags::OBJECT) && !i.tags.intersects(NOT_THE_OBJECT))
            .filter_map(|i| scene.meshes.get(i.mesh.0 as usize).map(|m| m.desc.bounds.transformed(&i.transform)))
            .filter(|b| !b.is_empty())
            .fold(Aabb::EMPTY, Aabb::union);
        Some(if drawn.is_empty() { Aabb { min: position.map(|v| v - BARE_PLACEMENT_HALF), max: position.map(|v| v + BARE_PLACEMENT_HALF) } } else { drawn })
    }

    /// Every created placement, in creation order.
    pub fn subjects(&self) -> impl Iterator<Item = &SubjectRef> {
        self.order.iter()
    }

    /// Every created placement with its [`world_box`](Self::world_box): the
    /// band's candidates.
    pub fn boxes<'a>(&'a self, scene: &'a Scene) -> impl Iterator<Item = (SubjectRef, Aabb)> + 'a {
        self.order.iter().filter_map(move |s| self.world_box(scene, s).map(|b| (*s, b)))
    }

    /// Created placements.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.order.len()
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::scenario::scenario::PlacementSource;
    use blam_tags::math::RealPoint3d;

    fn placement(kind: ObjectType, block_index: u32, at: [f32; 3]) -> Placement {
        Placement {
            kind,
            definition: None,
            name: None,
            position: RealPoint3d { x: at[0], y: at[1], z: at[2] },
            rotation: Default::default(),
            scale: 1.0,
            flags: Default::default(),
            stored_can_attach: Default::default(),
            manual_bsps: Default::default(),
            origin_bsp: None,
            unique_id: 0,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: None,
            bsp_policy: Default::default(),
            block_index,
            bounds: None,
        }
    }

    fn created(placement: u32) -> CreatedObject {
        CreatedObject { placement, bsps: Default::default(), device_position: None }
    }

    /// Halo 3's list leaves sound scenery out, so the scenery after it is
    /// pick 1; Halo CE counts every created object, so the same scenery is
    /// pick 2 (the control).
    #[test]
    fn the_object_pick_skips_sound_scenery_from_halo3_on_only() {
        let placements =
            vec![placement(ObjectType::Scenery, 0, [0.0; 3]), placement(ObjectType::SoundScenery, 0, [1.0; 3]), placement(ObjectType::Scenery, 1, [2.0; 3])];
        let objects = vec![created(0), created(1), created(2)];
        assert_eq!(object_pick_placements(LevelFamily::Halo3, &objects, &placements), vec![Some(0), Some(2)]);
        assert_eq!(object_pick_placements(LevelFamily::Halo1, &objects, &placements), vec![Some(0), Some(1), Some(2)]);
        let scene = Scene::default();
        let h3 = PlacementIndex::from_parts(&objects, &placements, &object_pick_placements(LevelFamily::Halo4, &objects, &placements), &scene);
        let second_scenery = SubjectRef::of_placement(&placements[2]);
        assert_eq!(h3.subject_of_pick(PickId::object(1)), Some(second_scenery));
        let ce = PlacementIndex::from_parts(&objects, &placements, &object_pick_placements(LevelFamily::Halo1, &objects, &placements), &scene);
        assert_ne!(ce.subject_of_pick(PickId::object(1)), Some(second_scenery));
        assert_eq!(ce.subject_of_pick(PickId::object(2)), Some(second_scenery));
        // Every created placement is a subject, the sound scenery too; a
        // structure pick and a pick past the list name nothing.
        assert_eq!(h3.len(), 3);
        assert_eq!(h3.subject_of_pick(PickId::instance(0)), None);
        assert_eq!(h3.subject_of_pick(PickId::object(9)), None);
        // Nothing drawn: the bare box at its position.
        let bare = h3.world_box(&scene, &SubjectRef::of_placement(&placements[1])).expect("a created placement");
        assert_eq!(bare.center(), [1.0; 3]);
    }
}
