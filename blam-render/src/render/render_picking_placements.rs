//! From what the world draws to what the scenario stores, and back: an
//! instance names its object ([`Instance::object`]), an object the placement
//! that made it, and a placement its [`SubjectRef`].
//!
//! What a placement brings along is its own: a model variant's children and a
//! unit's weapons belong to the placement of the object they hang on, so do
//! lights, flares and shadow casters of any of them. A placement attached to
//! another one's object stays itself. A sky and what the game makes by itself
//! belong to none.
//!
//! The index is built once for a loaded level and then follows the edits.
//!
//! [`Instance::object`]: crate::render::render_instance::Instance::object

use std::collections::HashMap;

use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::scenario::scenario_constants::PlacementSlot;
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_tags::math::matrix_math::{affine_inverse, transform_point};
use blam_tags::math::real_math::Aabb;

use crate::render::render_instance::{DrawableTags, PartChoice, PickId};
use crate::render::render_picking::{PickHit, Picked};
use crate::render::render_scene_patch::{EditReport, chain, placement_of};
use crate::render::render_world::WorldRef;

/// The half size of the box a placement with nothing drawn is shown and
/// band-selected by (a sound scenery, an object without a model).
pub const BARE_PLACEMENT_HALF: f32 = 0.25;

/// What an object's drawn box leaves out: the copies only the rig's and
/// Halo 4's own stages draw, which name their object.
pub const NOT_THE_OBJECT: DrawableTags = DrawableTags::RIG
    .union(DrawableTags::H4_SHADOW_MIRROR)
    .union(DrawableTags::H4_LIGHT_SHADOW_MIRROR)
    .union(DrawableTags::H4_SHADOW_BOX)
    .union(DrawableTags::H4_FORWARD_LIGHT)
    .union(DrawableTags::IMPOSTER)
    .union(DrawableTags::SKY);

/// One placement of the scenario.
#[derive(Debug, Clone)]
struct Indexed {
    subject: SubjectRef,
    /// The object it made. `None`: the game does not create it, or it was
    /// deleted.
    object: Option<ObjectIndex>,
    /// Its stored position in the object's own space, so that it goes with the
    /// object: the origin for most, not for a vehicle that stands on its
    /// wheels. The origin too for an object that was made later.
    stored: [f32; 3],
    /// Its stored position in the world.
    position: [f32; 3],
    /// The instances that belong to it, ascending.
    instances: Vec<u32>,
}

/// Placement of an instance and instances of a placement.
#[derive(Debug, Clone, Default)]
pub struct PlacementIndex {
    /// By [`PlacementSlot`]. `None`: a deleted one.
    placements: Vec<Option<Indexed>>,
    /// Only looked up, never walked.
    by_subject: HashMap<SubjectRef, PlacementSlot>,
    /// By [`ObjectIndex`].
    by_object: Vec<Option<PlacementSlot>>,
    /// By instance slot.
    by_instance: Vec<Option<PlacementSlot>>,
}

/// The placement that `object` came with: its own, else that of the nearest
/// object up its chain that has one.
fn came_with(objects: &LevelObjects, object: ObjectIndex) -> Option<PlacementSlot> {
    chain(objects, object).find_map(|up| placement_of(objects, up))
}

impl PlacementIndex {
    /// Every placement of `level`, as `world` draws it.
    pub fn build(level: &LoadedLevel, world: WorldRef<'_>) -> Self {
        let mut index = Self::default();
        for (slot, placement) in level.scenario.placements.living() {
            index.add(slot, SubjectRef::of_placement(placement), placement.position.to_array());
        }
        let objects = world.objects.objects();
        for (object, _) in objects.iter() {
            index.by_object.push(came_with(objects, object));
            // A placement that was deleted and put back has two; the shown one
            // counts.
            if let Some(slot) = placement_of(objects, object).filter(|_| world.objects.row(object).shown) {
                index.stand_on(slot, object, &world.objects.row(object).transform);
            }
        }
        for (instance, row) in world.instances.iter() {
            let placement = row.object.and_then(|object| index.of_object(object));
            index.give(instance, placement);
        }
        index
    }

    /// After `edit` was applied to `world`. It learns moved, new and hidden
    /// objects and instances. What only the scenario says it cannot learn: a
    /// placement that was not there when the index was built, and other row
    /// numbers in [`SubjectRef::Placement`]. After such a change the caller
    /// builds it again.
    pub fn follow(&mut self, world: WorldRef<'_>, edit: &EditReport) {
        let (states, objects) = (world.objects, world.objects.objects());
        let known = self.by_object.len();
        self.by_object.resize(objects.objects.len().max(known), None);
        let new = (known..objects.objects.len()).map(|object| ObjectIndex(object as u32));
        for object in new.chain(edit.objects.iter().copied()) {
            self.by_object[object.at()] = came_with(objects, object);
        }
        for &slot in &edit.placements {
            if let Some(row) = self.row_mut(slot) {
                row.object = objects.of_placement(slot.0).filter(|object| states.row(*object).shown);
            }
            self.go_with_object(world, slot);
        }
        for &object in &edit.objects {
            if let Some(slot) = placement_of(objects, object) {
                self.go_with_object(world, slot);
            }
        }
        for instance in edit.rows.iter().copied().chain(edit.added.clone()) {
            let object = world.instance(instance).object;
            let placement = object.and_then(|object| self.of_object(object));
            self.give(instance, placement);
            // An object that another one carries is named by its instances
            // alone.
            if let Some(slot) = object.and_then(|object| placement_of(objects, object)) {
                self.go_with_object(world, slot);
            }
        }
        for &instance in &edit.retired {
            self.give(instance, None);
        }
    }

    fn add(&mut self, slot: PlacementSlot, subject: SubjectRef, position: [f32; 3]) {
        if self.placements.len() <= slot.at() {
            self.placements.resize(slot.at() + 1, None);
        }
        self.placements[slot.at()] = Some(Indexed { subject, object: None, stored: [0.0; 3], position, instances: Vec::new() });
        self.by_subject.insert(subject, slot);
    }

    fn row(&self, slot: PlacementSlot) -> Option<&Indexed> {
        self.placements.get(slot.at())?.as_ref()
    }

    fn row_mut(&mut self, slot: PlacementSlot) -> Option<&mut Indexed> {
        self.placements.get_mut(slot.at())?.as_mut()
    }

    fn of_object(&self, object: ObjectIndex) -> Option<PlacementSlot> {
        self.by_object.get(object.at()).copied().flatten()
    }

    /// `subject`'s placement, if the game created it.
    fn created(&self, subject: &SubjectRef) -> Option<&Indexed> {
        self.row(*self.by_subject.get(subject)?).filter(|row| row.object.is_some())
    }

    /// `object`, at `transform`, is the one of `slot`, which stands at its
    /// stored position.
    fn stand_on(&mut self, slot: PlacementSlot, object: ObjectIndex, transform: &[f32; 12]) {
        if let Some(row) = self.row_mut(slot) {
            row.object = Some(object);
            row.stored = transform_point(&affine_inverse(transform), row.position);
        }
    }

    /// The position of `slot` where its object is now.
    fn go_with_object(&mut self, world: WorldRef<'_>, slot: PlacementSlot) {
        if let Some(row) = self.row_mut(slot)
            && let Some(object) = row.object
        {
            row.position = transform_point(&world.objects.row(object).transform, row.stored);
        }
    }

    /// `instance` belongs to `to` from now on.
    fn give(&mut self, instance: u32, to: Option<PlacementSlot>) {
        let at = instance as usize;
        if self.by_instance.len() <= at {
            self.by_instance.resize(at + 1, None);
        }
        let from = std::mem::replace(&mut self.by_instance[at], to);
        if from == to {
            return;
        }
        if let Some(row) = from.and_then(|slot| self.row_mut(slot))
            && let Ok(place) = row.instances.binary_search(&instance)
        {
            row.instances.remove(place);
        }
        if let Some(row) = to.and_then(|slot| self.row_mut(slot))
            && let Err(place) = row.instances.binary_search(&instance)
        {
            row.instances.insert(place, instance);
        }
    }

    /// The subject instance `slot` belongs to; `None` for anything but a placed
    /// object (structure, a sky, a boid, a decal).
    pub fn subject_of_instance(&self, slot: u32) -> Option<SubjectRef> {
        let placement = self.by_instance.get(slot as usize).copied().flatten()?;
        self.row(placement).map(|row| row.subject)
    }

    /// The subject an object's pick names.
    pub fn subject_of_pick(&self, pick: PickId) -> Option<SubjectRef> {
        match pick.decode() {
            Picked::Object(object) => self.row(self.of_object(ObjectIndex(object))?).map(|row| row.subject),
            Picked::Nothing | Picked::Instance(_) | Picked::Effect(_) | Picked::Other(..) => None,
        }
    }

    /// The subject a mesh hit names (a structure hit names none).
    pub fn subject_of_hit(&self, hit: &PickHit) -> Option<SubjectRef> {
        self.subject_of_instance(hit.instance)
    }

    /// Its slot in `ScenarioModel::placements`.
    pub fn placement_of(&self, subject: &SubjectRef) -> Option<u32> {
        self.created(subject)?;
        self.by_subject.get(subject).map(|slot| slot.0)
    }

    /// The object it was created as; `None` for a subject that is not a
    /// created placement.
    pub fn object_of(&self, subject: &SubjectRef) -> Option<ObjectIndex> {
        self.created(subject)?.object
    }

    /// The instances that belong to it (shadow casters included), ascending.
    pub fn instances_of(&self, subject: &SubjectRef) -> &[u32] {
        self.created(subject).map_or(&[], |row| &row.instances[..])
    }

    /// The world box of what is drawn of it: the boxes of its instances'
    /// meshes, placed (the rig's and Halo 4's copies left out); a small box at
    /// its position when nothing of it is drawn; `None` for a subject that is
    /// not a created placement.
    pub fn world_box(&self, world: WorldRef<'_>, subject: &SubjectRef) -> Option<Aabb> {
        let created = self.created(subject)?;
        let state = created.object.filter(|object| object.at() < world.objects.len()).map(|object| world.objects.row(object));
        if state.is_some_and(|state| !state.shown) {
            return None;
        }
        let drawn = created
            .instances
            .iter()
            .copied()
            .filter(|&slot| {
                slot < world.instances.len() as u32
                    && world.instances.resolve(world.instances.handle(slot)).is_some()
                    && world.object_of(slot).is_none_or(|row| row.shown)
            })
            .map(|slot| world.instance(slot))
            .filter(|row| row.tags.intersects(DrawableTags::OBJECT) && !row.tags.intersects(NOT_THE_OBJECT) && row.parts != PartChoice::None)
            .map(|row| world.mesh(row.mesh).desc.bounds.transformed(&row.transform))
            .filter(|bounds| !bounds.is_empty())
            .fold(Aabb::EMPTY, Aabb::union);
        let position = || state.map_or(created.position, |state| transform_point(&state.transform, created.stored));
        Some(if drawn.is_empty() { bare_box(position()) } else { drawn })
    }

    /// Its stored position, moved with its object.
    pub fn position_of(&self, subject: &SubjectRef) -> Option<[f32; 3]> {
        self.created(subject).map(|row| row.position)
    }
}

fn bare_box(position: [f32; 3]) -> Aabb {
    Aabb { min: position.map(|axis| axis - BARE_PLACEMENT_HALF), max: position.map(|axis| axis + BARE_PLACEMENT_HALF) }
}

#[cfg(test)]
mod tests {
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::scenario::scenario::PlacementSource;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::translation;

    use super::*;
    use crate::render::render_scene::Scene;
    use crate::render::render_world::RenderWorld;

    fn scenery(block_index: u32) -> SubjectRef {
        SubjectRef::Placement { source: PlacementSource::Scenario, kind: ObjectType::Scenery, block_index }
    }

    /// Two placements at objects 0 and 1. Object 2 is a variant's child of
    /// object 1, object 3 a sky.
    fn index() -> PlacementIndex {
        let mut index = PlacementIndex::default();
        index.add(PlacementSlot(4), scenery(0), [1.0, 0.0, 0.0]);
        index.add(PlacementSlot(7), scenery(1), [5.0, 0.0, 2.0]);
        index.stand_on(PlacementSlot(4), ObjectIndex(0), &translation([1.0, 0.0, 0.0]));
        index.stand_on(PlacementSlot(7), ObjectIndex(1), &translation([5.0, 0.0, 2.5]));
        index.by_object = vec![Some(PlacementSlot(4)), Some(PlacementSlot(7)), Some(PlacementSlot(7)), None];
        for (instance, object) in [(10, 0), (11, 1), (12, 2), (13, 3)] {
            let placement = index.of_object(ObjectIndex(object));
            index.give(instance, placement);
        }
        index
    }

    #[test]
    fn a_child_names_the_placement_it_came_with_and_a_sky_none() {
        let index = index();
        assert_eq!([10, 11, 12, 13, 99].map(|instance| index.subject_of_instance(instance)), [Some(scenery(0)), Some(scenery(1)), Some(scenery(1)), None, None]);
        assert_eq!(index.instances_of(&scenery(1)), [11, 12]);
        assert_eq!([0, 2, 3, 9].map(|object| index.subject_of_pick(PickId::object(object))), [Some(scenery(0)), Some(scenery(1)), None, None]);
        assert_eq!(index.subject_of_pick(PickId::instance(0)), None);
        assert_eq!(index.placement_of(&scenery(1)), Some(7));
        assert_eq!(index.placement_of(&scenery(2)), None);
    }

    #[test]
    fn an_instance_that_goes_leaves_its_placement() {
        let mut index = index();
        index.give(11, None);
        index.give(14, Some(PlacementSlot(7)));
        assert_eq!(index.instances_of(&scenery(1)), [12, 14]);
        assert_eq!((index.subject_of_instance(11), index.subject_of_instance(14)), (None, Some(scenery(1))));
    }

    /// Nothing drawn: the bare box at the stored position, which is not the
    /// object's when that stands above it.
    #[test]
    fn a_placement_without_a_mesh_has_a_small_box() {
        let world = RenderWorld::of_scene(GameId::Halo3, Scene::default());
        let world = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        let mut index = index();
        index.placements[7].as_mut().expect("an indexed placement").instances.clear();
        let bare = index.world_box(world, &scenery(1)).expect("a created placement");
        assert_eq!((bare.min, bare.max), ([4.75, -0.25, 1.75], [5.25, 0.25, 2.25]));
        assert_eq!(index.position_of(&scenery(1)), Some([5.0, 0.0, 2.0]));
        assert_eq!(index.row(PlacementSlot(7)).map(|row| row.stored), Some([0.0, 0.0, -0.5]));
        index.placements[7].as_mut().expect("an indexed placement").object = None;
        assert_eq!(index.world_box(world, &scenery(1)).map(|bounds| bounds.min), None, "a deleted one");
    }

    /// A kit level's gate: an object instance picked by a ray resolves to its
    /// subject, whose stored position lies at the drawn box (a parented one
    /// stands at its parent's marker and is left out); the objects that came
    /// with a placement of their own name each their own subject; a structure
    /// hit (a cluster's mesh or a placed instance of the BSP's) names none.
    fn kit_picks_resolve_to_placements(game: GameId, scenario: &str) {
        use std::collections::HashMap;

        use blam_sim::game::game_rules::GameRules;

        use crate::harness::world_shot::WorldShot;
        use crate::render::render_picking::pick;
        use crate::render::render_structure::InstanceOrigin;
        use crate::render::render_visibility::{VisibleLevel, VisibleSet};

        let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
        let input = shot.input(shot.opening_camera().view(GameRules::of(Some(game)).camera, [640, 360]));
        let frame = shot.frame(&input);
        let preview = &shot.preview;
        let level = preview.level.as_deref().expect("a level");
        let world = WorldRef { assets: &preview.world.assets, instances: &preview.world.instances, objects: &preview.world.objects };
        let index = PlacementIndex::build(level, world);
        let only = |slots: &[u32]| VisibleLevel {
            set: VisibleSet::new(slots.iter().map(|&slot| (slot, 1.0)).collect(), Vec::new()),
            clusters: Vec::new(),
            start: None,
            outside: false,
            overflowed: false,
            walk: None,
        };
        // Rays at `target` from six sides, against `slots` only.
        let pick_at = |slots: &[u32], target: [f32; 3], reach: f32| {
            let visible = only(slots);
            let sides = [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
            sides.into_iter().find_map(|d: [f32; 3]| {
                let origin = std::array::from_fn(|k| target[k] - d[k] * reach);
                pick(world, &visible, &frame.game, origin, d)
            })
        };
        let distance_to_box = |b: &Aabb, p: [f32; 3]| (0..3).map(|k| (b.min[k] - p[k]).max(p[k] - b.max[k]).max(0.0).powi(2)).sum::<f32>().sqrt();

        let placements = &level.scenario.placements;
        let drawn: Vec<SubjectRef> =
            placements.living().map(|(_, placement)| SubjectRef::of_placement(placement)).filter(|subject| !index.instances_of(subject).is_empty()).collect();
        assert!(!drawn.is_empty(), "{scenario}: no object drawn");

        // Objects that came with a placement of their own: one subject each.
        let objects = world.objects.objects();
        let mut owners: HashMap<SubjectRef, u32> = HashMap::new();
        for (_, row) in world.instances.iter() {
            if let Picked::Object(object) = row.pick.decode()
                && placement_of(objects, ObjectIndex(object)).is_some()
                && let Some(subject) = index.subject_of_pick(row.pick)
            {
                let owner = *owners.entry(subject).or_insert(object);
                assert_eq!(owner, object, "{scenario}: objects {owner} and {object} both name {}", subject.label());
            }
        }

        let mut tested = 0;
        for subject in drawn.iter().take(40) {
            let slot = index.placement_of(subject).expect("a placement");
            let placement = placements.get(slot as usize).expect("its row");
            if placement.parent.is_some() {
                continue;
            }
            let bounds = index.world_box(world, subject).expect("a box");
            let slots: Vec<u32> = index
                .instances_of(subject)
                .iter()
                .copied()
                .filter(|&slot| {
                    let tags = world.instance(slot).tags;
                    tags.intersects(DrawableTags::OBJECT) && !tags.intersects(NOT_THE_OBJECT)
                })
                .collect();
            let Some(hit) = pick_at(&slots, bounds.center(), bounds.radius() + 5.0) else { continue };
            assert_eq!(index.subject_of_hit(&hit), Some(*subject), "{scenario}: the hit names its own subject");
            let off = distance_to_box(&bounds, placement.position.to_array());
            assert!(off <= 1.0 + 0.5 * bounds.radius(), "{scenario}: {} sits {off} from its drawn box {bounds:?}", subject.label());
            tested += 1;
        }
        assert!(tested > 0, "{scenario}: no object could be picked");

        // The control: structure names no subject. The first twenty with
        // geometry are tried (a Halo 4 cluster may hold no mesh of its own).
        let mut structure_hits = 0;
        let origins = &world.assets.origins.instances;
        let structure = (0..world.instances.len() as u32).filter(|&slot| {
            let has_geometry = !world.mesh(world.instance(slot).mesh).desc.bounds.is_empty();
            matches!(origins.get(slot as usize), Some(InstanceOrigin::Cluster { .. } | InstanceOrigin::Instance { .. })) && has_geometry
        });
        for slot in structure.take(20) {
            let row = world.instance(slot);
            let bounds = world.mesh(row.mesh).desc.bounds.transformed(&row.transform);
            if let Some(hit) = pick_at(&[slot], bounds.center(), bounds.radius() + 5.0) {
                assert_eq!(index.subject_of_hit(&hit), None, "{scenario}: structure slot {slot} names a subject");
                structure_hits += 1;
            }
        }
        assert!(structure_hits > 0, "{scenario}: no structure hit to check");
    }

    #[test]
    fn a10_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::HaloCe, r"levels\a10\a10");
    }

    #[test]
    fn high_charity_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::Halo2, r"scenarios\solo\07a_highcharity\07a_highcharity");
    }

    #[test]
    fn guardian_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::Halo3, r"levels\multi\guardian\guardian");
    }

    #[test]
    fn voi_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::Halo3, r"levels\solo\040_voi\040_voi");
    }

    #[test]
    fn sc100_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::Halo3Odst, r"levels\atlas\sc100\sc100");
    }

    #[test]
    fn m60_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::HaloReach, r"levels\solo\m60\m60");
    }

    #[test]
    fn warhouse_picks_resolve_to_placements() {
        kit_picks_resolve_to_placements(GameId::Halo4, r"levels\multi\ca_warhouse\ca_warhouse");
    }
}
