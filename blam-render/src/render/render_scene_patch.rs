//! Edits of a loaded world: what one change of the scenario does to its rows,
//! as a value that [`RenderWorld::edit`] applies.
//!
//! One editor serves every game ([`LevelEditor`]). It works in three ways:
//!
//! - **`prepare`**, on a worker, for a change of the document. A moved object
//!   gets its new place, its clusters and its light; one whose definition,
//!   variant or parent changed is placed again with the builder the load used,
//!   which makes only the meshes the world never had. A deleted object is only
//!   hidden: its rows, its shadow and its shield stay for an undo.
//! - **`moved`**, on the UI thread, for every frame of a drag: places only.
//! - **`complete`**, for an object page after its first picture: the meshes of
//!   the parts that were not shown.
//!
//! An edit never compounds. It names absolute values that follow from the
//! document: a transform is the placement's own matrix times what stands
//! between that and the object (`LevelEditor::offsets`), so a document back at
//! its first values gives the first transforms, and the newest of several edits
//! gives the state of the document.
//!
//! What hangs from an object goes with it: its variant's children, weapons and
//! placements attached to it (`ObjectStates::set_transform` moves the family),
//! and every row that names one of them. Lights, flares, effects and shadows
//! follow by themselves from the [`EditReport`].
//!
//! [`RenderWorld::edit`]: crate::render::render_world::RenderWorld::edit

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::cubemaps::cubemap::{ObjectCubemap, ObjectCubemaps};
use blam_sim::effects::surroundings::{StructureGround, Surroundings};
use blam_sim::objects::carried::CarriedThings;
use blam_sim::objects::object_definitions::{FarModelKind, ObjectModel};
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, placed_object_transform};
use blam_sim::objects::object_states::{ObjectLight, ObjectStateEdit, ObjectStates, PreparedObjectRows};
use blam_sim::objects::objects::{OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE, sphere_contact_cluster};
use blam_sim::render::render_objects_static_lighting::ObjectLighter;
use blam_sim::scenario::level_edit::{LevelUpdate, PlacedKind, ScenarioChange};
use blam_sim::scenario::scenario::Placement;
use blam_sim::scenario::scenario_constants::{BspIndex, PlacementSlot};
use blam_sim::scenario::scenario_zone_state::{Level, LoadedLevel};
use blam_sim::structures::cluster_partitions::{
    MAXIMUM_CLUSTERS_PER_OBJECT, ObjectLocationRetry, casts_lightmap_shadow, object_clusters_in_sphere, object_stored_location,
};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, affine_inverse, compose, euler_basis, frame};
use blam_tags::math::real_math::{BoundingSphere, distance};
use blam_tags::math::{RealEulerAngles3d, RealPoint3d};
use blam_tags::{TagKey, TagLoadError};

use crate::decorators::decorator_layer::{DecoratorSetBuffers, DecoratorSets};
use crate::main::preview_load::{SceneBase, level_surroundings};
use crate::objects::cloth::CLOTH;
use crate::render::render_instance::{DrawableTags, Instance, InstanceHandle, InstanceTable, PartChoice, PickId, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lightmap_shadows::edit_caster_rules;
use crate::render::render_lightmap_shadows_halo4::sun::mark_floating_shadow_sources;
use crate::render::render_mesh::MeshId;
use crate::render::render_object_imposters::{EditedImposter, ImposterBuilder};
use crate::render::render_object_layer::{ObjectLayer, ObjectSlots, complete_slots, place_object};
use crate::render::render_object_model::{ModelMeshes, ModelRules, ObjectModelBuilder, RegionOrder, WantedParts};
use crate::render::render_rules::RenderRules;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::EditStandIns;
use crate::render::render_shields::{Covered, ShieldBuilder};
use crate::render::render_sky::skies_of;
use crate::render::render_world::LevelAssets;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

// ------------------------------------------------------------------ the edit

/// One change of a loaded world: made on a worker, applied by
/// `RenderWorld::edit`. It never compounds: every edit is made from the
/// document and names absolute values, so applying the newest one after several
/// older ones gives the state of the document.
#[derive(Default)]
pub struct WorldEdit {
    /// Meshes and materials the world does not have yet, with their final ids
    /// (`SceneSink::base`). Its instances are in [`Self::rows`].
    pub added: SceneSink,
    /// In this order; a [`RowEdit::Push`] takes the next slot.
    pub rows: Vec<RowEdit>,
    /// Materials put in place of others, all in one picture.
    pub materials: Vec<(MaterialId, MaterialEntry)>,
    /// The objects' rows. An object that others hang from comes before them,
    /// since its transform takes them along.
    pub states: Vec<(ObjectIndex, ObjectStateEdit)>,
    /// New slots of objects that were made again, new buffers of decorator
    /// sets. `RenderWorld::edit` moves both into [`EditReport`].
    pub placed: Vec<(ObjectIndex, ObjectSlots)>,
    pub decorators: Vec<DecoratorSetBuffers>,
    /// What changed, by placement, for the app's selection and for features.
    pub placements: Vec<PlacementSlot>,
    /// The level's objects after the change, when objects were added or made
    /// again, with the prepared rows and the surroundings of their final
    /// transforms. Without it an added object would have no row and no effects.
    pub objects: Option<ReplacedObjects>,
    pub notes: Vec<String>,
}

/// What `ObjectStates::replace_prepared`, `EffectWorld::set_surroundings` and
/// `EffectWorld::replace_objects` take.
pub struct ReplacedObjects {
    pub objects: Arc<LevelObjects>,
    /// The rows that start anew, ascending; all others go on.
    pub family: Vec<ObjectIndex>,
    pub around: Arc<dyn Surroundings>,
    pub tags: Tags,
    /// Rest stacks decoded and suspension settled by the edit worker.
    pub prepared: PreparedObjectRows,
}

impl ReplacedObjects {
    /// Build the colliders once, from the same prepared rows and state edits
    /// the renderer will apply to the shown objects.
    pub(crate) fn new(
        level: &LoadedLevel,
        before: &ObjectStates,
        family: Vec<ObjectIndex>,
        prepared: PreparedObjectRows,
        edits: &[(ObjectIndex, ObjectStateEdit)],
        tags: &Tags,
    ) -> Self {
        let objects = Arc::clone(&level.objects);
        let mut states = before.clone();
        states.replace_prepared(Arc::clone(&objects), &family, prepared.clone());
        for (object, state) in edits {
            states.apply(*object, state.clone());
        }
        let around = level_surroundings(level, &states, tags);
        Self { objects, family, around, tags: tags.clone(), prepared }
    }
}

pub enum RowEdit {
    Move { slot: u32, transform: [f32; 12] },
    Parts { slot: u32, parts: PartChoice },
    /// Another row for the same instance, and the clusters that list it.
    Replace { slot: u32, row: Box<Instance>, clusters: Vec<ClusterReference> },
    Push { row: Box<Instance>, clusters: Vec<ClusterReference> },
    Retire { slot: u32 },
}

fn shift(id: &mut u32, from: u32, to: u32) {
    if *id >= from {
        *id = *id - from + to;
    }
}

fn shift_model(model: &mut Option<Arc<ModelMeshes>>, from: SceneBase, to: SceneBase) {
    let Some(model) = model else { return };
    if model.meshes.iter().any(|mesh| mesh.mesh.0 >= from.mesh) {
        for mesh in &mut Arc::make_mut(model).meshes {
            shift(&mut mesh.mesh.0, from.mesh, to.mesh);
        }
    }
}

impl WorldEdit {
    /// `RenderWorld::edit` calls it when the world has another size than the
    /// edit was prepared for (two edits made side by side): new ids move, old
    /// ones stay.
    pub fn rebase(&mut self, to: SceneBase) {
        let from = self.added.base;
        for mesh in &mut self.added.scene.meshes {
            for part in &mut mesh.desc.parts {
                shift(&mut part.material.0, from.material, to.material);
            }
        }
        for row in &mut self.added.scene.instances {
            shift(&mut row.mesh.0, from.mesh, to.mesh);
        }
        for edit in &mut self.rows {
            match edit {
                RowEdit::Replace { row, .. } | RowEdit::Push { row, .. } => shift(&mut row.mesh.0, from.mesh, to.mesh),
                RowEdit::Move { .. } | RowEdit::Parts { .. } | RowEdit::Retire { .. } => {}
            }
        }
        for (_, slots) in &mut self.placed {
            for (slot, _) in slots.near.iter_mut().chain(&mut slots.far) {
                shift(slot, from.instance, to.instance);
            }
            shift_model(&mut slots.model, from, to);
            shift_model(&mut slots.far_model, from, to);
            for shield in slots.shields.iter_mut().flatten() {
                shield.rebase(from, to);
            }
            if let Some(imposter) = &mut slots.imposter {
                imposter.rebase(from, to);
            }
        }
        for set in &mut self.decorators {
            // The end of an empty range at the border moves with its start.
            shift(&mut set.slots.start, from.instance, to.instance);
            shift(&mut set.slots.end, from.instance, to.instance);
        }
        self.added.base = to;
    }
}

/// What `RenderWorld::edit` returns and features read.
#[derive(Debug, Clone, Default)]
pub struct EditReport {
    /// Slots that were there before and changed.
    pub rows: Vec<u32>,
    pub objects: Vec<ObjectIndex>,
    /// New slots.
    pub added: Range<u32>,
    pub retired: Vec<u32>,
    pub materials: Vec<MaterialId>,
    pub placed: Vec<(ObjectIndex, ObjectSlots)>,
    pub decorators: Vec<DecoratorSetBuffers>,
    pub placements: Vec<PlacementSlot>,
    /// Nothing but places (and what follows from a place) changed.
    pub moved_only: bool,
}

// ---------------------------------------------------------------- the editor

/// Turns a change of the scenario into a [`WorldEdit`]. Got from
/// `GameFrame::editor`.
pub trait WorldEditor: Send + Sync {
    /// Any thread. `Err`: the change is not one of an object (structure,
    /// lightmap, skies), and the caller reloads. Every object that was moved,
    /// scaled, made again or added gets the light of its final place, in every
    /// game: that is the light the saved scenario shows after a load.
    /// If the edit supplies replacement objects, their surroundings include
    /// the final poses from the edit's state changes.
    fn prepare(&self, world: &EditView, change: &ScenarioChange, tags: &Tags) -> Result<WorldEdit, EditRefused>;

    /// For an object page, after its first whole picture: the meshes and
    /// materials that `WantedParts::Of` left out, for every model of the
    /// object, far models too. Existing slots are retained; meshes for other
    /// preview selections get hidden slots until that selection is used.
    /// `None`: nothing is missing, or a level.
    fn complete(&self, world: &EditView, tags: &Tags) -> Result<Option<WorldEdit>, EditRefused>;

    /// The dragged objects at new places, for every frame of a drag: on the UI
    /// thread, with no tag and no build.
    ///
    /// What moves is lit as the game lights an object that moves: sampled
    /// again on the way, its shown light stepping after the samples
    /// ([`ObjectLighter::blend`]). Sapien's own edits give an object no speed,
    /// so there it keeps its old light; a drag here counts as movement. Back
    /// at the place it left, it has the light it had there.
    fn moved(&self, world: &EditView, places: &[(PlacementSlot, PlacementPose)]) -> WorldEdit;
}

/// `Arc`s of the world an edit is made against, and what the level knew of
/// itself before the change (`None`: an object preview).
#[derive(Clone)]
pub struct EditView {
    pub assets: Arc<LevelAssets>,
    pub instances: Arc<InstanceTable>,
    pub objects: Arc<ObjectStates>,
    pub level: Option<Arc<LoadedLevel>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditRefused {
    /// The caller loads again; the text says why.
    Reload(String),
    Cancelled,
}

/// A placement's stored pose: what a gizmo drag changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementPose {
    pub position: [f32; 3],
    /// Radians, as stored.
    pub rotation: RealEulerAngles3d,
    /// As stored (0 and below draw as 1, `Placement::scale_or_one`).
    pub scale: f32,
}

impl PlacementPose {
    pub fn of(p: &Placement) -> Self {
        PlacementPose { position: p.position.to_array(), rotation: p.rotation, scale: p.scale }
    }

    /// `p` with this pose.
    pub fn applied(&self, p: &Placement) -> Placement {
        let mut out = p.clone();
        out.position = RealPoint3d { x: self.position[0], y: self.position[1], z: self.position[2] };
        out.rotation = self.rotation;
        out.scale = self.scale;
        out
    }

    /// The placement's own matrix, as `placement_transform` has it for every
    /// game: Halo 2's `rotate_euler` (Sapien `0x5C3F60`) is the same rotation.
    fn matrix(&self) -> [f32; 12] {
        frame(euler_basis(self.rotation), self.position, if self.scale > 0.0 { self.scale } else { 1.0 })
    }

    /// What stands between this pose's matrix and an object at `transform`:
    /// a vehicle at rest on its wheels, a child at a marker. The identity for
    /// most objects, and then exactly that, so that a moved object stands where
    /// a load would put it.
    fn offset_to(&self, transform: &[f32; 12]) -> [f32; 12] {
        let offset = compose(&affine_inverse(&self.matrix()), transform);
        if same_place(&offset, &IDENTITY_TRANSFORM) { IDENTITY_TRANSFORM } else { offset }
    }
}

/// Whether two transforms differ by no more than rounding.
fn same_place(a: &[f32; 12], b: &[f32; 12]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-4 * a.abs().max(1.0))
}

/// Rows that no cluster lists, or that have lists of their own.
const NOT_LISTED: DrawableTags = DrawableTags::RIG.union(DrawableTags::SKY).union(DrawableTags::SHIELD);

/// Rows that name an object and are not its own meshes: what casts its shadow,
/// what its lights draw again, its imposter and its shield.
const HUNG: DrawableTags = DrawableTags::RIG.union(DrawableTags::IMPOSTER).union(DrawableTags::SHIELD).union(CLOTH);

/// The one implementation, made in `GameLoad::finish`. Two `prepare`s of a
/// world run one after the other (the builder's lock); their edits are applied
/// in that order.
pub struct LevelEditor<R: ModelRules> {
    game: GameId,
    /// The builder of the load: it knows every mesh the world has.
    models: Arc<Mutex<ObjectModelBuilder<R>>>,
    /// `None`: the level was loaded without decorators.
    decorators: Option<Arc<dyn DecoratorSets>>,
    /// By placement, [`PlacementPose::offset_to`] of its object, taken when an
    /// edit first moves it. An object that is carried by another one loses its
    /// entry: it no longer stands where its own placement put it.
    offsets: Mutex<BTreeMap<PlacementSlot, [f32; 12]>>,
    given: Mutex<Given>,
    /// Prepared edits so far: a drag starts anew after one.
    prepared: AtomicU64,
    /// Only the UI thread takes it.
    drag: Mutex<Drag>,
}

/// The ids that edits were given.
#[derive(Default)]
struct Given {
    /// Where they end. The builder knows meshes by them before the edit that
    /// adds them is applied.
    end: SceneBase,
    /// What an edit had made when it was given up. The builder knows it too, so
    /// the next edit adds it.
    left: Option<SceneSink>,
}

fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<R: ModelRules> LevelEditor<R> {
    pub fn new(game: GameId, objects: &ObjectLayer<R>, decorators: Option<Arc<dyn DecoratorSets>>) -> Self {
        Self {
            game,
            models: Arc::clone(&objects.models),
            decorators,
            offsets: Mutex::default(),
            given: Mutex::default(),
            prepared: AtomicU64::new(0),
            drag: Mutex::default(),
        }
    }

    /// Where `object` stands when its placement `slot` has `pose`.
    fn place(&self, world: &EditView, slot: PlacementSlot, object: ObjectIndex, pose: &PlacementPose) -> [f32; 12] {
        let mut offsets = lock(&self.offsets);
        let offset = offsets.entry(slot).or_insert_with(|| {
            let now = &world.objects.row(object).transform;
            let placed = world.level.as_ref().and_then(|level| level.scenario.placements.get(slot.at()));
            placed.map_or(IDENTITY_TRANSFORM, |placement| PlacementPose::of(placement).offset_to(now))
        });
        compose(&pose.matrix(), offset)
    }

    /// Drops the offsets of placed objects that others carried along.
    fn drop_carried_offsets(&self, objects: &LevelObjects, seats: &[Seat]) {
        let mut offsets = lock(&self.offsets);
        for seat in seats.iter().filter(|seat| seat.why == Why::Carried) {
            if let Some(slot) = placement_of(objects, seat.object) {
                offsets.remove(&slot);
            }
        }
    }

    /// The groups of `seats` that are looked for in the clusters together.
    /// Halo 3 on, a family has one sphere, its root's, widened over everything
    /// that hangs on it; in Halo CE and Halo 2 each object has its own
    /// (`RenderRules::family_sphere`).
    fn groups(&self, states: &ObjectStates, seats: &[Seat]) -> Vec<Group> {
        let family = RenderRules::of(Some(self.game)).family_sphere;
        let objects = states.objects();
        let mut members: BTreeMap<ObjectIndex, Vec<usize>> = BTreeMap::new();
        for (k, seat) in seats.iter().enumerate() {
            let key = if family { root_of(objects, seat.object) } else { seat.object };
            members.entry(key).or_default().push(k);
        }
        let group = |(key, members): (ObjectIndex, Vec<usize>)| {
            let own = members.iter().map(|&k| &seats[k]).find(|seat| seat.object == key);
            let (mut sphere, place) = match own {
                Some(seat) => (seat.sphere, seat.to),
                None => (states.row(key).sphere, states.row(key).transform),
            };
            if family {
                for &k in &members {
                    let child = &seats[k].sphere;
                    sphere.radius = sphere.radius.max(distance(sphere.center, child.center) + child.radius);
                }
                // The game connects the family by this sphere 0.1 wider (Halo 3
                // Sapien 0x140946E91, `ObjectStates::attached_sphere`).
                sphere.radius += OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE;
            }
            let casts = casts_lightmap_shadow(objects, key);
            Group { key, sphere, position: [place[9], place[10], place[11]], casts_lightmap_shadow: casts, members }
        };
        members.into_iter().map(group).collect()
    }
}

/// Why an object is in an edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    /// Its own placement moved.
    Named,
    /// It hangs on one that moved.
    Carried,
    /// It was made again, or is new.
    Made,
}

/// One object that an edit puts somewhere.
struct Seat {
    object: ObjectIndex,
    why: Why,
    /// Its new transform.
    to: [f32; 12],
    /// From where it stands to where it comes.
    by: [f32; 12],
    /// Its cull sphere there.
    sphere: BoundingSphere,
}

struct Group {
    key: ObjectIndex,
    sphere: BoundingSphere,
    position: [f32; 3],
    /// Whether `key` casts a lightmap shadow, by which Reach connects it with
    /// three times its radius.
    casts_lightmap_shadow: bool,
    /// Into the seats.
    members: Vec<usize>,
}

/// Where a sphere is found.
#[derive(Clone, Default)]
struct Found {
    /// The object's own cluster. `None`: it is outside the level.
    at: Option<ClusterReference>,
    /// The clusters that list its rows.
    clusters: Vec<ClusterReference>,
}

/// The clusters of an object as `object_reconnect_to_map` finds them (Halo 3
/// `cluster_partition_reconnect`, Halo CE `0x8059F0`, Halo 2 `0x8733E0`): the
/// one its sphere's center is in, with the game's own second tries, then all
/// that the sphere reaches through portals (Reach: through its BSPs' super
/// node trees, `object_clusters_in_sphere`). An object in no cluster is
/// listed nowhere.
fn find_clusters(game: GameId, level: &Level, group: &Group) -> Found {
    let (sphere, position) = (&group.sphere, group.position);
    let retry = ObjectLocationRetry::for_game(game);
    let touches = |center: [f32; 3], radius: f32| sphere_contact_cluster(&level.collision, level.active, center, radius);
    let contact: Option<&dyn Fn([f32; 3], f32) -> Option<ClusterReference>> = if retry.finds_by_contact() { Some(&touches) } else { None };
    let Some(start) = object_stored_location(retry, contact, &|point| level.cluster_at(point), sphere, position) else {
        return Found::default();
    };
    let mut clusters = object_clusters_in_sphere(&level.portals, start, *sphere, group.casts_lightmap_shadow, MAXIMUM_CLUSTERS_PER_OBJECT + 1);
    clusters.truncate(MAXIMUM_CLUSTERS_PER_OBJECT);
    Found { at: Some(start), clusters }
}

/// `object`, what it hangs on, and so on up. Ends after 64 steps, more than any
/// level has, in case the parents of a broken tag form a ring.
pub(super) fn chain(objects: &LevelObjects, object: ObjectIndex) -> impl Iterator<Item = ObjectIndex> + '_ {
    std::iter::successors(Some(object), move |up| objects.get(*up)?.parent).take(64)
}

fn root_of(objects: &LevelObjects, object: ObjectIndex) -> ObjectIndex {
    objects.get(object).map_or(object, |row| row.root)
}

/// The placement that `object` itself stands for.
pub(super) fn placement_of(objects: &LevelObjects, object: ObjectIndex) -> Option<PlacementSlot> {
    match objects.get(object)?.origin {
        ObjectOrigin::Placed { placement, .. } => Some(PlacementSlot(placement)),
        ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened => None,
    }
}

/// Each object once, those that hang on another one after it.
fn put_ancestors_first(objects: &LevelObjects, named: &mut Vec<(ObjectIndex, [f32; 12])>) {
    named.sort_by_cached_key(|(object, _)| (chain(objects, *object).count(), *object));
    named.dedup_by_key(|(object, _)| *object);
}

/// Every object that moves when the objects in `named` come to stand at the
/// places given, ascending. An object belongs to the nearest one up its chain
/// that is named, itself first, so a child that is dragged with its parent
/// keeps its own drag.
fn carried_seats(states: &ObjectStates, named: &[(ObjectIndex, [f32; 12])]) -> Vec<Seat> {
    if named.is_empty() {
        return Vec::new();
    }
    let objects = states.objects();
    let by: Vec<[f32; 12]> = named.iter().map(|(object, to)| compose(to, &affine_inverse(&states.row(*object).transform))).collect();
    let mut order: Vec<usize> = (0..named.len()).collect();
    order.sort_unstable_by_key(|&k| named[k].0);
    let find = |object: ObjectIndex| order.binary_search_by_key(&object, |&k| named[k].0).ok().map(|at| order[at]);
    let mut seats = Vec::with_capacity(named.len());
    for (object, _) in objects.iter() {
        let Some(k) = chain(objects, object).find_map(&find) else { continue };
        let row = states.row(object);
        let (why, to) = if named[k].0 == object { (Why::Named, named[k].1) } else { (Why::Carried, compose(&by[k], &row.transform)) };
        seats.push(Seat { object, why, to, by: by[k], sphere: row.sphere.transformed(&by[k]) });
    }
    seats
}

/// The row in `slot` after its object moved. A row that stands where its object
/// does takes the object's new place exactly; one with a place of its own moves
/// with it. `found`: the clusters, where they were looked for.
fn moved_row(table: &InstanceTable, slot: u32, now: &[f32; 12], seat: &Seat, found: Option<&Found>) -> RowEdit {
    let row = table.get(slot);
    let transform = if same_place(&row.transform, now) { seat.to } else { compose(&seat.by, &row.transform) };
    let Some(found) = found.filter(|_| !row.tags.intersects(NOT_LISTED)) else {
        return RowEdit::Move { slot, transform };
    };
    let cluster = row.cluster.and(found.at).map(|at| (at.bsp, at.cluster));
    RowEdit::Replace { slot, row: Box::new(Instance { transform, cluster, ..row.clone() }), clusters: found.clusters.clone() }
}

/// The transforms first, ancestors before what they carry, then the rest.
fn ordered_states(named: &[(ObjectIndex, [f32; 12])], mut edits: BTreeMap<ObjectIndex, ObjectStateEdit>) -> Vec<(ObjectIndex, ObjectStateEdit)> {
    let mut out = Vec::with_capacity(edits.len());
    for (object, to) in named {
        out.push((*object, ObjectStateEdit { transform: Some(*to), ..edits.remove(object).unwrap_or_default() }));
    }
    out.extend(edits);
    out
}

/// Whether an error ends the edit. Any other is about one tag: a note, and what
/// it is for is not drawn.
fn ends_edit(why: &TagLoadError) -> Option<EditRefused> {
    match why {
        TagLoadError::Cancelled => Some(EditRefused::Cancelled),
        // The document moved on while the edit was made from it.
        TagLoadError::Changed { .. } => Some(EditRefused::Reload(why.to_string())),
        TagLoadError::NoReference
        | TagLoadError::UnknownGroup(_)
        | TagLoadError::NotFound { .. }
        | TagLoadError::Unreadable { .. }
        | TagLoadError::NotUsable { .. }
        | TagLoadError::Cyclic { .. } => None,
    }
}

fn sizes_of(world: &EditView) -> SceneBase {
    SceneBase { mesh: world.assets.meshes.len() as u32, material: world.assets.materials.len() as u32, instance: world.instances.len() as u32 }
}

// --------------------------------------------------------------- the document

/// What a change does to the objects, worked out before anything is built.
struct Plan {
    /// The level's objects after the change.
    objects: Arc<LevelObjects>,
    /// Rows as they will be: those that are made again at rest at their places.
    states: ObjectStates,
    /// Objects with a new transform of their own, ancestors first.
    named: Vec<(ObjectIndex, [f32; 12])>,
    /// By object, ascending.
    seats: Vec<Seat>,
    /// Beside `seats`.
    found: Vec<Found>,
    /// Objects of deleted placements.
    gone: Vec<ObjectIndex>,
    replacement: Option<(Vec<ObjectIndex>, PreparedObjectRows)>,
}

impl Plan {
    fn made(&self) -> impl Iterator<Item = (&Seat, &Found)> {
        self.seats.iter().zip(&self.found).filter(|(seat, _)| seat.why == Why::Made)
    }
}

/// What `prepare` works with.
struct Job<'a> {
    world: &'a EditView,
    change: &'a ScenarioChange,
    tags: &'a Tags,
    plan: Plan,
    /// The live rows of every object in the plan.
    rows: BTreeMap<ObjectIndex, Vec<u32>>,
}

/// The edit under construction, and the slot its next new row gets.
struct Making {
    edit: WorldEdit,
    next: u32,
}

/// The models `object` is drawn with: its own, and a far one that is a render
/// model. (An imposter's meshes are not the object builder's.)
fn models_of(objects: &LevelObjects, object: ObjectIndex) -> [Option<&Arc<ObjectModel>>; 2] {
    let far = objects.definition_of(object).and_then(|definition| definition.far_model.as_ref()).and_then(|far| match &far.kind {
        FarModelKind::LodRenderModel => Some(&far.model),
        FarModelKind::Imposter(_) => None,
    });
    [objects.model_of(object), far]
}

/// The order of regions that the load built `model` in: that of the object, or
/// none for a far model, whose regions are its own.
fn built_order<R: ModelRules>(models: &ObjectModelBuilder<R>, tags: &Tags, model: &ObjectModel, order: &RegionOrder) -> RegionOrder {
    let none = RegionOrder::default();
    let Ok(key) = tags.key(&model.render_model) else { return order.clone() };
    if models.known(&key, order).is_none() && models.known(&key, &none).is_some() { none } else { order.clone() }
}

impl<R: ModelRules> LevelEditor<R> {
    fn plan(&self, world: &EditView, change: &ScenarioChange, tags: &Tags) -> Plan {
        let shown = world.objects.objects();
        let objects = &change.level.objects;
        let mut named = Vec::new();
        let mut made = Vec::new();
        let mut gone = Vec::new();
        for placed in &change.placements {
            let slot = placed.slot;
            match placed.kind {
                PlacedKind::Data => {}
                PlacedKind::Gone => gone.extend(shown.of_placement(slot.0)),
                PlacedKind::Moved | PlacedKind::Scaled => {
                    if let (Some(object), Some(placement)) = (shown.of_placement(slot.0), change.level.scenario.placements.get(slot.at())) {
                        let transform = if self.game == GameId::HaloCe {
                            placed_object_transform(placement, self.game, tags)
                        } else {
                            self.place(world, slot, object, &PlacementPose::of(placement))
                        };
                        named.push((object, transform));
                    }
                }
                PlacedKind::Rebuilt(_) | PlacedKind::Added => match objects.of_placement(slot.0) {
                    Some(object) => made.push(object),
                    // The game does not create it now.
                    None => gone.extend(shown.of_placement(slot.0)),
                },
            }
        }
        let mut family: Vec<ObjectIndex> = made.into_iter().flat_map(|object| objects.family(object)).collect();
        family.sort_unstable();
        family.dedup();
        let is_made = |object: ObjectIndex| family.binary_search(&object).is_ok();

        named.retain(|(object, _)| !is_made(*object));
        put_ancestors_first(shown, &mut named);
        let mut seats = carried_seats(&world.objects, &named);
        seats.retain(|seat| !is_made(seat.object));

        let mut states = ObjectStates::clone(&world.objects);
        let mut prepared_rows = None;
        if !family.is_empty() {
            let mut prepared = PreparedObjectRows::new(objects, &family, &ObjectClips::new(tags));
            let ground = StructureGround::of_level(&change.level.level, tags.game());
            prepared.settle(objects, &ground);
            states.replace_prepared(Arc::clone(objects), &family, prepared.clone());
            prepared_rows = Some(prepared);
            let tops = made_places(objects, &states, &family, &seats);
            seats.extend(seat_made(world, &mut states, &family, &tops));
            seats.sort_unstable_by_key(|seat| seat.object);
            named.extend(tops);
            put_ancestors_first(objects, &mut named);
        }
        let mut found = vec![Found::default(); seats.len()];
        for group in self.groups(&states, &seats) {
            let at = find_clusters(self.game, &change.level, &group);
            for k in group.members {
                found[k] = at.clone();
            }
        }
        // An object goes with the placement it was made for. Another placement
        // that was attached to it stays: the level makes it again by itself.
        gone.retain(|object| !is_made(*object));
        let nearest_placed = |object| chain(shown, object).find(|up| placement_of(shown, *up).is_some());
        let gone = if gone.is_empty() {
            Vec::new()
        } else {
            shown.iter().map(|(object, _)| object).filter(|object| nearest_placed(*object).is_some_and(|placed| gone.contains(&placed))).collect()
        };
        let replacement = prepared_rows.map(|prepared| (family, prepared));
        Plan { objects: Arc::clone(objects), states, named, seats, found, gone, replacement }
    }

    /// The states of the plan's objects: places, clusters and light.
    fn states(&self, job: &Job<'_>) -> Result<Vec<(ObjectIndex, ObjectStateEdit)>, EditRefused> {
        let plan = &job.plan;
        // Children take their root's light and are not sampled themselves.
        let mut lights: BTreeMap<ObjectIndex, (ObjectLight, ObjectCubemaps)> = BTreeMap::new();
        let assembly = &job.change.level.assembly;
        for (seat, found) in plan.seats.iter().zip(&plan.found).filter(|(seat, _)| root_of(&plan.objects, seat.object) == seat.object) {
            if job.tags.is_cancelled() {
                return Err(EditRefused::Cancelled);
            }
            let cubemap = found.at.and_then(|at| {
                let lists = assembly.bsp(at.bsp)?.cubemaps.as_ref()?;
                ObjectCubemap::nearest(self.game, lists, at, seat.sphere.center)
            });
            let light = job.change.level.lighter.light_one(&plan.objects, seat.object, &seat.to);
            lights.insert(seat.object, (light, ObjectCubemaps::at_rest(cubemap)));
        }
        let mut edits = BTreeMap::new();
        for (seat, found) in plan.seats.iter().zip(&plan.found) {
            let root = root_of(&plan.objects, seat.object);
            let made = seat.why == Why::Made;
            // A child that moved on its own shows its root's light already.
            let light = lights.get(&root).cloned().or_else(|| made.then(|| (plan.states.row(root).light.clone(), plan.states.row(root).cubemaps)));
            let (light, cubemaps) = light.unzip();
            let edit = ObjectStateEdit {
                light,
                cubemaps,
                cluster: Some(found.at),
                shown: made.then(|| plan.states.row(seat.object).shown),
                ..ObjectStateEdit::default()
            };
            edits.insert(seat.object, edit);
        }
        for object in &plan.gone {
            edits.insert(*object, ObjectStateEdit { shown: Some(false), ..ObjectStateEdit::default() });
        }
        Ok(ordered_states(&plan.named, edits))
    }

    /// Places the objects that are made again. An object that shows the same
    /// meshes as before keeps its slots, and with them its place in every sort,
    /// its shadow and its shield. Another one gets new slots.
    fn make_objects(&self, job: &Job<'_>, models: &mut ObjectModelBuilder<R>, cx: &MaterialBuild<'_>, making: &mut Making) -> Result<(), EditRefused> {
        let (plan, table) = (&job.plan, &*job.world.instances);
        let shown = job.world.objects.objects();
        for key in changed_models(shown, plan, job.tags) {
            models.forget(&key);
        }
        let made: Vec<_> = plan.made().map(|(seat, _)| seat.object).collect();
        if made.is_empty() {
            return Ok(());
        }
        let carried = if matches!(self.game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
            CarriedThings::of(&plan.objects, &made, job.tags)
        } else {
            CarriedThings::default()
        };
        let mut shields = ShieldBuilder::for_edit(cx, models.rules.spec().clone(), &job.world.assets, &carried);
        let mut imposters = ImposterBuilder::new(cx);
        // Shadow stand-ins as the level's load makes them (`CasterSet::load`),
        // so a made object casts at once with all its parts.
        let (meshes, materials) = (job.world.assets.meshes.as_slice(), job.world.assets.materials.as_slice());
        let mut stand_ins = edit_caster_rules(self.game).map(|rules| EditStandIns::new(rules, table, meshes, materials));
        let skies: BTreeMap<_, _> = skies_of(&job.change.level, &plan.objects)
            .into_iter()
            .flat_map(|(sky, objects)| objects.into_iter().map(move |object| (object, sky)))
            .collect();
        for (seat, found) in plan.made() {
            if job.tags.is_cancelled() {
                return Err(EditRefused::Cancelled);
            }
            let object = seat.object;
            let edit = &mut making.edit;
            // The rows are taken out of the sink object by object, so the sink
            // counts from the slot that comes next.
            edit.added.base.instance = making.next;
            let sky = skies.get(&object).copied();
            let layer = if sky.is_some() { Layer::Sky } else { Layer::Objects };
            let placed = place_object(models, &mut edit.added, cx, &plan.objects, &plan.states, object, layer);
            let mut fresh = std::mem::take(&mut edit.added.scene.instances);
            let mut slots = match placed {
                Ok(slots) => slots,
                Err(why) => {
                    if let Some(refused) = ends_edit(&why) {
                        return Err(refused);
                    }
                    edit.notes.push(why.to_string());
                    fresh.clear();
                    ObjectSlots::default()
                }
            };
            slots.sky = sky;
            let old = job.rows.get(&object).map(Vec::as_slice).unwrap_or_default();
            let (hung, own): (Vec<u32>, Vec<u32>) = old.iter().partition(|&&slot| table.get(slot).tags.intersects(HUNG));
            let old_definition = shown.definition_of(object);
            let definition = plan.objects.definition_of(object);
            if matches!(self.game, GameId::Halo4 | GameId::Halo2Amp) {
                mark_floating_shadow_sources(job.tags, definition.map(Arc::as_ref), &mut fresh);
            }
            let same_tag = old_definition.map(|definition| &definition.tag) == definition.map(|definition| &definition.tag);
            let same_definition = old_definition.zip(definition).is_some_and(|(old, new)| Arc::ptr_eq(old, new));
            let keep_imposter = layer != Layer::Sky
                && same_definition
                && hung.iter().any(|&slot| table.get(slot).tags.intersects(DrawableTags::IMPOSTER))
                // A shield over it is made with it.
                && !shields.as_mut().zip(definition).is_some_and(|(shields, definition)| shields.covers_imposter(object, definition));
            let same = own.len() == fresh.len()
                && own.iter().zip(&fresh).all(|(&slot, row)| {
                    let old = table.get(slot);
                    old.mesh == row.mesh && old.layer == row.layer
                });
            let near = &fresh[..slots.near.len()];
            if same {
                for (slot, _) in slots.near.iter_mut().chain(&mut slots.far) {
                    if let Some(kept) = slot.checked_sub(making.next).and_then(|k| own.get(k as usize)) {
                        *slot = *kept;
                    }
                }
            }
            edit.added.base.instance = making.next + if same { 0 } else { fresh.len() as u32 };
            let keep_shield = layer != Layer::Sky
                && same
                && same_definition
                && matches!(self.game, GameId::HaloCe | GameId::Halo3 | GameId::Halo3Odst)
                && hung.iter().any(|&slot| table.get(slot).tags.intersects(DrawableTags::SHIELD));
            if let Some(imposters) = &mut imposters
                && layer != Layer::Sky
                && !keep_imposter
            {
                match imposters.object(&mut edit.added, &plan.states, object) {
                    Ok(imposter) => slots.imposter = imposter,
                    Err(why) => edit.notes.push(format!("object {} without its imposter: {why}", object.0)),
                }
            }
            if let Some(shields) = &mut shields
                && !keep_shield
            {
                slots.shields = Some(if layer == Layer::Sky {
                    Vec::new()
                } else {
                    let imposter = slots.imposter.as_ref().map(EditedImposter::over);
                    shields.object(&mut edit.added, &plan.objects, &plan.states, object, &Covered { slots: &slots, near, imposter })
                });
            }
            let auxiliary = std::mem::take(&mut edit.added.scene.instances);
            // The rows kept in their slots keep their stand-ins (`hung`); new
            // rows get theirs after every row whose slot is already given.
            let mut casters = Vec::new();
            if same {
                for (&slot, row) in own.iter().zip(fresh) {
                    let clusters = if layer == Layer::Sky { Vec::new() } else { found.clusters.clone() };
                    edit.rows.push(RowEdit::Replace { slot, row: Box::new(row), clusters });
                }
            } else {
                if let Some(stand_ins) = &mut stand_ins {
                    casters = (making.next..).zip(&fresh).filter_map(|(slot, row)| stand_ins.stand_in(&mut edit.added, slot, row)).collect();
                }
                edit.rows.extend(own.iter().map(|&slot| RowEdit::Retire { slot }));
                making.next += fresh.len() as u32;
                edit.rows.extend(fresh.into_iter().map(|row| RowEdit::Push {
                    row: Box::new(row),
                    clusters: if layer == Layer::Sky { Vec::new() } else { found.clusters.clone() },
                }));
            }
            making.next += auxiliary.len() as u32;
            edit.rows.extend(auxiliary.into_iter().map(|row| RowEdit::Push { row: Box::new(row), clusters: Vec::new() }));
            making.next += casters.len() as u32;
            edit.rows.extend(casters.into_iter().map(|row| RowEdit::Push { row: Box::new(row), clusters: Vec::new() }));
            for slot in hung {
                // An imposter belongs to the definition; what casts and shields
                // belongs to the meshes.
                let tags = table.get(slot).tags;
                let stays = if tags.intersects(DrawableTags::SHIELD) {
                    slots.shields.is_none() && same
                } else if tags.intersects(DrawableTags::IMPOSTER) {
                    keep_imposter
                } else if tags.intersects(CLOTH) {
                    same_tag && layer == Layer::Objects
                } else {
                    same
                };
                edit.rows.push(if stays {
                    moved_row(table, slot, &job.world.objects.row(object).transform, seat, Some(found))
                } else {
                    RowEdit::Retire { slot }
                });
            }
            edit.placed.push((object, slots));
        }
        if job.tags.is_cancelled() { Err(EditRefused::Cancelled) } else { Ok(()) }
    }

    /// Makes the decorator sets of the change again; the old rows of each go.
    fn make_decorators(&self, job: &Job<'_>, cx: &MaterialBuild<'_>, making: &mut Making) -> Result<(), EditRefused> {
        let Some(sets) = &self.decorators else { return Ok(()) };
        for &(bsp, set) in &job.change.decorator_sets {
            let edit = &mut making.edit;
            edit.added.base.instance = making.next;
            let built = sets.rebuild(&mut edit.added, cx, &job.change.level.assembly.decorators, bsp, set);
            let rows = std::mem::take(&mut edit.added.scene.instances);
            let buffers = match built {
                Ok(buffers) => buffers,
                Err(why) => {
                    if let Some(refused) = ends_edit(&why) {
                        return Err(refused);
                    }
                    edit.notes.push(why.to_string());
                    continue;
                }
            };
            let pick = PickId::new(pick_kind::DECORATOR, u32::from(bsp) << 16 | u32::from(set));
            let old = job.world.instances.iter().filter(|(_, row)| row.layer == Layer::Decorators && row.pick == pick);
            edit.rows.extend(old.map(|(slot, _)| RowEdit::Retire { slot }));
            making.next += rows.len() as u32;
            let lists = decorator_clusters(&buffers, rows.len());
            edit.rows.extend(rows.into_iter().zip(lists).map(|(row, clusters)| RowEdit::Push { row: Box::new(row), clusters }));
            edit.decorators.push(buffers);
        }
        Ok(())
    }

    /// Where the meshes and materials of an edit go: after all the world has
    /// and all that earlier edits bring. What a given-up edit made is in it.
    fn sink(&self, world: &EditView) -> SceneSink {
        let mut given = lock(&self.given);
        let now = sizes_of(world);
        let base = SceneBase { mesh: now.mesh.max(given.end.mesh), material: now.material.max(given.end.material), instance: now.instance.max(given.end.instance) };
        match given.left.take() {
            Some(left) => SceneSink { base: SceneBase { instance: base.instance, ..left.base }, ..left },
            None => SceneSink::new(base),
        }
    }

    /// The edit is ready: its ids are given. `base`: what its sink began with,
    /// `next`: the slot after its last row.
    fn give(&self, base: SceneBase, edit: &mut WorldEdit, next: u32) {
        edit.added.base = base;
        let scene = &edit.added.scene;
        lock(&self.given).end = SceneBase { mesh: base.mesh + scene.meshes.len() as u32, material: base.material + scene.materials.len() as u32, instance: next };
        self.prepared.fetch_add(1, Ordering::Relaxed);
    }

    /// The edit is given up. Its rows are lost; what it made is kept.
    fn keep(&self, mut added: SceneSink) {
        added.scene.instances.clear();
        lock(&self.given).left = Some(added);
    }

    /// The offsets of the plan's placements, as they are once it is applied.
    fn note_offsets(&self, job: &Job<'_>) {
        self.drop_carried_offsets(&job.plan.objects, &job.plan.seats);
        let mut offsets = lock(&self.offsets);
        for (seat, _) in job.plan.made() {
            let Some(slot) = placement_of(&job.plan.objects, seat.object) else { continue };
            if let Some(placement) = job.change.level.scenario.placements.get(slot.at()) {
                offsets.insert(slot, PlacementPose::of(placement).offset_to(&seat.to));
            }
        }
    }
}

/// The models that an object of the plan had before with other content: the
/// builder still knows the meshes of the old one.
fn changed_models(shown: &LevelObjects, plan: &Plan, tags: &Tags) -> BTreeSet<TagKey> {
    let mut changed = BTreeSet::new();
    for (seat, _) in plan.made() {
        for (was, now) in models_of(shown, seat.object).into_iter().zip(models_of(&plan.objects, seat.object)) {
            if let (Some(was), Some(now)) = (was, now)
                && was.render_model == now.render_model
                && !Arc::ptr_eq(was, now)
                && let Ok(key) = tags.key(&now.render_model)
            {
                changed.insert(key);
            }
        }
    }
    changed
}

/// Where the objects of `family` that hang on nothing in it come to stand.
/// `seats`: the objects that move in the same edit.
fn made_places(objects: &LevelObjects, states: &ObjectStates, family: &[ObjectIndex], seats: &[Seat]) -> Vec<(ObjectIndex, [f32; 12])> {
    let place = |&object: &ObjectIndex| {
        let row = objects.get(object)?;
        let Some(parent) = row.parent else { return Some((object, row.transform)) };
        if family.binary_search(&parent).is_ok() {
            return None;
        }
        // The table has the parent where it was when the parent itself was
        // made; since then it may have moved.
        let Some(attached) = row.attach else { return Some((object, row.transform)) };
        let node = states.node_world(parent, attached.node);
        let node = seats.iter().find(|seat| seat.object == parent).map_or(node, |seat| compose(&seat.by, &node));
        Some((object, compose(&node, &attached.local)))
    };
    family.iter().filter_map(place).collect()
}

/// Puts the objects of `family` at `tops` and what hangs on them along, and
/// gives their seats.
fn seat_made(world: &EditView, states: &mut ObjectStates, family: &[ObjectIndex], tops: &[(ObjectIndex, [f32; 12])]) -> Vec<Seat> {
    let rest: Vec<([f32; 12], BoundingSphere)> = family.iter().map(|&object| (states.row(object).transform, states.row(object).sphere)).collect();
    for (object, to) in tops {
        if states.row(*object).transform != *to {
            states.set_transform(*object, *to);
        }
    }
    let seat = |(&object, (placed, sphere)): (&ObjectIndex, &([f32; 12], BoundingSphere))| {
        let to = states.row(object).transform;
        let sphere = if to == *placed { *sphere } else { sphere.transformed(&compose(&to, &affine_inverse(placed))) };
        // A new object has no row in the world yet.
        let by = if object.at() < world.objects.len() { compose(&to, &affine_inverse(&world.objects.row(object).transform)) } else { IDENTITY_TRANSFORM };
        Seat { object, why: Why::Made, to, by, sphere }
    };
    family.iter().zip(&rest).map(seat).collect()
}

/// The clusters that list each of a set's `rows` rows. A set has as many rows
/// for one block as for another, block by block; a row that cannot be told
/// apart is listed wherever the set stands.
fn decorator_clusters(set: &DecoratorSetBuffers, rows: usize) -> Vec<Vec<ClusterReference>> {
    let blocks = set.clusters.len();
    if blocks > 0 && rows.is_multiple_of(blocks) {
        let each = rows / blocks;
        return (0..rows).map(|row| set.clusters[row / each].clone()).collect();
    }
    let mut all: Vec<ClusterReference> = set.clusters.iter().flatten().copied().collect();
    all.sort_unstable_by_key(|at| (at.bsp, at.cluster));
    all.dedup();
    vec![all; rows]
}

/// Whether the level has decorators of `set` on `bsp`.
fn has_decorators(change: &ScenarioChange, bsp: BspIndex, set: u16) -> bool {
    let bsps = change.level.assembly.decorators.bsps.iter().filter(|placed| placed.bsp == bsp);
    bsps.flat_map(|placed| &placed.sets).any(|placed| placed.set == set && !placed.instances.is_empty())
}

// ------------------------------------------------------------------ the drag

/// Objects of a drag that are looked for in the clusters in one call.
const LOCATED_A_CALL: usize = 64;

/// New light samples in one call.
const SAMPLES_A_CALL: usize = 8;

/// What a drag keeps from call to call.
#[derive(Default)]
struct Drag {
    /// [`LevelEditor::prepared`] at its start.
    edits: u64,
    /// The rows of all objects, by object, then slot, of a table with `slots`
    /// slots.
    rows: Vec<(ObjectIndex, InstanceHandle)>,
    slots: usize,
    /// The clusters given last, by [`Group::key`].
    clusters: BTreeMap<ObjectIndex, Vec<ClusterReference>>,
    cluster_turn: usize,
    /// By root.
    lights: BTreeMap<ObjectIndex, DragLight>,
    light_turn: usize,
}

struct DragLight {
    /// Where the drag began, and what the family showed there.
    began: [f32; 3],
    before: Vec<(ObjectIndex, ObjectLight, ObjectCubemaps)>,
    /// The newest sample; the shown light is the object's row.
    sampled: ObjectLight,
    /// The center it was taken at.
    at: [f32; 3],
    /// Calls since.
    calls: u32,
    /// The shown light is near enough.
    reached: bool,
}

impl Drag {
    fn begin(&mut self, table: &InstanceTable, edits: u64) {
        if self.edits != edits {
            *self = Self { edits, ..Self::default() };
        }
        if self.slots != table.len() {
            self.slots = table.len();
            self.rows.clear();
            self.rows.extend(table.iter().filter_map(|(slot, row)| Some((row.object?, table.handle(slot)))));
            self.rows.sort_unstable_by_key(|(object, handle)| (*object, handle.slot));
        }
    }

    fn rows_of(&self, object: ObjectIndex) -> &[(ObjectIndex, InstanceHandle)] {
        let rows = &self.rows[self.rows.partition_point(|(of, _)| *of < object)..];
        &rows[..rows.partition_point(|(of, _)| *of == object)]
    }

    /// The groups whose clusters are others than the last call gave. One that
    /// was dragged out of the level keeps those it had, so that it stays in
    /// sight.
    fn find(&mut self, game: GameId, level: &Level, groups: &[Group], found: &mut [Option<Found>]) {
        let count = groups.len().min(LOCATED_A_CALL);
        for k in 0..count {
            let group = &groups[(self.cluster_turn + k) % groups.len()];
            let now = find_clusters(game, level, group);
            if now.at.is_none() || self.clusters.get(&group.key) == Some(&now.clusters) {
                continue;
            }
            self.clusters.insert(group.key, now.clusters.clone());
            for &member in &group.members {
                found[member] = Some(now.clone());
            }
        }
        self.cluster_turn = if groups.is_empty() { 0 } else { (self.cluster_turn + count) % groups.len() };
    }

    /// One frame of the light of what is dragged: a new sample where one is
    /// due, and one step of every shown light toward its newest sample.
    fn light(&mut self, level: &LoadedLevel, states: &ObjectStates, seats: &[Seat], edits: &mut BTreeMap<ObjectIndex, ObjectStateEdit>) {
        let objects = states.objects();
        let mut families: BTreeMap<ObjectIndex, (Option<&Seat>, Vec<ObjectIndex>)> = BTreeMap::new();
        for seat in seats {
            let root = root_of(objects, seat.object);
            let family = families.entry(root).or_default();
            family.1.push(seat.object);
            if seat.object == root {
                family.0 = Some(seat);
            }
        }
        // A child dragged on its own keeps its root's light.
        let roots: Vec<(&Seat, Vec<ObjectIndex>)> = families.into_values().filter_map(|(root, family)| Some((root?, family))).collect();
        self.lights.retain(|object, _| roots.iter().any(|(seat, _)| seat.object == *object));
        let start = self.light_turn;
        let mut samples = 0;
        for k in 0..roots.len() {
            let at = (start + k) % roots.len();
            let (seat, family) = &roots[at];
            let row = states.row(seat.object);
            let light = self.lights.entry(seat.object).or_insert_with(|| DragLight {
                began: row.sphere.center,
                before: family.iter().map(|&object| (object, states.row(object).light.clone(), states.row(object).cubemaps)).collect(),
                sampled: row.light.clone(),
                at: row.sphere.center,
                calls: 0,
                reached: true,
            });
            light.calls += 1;
            let sphere = &seat.sphere;
            if distance(sphere.center, light.began) < 1e-4 {
                // Not moved yet, or put back: a canceled drag has no edit that
                // would light it.
                if light.at != light.began || !light.reached {
                    for (object, before, cubemaps) in &light.before {
                        let edit = edits.entry(*object).or_default();
                        (edit.light, edit.cubemaps) = (Some(before.clone()), Some(*cubemaps));
                    }
                    (light.at, light.calls, light.reached) = (light.began, 0, true);
                }
                continue;
            }
            let mut cubemaps = row.cubemaps;
            if samples < SAMPLES_A_CALL && level.lighter.sample_due(distance(sphere.center, light.at), light.calls, sphere.radius) {
                if let Some(at) = level.cluster_at(sphere.center)
                    && let Some(lists) = level.assembly.bsp(at.bsp).and_then(|bsp| bsp.cubemaps.as_ref())
                {
                    cubemaps.search(objects.game, lists, at, sphere.center);
                }
                light.sampled = level.lighter.light_one(objects, seat.object, &seat.to);
                (light.at, light.calls, light.reached) = (sphere.center, 0, false);
                samples += 1;
                self.light_turn = (at + 1) % roots.len();
            }
            if cubemaps.blend < 1.0 {
                cubemaps.step(level.lighter.cubemap_step(light.reached, 0.0, sphere.radius));
            }
            if cubemaps != row.cubemaps {
                for object in family {
                    edits.entry(*object).or_default().cubemaps = Some(cubemaps);
                }
            }
            if light.reached {
                continue;
            }
            let shown = if matches!(row.light, ObjectLight::None) {
                light.reached = true;
                light.sampled.clone()
            } else {
                let (shown, reached) = level.lighter.blend(&row.light, &light.sampled, 0.0, sphere.radius);
                light.reached = reached;
                shown
            };
            for object in family {
                edits.entry(*object).or_default().light = Some(ObjectLighter::inherited(&states.row(*object).light, &shown));
            }
        }
    }
}

impl<R: ModelRules> WorldEditor for LevelEditor<R> {
    fn prepare(&self, world: &EditView, change: &ScenarioChange, tags: &Tags) -> Result<WorldEdit, EditRefused> {
        match &change.update {
            LevelUpdate::Reload(why) => return Err(EditRefused::Reload(why.clone())),
            LevelUpdate::Nothing | LevelUpdate::Data => {
                let placements = change.placements.iter().map(|placed| placed.slot).collect();
                return Ok(WorldEdit { added: SceneSink::new(sizes_of(world)), placements, ..WorldEdit::default() });
            }
            LevelUpdate::Edit => {}
        }
        let Some(before) = &world.level else {
            return Err(EditRefused::Reload("the world is not a level".to_owned()));
        };
        let after = &change.level;
        let before_doors = before.doors.as_deref().filter(|doors| doors.closed > 0);
        let after_doors = after.doors.as_deref().filter(|doors| doors.closed > 0);
        if !Arc::ptr_eq(&before.portals, &after.portals)
            || before_doors.map(|doors| &doors.activity) != after_doors.map(|doors| &doors.activity)
        {
            return Err(EditRefused::Reload("the level's portal visibility changed".to_owned()));
        }
        let Some(stores) = &world.assets.stores else {
            return Err(EditRefused::Reload("the world was loaded without its shaders".to_owned()));
        };
        if self.decorators.is_none() && change.decorator_sets.iter().any(|&(bsp, set)| has_decorators(change, bsp, set)) {
            return Err(EditRefused::Reload("the first decorators of the level".to_owned()));
        }
        // Held to the end: the builder and the ids it gives out belong together.
        let mut models = lock(&self.models);
        let plan = self.plan(world, change, tags);
        let touched: BTreeSet<ObjectIndex> = plan.seats.iter().map(|seat| seat.object).collect();
        let mut rows: BTreeMap<ObjectIndex, Vec<u32>> = BTreeMap::new();
        for (slot, row) in world.instances.iter() {
            if let Some(object) = row.object.filter(|object| touched.contains(object)) {
                rows.entry(object).or_default().push(slot);
            }
        }
        let mut job = Job { world, change, tags, plan, rows };
        let states = self.states(&job)?;
        let added = self.sink(world);
        let base = added.base;
        let mut edit = WorldEdit { added, states, placements: change.placements.iter().map(|placed| placed.slot).collect(), ..WorldEdit::default() };
        for (seat, found) in job.plan.seats.iter().zip(&job.plan.found).filter(|(seat, _)| seat.why != Why::Made) {
            let now = &world.objects.row(seat.object).transform;
            let slots = job.rows.get(&seat.object).into_iter().flatten();
            edit.rows.extend(slots.map(|&slot| moved_row(&world.instances, slot, now, seat, Some(found))));
        }
        let mut making = Making { edit, next: base.instance };
        if job.plan.made().next().is_some() || !change.decorator_sets.is_empty() {
            let session = stores.session(tags);
            let cx = stores.build(self.game, tags, &session);
            let made = self.make_objects(&job, &mut models, &cx, &mut making).and_then(|()| self.make_decorators(&job, &cx, &mut making));
            if let Err(why) = made {
                self.keep(making.edit.added);
                return Err(why);
            }
            crate::render::render_lightmap_shadows_dx9::install_edit(&cx, &mut making.edit.added);
        }
        let Making { mut edit, next } = making;
        self.give(base, &mut edit, next);
        self.note_offsets(&job);
        let replacement = job.plan.replacement.take();
        drop(job);
        edit.objects = replacement.map(|(family, prepared)| {
            ReplacedObjects::new(after, &world.objects, family, prepared, &edit.states, tags)
        });
        Ok(edit)
    }

    fn complete(&self, world: &EditView, tags: &Tags) -> Result<Option<WorldEdit>, EditRefused> {
        let (None, Some(stores)) = (&world.level, &world.assets.stores) else { return Ok(None) };
        let objects = world.objects.objects();
        let mut models = lock(&self.models);
        let added = self.sink(world);
        let base = added.base;
        let mut edit = WorldEdit { added, ..WorldEdit::default() };
        let session = stores.session(tags);
        let cx = stores.build(self.game, tags, &session);
        let mut whole = Vec::new();
        for (object, row) in objects.iter() {
            let Some(definition) = objects.definition_of(object) else { continue };
            let order = RegionOrder::of(tags, self.game, definition, definition.variant(&row.variant));
            let mut meshes = [None, None];
            for (model, of) in models_of(objects, object).into_iter().zip(&mut meshes) {
                let Some(model) = model else { continue };
                let order = built_order(&models, tags, model, &order);
                match models.meshes(&mut edit.added, &cx, &[(model, &order, WantedParts::All)]) {
                    Ok(made) => *of = made.into_iter().next(),
                    Err(why) => match ends_edit(&why) {
                        Some(refused) => {
                            self.keep(edit.added);
                            return Err(refused);
                        }
                        None => edit.notes.push(why.to_string()),
                    },
                }
            }
            whole.push((object, meshes));
        }
        for (object, [model, far_model]) in whole {
            if model.is_some() || far_model.is_some() {
                let mut near = slots_of(&world.instances, object, model.as_deref());
                let mut far = slots_of(&world.instances, object, far_model.as_deref());
                if let Some(model) = &model {
                    complete_slots(&mut edit.added, &world.objects, object, model, &mut near);
                }
                if let Some(model) = &far_model {
                    complete_slots(&mut edit.added, &world.objects, object, model, &mut far);
                }
                edit.placed.push((object, ObjectSlots { model, near, far_model, far, ..ObjectSlots::default() }));
            }
        }
        let rows = std::mem::take(&mut edit.added.scene.instances);
        if edit.added.scene.meshes.is_empty() && rows.is_empty() {
            self.keep(edit.added);
            return Ok(None);
        }
        crate::render::render_lightmap_shadows_dx9::install_edit(&cx, &mut edit.added);
        let next = base.instance + rows.len() as u32;
        edit.rows.extend(rows.into_iter().map(|row| RowEdit::Push { row: Box::new(row), clusters: Vec::new() }));
        self.give(base, &mut edit, next);
        Ok(Some(edit))
    }

    fn moved(&self, world: &EditView, places: &[(PlacementSlot, PlacementPose)]) -> WorldEdit {
        let mut edit = WorldEdit { added: SceneSink::new(sizes_of(world)), ..WorldEdit::default() };
        let states = &*world.objects;
        let objects = states.objects();
        let mut named = Vec::with_capacity(places.len());
        for (slot, pose) in places {
            if let Some(object) = objects.of_placement(slot.0) {
                named.push((object, self.place(world, *slot, object, pose)));
                edit.placements.push(*slot);
            }
        }
        put_ancestors_first(objects, &mut named);
        let seats = carried_seats(states, &named);
        self.drop_carried_offsets(objects, &seats);

        let mut drag = lock(&self.drag);
        drag.begin(&world.instances, self.prepared.load(Ordering::Relaxed));
        let mut edits: BTreeMap<ObjectIndex, ObjectStateEdit> = BTreeMap::new();
        let mut found = vec![None; seats.len()];
        if let Some(level) = &world.level {
            drag.find(self.game, level, &self.groups(states, &seats), &mut found);
            drag.light(level, states, &seats, &mut edits);
        }
        for (seat, found) in seats.iter().zip(&found) {
            if let Some(found) = found {
                edits.entry(seat.object).or_default().cluster = Some(found.at);
            }
            let now = &states.row(seat.object).transform;
            let slots = drag.rows_of(seat.object).iter().filter_map(|(_, handle)| world.instances.resolve(*handle));
            edit.rows.extend(slots.map(|slot| moved_row(&world.instances, slot, now, seat, found.as_ref())));
        }
        edit.states = ordered_states(&named, edits);
        edit
    }
}

/// The slots of `object` that show a mesh of `model`, each with the mesh's
/// place in it.
fn slots_of(table: &InstanceTable, object: ObjectIndex, model: Option<&ModelMeshes>) -> Vec<(u32, u16)> {
    let place = |mesh: MeshId| model?.meshes.iter().position(|of| of.mesh == mesh).map(|at| at as u16);
    let own = table.iter().filter(|(_, row)| row.object == Some(object) && !row.tags.intersects(HUNG));
    own.filter_map(|(slot, row)| Some((slot, place(row.mesh)?))).collect()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::math::matrix_math::transform_point;
    use blam_tags::math::real_math::Aabb;
    use blam_tags::{StoreId, TagName};

    use super::*;
    use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
    use crate::render::render_instance::InstanceLighting;
    use crate::render::render_mesh::{MeshDesc, MeshPart};
    use crate::render::render_object_model::ModelMesh;

    fn row(mesh: u32) -> Box<Instance> {
        Box::new(Instance {
            mesh: MeshId(mesh),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Objects,
        })
    }

    fn model(meshes: &[u32]) -> Option<Arc<ModelMeshes>> {
        let key = TagKey { store: StoreId::of(Path::new("test"), None, None), group: 0, name: TagName::new("a") };
        let meshes = meshes.iter().map(|&mesh| ModelMesh { mesh: MeshId(mesh), parts: Vec::new() }).collect();
        Some(Arc::new(ModelMeshes { model: key, order: RegionOrder::default(), meshes, bounds: Aabb::EMPTY, bytes: 0 }))
    }

    /// An edit prepared for 10 meshes, 20 materials and 30 slots that meets a
    /// world with more of each: what it adds moves up, what it names of the
    /// world stays.
    #[test]
    fn a_rebase_moves_new_ids_and_leaves_old_ones() {
        let mut edit = WorldEdit { added: SceneSink::new(SceneBase { mesh: 10, material: 20, instance: 30 }), ..WorldEdit::default() };
        let parts = [19, 20].map(|material| MeshPart::new(0, 3, MaterialId(material))).to_vec();
        assert_eq!(edit.added.mesh(MeshDesc::new(position_layout(), vec![0u8; 36], vec![0u32, 1, 2], parts, Aabb::default())), MeshId(10));
        edit.rows = vec![
            RowEdit::Replace { slot: 4, row: row(9), clusters: Vec::new() },
            RowEdit::Push { row: row(10), clusters: Vec::new() },
            RowEdit::Push { row: row(3), clusters: Vec::new() },
        ];
        let slots = ObjectSlots { model: model(&[9, 10]), near: vec![(4, 0), (30, 1)], far_model: model(&[2]), far: vec![(31, 0)], ..ObjectSlots::default() };
        edit.placed = vec![(ObjectIndex(1), slots)];
        let mut decorators = DecoratorSetBuffers::empty(0, 0, 32);
        decorators.slots = 32..35;
        edit.decorators = vec![decorators];

        edit.rebase(SceneBase { mesh: 12, material: 25, instance: 100 });

        let materials: Vec<u32> = edit.added.scene.meshes[0].desc.parts.iter().map(|part| part.material.0).collect();
        assert_eq!(materials, [19, 25]);
        let meshes: Vec<u32> = edit
            .rows
            .iter()
            .filter_map(|edit| match edit {
                RowEdit::Replace { row, .. } | RowEdit::Push { row, .. } => Some(row.mesh.0),
                RowEdit::Move { .. } | RowEdit::Parts { .. } | RowEdit::Retire { .. } => None,
            })
            .collect();
        assert_eq!(meshes, [9, 12, 3]);
        assert!(matches!(edit.rows[0], RowEdit::Replace { slot: 4, .. }));
        let slots = &edit.placed[0].1;
        assert_eq!((&slots.near[..], &slots.far[..]), (&[(4, 0), (100, 1)][..], &[(101, 0)][..]));
        let named = |model: &Option<Arc<ModelMeshes>>| model.iter().flat_map(|model| &model.meshes).map(|mesh| mesh.mesh.0).collect::<Vec<_>>();
        assert_eq!((named(&slots.model), named(&slots.far_model)), (vec![9, 12], vec![2]));
        assert_eq!(edit.decorators[0].slots, 102..105);
        assert_eq!(edit.added.mesh(MeshDesc::new(position_layout(), vec![0u8; 36], vec![0u32, 1, 2], Vec::new(), Aabb::default())), MeshId(13));
    }

    /// An object that stands beside its placement (a vehicle on its wheels)
    /// keeps that offset at every pose, and the first pose gives the first
    /// transform again. One that stands on it gets the placement's own matrix.
    #[test]
    fn an_object_keeps_its_offset_from_its_placement() {
        let pose = |x: f32, yaw: f32| PlacementPose { position: [x, 2.0, 3.0], rotation: RealEulerAngles3d { yaw, pitch: 0.0, roll: 0.0 }, scale: 0.0 };
        let first = pose(5.0, 0.4);
        assert_eq!(first.offset_to(&first.matrix()), IDENTITY_TRANSFORM);
        let mut raised = first.matrix();
        raised[11] += 0.5;
        let offset = first.offset_to(&raised);
        assert!(same_place(&compose(&first.matrix(), &offset), &raised));
        let turned = compose(&pose(9.0, 1.9).matrix(), &offset);
        let origin = transform_point(&turned, [0.0; 3]);
        assert!(distance(origin, [9.0, 2.0, 3.5]) < 1e-4, "{origin:?}");
    }
}
