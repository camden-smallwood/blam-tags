//! What a ray meets of a world's objects: each object's collision model at
//! its present permutations and node matrices. Sound, light rays, particles
//! and effects ask one table ([`ObjectCollision`]).
//!
//! `collision_test_vector` with object bits tests the objects the ray
//! passes (Halo 2 halo2_tag_test 0x503440 → `sub_504E50`: an object of type
//! `t` is tested when the flags hold bit `t + 4`, its collision model's BSPs
//! at its nodes). A level's static collision holds the structure and its
//! instanced geometry only ([`crate::physics::collisions`]).
//!
//! - **Which objects.** Placed ones, the children their variants make (a
//!   vehicle's turret), and an object opened alone, while they are shown.
//!   What a unit holds, the sky and creatures of a flock are left out.
//! - **Which BSPs.** Halo 2 on: in the collision region with the name of a
//!   render region, the permutation with the name of the one drawn there,
//!   else the first, never `default` (`collision_permutation`). The games
//!   work this out when a `model` loads (Halo 2 0x6BC9F0, Halo 3
//!   0x1405B5560, ODST 0x14063A790, Reach 0x140605FA0, Halo 4 0x1406BC540,
//!   Halo 2 Anniversary 0x1406BAC30); the block `runtime regions` they put
//!   it in is empty in every file. A hidden region does not collide. Halo CE
//!   goes by number ([`crate::physics::collision_models_halo1`]).
//! - **Which models.** The same step drops a collision model whose nodes are
//!   not the render model's, or that has a region the render model has not
//!   ([`CollisionModel::fits`]): such an object is not collided with at all.
//! - **Where.** A BSP stands at its node's present matrix, so a door that
//!   moved is met where it stands.
//! - **The test.** A segment `p + t·v` (`t` in `[0, 1]`, the world) against
//!   each BSP whose world box it meets, in the BSP's space, through
//!   [`CollisionBspModel::test_vector`] with front faces and `invisible`
//!   skipped; the nearest hit, of two at one distance the later object's,
//!   its normal carried back to the world.
//!
//! Not done (named): breakable surfaces are all intact; a model's
//! `bsp_physics` and Havok shapes are not read (the BSP is what
//! `collision_test_vector` walks).

use std::cell::RefCell;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{affine_inverse, transform_point, transform_vector};
use blam_tags::math::real_math::{Aabb, cross, dot, unit_or_unchanged};
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::objects::object_definitions::{ObjectDefinition, ObjectModel};
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectKinds, ObjectOrigin, ObjectType};
use crate::objects::object_states::ObjectStates;
use crate::physics::box_bvh::BoxBvh;
use crate::physics::collision_bsp::{CollisionBspModel, CollisionError, CollisionTestFlags, read_collision_bsp};
use crate::physics::collision_models_halo1::{drawn_by_number, read_collision_model_halo1};
use crate::physics::collisions::{ObjectColliders, ObjectHit, PastFamily};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};

/// One `collision_model` tag (Halo CE: `model_collision_geometry`).
#[derive(Debug, Clone)]
pub struct CollisionModel {
    pub regions: Vec<CollisionRegion>,
    /// Every BSP once.
    pub bsps: Vec<Arc<CollisionBspModel>>,
    pub nodes: Vec<CollisionNode>,
    local_bounds: Vec<Aabb>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollisionRegion {
    pub name: String,
    /// Each permutation's name and its BSPs: `(node, index in
    /// [`CollisionModel::bsps`])`.
    pub permutations: Vec<(String, Vec<(u16, u32)>)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollisionNode {
    pub name: String,
    pub parent: Option<u16>,
    pub first_child: Option<u16>,
    pub sibling: Option<u16>,
}

impl RuntimeTag for CollisionModel {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        match cx.game() {
            Some(GameId::HaloCe) => Ok(read_collision_model_halo1(tag.root(), cx)),
            Some(
                game @ (GameId::Halo2
                | GameId::Halo2Amp
                | GameId::Halo3
                | GameId::Halo3Odst
                | GameId::HaloReach
                | GameId::Halo4
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest),
            ) => Ok(read_collision_model(tag.root(), game, cx)),
            None => Err(TagLoadError::NotUsable { file: format!("{}.collision_model", cx.key().name), why: "the kit's game is not known".into() }),
        }
    }

    fn heap_bytes(&self) -> usize {
        let regions: usize = self
            .regions
            .iter()
            .flat_map(|region| &region.permutations)
            .map(|(_, bsps)| size_of::<(String, Vec<(u16, u32)>)>() + size_of_val(bsps.as_slice()))
            .sum();
        let bsps: usize = self.bsps.iter().map(|bsp| size_of::<CollisionBspModel>() + bsp.heap_bytes()).sum();
        regions + bsps + size_of_val(self.nodes.as_slice()) + size_of_val(self.local_bounds.as_slice())
    }
}

impl CollisionModel {
    pub(super) fn assembled(
        regions: Vec<CollisionRegion>,
        bsps: Vec<Arc<CollisionBspModel>>,
        nodes: Vec<CollisionNode>,
    ) -> Self {
        let local_bounds = bsps.iter().map(|bsp| Aabb::from_points(bsp.vertices.iter().map(|point| point.to_array()))).collect();
        Self { regions, bsps, nodes, local_bounds }
    }

    /// Whether an object that draws `render` can be collided with through
    /// this model: equal node counts and all three authored links at each
    /// index, plus a render region for every collision region. The load step
    /// compares links without comparing node names (Halo 2 `0x6BC9F0`).
    pub fn fits(&self, render: &ObjectModel) -> bool {
        let same_nodes = self.nodes.len() == render.nodes.len()
            && render.node_links.len() == render.nodes.len()
            && self.nodes.iter().zip(render.nodes.iter().zip(render.node_links.iter())).all(|(own, (node, links))| {
                own.parent == node_link(node.parent)
                    && own.first_child == node_link(links.first_child)
                    && own.sibling == node_link(links.next_sibling)
            });
        same_nodes && self.regions.iter().all(|own| render.regions.iter().any(|region| region.name.eq_ignore_ascii_case(&own.name)))
    }

    /// What of the model collides while an object draws `permutations` of
    /// `render`, by name: `(node, index in [`Self::bsps`])`.
    pub(crate) fn drawn_by_name(&self, render: &ObjectModel, permutations: &[Option<u16>]) -> Vec<(u16, u32)> {
        let mut out = Vec::new();
        for (region, drawn) in render.regions.iter().zip(permutations) {
            let Some(drawn) = drawn.and_then(|number| region.permutations.get(usize::from(number))) else { continue };
            let Some(own) = self.regions.iter().find(|own| own.name.eq_ignore_ascii_case(&region.name)) else { continue };
            if let Some((_, bsps)) = own.permutations.get(collision_permutation(&own.permutations, &drawn.name)) {
                out.extend_from_slice(bsps);
            }
        }
        out
    }
}

/// Which of a collision region's permutations belongs to the drawn one: the
/// one of its name, else the first.
fn collision_permutation(permutations: &[(String, Vec<(u16, u32)>)], drawn: &str) -> usize {
    permutations.iter().position(|(name, _)| name.eq_ignore_ascii_case(drawn)).unwrap_or(0)
}

/// A BSP of the form's own tag was left out.
pub(super) fn note_left_out(cx: &BuildContext<'_>, error: &CollisionError) {
    cx.note(format!("{}: {error}", cx.key().name));
}

/// A node's fields in every game: `name` and its three links.
pub(super) fn read_nodes(root: TagStruct<'_>) -> Vec<CollisionNode> {
    let link = |node: &TagStruct<'_>, name: &str| node_link(node.read_block_index(name));
    root.elements("nodes")
        .iter()
        .map(|node| CollisionNode {
            name: node.string_id("name").to_owned(),
            parent: link(node, "parent node"),
            first_child: link(node, "first child node"),
            sibling: link(node, "next sibling node"),
        })
        .collect()
}

/// The comparison is of the stored words; only `-1` is NONE.
fn node_link(index: i16) -> Option<u16> {
    (index != -1).then_some(index as u16)
}

/// A `collision_model` from Halo 2 on: `regions[]/permutations[]/bsps[]`,
/// each a node and its BSP. A BSP that cannot be read is left out with a
/// note.
fn read_collision_model(root: TagStruct<'_>, game: GameId, cx: &BuildContext<'_>) -> CollisionModel {
    let mut bsps: Vec<Arc<CollisionBspModel>> = Vec::new();
    let mut regions = Vec::new();
    for region in root.elements("regions") {
        let mut permutations = Vec::new();
        for permutation in region.elements("permutations") {
            let mut own = Vec::new();
            for element in permutation.elements("bsps") {
                let Ok(node) = u16::try_from(element.int("node index")) else { continue };
                let Some(bsp) = element.field("bsp").and_then(|field| field.as_struct()) else { continue };
                match read_collision_bsp(bsp, game, false) {
                    Ok(model) => {
                        own.push((node, bsps.len() as u32));
                        bsps.push(Arc::new(model));
                    }
                    Err(error) => note_left_out(cx, &error),
                }
            }
            permutations.push((permutation.string_id("name").to_owned(), own));
        }
        regions.push(CollisionRegion { name: region.string_id("name").to_owned(), permutations });
    }
    CollisionModel::assembled(regions, bsps, read_nodes(root))
}

/// One collision BSP of one object, placed.
#[derive(Debug)]
struct PlacedBsp {
    bsp: Arc<CollisionBspModel>,
    to_world: [f32; 12],
    from_world: [f32; 12],
    /// In the world.
    bounds: Aabb,
}

#[derive(Debug, Clone)]
struct PlacedObject {
    object: ObjectIndex,
    kind: ObjectType,
    /// From its parent up; empty for a root.
    ancestors: Box<[ObjectIndex]>,
    /// [`KnownDefinition::fixed`].
    fixed: bool,
    /// Of all of `bsps`.
    bounds: Aabb,
    bsps: Arc<[PlacedBsp]>,
}

/// A definition of the world and what of it collides.
#[derive(Debug)]
struct KnownDefinition {
    definition: Arc<ObjectDefinition>,
    /// `None`: it names no collision model, or one that does not fit.
    collision: Option<Arc<CollisionModel>>,
    /// [`has_fixed_body`].
    fixed: bool,
}

/// The collision of a world's objects at their places and permutations
/// (module doc). One type for a level and for an object opened alone.
#[derive(Debug)]
pub struct ObjectCollision {
    /// In the order of the world's definitions; `None` for one that no
    /// object here uses.
    known: Arc<[Option<KnownDefinition>]>,
    /// Ascending by object; only objects with a BSP.
    placed: Vec<PlacedObject>,
    /// Over `placed`.
    bvh: BoxBvh,
}

/// How far a ray may pass an object's box and still be tested against the
/// object: room for rounding, a wall's box may have no thickness.
const BOX_PADDING: f32 = 1e-3;

impl ObjectCollision {
    /// `objects` as `states` has them now. A collision model that cannot be
    /// read or does not fit is left out with a note.
    pub fn new(objects: &LevelObjects, states: &ObjectStates, tags: &Tags) -> Self {
        let mut used = vec![false; objects.definitions.len()];
        for (_, object) in objects.iter() {
            if collides(object.origin)
                && let Some(used) = object.definition.and_then(|definition| used.get_mut(definition as usize))
            {
                *used = true;
            }
        }
        // Only a jetwash asks which are fixed: a world without one reads no
        // physics model for it.
        let washes = objects.definitions.iter().any(|definition| !definition.jetwash.is_empty());
        let known: Arc<[Option<KnownDefinition>]> = objects
            .definitions
            .iter()
            .zip(used)
            .map(|(definition, used)| {
                used.then(|| {
                    let collision = collision_of(definition, tags);
                    let fixed = washes && collision.is_some() && has_fixed_body(definition, tags);
                    KnownDefinition { definition: Arc::clone(definition), collision, fixed }
                })
            })
            .collect();
        let placed = objects.iter().filter_map(|(object, _)| place(objects, states, &known, object)).collect();
        Self::of(known, placed)
    }

    /// Another table with these objects changed: moved, posed, hidden, drawn
    /// with other permutations or added. Everything else is shared. An
    /// object of a definition that no object of this table's world had is
    /// not in it: its collision model would have to be read, which is what
    /// [`Self::new`] is for.
    pub fn with_changed(&self, states: &ObjectStates, changed: &[ObjectIndex]) -> Self {
        let mut placed = self.placed.clone();
        for &object in changed {
            let now = place(states.objects(), states, &self.known, object);
            match (placed.binary_search_by_key(&object, |placed| placed.object), now) {
                (Ok(at), Some(now)) => placed[at] = now,
                (Ok(at), None) => {
                    placed.remove(at);
                }
                (Err(at), Some(now)) => placed.insert(at, now),
                (Err(_), None) => {}
            }
        }
        Self::of(Arc::clone(&self.known), placed)
    }

    fn of(known: Arc<[Option<KnownDefinition>]>, placed: Vec<PlacedObject>) -> Self {
        let boxes: Vec<Aabb> = placed.iter().map(|object| object.bounds).collect();
        Self { known, placed, bvh: BoxBvh::build(&boxes) }
    }
}

/// Whether an object of this origin is one a ray meets.
fn collides(origin: ObjectOrigin) -> bool {
    match origin {
        ObjectOrigin::Placed { .. } | ObjectOrigin::VariantChild { .. } | ObjectOrigin::Opened => true,
        ObjectOrigin::Held { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made => false,
    }
}

/// The collision model of a definition, if objects of it collide.
fn collision_of(definition: &ObjectDefinition, tags: &Tags) -> Option<Arc<CollisionModel>> {
    let reference = definition.collision.as_ref()?;
    let collision = tags.noted(tags.runtime::<CollisionModel>(reference, &()))?;
    // Halo CE compares nothing, and collides without a render model too.
    if definition.game == GameId::HaloCe {
        return Some(collision);
    }
    let render = definition.model.as_deref()?;
    if !collision.fits(render) {
        tags.note(format!("{}: its nodes or regions are not those of {}, so nothing collides with it", reference.path, render.render_model.path));
        return None;
    }
    Some(collision)
}

/// Whether physics holds an object of `definition` still. Halo 4 and Halo 2
/// Anniversary put such a body in the layer of the structure (Halo 4 Sapien
/// 0x1405BA220, motion type 5), which a ray of the particles' layer meets; any
/// other body has a layer of its object's type (0x1405D4300), and it does not.
/// `collision group override`s are not read, nor which permutation a body is
/// of; an object out of the active clusters, which the games hold still too,
/// counts as active.
fn has_fixed_body(definition: &ObjectDefinition, tags: &Tags) -> bool {
    match definition.game {
        GameId::Halo4 | GameId::Halo2Amp => {}
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return false,
    }
    let Some(physics) = definition.physics.as_ref().and_then(|physics| tags.noted(tags.tag(physics))) else { return false };
    physics.root().elements("rigid bodies").iter().any(|body| body.option("motion type") == "fixed")
}

/// `object` as it stands now, or `None` when a ray meets nothing of it.
fn place(objects: &LevelObjects, states: &ObjectStates, known: &[Option<KnownDefinition>], object: ObjectIndex) -> Option<PlacedObject> {
    let entry = objects.get(object)?;
    if !collides(entry.origin) || object.at() >= states.len() {
        return None;
    }
    let row = states.row(object);
    if !row.shown {
        return None;
    }
    let definition = objects.definition_of(object)?;
    // Its place in the list first: the lists differ only after an edit.
    let is_it = |known: &&KnownDefinition| Arc::ptr_eq(&known.definition, definition);
    let at_its_place = known.get(entry.definition? as usize).and_then(Option::as_ref).filter(is_it);
    let known = at_its_place.or_else(|| known.iter().flatten().find(is_it))?;
    let collision = known.collision.as_ref()?;

    let render = definition.model.as_deref();
    let drawn = match definition.game {
        GameId::HaloCe => drawn_by_number(collision, &row.permutations),
        GameId::Halo2 | GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach
        | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => collision.drawn_by_name(render?, &row.permutations),
    };
    // An object without a render model has its own place and no other node.
    let nodes = render.map_or(1, |render| render.nodes.len());
    let bsps: Arc<[PlacedBsp]> = drawn
        .into_iter()
        .filter(|(node, _)| usize::from(*node) < nodes)
        .filter_map(|(node, bsp_index)| {
            let bsp = collision.bsps.get(bsp_index as usize)?;
            let to_world = if render.is_some() { states.node_world(object, node) } else { row.transform };
            // A clip can hide a node by giving it zero scale; it has no
            // inverse space for a ray to enter.
            let [ax, ay, az, bx, by, bz, cx, cy, cz, _, _, _] = to_world;
            let determinant = dot([ax, ay, az], cross([bx, by, bz], [cx, cy, cz]));
            if !determinant.is_finite() || determinant.abs() < 1e-20 {
                return None;
            }
            let bounds = collision.local_bounds.get(bsp_index as usize)?.transformed(&to_world);
            (!bounds.is_empty()).then(|| PlacedBsp { bsp: Arc::clone(bsp), to_world, from_world: affine_inverse(&to_world), bounds })
        })
        .collect();
    let bounds = bsps.iter().fold(Aabb::EMPTY, |all, bsp| all.union(bsp.bounds));
    (!bsps.is_empty()).then(|| PlacedObject { object, kind: entry.kind, ancestors: objects.ancestors(object).collect(), fixed: known.fixed, bounds, bsps })
}

impl ObjectColliders for ObjectCollision {
    fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<ObjectIndex>) -> Option<ObjectHit> {
        if kinds.is_empty() {
            return None;
        }
        self.nearest(p, v, |placed| kinds.contains(placed.kind) && Some(placed.object) != ignore)
    }

    fn test_vector_past(&self, p: [f32; 3], v: [f32; 3], PastFamily { kinds, head, fixed_only }: PastFamily) -> Option<ObjectHit> {
        self.nearest(p, v, |placed| {
            kinds.contains(placed.kind) && (placed.fixed || !fixed_only) && placed.object != head && !placed.ancestors.contains(&head)
        })
    }
}

impl ObjectCollision {
    /// The nearest hit on the objects that count.
    fn nearest(&self, p: [f32; 3], v: [f32; 3], counts: impl Fn(&PlacedObject) -> bool) -> Option<ObjectHit> {
        if self.placed.is_empty() {
            return None;
        }
        thread_local! {
            static NEAR: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        }
        NEAR.with_borrow_mut(|near| {
            self.bvh.segment(p, v, BOX_PADDING, near);
            let mut best: Option<ObjectHit> = None;
            // The BSP walk uses an exclusive limit. Visit the later object
            // first so clipping subsequent casts to its hit preserves ties.
            for placed in near.iter().rev().filter_map(|&at| self.placed.get(at as usize)) {
                if counts(placed) {
                    best = placed.test_vector(p, v, best);
                }
            }
            best
        })
    }
}

impl PlacedObject {
    /// Replace `best` only with a nearer hit from this object.
    fn test_vector(&self, p: [f32; 3], v: [f32; 3], mut best: Option<ObjectHit>) -> Option<ObjectHit> {
        let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
        for placed in self.bsps.iter() {
            let outside = (0..3).any(|k| {
                let end = p[k] + v[k];
                p[k].max(end) < placed.bounds.min[k] - BOX_PADDING || p[k].min(end) > placed.bounds.max[k] + BOX_PADDING
            });
            if outside {
                continue;
            }
            let start = transform_point(&placed.from_world, p);
            let along = transform_vector(&placed.from_world, v);
            let reach = best.map_or(1.0, |best| best.t);
            let hit = placed.bsp.test_vector(
                RealPoint3d { x: start[0], y: start[1], z: start[2] },
                RealVector3d { i: along[0], j: along[1], k: along[2] },
                reach,
                flags,
            );
            let Some(hit) = hit.filter(|hit| hit.t < reach) else { continue };
            let normal = placed.bsp.hit_normal(&hit);
            best = Some(ObjectHit {
                t: hit.t,
                point: transform_point(&placed.to_world, [hit.point.x, hit.point.y, hit.point.z]),
                normal: unit_or_unchanged(transform_vector(&placed.to_world, [normal.i, normal.j, normal.k])),
                object: self.object,
            });
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::render_model_markers::RenderModelPreviewNode;
    use crate::objects::object_definitions::{ModelNodeLinks, ModelPermutation, ModelRegion};
    use crate::physics::collision_bsp::tests::floor;

    /// The kinds hold their types' bits (control: a vehicle is no scenery).
    #[test]
    fn kinds_hold_their_types() {
        let static_things = ObjectKinds::SCENERY.union(ObjectKinds::CRATES);
        assert!(static_things.contains(ObjectType::Scenery) && static_things.contains(ObjectType::Crate));
        assert!(!static_things.contains(ObjectType::Vehicle));
        assert!(ObjectKinds::NONE.is_empty());
    }

    fn node(parent: i16) -> RenderModelPreviewNode {
        RenderModelPreviewNode {
            name: String::new(),
            parent,
            bind_rotation: [0.0, 0.0, 0.0, 1.0],
            bind_translation: [0.0; 3],
            inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        }
    }

    fn render(regions: &[(&str, &[&str])], parents: &[i16]) -> ObjectModel {
        let permutation = |name: &&str| ModelPermutation { name: (*name).to_owned(), sections: Vec::new() };
        ObjectModel {
            regions: regions.iter().map(|(name, permutations)| ModelRegion { name: (*name).to_owned(), permutations: permutations.iter().map(permutation).collect() }).collect(),
            nodes: parents.iter().map(|&parent| node(parent)).collect(),
            node_links: parents.iter().map(|_| ModelNodeLinks { first_child: -1, next_sibling: -1 }).collect(),
            ..ObjectModel::default()
        }
    }

    /// Two regions; each permutation has one BSP, numbered through.
    fn collision() -> CollisionModel {
        let link = |parent| CollisionNode { name: String::new(), parent, first_child: None, sibling: None };
        let one = |name: &str, node: u16, bsp: u32| (name.to_owned(), vec![(node, bsp)]);
        CollisionModel::assembled(
            vec![
                CollisionRegion { name: "Hull".to_owned(), permutations: vec![one("minor", 0, 0), one("default", 0, 1), one("major", 1, 2)] },
                CollisionRegion { name: "turret".to_owned(), permutations: vec![one("default", 1, 3)] },
            ],
            (0..4).map(|_| Arc::new(floor())).collect(),
            vec![link(None), link(Some(0))],
        )
    }

    /// The drawn permutation's name chooses, whatever its number and letter
    /// case; a name the collision region has not takes the first one, though
    /// a `default` stands beside it; a hidden region and one without a
    /// collision region give nothing.
    #[test]
    fn the_drawn_permutations_name_chooses_the_bsp() {
        let model = render(&[("glass", &["default"]), ("hull", &["major", "MINOR", "burnt"]), ("turret", &["default"])], &[-1, 0]);
        let drawn = |permutations: &[Option<u16>]| collision().drawn_by_name(&model, permutations);
        assert_eq!(drawn(&[Some(0), Some(0), Some(0)]), [(1, 2), (1, 3)]);
        assert_eq!(drawn(&[Some(0), Some(1), None]), [(0, 0)]);
        assert_eq!(drawn(&[None, Some(2), None]), [(0, 0)], "the first, not `default`");
        assert!(drawn(&[Some(0), None, None]).is_empty());
    }

    /// Other nodes, or a collision region the render model has not, and the
    /// whole model does not collide. A render region more is no matter.
    #[test]
    fn a_collision_model_has_to_fit_its_render_model() {
        let regions: &[(&str, &[&str])] = &[("hull", &["default"]), ("turret", &["default"]), ("glass", &["default"])];
        assert!(collision().fits(&render(regions, &[-1, 0])));
        assert!(!collision().fits(&render(regions, &[-1, 0, 0])), "a node more");
        assert!(!collision().fits(&render(regions, &[-1, -1])), "another parent");
        assert!(!collision().fits(&render(&regions[..1], &[-1, 0])), "no region `turret`");
    }

    #[test]
    fn collision_compares_authored_links_but_ignores_node_names() {
        let collision = CollisionModel::assembled(Vec::new(), Vec::new(), vec![
            CollisionNode { name: "root".into(), parent: None, first_child: Some(1), sibling: None },
            CollisionNode { name: "left".into(), parent: Some(0), first_child: None, sibling: Some(2) },
            CollisionNode { name: "right".into(), parent: Some(0), first_child: None, sibling: None },
        ]);
        let mut render = render(&[], &[-1, 0, 0]);
        render.node_links = Arc::from([
            ModelNodeLinks { first_child: 1, next_sibling: -1 },
            ModelNodeLinks { first_child: -1, next_sibling: 2 },
            ModelNodeLinks { first_child: -1, next_sibling: -1 },
        ]);
        assert!(collision.fits(&render), "render node names are empty");
        let mut wrong_child = render.clone();
        Arc::make_mut(&mut wrong_child.node_links)[0].first_child = 2;
        assert!(!collision.fits(&wrong_child), "same parents, different first child");
        Arc::make_mut(&mut render.node_links)[1].next_sibling = -1;
        assert!(!collision.fits(&render), "same parents, different sibling");
    }

    /// Two floors at one height under different objects: the later object is
    /// met, unless the ray passes through it or asks for another kind. A
    /// floor below is met only where the upper two are not.
    #[test]
    fn of_two_objects_at_one_distance_the_later_is_met() {
        let placed = |object: u32, kind: ObjectType, at: [f32; 3]| {
            let to_world = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, at[0], at[1], at[2]];
            let bsp = Arc::new(floor());
            let bounds = Aabb::from_points(bsp.vertices.iter().map(|v| transform_point(&to_world, [v.x, v.y, v.z])));
            let bsps = [PlacedBsp { bsp, to_world, from_world: affine_inverse(&to_world), bounds }].into();
            PlacedObject { object: ObjectIndex(object), kind, ancestors: Box::default(), fixed: false, bounds, bsps }
        };
        let table = ObjectCollision::of(
            [].into(),
            vec![placed(1, ObjectType::Scenery, [0.0, 0.0, -1.0]), placed(4, ObjectType::Scenery, [0.0; 3]), placed(9, ObjectType::Machine, [0.0; 3])],
        );
        let both = ObjectKinds::SCENERY.union(ObjectKinds::of(ObjectType::Machine));
        let down = |kinds: ObjectKinds, ignore: Option<u32>| {
            table.test_vector_ignoring([0.5, 0.5, 2.0], [0.0, 0.0, -4.0], kinds, ignore.map(ObjectIndex)).map(|hit| (hit.object.0, hit.t))
        };
        assert_eq!(down(both, None), Some((9, 0.5)));
        assert_eq!(down(both, Some(9)), Some((4, 0.5)));
        assert_eq!(down(ObjectKinds::SCENERY, Some(4)), Some((1, 0.75)));
        assert_eq!(down(ObjectKinds::VEHICLES, None), None);
        assert_eq!(table.test_vector([0.5, 0.5, -2.0], [0.0, 0.0, 4.0], both), None, "from below: their backs");
    }

    /// A cast past a family meets neither its head nor what hangs on it at any
    /// depth, and where only fixed objects count, no other.
    #[test]
    fn a_cast_past_a_family_meets_none_of_it() {
        let placed = |object: u32, height: f32, ancestors: &[u32], fixed: bool| {
            let to_world = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, height];
            let bsp = Arc::new(floor());
            let bounds = Aabb::from_points(bsp.vertices.iter().map(|v| transform_point(&to_world, [v.x, v.y, v.z])));
            let bsps = [PlacedBsp { bsp, to_world, from_world: affine_inverse(&to_world), bounds }].into();
            let ancestors = ancestors.iter().copied().map(ObjectIndex).collect();
            PlacedObject { object: ObjectIndex(object), kind: ObjectType::Crate, ancestors, fixed, bounds, bsps }
        };
        let table = ObjectCollision::of(
            [].into(),
            vec![placed(1, 1.0, &[], false), placed(2, 0.5, &[1], true), placed(3, 0.0, &[2, 1], false), placed(4, -0.5, &[], false), placed(5, -1.0, &[], true)],
        );
        let down = |head: u32, fixed_only: bool| {
            let past = PastFamily { kinds: ObjectKinds::CRATES, head: ObjectIndex(head), fixed_only };
            table.test_vector_past([0.5, 0.5, 2.0], [0.0, 0.0, -4.0], past).map(|hit| hit.object.0)
        };
        assert_eq!(down(1, false), Some(4), "past its child and its child's child");
        assert_eq!(down(2, false), Some(1), "its parent is no part of its family");
        assert_eq!(down(1, true), Some(5));
        assert_eq!(down(4, true), Some(2));
        let alone = table.test_vector_ignoring([0.5, 0.5, 2.0], [0.0, 0.0, -4.0], ObjectKinds::CRATES, Some(ObjectIndex(1)));
        assert_eq!(alone.map(|hit| hit.object.0), Some(2), "control: other casts ignore one object");
    }

    /// With `BLAM_TEST_H2EK`: 03a's crates placed at load stand in the table,
    /// and a segment dropped onto one from two units above its origin meets
    /// it, between the start and the origin, facing up-ish. One that is
    /// hidden is not met. Controls: the same segment asking for vehicles only
    /// meets another object or nothing, and a segment beside every object
    /// (far above the level) meets nothing.
    #[test]
    fn halo2_crates_meet_a_dropped_segment() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_placement::CreationOptions;
        use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let scenario = "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa";
        if !tags.exists((b"scnr", scenario)) {
            return;
        }
        let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
        let level = LoadedLevel::load(&tags, &inputs).expect("03a loads");
        let mut states = ObjectStates::new(Arc::clone(&level.objects), &ObjectClips::new(&tags));
        let collision = ObjectCollision::new(&level.objects, &states, &tags);
        println!("03a: {} objects collide; notes {:?}", collision.placed.len(), tags.report().notes().iter().take(5).collect::<Vec<_>>());
        let crates: Vec<ObjectIndex> = level
            .objects
            .iter()
            .filter(|(_, object)| object.kind == ObjectType::Crate && matches!(object.origin, ObjectOrigin::Placed { .. }))
            .map(|(index, _)| index)
            .collect();
        assert!(!crates.is_empty(), "03a places crates at load");
        let drop_onto = |collision: &ObjectCollision, states: &ObjectStates, index: ObjectIndex, kinds: ObjectKinds| {
            let at = &states.row(index).transform[9..];
            let start = [at[0], at[1], at[2] + 2.0];
            collision.test_vector(start, [0.0, 0.0, -2.5], kinds).map(|hit| (hit, start))
        };
        let mut met = Vec::new();
        for &index in &crates {
            if let Some((hit, start)) = drop_onto(&collision, &states, index, ObjectKinds::CRATES) {
                assert!(hit.point[2] < start[2] && hit.point[2] > start[2] - 2.6, "{hit:?} from {start:?}");
                assert!(hit.normal[2] > 0.0, "the top faces up: {hit:?}");
                let vehicle = drop_onto(&collision, &states, index, ObjectKinds::VEHICLES);
                assert!(vehicle.is_none_or(|(v, _)| v.object != hit.object), "control: not a vehicle");
                met.push((index, hit.object));
            }
        }
        println!("{} of {} crates met from above", met.len(), crates.len());
        assert!(met.len() * 2 >= crates.len(), "most crates are met from above ({} of {})", met.len(), crates.len());
        assert!(collision.test_vector([0.0, 0.0, 5000.0], [1.0, 0.0, 0.0], ObjectKinds(u32::MAX)).is_none(), "control: nothing far above");

        let (over, hidden) = met[0];
        let at = states.row(over).transform;
        let start = [at[9], at[10], at[11] + 2.0];
        let step = [0.0, 0.0, -2.5];
        let mut moved = states.row(hidden).transform;
        moved[11] += 1000.0;
        states.set_transform(hidden, moved);
        let relocated = collision.with_changed(&states, &[hidden]);
        assert!(relocated.test_vector(start, step, ObjectKinds::CRATES).is_none_or(|hit| hit.object != hidden));
        let above_moved = [start[0], start[1], start[2] + 1000.0];
        assert_eq!(
            relocated.test_vector(above_moved, step, ObjectKinds::CRATES).map(|hit| hit.object),
            Some(hidden),
        );

        states.set_shown(hidden, false);
        let without = relocated.with_changed(&states, &[hidden]);
        assert_eq!(without.placed.len() + 1, collision.placed.len());
        assert!(without.test_vector(above_moved, step, ObjectKinds::CRATES).is_none_or(|hit| hit.object != hidden));
    }
}
