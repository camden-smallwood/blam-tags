//! The level's collision: every active BSP's structure and instances, and the
//! queries the other level readers use through [`LeafLocator`] and
//! [`BspPointQuery`] (Ares `physics/collisions.cpp`).
//!
//! A BSP's collision is read once, as a part of the BSP's runtime form, and
//! shared: a level's table names the BSPs it holds, and sound, effects and
//! light rays hold the same `Arc`s.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::math::real_math::{cross, dot, minus as sub, plus_scaled};
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};
use blam_tags::{Reads, TagStruct, Want};

use crate::geometry::geometry_sampling::CollisionMaterialInfo;
use crate::objects::object_placement::{ObjectIndex, ObjectKinds};
use crate::physics::collision_bsp::{
    BspHit, CollisionBspModel, CollisionMaterialState, CollisionMaterialStates, CollisionSurface, CollisionTestFlags, columns,
};
use crate::physics::collision_instanced_geometry::{InstanceHit, InstancedGeometry};
use crate::physics::havok_environment_halo4::{HavokCompound, HavokGroupFilter, HavokHit, QsTransform};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_parts::StructurePartContext;
use crate::structures::structure_prefabs_halo4::{PrefabReferenceOutcome, StructurePrefabMerge};
use crate::structures::structure_seams::SeamMap;
use crate::tag_files::Tags;

/// Finds the cluster holding a point.
pub trait LeafLocator {
    /// The cluster of the active BSPs holding `p`, or `None` outside them.
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference>;
}

/// Finds the BSPs at a point or touching a sphere, for object placement.
pub trait BspPointQuery {
    /// The active BSPs a sphere at `c` of radius `r` touches.
    fn bsps_touching_sphere(&self, active: BspMask, c: RealPoint3d, r: f32) -> BspMask;

    /// The active BSP holding `p`.
    fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<BspIndex>;
}

/// A leaf with no cluster in [`BspCollision::leaf_clusters`].
pub const NO_CLUSTER: u16 = u16::MAX;

/// One BSP's collision: its structure, leaf to cluster, and its instances.
/// Which of a level's BSPs it is stands in [`LevelCollision::bsps`]. Cheap to
/// clone.
#[derive(Debug, Clone, Default)]
pub struct BspCollision {
    pub structure: Arc<CollisionBspModel>,
    /// Per collision leaf, the structure BSP `leaves[leaf].cluster`
    /// ([`NO_CLUSTER`] for none). The structure and collision leaves are one
    /// block apiece with the same count (5-ce §A.1, 5-h2 §A1).
    pub leaf_clusters: Arc<[u16]>,
    pub instances: InstancedGeometry,
    /// Which of the structure's materials the level has
    /// ([`LevelCollision::connect_seams`]); all, as read from the tag.
    pub materials: CollisionMaterialStates,
}

impl BspCollision {
    /// Everything a level's queries need from one structure BSP tag: its
    /// collision, its `leaves` block's clusters, and its instances. Opens no
    /// other tag. A BSP without collision gives an empty value; a broken one
    /// too, with a note.
    pub fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) -> Self {
        if !CollisionBspModel::structure_bsp_has_one(*root, cx.game) {
            return Self::default();
        }
        let structure = match CollisionBspModel::from_structure_bsp(*root, cx.game) {
            Ok(structure) => structure,
            Err(error) => {
                cx.notes.note(error.to_string());
                return Self::default();
            }
        };
        let instances = InstancedGeometry::from_structure_bsp(*root, cx.game);
        // The level names a broken Havok shape itself, with its BSP.
        for (definition, error) in &instances.unreadable {
            cx.notes.note(format!("instance definition {definition}: {error}"));
        }
        BspCollision {
            structure: Arc::new(structure),
            leaf_clusters: structure_leaf_clusters(*root).into(),
            instances,
            materials: CollisionMaterialStates::default(),
        }
    }

    /// The structure's first hit (its instances are not asked), through the
    /// seams the level has open: `collision_test_vector`'s structure part,
    /// which gives the BSP's walk the table of its materials (Halo 3 Sapien
    /// `0x1403F4680`, ODST `0x140454420`, Reach `0x140454BA0` and
    /// `0x1404531C0`).
    pub fn structure_test_vector(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<BspHit> {
        self.structure.test_vector_with_materials(p, v, max_t, f, &self.materials)
    }

    /// The same with the shapes of the prefabs merged into the BSP (Halo 4,
    /// Halo 2 Anniversary); everything else is shared. A prefab whose BSP
    /// cannot be read is left out with a note.
    pub fn with_prefab_havok(&self, merge: &StructurePrefabMerge, tags: &Tags) -> Self {
        let mut out = self.clone();
        halo4_add_prefab_havok(&mut out.instances, merge, tags);
        out
    }

    /// The heap bytes, for the budget of the BSP's form.
    pub fn heap_bytes(&self) -> usize {
        self.structure.heap_bytes() + std::mem::size_of_val(&*self.leaf_clusters) + self.instances.heap_bytes()
    }

    /// The cluster of a collision leaf.
    pub fn cluster_of_leaf(&self, leaf: u32) -> Option<u16> {
        self.leaf_clusters.get(leaf as usize).copied().filter(|&c| c != NO_CLUSTER)
    }
}

/// Each merged prefab reference's Havok shapes placed among `instances`' own
/// (`PrefabBuilder::AddExternalReferencesToBSP` → `AddHavokDataToBSP` /
/// `AddHavokInstanceToBSP`, Sapien M `0x14057E470` → `0x14057FAE0` /
/// `0x1405806B0`): skipped when the reference's `instance flags Mask` and
/// `override flags` both set `render only` (bit 1, M `0x14057F214`); placed
/// by the reference's composed matrix with `userData` the level's instance
/// count before its instances were appended (M `0x14057F347`, `+0x274`).
/// The shapes are those of each prefab BSP's own form.
fn halo4_add_prefab_havok(instances: &mut InstancedGeometry, merge: &StructurePrefabMerge, tags: &Tags) {
    let mut prefabs: Vec<Arc<[HavokCompound]>> = Vec::new();
    let mut placements: Vec<(usize, QsTransform, u32)> = Vec::new();
    // Per prefab BSP of the merge: its place in `prefabs`, or none.
    let mut places: HashMap<u16, Option<usize>> = HashMap::new();
    for reference in &merge.references {
        let PrefabReferenceOutcome::Merged { prefab_bsp, first_instance, .. } = reference.outcome else { continue };
        if reference.flags_mask & 2 != 0 && reference.override_flags & 2 != 0 {
            continue;
        }
        let place = *places.entry(prefab_bsp).or_insert_with(|| {
            let prefab = merge.prefab_bsps.get(usize::from(prefab_bsp))?;
            let shapes = &prefab.form.parts.collision.instances;
            if let Some(error) = &shapes.havok_error {
                tags.note(format!("{}: {error}", prefab.bsp.path));
            }
            prefabs.push(Arc::clone(&shapes.havok.compounds));
            Some(prefabs.len() - 1)
        });
        let Some(place) = place else { continue };
        let m = &reference.transform;
        let transform = QsTransform::from_matrix(
            m.scale,
            [m.forward.i, m.forward.j, m.forward.k],
            [m.left.i, m.left.j, m.left.k],
            [m.up.i, m.up.j, m.up.k],
            [m.position.x, m.position.y, m.position.z],
        );
        placements.push((place, transform, first_instance));
    }
    instances.havok = instances.havok.with_prefabs(prefabs, &placements);
}

struct LeafFields;
impl Reads for LeafFields {
    const FIELDS: &'static [Want] = &[Want::new("cluster")];
}

/// A structure BSP's `leaves[].cluster`, read at the field's width and
/// unsigned (Halo 3 onward store a byte; CE and Halo 2 a word, where `-1`
/// is none).
pub fn structure_leaf_clusters(root: TagStruct<'_>) -> Vec<u16> {
    let Some(leaves) = root.field("leaves").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let [cluster] = columns::<LeafFields, 1>(&leaves);
    let Some(cluster) = cluster else {
        return vec![NO_CLUSTER; leaves.len()];
    };
    (0..leaves.len())
        .map(|leaf| {
            let value = cluster.int(leaf);
            // A byte has no value for none: 255 is a cluster.
            if cluster.bytes(leaf).len() == 1 { u16::from(value as u8) } else { u16::try_from(value).unwrap_or(NO_CLUSTER) }
        })
        .collect()
}

/// Per BSP: its collision model, leaf to cluster, and its instances
/// (transform, definition model).
#[derive(Debug, Clone, Default)]
pub struct LevelCollision {
    /// Ascending by index.
    pub bsps: Vec<(BspIndex, Arc<BspCollision>)>,
    /// Halo 4: the world's Havok group filter (from the globals'
    /// `havok collision filter`), which a ray's layer is tested against.
    pub havok_filter: Option<HavokGroupFilter>,
}

/// Where a segment met a placed object ([`ObjectColliders`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectHit {
    /// Along the segment: `point = p + t·v`.
    pub t: f32,
    pub point: [f32; 3],
    /// The surface's normal in the world, facing the segment.
    pub normal: [f32; 3],
    pub object: ObjectIndex,
}

/// The level's placed objects as `collision_test_vector` meets them when its
/// flags hold object bits (Halo 2 halo2_tag_test 0x503440; Halo 3
/// `geometry_test_vector`, halo3.dll 0x1802289E4): each object's collision
/// model at its nodes. [`LevelCollision`] holds the structure and its
/// instances only; the objects are in
/// [`ObjectCollision`](crate::physics::collision_models::ObjectCollision).
pub trait ObjectColliders: Send + Sync + std::fmt::Debug {
    /// The nearest hit of `p + t·v` (`t` in `[0, 1]`, the world) on objects
    /// of `kinds`.
    fn test_vector(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds) -> Option<ObjectHit> {
        self.test_vector_ignoring(p, v, kinds, None)
    }

    /// [`Self::test_vector`] passing through object `ignore`
    /// (`collision_test_vector`'s ignored object).
    fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<ObjectIndex>) -> Option<ObjectHit>;

    /// [`Self::test_vector`] passing through a whole family. A table that
    /// knows no parents passes through its head alone.
    fn test_vector_past(&self, p: [f32; 3], v: [f32; 3], past: PastFamily) -> Option<ObjectHit> {
        self.test_vector_ignoring(p, v, past.kinds, Some(past.head))
    }
}

/// What a cast that passes through an object and all that hangs on it meets.
#[derive(Debug, Clone, Copy)]
pub struct PastFamily {
    pub kinds: ObjectKinds,
    /// It and everything whose parent chain reaches it are passed through.
    pub head: ObjectIndex,
    /// Halo 4 and Halo 2 Anniversary: only objects with a fixed rigid body.
    pub fixed_only: bool,
}

/// Where a vector hit the level.
#[derive(Debug, Clone, Copy)]
pub struct LevelHit {
    pub bsp: BspIndex,
    pub instance: Option<u16>,
    pub surface: u32,
    pub t: f32,
    pub point: RealPoint3d,
    pub normal: RealVector3d,
    /// Halo 4: the Havok hit (its render triangles through
    /// [`crate::physics::havok_environment_halo4::HavokEnvironment::render_triangles`]).
    pub havok: Option<HavokHit>,
}

impl LevelHit {
    fn of_structure(index: BspIndex, bsp: &BspCollision, hit: &BspHit) -> Self {
        Self { bsp: index, instance: None, surface: hit.surface, t: hit.t, point: hit.point, normal: bsp.structure.hit_normal(hit), havok: None }
    }

    fn of_instance(index: BspIndex, hit: &InstanceHit) -> Self {
        Self { bsp: index, instance: Some(hit.instance), surface: hit.local.surface, t: hit.local.t, point: hit.point, normal: hit.normal, havok: None }
    }
}

impl LevelCollision {
    pub fn new() -> Self {
        LevelCollision::default()
    }

    /// Add BSP `index`, keeping them in index order (a BSP added twice
    /// replaces the first).
    pub fn insert(&mut self, index: BspIndex, bsp: Arc<BspCollision>) {
        match self.bsps.binary_search_by_key(&index, |(index, _)| *index) {
            Ok(i) => self.bsps[i].1 = bsp,
            Err(i) => self.bsps.insert(i, (index, bsp)),
        }
    }

    /// BSP `index`, if loaded.
    pub fn bsp(&self, index: BspIndex) -> Option<&Arc<BspCollision>> {
        self.bsps.binary_search_by_key(&index, |(index, _)| *index).ok().map(|i| &self.bsps[i].1)
    }

    /// Sets which materials of BSP `index` the level has, from its active
    /// BSPs' `seams` and the BSP's own `collision materials`. A material on a
    /// seam whose two BSPs are active is absent, and from Reach on (the only
    /// layouts with the flag) also one marked `is seam` on no seam (Halo 3
    /// Sapien `0x140617AF0`, ODST `0x14069F520`, Reach `0x1405D4CF0`, Halo 4
    /// `0x14082D6A0`). To be called for every BSP of the level each time its
    /// BSPs change: a BSP taken over from another level brings that level's.
    /// The BSP is copied only where the answer is new.
    pub fn connect_seams(&mut self, index: BspIndex, materials: &[CollisionMaterialInfo], seams: &SeamMap) {
        let Ok(at) = self.bsps.binary_search_by_key(&index, |(index, _)| *index) else { return };
        let states = CollisionMaterialStates::new(materials.iter().map(|material| match material.seam_mapping {
            Some(seam) if seams.is_connected(usize::from(seam)) => CollisionMaterialState::ConnectedSeam,
            None if material.is_seam => CollisionMaterialState::UnmappedSeam,
            Some(_) | None => CollisionMaterialState::Present,
        }));
        let bsp = &mut self.bsps[at].1;
        if bsp.materials != states {
            *bsp = Arc::new(BspCollision { materials: states, ..BspCollision::clone(bsp) });
        }
    }

    fn active(&self, active: BspMask) -> impl Iterator<Item = (BspIndex, &BspCollision)> {
        self.bsps.iter().filter(move |(index, _)| active.contains(*index)).map(|(index, bsp)| (*index, &**bsp))
    }

    /// The first hit along `v` from `p` in the active BSPs and their
    /// instances.
    ///
    /// `v` is the whole segment (`p + t·v`, `t` in `[0, 1]`), as
    /// `collision_test_vector` takes it (CE `[read M:0x81EE60]`). Each active
    /// BSP's structure and then its instances are tested with the nearest
    /// hit so far as the limit, so the nearest of all wins.
    pub fn test_vector(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags) -> Option<LevelHit> {
        self.test_vector_layer(active, p, v, f, None)
    }

    /// Halo 3's swarm avoidance (Sapien 0x1405C410B, mask 0x809) meets
    /// front-facing surfaces of the structure and its instances, including
    /// invisible ones.
    pub(crate) fn halo3_swarm_hit(&self, active: BspMask, p: RealPoint3d, v: RealVector3d) -> Option<LevelHit> {
        self.test_vector(active, p, v, CollisionTestFlags::front_facing())
    }

    /// [`Self::test_vector`] for a ray of Havok layer `layer` (Halo 4's
    /// `PhysicsRayCast`). A BSP with Havok environment shapes is then met
    /// through them alone, filtered by [`Self::havok_filter`]; the structure
    /// collision BSP is not in Halo 4's Havok world (see
    /// [`crate::physics::havok_environment_halo4`]). Without a layer, or for
    /// a BSP without Havok shapes, the structure and the instances'
    /// collision BSPs are tested as before.
    pub fn test_vector_layer(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags, layer: Option<u8>) -> Option<LevelHit> {
        let mut best: Option<LevelHit> = None;
        let mut best_t = 1.0f32;
        for (index, bsp) in self.active(active) {
            if let (Some(layer), Some(filter)) = (layer, self.havok_filter.as_ref())
                && !bsp.instances.havok.is_empty()
            {
                let from = [p.x, p.y, p.z];
                let to = [p.x + v.i, p.y + v.j, p.z + v.k];
                if let Some(h) = bsp.instances.havok.cast(from, to, best_t, filter.mask_for(layer)) {
                    best_t = h.t;
                    best = Some(LevelHit {
                        bsp: index,
                        instance: u16::try_from(h.instance).ok(),
                        surface: h.triangle,
                        t: h.t,
                        point: RealPoint3d { x: h.point[0], y: h.point[1], z: h.point[2] },
                        normal: RealVector3d { i: h.normal[0], j: h.normal[1], k: h.normal[2] },
                        havok: Some(h),
                    });
                }
                continue;
            }
            if let Some(hit) = bsp.structure_test_vector(p, v, best_t, f)
                && best.is_none_or(|b| hit.t < b.t)
            {
                best_t = hit.t;
                best = Some(LevelHit::of_structure(index, bsp, &hit));
            }
            if let Some(hit) = bsp.instances.test_vector(p, v, best_t, f)
                && best.is_none_or(|b| hit.local.t < b.t)
            {
                best_t = hit.local.t;
                best = Some(LevelHit::of_instance(index, &hit));
            }
        }
        best
    }

    /// [`Self::test_vector`] on the BSPs' structures alone.
    pub(crate) fn structure_hit(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags) -> Option<LevelHit> {
        let hits = self.active(active).filter_map(|(index, bsp)| Some(LevelHit::of_structure(index, bsp, &bsp.structure_test_vector(p, v, 1.0, f)?)));
        hits.min_by(|a, b| a.t.total_cmp(&b.t))
    }

    /// [`Self::test_vector`] on the BSPs' instances alone.
    pub(crate) fn instance_hit(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags) -> Option<LevelHit> {
        let hits = self.active(active).filter_map(|(index, bsp)| Some(LevelHit::of_instance(index, &bsp.instances.test_vector(p, v, 1.0, f)?)));
        hits.min_by(|a, b| a.t.total_cmp(&b.t))
    }

    /// The first active BSP with a leaf at `p`, and the leaf: BSPs in index
    /// order, the first that answers wins (`scenario_leaf_index_from_point`
    /// `[read halo3.dll 0x18009BDB8]`, 5-h3 §A2; Halo 4 the same, 5-h4 §A.2).
    pub fn leaf_at(&self, active: BspMask, p: RealPoint3d) -> Option<(BspIndex, u32)> {
        self.active(active).find_map(|(index, b)| b.structure.bsp3d_test_point(p).map(|leaf| (index, leaf)))
    }
}

impl LeafLocator for LevelCollision {
    /// `scenario_cluster_reference_from_point`: the first active BSP with a
    /// leaf at `p`, and that leaf's cluster (`[read ODST atlas_tag_test 0x1402F5380]`
    /// in ODST, 5-odst §A.2; CE and Halo 2 read their one BSP the same way,
    /// 5-ce §A.2, 5-h2 §A2). A leaf with no cluster gives none.
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference> {
        let (bsp, leaf) = self.leaf_at(active, p)?;
        let cluster = self.bsp(bsp)?.cluster_of_leaf(leaf)?;
        Some(ClusterReference { bsp, cluster })
    }
}

impl BspPointQuery for LevelCollision {
    /// `object_placement_find_initial_location_bsp_mask`: a BSP's bit is set
    /// when the centre is in one of its leaves, or the sphere touches its
    /// collision geometry (`collision_bsp_test_sphere`, flags 5) `[read
    /// X:0x82BDA030, M:0x140D32630]` (3-reach §2.2, 2-h3 §1.7). Instances are
    /// not tested, as the game's call tests the structure BSP only.
    fn bsps_touching_sphere(&self, active: BspMask, c: RealPoint3d, r: f32) -> BspMask {
        let mut mask = BspMask::EMPTY;
        for (index, bsp) in self.active(active) {
            if bsp.structure.bsp3d_test_point(c).is_some() || bsp.structure.sphere_touches_geometry(c, r) {
                mask = mask.with(index);
            }
        }
        mask
    }

    fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<BspIndex> {
        self.leaf_at(active, p).map(|(bsp, _)| bsp)
    }
}

// ---------------------------------------------------- unobstructed point
//
// `collision_get_unobstructed_point` (REACH-FX-AUDIT): where an effect part
// marked `offset origin away from geometry (lights)` is moved to.
//
// `event_generate_parts` (Reach's 0x82EB4108; Halo 3's Ares
// `effects.cpp:6170`) draws a radius from the part's `radius modifier
// bounds`, gathers the collision features in that sphere about the part's
// origin (`collision_get_features_in_sphere`: structure and instanced
// geometry, both faces, invisible and breakable surfaces ignored), and asks
// `collision_get_unobstructed_point` (Reach 0x82F8C538, Ares
// `collisions.cpp:1813`) for a new centre; the part is then made
// unattached at it. Per prism (surface) the centre is dropped onto its plane
// and the nearest point of the polygon found; a prism the sphere reaches
// brackets a midpoint between two casts (along the plane's normal when the
// centre lies on the surface, else toward and away from the nearest point),
// and the new centre is the mean of the midpoints of the surfaces under it,
// else of the clear ones. Prisms are the surfaces `collision_bsp_test_sphere`
// lists (`surfaces_in_sphere`), their planes facing as the
// surface does; a cast hits a prism only front on (`collision_prism_test_vector`
// at height 0, `collision_features_test_vector`'s `v·n < −ε`).

/// `k_obstructed_by_plane_tolerance`.
const PLANE_TOLERANCE: f32 = 0.01;
/// `k_real_epsilon`.
const EPSILON: f32 = 1.0e-6;

/// One collision prism of height 0: a surface's polygon and its plane.
#[derive(Debug, Clone, PartialEq)]
pub struct Prism {
    pub normal: [f32; 3],
    pub d: f32,
    pub points: Vec<[f32; 3]>,
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// `collision_features_from_surface`: surface `s` of `bsp`, carried by
/// `matrix` (an instance's) where given.
fn prism_of(bsp: &CollisionBspModel, s: u32, matrix: Option<&RealMatrix4x3>) -> Option<Prism> {
    let surface = bsp.surfaces.get(s as usize)?;
    if surface.flags & (CollisionSurface::INVISIBLE | CollisionSurface::BREAKABLE) != 0 {
        return None;
    }
    let plane = bsp.planes.get(surface.plane_index() as usize)?;
    let sign = if surface.faces_back() { -1.0 } else { 1.0 };
    let mut normal = [plane.i * sign, plane.j * sign, plane.k * sign];
    let mut points: Vec<[f32; 3]> = bsp.surface_polygon(s).into_iter().map(xyz).collect();
    if points.len() < 3 {
        return None;
    }
    if let Some(m) = matrix {
        let turn = |v: [f32; 3]| {
            let (f, l, u) = (m.forward, m.left, m.up);
            [f.i * v[0] + l.i * v[1] + u.i * v[2], f.j * v[0] + l.j * v[1] + u.j * v[2], f.k * v[0] + l.k * v[1] + u.k * v[2]]
        };
        points = points.into_iter().map(|p| plus_scaled(xyz(m.position), turn(p), m.scale)).collect();
        normal = turn(normal);
    }
    let d = dot(normal, points[0]);
    Some(Prism { normal, d, points })
}

/// The prisms in the sphere about `c` of radius `r` (`collision_get_features_in_sphere`
/// with the effect's flags): each active BSP's structure, then its
/// instances whose bounds reach the sphere, tested in their own space. The
/// structure's surfaces on a connected seam are left out; unlike a cast, this
/// does not ask for `is seam` (Halo 3 Sapien `0x140666620`, Reach
/// `0x140787150`, Halo 4 `0x1409088A0`).
pub fn prisms_in_sphere(collision: &LevelCollision, active: BspMask, c: [f32; 3], r: f32) -> Vec<Prism> {
    let mut out = Vec::new();
    for (_, bsp) in collision.active(active) {
        let model = &bsp.structure;
        for s in model.surfaces_in_sphere(RealPoint3d { x: c[0], y: c[1], z: c[2] }, r) {
            let material = model.surfaces.get(s as usize).map_or(-1, |surface| surface.material);
            if bsp.materials.state(material) != CollisionMaterialState::ConnectedSeam {
                out.extend(prism_of(model, s, None));
            }
        }
        let instances = &bsp.instances;
        for instance in instances.instances.iter() {
            let Some(Some(model)) = instances.definitions.get(instance.definition as usize) else { continue };
            let to_center = sub(c, instance.center);
            if instance.radius < 0.0 || dot(to_center, to_center) > (r + instance.radius).powi(2) {
                continue;
            }
            let m = &instance.transform;
            let scale = if m.scale.abs() > EPSILON { m.scale } else { 1.0 };
            let rel = sub(c, xyz(m.position));
            let local = [
                (m.forward.i * rel[0] + m.forward.j * rel[1] + m.forward.k * rel[2]) / scale,
                (m.left.i * rel[0] + m.left.j * rel[1] + m.left.k * rel[2]) / scale,
                (m.up.i * rel[0] + m.up.j * rel[1] + m.up.k * rel[2]) / scale,
            ];
            for s in model.surfaces_in_sphere(RealPoint3d { x: local[0], y: local[1], z: local[2] }, r / scale) {
                out.extend(prism_of(model, s, Some(m)));
            }
        }
    }
    out
}

/// `collision_prism_test_vector` at height 0: where along `v` (0 to 1) from
/// `p` the segment crosses the prism's polygon, front on.
fn prism_test_vector(prism: &Prism, p: [f32; 3], v: [f32; 3]) -> Option<f32> {
    let d = dot(prism.normal, p) - prism.d;
    let vn = dot(v, prism.normal);
    if vn >= -EPSILON {
        return None;
    }
    let t = -d / vn;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let hit = plus_scaled(p, v, t);
    // Inside every edge, the polygon's winding about its normal.
    let count = prism.points.len();
    (0..count)
        .all(|at| {
            let (a, b) = (prism.points[at], prism.points[(at + 1) % count]);
            dot(cross(sub(b, a), sub(hit, a)), prism.normal) >= 0.0
        })
        .then_some(t)
}

/// `collision_features_test_vector`: the nearest front-on crossing of the
/// prisms along `v` from `p`, its point.
fn features_test_vector(prisms: &[Prism], p: [f32; 3], v: [f32; 3]) -> Option<[f32; 3]> {
    prisms.iter().filter_map(|prism| prism_test_vector(prism, p, v)).fold(None, |best: Option<f32>, t| Some(best.map_or(t, |b| b.min(t)))).map(|t| plus_scaled(p, v, t))
}

/// `collision_get_unobstructed_point` over `prisms`: the new centre and
/// radius, and whether it moved (module doc).
pub fn unobstructed_point(prisms: &[Prism], center: [f32; 3], radius: f32) -> ([f32; 3], f32, bool) {
    if radius <= 0.0 {
        return (center, radius, false);
    }
    let (mut surface_sum, mut surface_count, mut surface_radius) = ([0.0f32; 3], 0usize, radius);
    let (mut clear_sum, mut clear_count, mut clear_radius) = ([0.0f32; 3], 0usize, radius);
    for prism in prisms {
        let plane_distance = dot(prism.normal, center) - prism.d;
        let test_point = plus_scaled(center, prism.normal, -plane_distance);
        let mut inside = true;
        let mut closest = test_point;
        let mut closest_distance = f32::MAX;
        let count = prism.points.len().min(8);
        for at in 0..count {
            let point = prism.points[at];
            let other = prism.points[(at + 1) % prism.points.len()];
            let to_point = sub(test_point, point);
            let edge = sub(other, point);
            if dot(cross(edge, to_point), prism.normal) < 0.0 {
                inside = false;
                continue;
            }
            // Sic: the game's perpendicular is not unit length.
            let perpendicular = cross(edge, prism.normal);
            let edge_point = plus_scaled(test_point, perpendicular, -dot(to_point, perpendicular));
            let distance_along = dot(sub(edge_point, point), edge);
            let length2 = dot(edge, edge);
            let possible = if distance_along <= 0.0 {
                point
            } else if distance_along >= length2 {
                other
            } else {
                edge_point
            };
            let gap = sub(test_point, possible);
            let distance2 = dot(gap, gap);
            if distance2 < closest_distance {
                closest_distance = distance2;
                closest = possible;
            }
        }
        if inside {
            closest_distance = 0.0;
            closest = test_point;
        }
        if closest_distance >= radius * radius {
            continue;
        }
        let mut on_surface = true;
        let mut ray = [0.0f32; 3];
        if plane_distance.abs() >= PLANE_TOLERANCE || !inside {
            ray = sub(closest, center);
            let length = dot(ray, ray).sqrt();
            if length > 0.0 {
                ray = ray.map(|axis| axis / length);
            }
            if length > PLANE_TOLERANCE {
                on_surface = false;
            }
        }
        let (bracket0, bracket1) = if on_surface {
            let reach = prism.normal.map(|axis| axis * radius);
            (features_test_vector(prisms, center, reach).unwrap_or_else(|| plus_scaled(center, reach, 1.0)), center)
        } else {
            let out = ray.map(|axis| axis * radius);
            let back = ray.map(|axis| -axis * radius);
            (
                features_test_vector(prisms, center, out).unwrap_or_else(|| plus_scaled(center, out, 1.0)),
                features_test_vector(prisms, center, back).unwrap_or_else(|| plus_scaled(center, back, 1.0)),
            )
        };
        let midpoint = std::array::from_fn(|axis| (bracket0[axis] + bracket1[axis]) * 0.5);
        let gap = sub(bracket0, midpoint);
        let midpoint_radius = dot(gap, gap).sqrt();
        if on_surface {
            surface_sum = plus_scaled(surface_sum, midpoint, 1.0);
            surface_radius = surface_radius.min(midpoint_radius);
            surface_count += 1;
        } else {
            clear_sum = plus_scaled(clear_sum, midpoint, 1.0);
            clear_radius = clear_radius.min(midpoint_radius);
            clear_count += 1;
        }
    }
    if surface_count > 0 {
        (surface_sum.map(|axis| axis / surface_count as f32), surface_radius, true)
    } else if clear_count > 0 {
        (clear_sum.map(|axis| axis / clear_count as f32), clear_radius, true)
    } else {
        (center, radius, false)
    }
}

/// [`unobstructed_point`] against the level about `center`.
pub fn level_unobstructed_point(collision: &LevelCollision, active: BspMask, center: [f32; 3], radius: f32) -> ([f32; 3], f32, bool) {
    if radius <= 0.0 {
        return (center, radius, false);
    }
    unobstructed_point(&prisms_in_sphere(collision, active, center, radius), center, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table stays in index order whatever the order of the inserts, and
    /// the first BSP that meets a ray at one distance keeps it.
    #[test]
    fn bsps_are_kept_and_asked_in_index_order() {
        let square = Arc::new(BspCollision { structure: Arc::new(crate::physics::collision_bsp::tests::floor()), ..BspCollision::default() });
        let mut level = LevelCollision::new();
        for index in [7, 2, 4] {
            level.insert(index, Arc::clone(&square));
        }
        level.insert(4, Arc::new(BspCollision::default()));
        assert_eq!(level.bsps.iter().map(|(index, _)| *index).collect::<Vec<_>>(), [2, 4, 7]);
        assert!(level.bsp(3).is_none() && level.bsp(4).is_some_and(|b| b.structure.surfaces.is_empty()));
        let down = |active: BspMask| {
            let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING);
            level.test_vector(active, RealPoint3d { x: 0.5, y: 0.5, z: 2.0 }, RealVector3d { i: 0.0, j: 0.0, k: -4.0 }, flags).map(|hit| hit.bsp)
        };
        let all = BspMask::EMPTY.with(2).with(4).with(7);
        assert_eq!(down(all), Some(2));
        assert_eq!(down(BspMask::EMPTY.with(4).with(7)), Some(7), "an empty BSP meets nothing");
        assert_eq!(down(BspMask::EMPTY.with(4)), None);
    }

    /// BSP 2 ends in a seam surface at z = 0 and BSP 4 has a wall behind it at
    /// z = -1. With both active the ray passes the seam and meets the wall;
    /// alone, BSP 2 is closed by it, also when it is taken over from the level
    /// where it was open.
    #[test]
    fn a_ray_passes_a_seam_only_while_both_its_bsps_are_active() {
        use crate::structures::structure_seams::{SeamBspInput, SeamIdentifierInput};

        let on_seam = |bsp: BspIndex| SeamBspInput {
            bsp,
            seams: vec![SeamIdentifierInput { identifier: [1, 2, 3, 4], clusters: vec![(0, RealPoint3d { x: 0.5, y: 0.5, z: 0.0 })] }],
            cluster_seam_indices: vec![vec![0]],
        };
        let mut wall = crate::physics::collision_bsp::tests::floor();
        wall.planes[0].d = -1.0;
        for vertex in &mut wall.vertices {
            vertex.z = -1.0;
        }
        let seam = CollisionMaterialInfo { seam_mapping: Some(0), ..CollisionMaterialInfo::default() };
        let from = RealPoint3d { x: 0.5, y: 0.5, z: 2.0 };
        let down = |level: &LevelCollision| {
            let active = level.bsps.iter().fold(BspMask::EMPTY, |mask, (index, _)| mask.with(*index));
            level.test_vector(active, from, RealVector3d { i: 0.0, j: 0.0, k: -4.0 }, CollisionTestFlags::front_facing()).map(|hit| (hit.bsp, hit.point.z))
        };

        let mut level = LevelCollision::new();
        level.insert(2, Arc::new(BspCollision { structure: Arc::new(crate::physics::collision_bsp::tests::floor()), ..BspCollision::default() }));
        level.insert(4, Arc::new(BspCollision { structure: Arc::new(wall), ..BspCollision::default() }));
        let both = SeamMap::build(&[on_seam(2), on_seam(4)], None);
        level.connect_seams(2, std::slice::from_ref(&seam), &both);
        level.connect_seams(4, &[CollisionMaterialInfo::default()], &both);
        assert_eq!(down(&level), Some((4, -1.0)));
        assert!(prisms_in_sphere(&level, BspMask::single(2), [0.5, 0.5, 0.1], 0.3).is_empty());

        let open = level.bsp(2).unwrap().clone();
        level.connect_seams(2, std::slice::from_ref(&seam), &both);
        assert!(Arc::ptr_eq(&open, level.bsp(2).unwrap()), "the same answer keeps the BSP");

        // The neighbour is not loaded: the same BSP is solid again.
        let mut alone = LevelCollision::new();
        alone.insert(2, Arc::clone(&open));
        let one = SeamMap::build(&[on_seam(2)], None);
        alone.connect_seams(2, std::slice::from_ref(&seam), &one);
        assert_eq!(down(&alone), Some((2, 0.0)));
        assert_eq!(prisms_in_sphere(&alone, BspMask::single(2), [0.5, 0.5, 0.1], 0.3).len(), 1);
        assert_eq!(down(&level), Some((4, -1.0)), "the other level is as it was");

        // Reach's `is seam` on no seam is absent to a cast, but not to the
        // features about a point.
        let unmapped = CollisionMaterialInfo { is_seam: true, ..CollisionMaterialInfo::default() };
        alone.connect_seams(2, &[unmapped], &one);
        assert_eq!(down(&alone), None);
        assert_eq!(prisms_in_sphere(&alone, BspMask::single(2), [0.5, 0.5, 0.1], 0.3).len(), 1);
        // With its seam named and not connected it is solid.
        alone.connect_seams(2, &[CollisionMaterialInfo { is_seam: true, ..seam }], &one);
        assert_eq!(down(&alone), Some((2, 0.0)));
    }

    #[test]
    fn halo3_swarm_meets_invisible_structure_and_instances_from_the_front() {
        use blam_tags::math::RealPlane2d;

        use crate::physics::bsp2d::{Bsp2dNode, NONE};
        use crate::physics::collision_instanced_geometry::InstanceCollision;

        let mut invisible = crate::physics::collision_bsp::tests::floor();
        invisible.surfaces[0].flags |= CollisionSurface::INVISIBLE;
        // The usual fixture's direct surface reference covers the entire split
        // plane for a front-face cast. Give this floor its square footprint so
        // the structure and the translated instance do not overlap.
        invisible.bsp2d_refs[0].node = 0;
        let clip = |i, j, d, right| Bsp2dNode { plane: RealPlane2d { i, j, d }, left: NONE, right };
        invisible.bsp2d_nodes = vec![
            clip(1.0, 0.0, 0.0, 1),
            clip(-1.0, 0.0, -1.0, 2),
            clip(0.0, 1.0, 0.0, 3),
            clip(0.0, -1.0, -1.0, i32::MIN),
        ];
        let instances = InstancedGeometry {
            definitions: [Some(invisible.clone())].into(),
            instances: [InstanceCollision {
                instance: 3,
                definition: 0,
                transform: RealMatrix4x3 {
                    scale: 1.0,
                    forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
                    left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
                    up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                    position: RealPoint3d { x: 2.0, y: 0.0, z: 0.0 },
                },
                center: [2.5, 0.5, 0.0],
                radius: 1.0,
                render_center: [0.0; 3],
                render_radius: -1.0,
            }].into(),
            ..InstancedGeometry::default()
        };
        let mut level = LevelCollision::new();
        level.insert(0, Arc::new(BspCollision {
            structure: Arc::new(invisible),
            instances,
            ..BspCollision::default()
        }));

        let active = BspMask::EMPTY.with(0);
        let down = RealVector3d { i: 0.0, j: 0.0, k: -4.0 };
        let up = RealVector3d { k: 4.0, ..down };
        let ordinary = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
        for (x, instance) in [(0.5, None), (2.5, Some(3))] {
            let from = RealPoint3d { x, y: 0.5, z: 2.0 };
            let hit = level.halo3_swarm_hit(active, from, down).expect("a front-facing invisible surface");
            assert_eq!(hit.instance, instance);
            assert_eq!(hit.normal.to_array(), [0.0, 0.0, 1.0]);
            assert!(level.test_vector(active, from, down, ordinary).is_none());
            assert!(level.halo3_swarm_hit(active, RealPoint3d { z: -2.0, ..from }, up).is_none());
        }
    }

    /// A unit floor square at z = 0 facing up, wound about +z.
    fn floor() -> Prism {
        Prism { normal: [0.0, 0.0, 1.0], d: 0.0, points: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]] }
    }

    /// A light 0.1 above a floor, pushed with radius 0.5: the floor is clear
    /// of the centre (0.1 off its plane), so the casts toward it (down) and
    /// away (up, nothing hit) bracket the midpoint of the floor and 0.6
    /// up, 0.3 above the floor, radius 0.3. Controls: a sphere that reaches
    /// no point of the floor (2 past its edge) stays where it was; no
    /// radius, no move. (A sphere above the floor's middle is kept out by
    /// the gather, `collision_get_features_in_sphere`, not here: the game's
    /// loop measures from the centre dropped onto the plane.)
    #[test]
    fn a_light_by_a_floor_moves_off_it() {
        let (center, radius, moved) = unobstructed_point(&[floor()], [0.0, 0.0, 0.1], 0.5);
        assert!(moved);
        assert!((center[2] - 0.3).abs() < 1e-5 && center[0].abs() < 1e-6 && center[1].abs() < 1e-6, "{center:?}");
        assert!((radius - 0.3).abs() < 1e-5, "{radius}");
        assert_eq!(unobstructed_point(&[floor()], [3.0, 0.0, 0.1], 0.5), ([3.0, 0.0, 0.1], 0.5, false), "the control: out of reach");
        assert_eq!(unobstructed_point(&[floor()], [0.0, 0.0, 0.1], 0.0), ([0.0, 0.0, 0.1], 0.0, false), "the control: no radius");
    }

    /// A centre on the floor casts along the floor's normal: the bracket is
    /// the centre and the radius above it, so it moves up half the radius.
    /// A cast meets a prism only front on (control: from below, the floor's
    /// back, no hit).
    #[test]
    fn a_centre_on_a_surface_moves_along_its_normal_and_casts_hit_front_on() {
        let (center, _, moved) = unobstructed_point(&[floor()], [0.2, 0.2, 0.0], 0.4);
        assert!(moved);
        assert!((center[2] - 0.2).abs() < 1e-5 && (center[0] - 0.2).abs() < 1e-6, "{center:?}");
        assert_eq!(features_test_vector(&[floor()], [0.0, 0.0, 1.0], [0.0, 0.0, -2.0]), Some([0.0, 0.0, 0.0]));
        assert_eq!(features_test_vector(&[floor()], [0.0, 0.0, -1.0], [0.0, 0.0, 2.0]), None, "the control: its back");
    }
}
