//! The level's collision: every active BSP's structure and instances, and the
//! queries the other level readers use through [`LeafLocator`] and
//! [`BspPointQuery`] (Ares `physics/collisions.cpp`). The traits are frozen
//! (P0); the body is package E-C's.

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::objects::object_placement::ObjectKinds;
use crate::physics::collision_bsp::{CollisionBspModel, CollisionError, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::InstancedGeometry;
use crate::physics::havok_environment_halo4::{HavokGroupFilter, HavokHit};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::structures::structure_bsp_constants::ClusterReference;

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
#[derive(Debug, Clone)]
pub struct BspCollision {
    pub index: BspIndex,
    pub structure: CollisionBspModel,
    /// Per collision leaf, the structure BSP `leaves[leaf].cluster`
    /// ([`NO_CLUSTER`] for none). The structure and collision leaves are one
    /// block apiece with the same count (5-ce §A.1, 5-h2 §A1).
    pub leaf_clusters: Vec<u16>,
    pub instances: InstancedGeometry,
}

impl BspCollision {
    /// Everything a level's queries need from one structure BSP tag: its
    /// collision, its `leaves` block's clusters, and its instances.
    pub fn from_structure_bsp(index: BspIndex, root: TagStruct<'_>, game: GameId) -> Result<BspCollision, CollisionError> {
        Ok(BspCollision {
            index,
            structure: CollisionBspModel::from_structure_bsp(root, game)?,
            leaf_clusters: structure_leaf_clusters(root),
            instances: InstancedGeometry::from_structure_bsp(root, game),
        })
    }

    /// The cluster of a collision leaf.
    pub fn cluster_of_leaf(&self, leaf: u32) -> Option<u16> {
        self.leaf_clusters.get(leaf as usize).copied().filter(|&c| c != NO_CLUSTER)
    }
}

/// A structure BSP's `leaves[].cluster`, read at the field's width and
/// unsigned (Halo 3 onward store a byte; CE and Halo 2 a word, where `-1`
/// is none).
pub fn structure_leaf_clusters(root: TagStruct<'_>) -> Vec<u16> {
    let Some(leaves) = root.field("leaves").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    leaves
        .iter()
        .map(|leaf| {
            let Some(field) = leaf.field("cluster") else {
                return NO_CLUSTER;
            };
            match (field.field_type(), leaf.read_int_any("cluster")) {
                (TagFieldType::CharInteger | TagFieldType::ByteInteger, Some(v)) => (v as i64 & 0xFF) as u16,
                (_, Some(v)) if v < 0 => NO_CLUSTER,
                (_, Some(v)) => u16::try_from(v).unwrap_or(NO_CLUSTER),
                (_, None) => NO_CLUSTER,
            }
        })
        .collect()
}

/// Per BSP: its collision model, leaf to cluster, and its instances
/// (transform, definition model).
#[derive(Debug, Clone, Default)]
pub struct LevelCollision {
    /// In BSP index order.
    pub bsps: Vec<BspCollision>,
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
    /// The object's [`crate::scenario::scenario_zone_state::Level::objects`] index.
    pub object: u32,
}

/// The level's placed objects as `collision_test_vector` meets them when its
/// flags hold object bits (Halo 2 halo2_tag_test 0x503440; Halo 3
/// `geometry_test_vector`, halo3.dll 0x1802289E4): each object's collision
/// model at its nodes. [`LevelCollision`] holds the structure and its
/// instances only; the caller that reads the objects' models places them.
pub trait ObjectColliders: Send + Sync + std::fmt::Debug {
    /// The nearest hit of `p + t·v` (`t` in `[0, 1]`, the world) on objects
    /// of `kinds`.
    fn test_vector(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds) -> Option<ObjectHit> {
        self.test_vector_ignoring(p, v, kinds, None)
    }

    /// [`Self::test_vector`] passing through object `ignore`
    /// (`collision_test_vector`'s ignored object).
    fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<u32>) -> Option<ObjectHit>;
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

impl LevelCollision {
    pub fn new() -> Self {
        LevelCollision::default()
    }

    /// Add a BSP, keeping them in index order (a BSP added twice replaces the
    /// first).
    pub fn insert(&mut self, bsp: BspCollision) {
        match self.bsps.binary_search_by_key(&bsp.index, |b| b.index) {
            Ok(i) => self.bsps[i] = bsp,
            Err(i) => self.bsps.insert(i, bsp),
        }
    }

    /// BSP `index`, if loaded.
    pub fn bsp(&self, index: BspIndex) -> Option<&BspCollision> {
        self.bsps.binary_search_by_key(&index, |b| b.index).ok().map(|i| &self.bsps[i])
    }

    fn active(&self, active: BspMask) -> impl Iterator<Item = &BspCollision> {
        self.bsps.iter().filter(move |b| active.contains(b.index))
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
        for bsp in self.active(active) {
            if let (Some(layer), Some(filter)) = (layer, self.havok_filter.as_ref())
                && !bsp.instances.havok.is_empty()
            {
                let from = [p.x, p.y, p.z];
                let to = [p.x + v.i, p.y + v.j, p.z + v.k];
                if let Some(h) = bsp.instances.havok.cast(from, to, best_t, filter.mask_for(layer)) {
                    best_t = h.t;
                    best = Some(LevelHit {
                        bsp: bsp.index,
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
            if let Some(hit) = bsp.structure.test_vector(p, v, best_t, f)
                && best.is_none_or(|b| hit.t < b.t)
            {
                best_t = hit.t;
                best = Some(LevelHit {
                    bsp: bsp.index,
                    instance: None,
                    surface: hit.surface,
                    t: hit.t,
                    point: hit.point,
                    normal: bsp.structure.hit_normal(&hit),
                    havok: None,
                });
            }
            if let Some(hit) = bsp.instances.test_vector(p, v, best_t, f)
                && best.is_none_or(|b| hit.local.t < b.t)
            {
                best_t = hit.local.t;
                best = Some(LevelHit {
                    bsp: bsp.index,
                    instance: Some(hit.instance),
                    surface: hit.local.surface,
                    t: hit.local.t,
                    point: hit.point,
                    normal: hit.normal,
                    havok: None,
                });
            }
        }
        best
    }

    /// The first active BSP with a leaf at `p`, and the leaf: BSPs in index
    /// order, the first that answers wins (`scenario_leaf_index_from_point`
    /// `[read halo3.dll 0x18009BDB8]`, 5-h3 §A2; Halo 4 the same, 5-h4 §A.2).
    pub fn leaf_at(&self, active: BspMask, p: RealPoint3d) -> Option<(BspIndex, u32)> {
        self.active(active).find_map(|b| b.structure.bsp3d_test_point(p).map(|leaf| (b.index, leaf)))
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
        for bsp in self.active(active) {
            if bsp.structure.bsp3d_test_point(c).is_some() || bsp.structure.sphere_touches_geometry(c, r) {
                mask = mask.with(bsp.index);
            }
        }
        mask
    }

    fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<BspIndex> {
        self.leaf_at(active, p).map(|(bsp, _)| bsp)
    }
}
