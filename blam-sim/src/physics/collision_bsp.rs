//! A collision BSP and its point, vector and sphere tests over its three
//! layouts (Ares `physics/collision_bsp.cpp`).
//!
//! # Layouts
//!
//! | Layout | Where | Nodes | Other blocks |
//! |---|---|---|---|
//! | classic | Halo CE `collision bsp[0]`; Halo 2 version-0 tags | 12-byte longs | longs, flags in bit 31 |
//! | small | Halo 2 `collision bsp[0]` (version 2); Halo 3 onward `resource interface/raw_resources[0]/raw_items/collision bsp[0]`, instance `collision info` | packed 8 bytes | words, flags in bit 15 |
//! | large | MCC Halo 3, ODST and Reach `…/large collision bsp[0]` | 12-byte longs | longs, flags in bit 31 |
//!
//! Every layout is read into one in-memory form (indices widened, flags in
//! bit 31; see [`crate::physics::bsp2d`]), so one walk serves them all, as one
//! walk serves them in the game.
//!
//! # How the blocks are read
//!
//! By column ([`Column`]): a field's name is looked up once per layout, and
//! the rows are then read at a stride. A collision BSP is bulk data (a large
//! one holds hundreds of thousands of elements), and its elements are split
//! across many generated types by game and width (`CollisionSurface`,
//! `CollisionSurface2`, `CollisionSurface3`, Halo 2's `CollisionBspV0`/`V1`,
//! …), where a column serves every width under one name. Packed nodes go
//! through `blam_tags::collision_codec`.

use std::sync::Arc;

use blam_tags::{Column, Reads, TagBlock, TagStruct, Want};
use blam_tags::collision_codec::unpack_s15;
use blam_tags::game::GameId;
use blam_tags::geometry::{CollisionEdge as RingEdge, collision_ring};
use blam_tags::math::{RealPlane2d, RealPlane3d, RealPoint3d, RealVector3d};

use crate::physics::bsp2d::{self, Bsp2dNode, Bsp2dRef, NONE};
use crate::physics::bsp3d::{self, KdSupernode, plane3d_distance, xyz};
use blam_tags::math::real_math::unit_above;

/// A 3D BSP's nodes in the encoding the tag stores.
#[derive(Debug, Clone)]
pub enum Bsp3dNodes {
    /// Plane, back, front.
    Classic(Vec<[i32; 3]>),
    /// Plane s16, back and front s24, bit 23 = leaf.
    Small(Vec<i64>),
    /// Plane, back, front; negative = leaf.
    Large(Vec<[i32; 3]>),
}

impl Default for Bsp3dNodes {
    fn default() -> Self {
        Bsp3dNodes::Small(Vec::new())
    }
}

/// A collision BSP, owned. The default has no nodes: nothing hits it, and no
/// point has a leaf in it.
#[derive(Debug, Clone, Default)]
pub struct CollisionBspModel {
    pub planes: Vec<RealPlane3d>,
    pub nodes: Bsp3dNodes,
    pub supernodes: Option<Vec<KdSupernode>>,
    pub leaves: Vec<CollisionLeaf>,
    pub bsp2d_refs: Vec<Bsp2dRef>,
    pub bsp2d_nodes: Vec<Bsp2dNode>,
    pub surfaces: Vec<CollisionSurface>,
    pub edges: Vec<CollisionEdge>,
    pub vertices: Vec<RealPoint3d>,
    /// Reach onward: where the walk checks a surface between two leaves with
    /// two-sided surfaces, it also needs the vector to face the surface
    /// (see [`CollisionBspModel::test_vector`]). Halo CE, 2 and 3 do not.
    pub facing_checked: bool,
}

/// A collision leaf: open space, its surfaces named through a run of bsp2d
/// references.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CollisionLeaf {
    /// Bit 0: the leaf holds two-sided surfaces
    /// (`_collision_leaf_contains_two_sided_bit`).
    pub flags: u16,
    pub bsp2d_reference_count: u32,
    pub first_bsp2d_reference: u32,
}

impl CollisionLeaf {
    pub const CONTAINS_TWO_SIDED: u16 = 1;
}

/// A collision surface: a convex polygon on a plane, walked as an edge ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollisionSurface {
    /// The plane's index, flagged (bit 31) when the surface faces its back.
    pub plane: i32,
    pub first_edge: u32,
    /// `_collision_surface_*` bits: two-sided 0x1, invisible 0x2, climbable
    /// 0x4, breakable 0x8, invalid 0x10, conveyor 0x20, slip 0x40.
    pub flags: u8,
    pub breakable_surface: i16,
    pub material: i16,
}

impl Default for CollisionSurface {
    fn default() -> Self {
        CollisionSurface { plane: NONE, first_edge: 0, flags: 0, breakable_surface: -1, material: -1 }
    }
}

impl CollisionSurface {
    pub const TWO_SIDED: u8 = 0x1;
    pub const INVISIBLE: u8 = 0x2;
    pub const CLIMBABLE: u8 = 0x4;
    pub const BREAKABLE: u8 = 0x8;
    pub const CONVEYOR: u8 = 0x20;

    /// The plane's index, without the facing flag.
    pub fn plane_index(&self) -> u32 {
        self.plane as u32 & 0x7FFF_FFFF
    }

    /// Whether the surface faces its plane's back.
    pub fn faces_back(&self) -> bool {
        self.plane < 0 && self.plane != NONE
    }
}

/// A winged edge: its two vertices, the next edge around the surface on its
/// left and on its right, and those two surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollisionEdge {
    pub start_vertex: u32,
    pub end_vertex: u32,
    pub forward_edge: u32,
    pub reverse_edge: u32,
    pub left_surface: i32,
    pub right_surface: i32,
}

impl Default for CollisionEdge {
    fn default() -> Self {
        CollisionEdge { start_vertex: 0, end_vertex: 0, forward_edge: 0, reverse_edge: 0, left_surface: NONE, right_surface: NONE }
    }
}

/// What a vector test hits and skips: the BSP test flags of
/// `collision_bsp_test_vector` (Ares `collision_bsp.h`; CE `[read
/// M:0x8156C0]`, 5-ce §C.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CollisionTestFlags {
    pub bits: u32,
}

impl CollisionTestFlags {
    /// Report surfaces entered from open space (front faces).
    pub const FRONT_FACING: u32 = 0x1;
    /// Report surfaces left into open space (back faces).
    pub const BACK_FACING: u32 = 0x2;
    /// Ignore the crossing between two leaves that both hold two-sided
    /// surfaces.
    pub const IGNORE_TWO_SIDED: u32 = 0x4;
    /// Skip `invisible` surfaces.
    pub const IGNORE_INVISIBLE: u32 = 0x8;
    /// Skip `breakable` surfaces.
    pub const IGNORE_BREAKABLE: u32 = 0x10;
    /// Not a BSP walk bit: test an instance against its definition's `render
    /// bsp[0]` when it has one, not its `collision info`
    /// (`_collision_test_render_only_bsps_bit`, Ares `collisions.cpp:658`
    /// `instanced_geometry_test_vector_internal`). The render BSP's surfaces
    /// are parallel to the definition's `surfaces` and its triangle mapping;
    /// the `collision info`'s are a simplified physics shell.
    pub const RENDER_ONLY_BSPS: u32 = 0x1_0000;
    /// Not a BSP walk bit: skip an instance whose definition's `collision
    /// info` holds no surfaces, even when its `render bsp` would be tested.
    /// Reach's `instanced_geometry_test_vector` (X `0x82F84058`) culls an
    /// instance whose cull flags meet the test's
    /// (`collision_compute_instance_cull_flags` X `0x82F8E460` always sets
    /// bit 0; `collision_instance_cull_flags_from_instance` X `0x82F841D8`
    /// sets it for a `render only` instance or a definition whose `collision
    /// info` `surfaces` count, at +80, is 0). Halo 3's has no such cull
    /// (halo3_cache_debug `0x829D2E28`).
    pub const SKIP_INSTANCES_WITHOUT_COLLISION: u32 = 0x2_0000;

    pub const fn new(bits: u32) -> Self {
        CollisionTestFlags { bits }
    }

    /// Front faces only: what a ray at the world sees.
    pub const fn front_facing() -> Self {
        CollisionTestFlags::new(Self::FRONT_FACING)
    }

    /// The structure flags Halo 2's object light sample casts with
    /// (`object_lights_cast_ray` `0x0480090D`, 5-h2 §C3): front faces,
    /// ignoring two-sided crossings and invisible surfaces.
    pub const fn halo2_light_sample() -> Self {
        CollisionTestFlags::new(0x0480_090D & 0x1F)
    }

    /// Whether [`Self::RENDER_ONLY_BSPS`] is set.
    pub fn render_only_bsps(self) -> bool {
        self.has(Self::RENDER_ONLY_BSPS)
    }

    /// Whether [`Self::SKIP_INSTANCES_WITHOUT_COLLISION`] is set.
    pub fn skip_instances_without_collision(self) -> bool {
        self.has(Self::SKIP_INSTANCES_WITHOUT_COLLISION)
    }

    fn has(self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// Where a vector hit a BSP.
#[derive(Debug, Clone, Copy)]
pub struct BspHit {
    /// Along the vector, `point = p + t·v`.
    pub t: f32,
    pub point: RealPoint3d,
    /// The splitting plane the surface was found on (an index into
    /// `planes`). The surface faces the ray; see
    /// [`CollisionBspModel::hit_normal`].
    pub plane: u32,
    pub surface: u32,
    /// The last leaf the vector was in before the hit, the hit's location
    /// (CE result +12; 5-ce §C.1); `u32::MAX` when it started outside.
    pub leaf: u32,
}

/// Why a collision BSP couldn't be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollisionError {
    /// A block or field the reader needs is missing.
    Missing(String),
    /// A block is there but its elements are not in a form this reader
    /// knows.
    Unreadable(String),
    /// The game has no collision BSP of this kind.
    Unsupported(GameId),
}

impl std::fmt::Display for CollisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CollisionError::Missing(m) => write!(f, "collision bsp: missing {m}"),
            CollisionError::Unreadable(m) => write!(f, "collision bsp: cannot read {m}"),
            CollisionError::Unsupported(g) => write!(f, "collision bsp: not read for {g:?}"),
        }
    }
}

impl std::error::Error for CollisionError {}

/// Which layout a collision BSP is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollisionLayout {
    Classic,
    Small,
    Large,
}

impl CollisionBspModel {
    /// A structure BSP's collision: Halo CE and Halo 2 inline; Halo 3 onward
    /// the resource interface's `collision bsp[0]`, else `large collision
    /// bsp[0]`.
    ///
    /// The choice is the game's: `structure_bsp_get_collision_bsp_or_large_mcc`
    /// takes `collision bsp` when that block holds exactly one element, and
    /// `large collision bsp` otherwise `[read halo3.dll 0x18016A3DC]`
    /// (5-h3 §A2, 5-odst §A.2).
    pub fn from_structure_bsp(root: TagStruct<'_>, game: GameId) -> Result<Self, CollisionError> {
        let (bsp, large) = structure_collision_bsp(root, game)?;
        read_collision_bsp(bsp, game, large)
    }

    /// Whether a structure BSP has a collision BSP at all.
    pub(super) fn structure_bsp_has_one(root: TagStruct<'_>, game: GameId) -> bool {
        structure_collision_bsp(root, game).is_ok()
    }

    /// An instance definition's collision: its inline `collision info`
    /// (Halo 2, Halo 3 onward). The game tests instances against this, not
    /// the `render bsp` beside it (H3 `0x18016A46C` takes `collision info`
    /// unless asked for the render copy).
    pub fn from_instance_definition(def: TagStruct<'_>, game: GameId) -> Result<Self, CollisionError> {
        // Halo CE has no instances; Halo 4 and Halo 2 Anniversary instance
        // definitions carry no collision BSP (their instances collide
        // through the BSP's Havok data, `havok_environment_halo4`).
        if matches!(game, GameId::HaloCe | GameId::Halo4 | GameId::Halo2Amp) {
            return Err(CollisionError::Unsupported(game));
        }
        let info = def
            .field("collision info")
            .and_then(|f| f.as_struct())
            .ok_or_else(|| CollisionError::Missing("collision info".into()))?;
        read_collision_bsp(info, game, false)
    }

    /// An instance definition's `render bsp[0]`, the BSP a render-only test
    /// takes (Halo 3, ODST, Reach); `None` when the block is empty.
    pub fn from_instance_render_bsp(def: TagStruct<'_>, game: GameId) -> Result<Option<Self>, CollisionError> {
        let Some(bsp) = def.field("render bsp").and_then(|f| f.as_block()).and_then(|b| b.iter().next()) else {
            return Ok(None);
        };
        read_collision_bsp(bsp, game, false).map(Some)
    }

    /// The layout the nodes were stored in.
    pub fn layout(&self) -> CollisionLayout {
        match self.nodes {
            Bsp3dNodes::Classic(_) => CollisionLayout::Classic,
            Bsp3dNodes::Small(_) => CollisionLayout::Small,
            Bsp3dNodes::Large(_) => CollisionLayout::Large,
        }
    }

    /// The leaf holding `p`, or `None` outside the BSP: through the kd
    /// supernodes first when the BSP has any (Reach, Halo 4), then the bsp3d
    /// nodes ([`bsp3d::bsp3d_test_point_with_super_nodes`]).
    pub fn bsp3d_test_point(&self, p: RealPoint3d) -> Option<u32> {
        bsp3d::bsp3d_test_point_with_super_nodes(&self.nodes, &self.planes, self.super_nodes(), xyz(p))
    }

    /// The kd supernodes, when there are any.
    pub fn super_nodes(&self) -> Option<&[KdSupernode]> {
        self.supernodes.as_deref().filter(|s| !s.is_empty())
    }

    /// The first hit along `v` from `p`, within `max_t` of it.
    ///
    /// `collision_bsp_test_vector`: the vector is `p + t·v` for `t` in `[0,
    /// min(1, max_t)]`; a hit nearer than `max(0, max_t)` wins. CE `[read
    /// M:0x8155D0, 0x8156C0, 0x815AA0, 0x813D20, 0x816BA0]` (transcribed in
    /// 5-ce §C.1), Halo 2 `[read H2 tag_test 0x600920, 0x600CE0]`, Halo 3
    /// `[read halo3_cache_debug 0x82A92200, 0x82A92418, 0x82A92AD0,
    /// 0x82A92D40]`: the same walk in all three. Where the BSP has kd
    /// supernodes the walk starts in them (Reach MCC `[read reach_tag_test
    /// 0x1404B4D00, 0x1404B2590]`; see `VectorWalk::super_walk`). Breakable
    /// surfaces are all taken as intact, and every collision material as
    /// present, as the game casts at instances and objects (it passes them no
    /// table of materials: Halo 3 Sapien `0x1403F5EC0`). A level's structure
    /// is cast at with [`Self::test_vector_with_materials`].
    pub fn test_vector(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<BspHit> {
        self.run_vector(p, v, max_t, f, &CollisionMaterialStates::default(), None).hit
    }

    /// [`Self::test_vector`] passing through the surfaces whose material is
    /// absent by `materials`.
    pub fn test_vector_with_materials(
        &self,
        p: RealPoint3d,
        v: RealVector3d,
        max_t: f32,
        f: CollisionTestFlags,
        materials: &CollisionMaterialStates,
    ) -> Option<BspHit> {
        self.run_vector(p, v, max_t, f, materials, None).hit
    }

    /// The leaves a vector passes through before its hit (or to its end), in
    /// order, as the game collects them (256 at most, the last slot
    /// overwritten when full).
    pub fn vector_leaves(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Vec<u32> {
        self.run_vector(p, v, max_t, f, &CollisionMaterialStates::default(), Some(Vec::new())).leaves.unwrap_or_default()
    }

    /// `leaves`: where to list the leaves passed, for a caller that asks.
    fn run_vector<'a>(
        &'a self,
        p: RealPoint3d,
        v: RealVector3d,
        max_t: f32,
        f: CollisionTestFlags,
        materials: &'a CollisionMaterialStates,
        leaves: Option<Vec<u32>>,
    ) -> VectorWalk<'a> {
        let mut walk = VectorWalk {
            bsp: self,
            materials,
            flags: f,
            p: xyz(p),
            v: [v.i, v.j, v.k],
            last_leaf: NONE,
            last_type: 0,
            plane: NONE,
            best_t: max_t.max(0.0),
            hit: None,
            leaves,
        };
        if self.nodes.is_empty() {
            return walk;
        }
        let t1 = max_t.clamp(0.0, 1.0);
        match self.super_nodes() {
            Some(_) => {
                walk.super_walk(0, 0, 0, 0.0, t1, 0);
            }
            None => {
                walk.walk(0, 0.0, t1, 0);
            }
        }
        walk
    }

    /// The hit's surface normal, facing the ray for a front-face hit: the
    /// split plane, negated when the surface faces its back (CE
    /// `collision_test_vector` `[read M:0x81EE60]`, 5-ce §C.1).
    pub fn hit_normal(&self, hit: &BspHit) -> RealVector3d {
        let Some(plane) = self.planes.get(hit.plane as usize) else {
            return RealVector3d::default();
        };
        let s = if self.surfaces.get(hit.surface as usize).is_some_and(CollisionSurface::faces_back) { -1.0 } else { 1.0 };
        RealVector3d { i: plane.i * s, j: plane.j * s, k: plane.k * s }
    }

    /// Whether a sphere touches any of the BSP's surfaces, edges or vertices.
    ///
    /// `collision_bsp_test_sphere` with the "early out" and "test geometry"
    /// flags, as object placement calls it (MCC flags 5; 3-reach §2.2) `[read
    /// halo3_cache_debug 0x82A910B0, 0x82A91328, 0x82A91B08, 0x82A91C48]`:
    /// descend every child the sphere reaches, keeping the planes it
    /// straddles; in a leaf, a bsp2d reference on a straddled plane walks its
    /// 2D tree within the radius, and a surface counts when a vertex lies in
    /// the sphere, an edge passes through it, or the centre projects inside
    /// the polygon.
    pub fn sphere_touches_geometry(&self, c: RealPoint3d, r: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let mut walk = SphereWalk { bsp: self, c: xyz(c), r, stack: Vec::new(), found: false, collected: None };
        match self.super_nodes() {
            Some(_) => walk.super_walk(0, 0),
            None => walk.walk(0, 0),
        }
        walk.found
    }

    /// Every surface the same walk reaches, without the early out: the
    /// surfaces `collision_bsp_test_sphere` lists with "test geometry" alone
    /// (Ares `collision_bsp.cpp:446`, `collision_surface_test_sphere` `:802`),
    /// each once, in the order the walk meets them.
    pub fn surfaces_in_sphere(&self, c: RealPoint3d, r: f32) -> Vec<u32> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let mut walk = SphereWalk { bsp: self, c: xyz(c), r, stack: Vec::new(), found: false, collected: Some(Vec::new()) };
        match self.super_nodes() {
            Some(_) => walk.super_walk(0, 0),
            None => walk.walk(0, 0),
        }
        walk.collected.unwrap_or_default()
    }

    /// The leaves a sphere reaches, in the order the walk meets them, 256
    /// at most: at each node the back child alone when the centre is at
    /// least `r` behind the plane, the front alone when at least `r` in
    /// front, else the back then the front. Halo 2's
    /// `collision_bsp_test_sphere` with no flags, as object placement calls
    /// it (`halo2_tag_test` `0x86E9E0` → `0x600760` → `0x6001E0`, which
    /// records every leaf index but NONE). The bsp3d nodes only: Halo 2's
    /// BSPs have no kd supernodes.
    pub fn sphere_leaves(&self, c: RealPoint3d, r: f32) -> Vec<u32> {
        let mut out = Vec::new();
        if !self.nodes.is_empty() {
            self.sphere_leaves_from(0, xyz(c), r, 0, &mut out);
        }
        out
    }

    fn sphere_leaves_from(&self, node: i32, c: [f32; 3], r: f32, depth: usize, out: &mut Vec<u32>) {
        if node < 0 {
            if node != NONE && out.len() < 256 {
                out.push(node as u32 & 0x7FFF_FFFF);
            }
            return;
        }
        if depth > MAXIMUM_WALK_DEPTH {
            return;
        }
        let Some((plane, back, front)) = self.nodes.node(node as usize) else { return };
        let Some(plane) = self.planes.get(plane as usize) else { return };
        let d = plane3d_distance(plane, c);
        if d <= -r {
            self.sphere_leaves_from(back, c, r, depth + 1, out);
        } else if d >= r {
            self.sphere_leaves_from(front, c, r, depth + 1, out);
        } else {
            self.sphere_leaves_from(back, c, r, depth + 1, out);
            self.sphere_leaves_from(front, c, r, depth + 1, out);
        }
    }

    /// Surface `s`'s vertices, walked around its edge ring (the order the
    /// game's surface tests walk it); empty for a ring that does not close.
    pub fn surface_polygon(&self, s: u32) -> Vec<RealPoint3d> {
        let Some(surface) = self.surfaces.get(s as usize) else {
            return Vec::new();
        };
        let ring = collision_ring(s as i32, surface.first_edge as i32, MAXIMUM_RING_EDGES, |e| {
            let edge = self.edges.get(usize::try_from(e).ok()?)?;
            Some(RingEdge {
                start: edge.start_vertex as i32,
                end: edge.end_vertex as i32,
                forward: edge.forward_edge as i32,
                reverse: edge.reverse_edge as i32,
                left: edge.left_surface,
                right: edge.right_surface,
            })
        });
        ring.and_then(|ring| ring.into_iter().map(|v| self.vertices.get(usize::try_from(v).ok()?).copied()).collect()).unwrap_or_default()
    }

    /// Heap bytes, for the budget of the table of runtime forms.
    pub(super) fn heap_bytes(&self) -> usize {
        let nodes = match &self.nodes {
            Bsp3dNodes::Classic(n) | Bsp3dNodes::Large(n) => size_of_val(n.as_slice()),
            Bsp3dNodes::Small(n) => size_of_val(n.as_slice()),
        };
        nodes
            + size_of_val(self.planes.as_slice())
            + self.supernodes.as_ref().map_or(0, |s| size_of_val(s.as_slice()))
            + size_of_val(self.leaves.as_slice())
            + size_of_val(self.bsp2d_refs.as_slice())
            + size_of_val(self.bsp2d_nodes.as_slice())
            + size_of_val(self.surfaces.as_slice())
            + size_of_val(self.edges.as_slice())
            + size_of_val(self.vertices.as_slice())
    }

    /// Whether the projected point `q` is inside surface `s`
    /// (`collision_surface_test_point`): for every edge from `v0` to `v1`
    /// around the ring, `cross(q − v0, v1 − v0) <= 0`. CE `[read
    /// M:0x816BA0]`, Halo 3 `[read halo3_cache_debug 0x82A92D40]`.
    fn surface_test_point(&self, s: u32, axis: usize, sign: bool, q: [f32; 2]) -> bool {
        let Some(surface) = self.surfaces.get(s as usize) else {
            return false;
        };
        let first = surface.first_edge;
        let mut e = first;
        for _ in 0..MAXIMUM_RING_EDGES {
            let Some(edge) = self.edges.get(e as usize) else {
                return false;
            };
            let right = edge.right_surface == s as i32;
            let (a, b) = if right { (edge.end_vertex, edge.start_vertex) } else { (edge.start_vertex, edge.end_vertex) };
            let (Some(&v0), Some(&v1)) = (self.vertices.get(a as usize), self.vertices.get(b as usize)) else {
                return false;
            };
            let v0 = bsp2d::project_point(xyz(v0), axis, sign);
            let v1 = bsp2d::project_point(xyz(v1), axis, sign);
            let qa = [q[0] - v0[0], q[1] - v0[1]];
            let ab = [v1[0] - v0[0], v1[1] - v0[1]];
            if qa[0] * ab[1] - qa[1] * ab[0] > 0.0 {
                return false;
            }
            e = if right { edge.reverse_edge } else { edge.forward_edge };
            if e == first {
                return true;
            }
        }
        false
    }

    /// The surface the point `p + t·v` lies on, searched through `leaf`'s
    /// references on `plane` (`collision_leaf_test_vector`: CE `[read
    /// M:0x815AA0]`, H2 `[read 0x600CE0]`, H3 `[read halo3_cache_debug
    /// 0x82A92AD0]`). Without `check` the first matching reference answers,
    /// even with no surface; with it, a surface must also contain the point.
    /// Either way a surface whose material is absent does not answer, and the
    /// next reference is asked (Halo 3 Sapien `0x1403FD3A0`, ODST
    /// `0x14045F750`, Reach `0x1404F0C50`, Halo 4 `0x1409055D0`).
    #[allow(clippy::too_many_arguments, reason = "the walk's state at one crossing")]
    fn leaf_surface(&self, leaf: i32, plane: i32, p: [f32; 3], v: [f32; 3], t: f32, check: bool, materials: &CollisionMaterialStates) -> i32 {
        let Some(l) = usize::try_from(leaf).ok().and_then(|l| self.leaves.get(l)) else {
            return NONE;
        };
        let Some(pl) = usize::try_from(plane).ok().and_then(|i| self.planes.get(i)) else {
            return NONE;
        };
        let n = [pl.i, pl.j, pl.k];
        let first = l.first_bsp2d_reference as usize;
        for r in first..first.saturating_add(l.bsp2d_reference_count as usize) {
            let Some(reference) = self.bsp2d_refs.get(r) else {
                break;
            };
            if reference.plane_index() != plane as u32 {
                continue;
            }
            let axis = bsp2d::projection_axis(n);
            let sign = bsp2d::projection_sign(n, axis, reference.faces_back());
            let q3 = [p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t];
            let q = bsp2d::project_point(q3, axis, sign);
            let surface = bsp2d::bsp2d_test_point(&self.bsp2d_nodes, q, reference.node);
            if !materials.all_present()
                && let Some(surface) = surface.and_then(|s| self.surfaces.get(s as usize))
                && !materials.is_present(surface.material)
            {
                continue;
            }
            if !check {
                return surface.map_or(NONE, |s| s as i32);
            }
            // Reach onward: the vector must also travel against the faces'
            // normal (`(n·v > 0) == faces_back`) before the point test
            // (`[read reach_tag_test 0x1404B8410]`).
            if self.facing_checked && (n[0] * v[0] + n[1] * v[1] + n[2] * v[2] > 0.0) != reference.faces_back() {
                continue;
            }
            if let Some(s) = surface
                && self.surface_test_point(s, axis, sign, q)
            {
                return s as i32;
            }
        }
        NONE
    }
}

/// Whether a structure's collision material is there for a level, by its seam
/// (the game's per-BSP `collision materials extant` flags, made anew whenever
/// BSPs activate: Halo 3 Sapien `0x140617AF0`, ODST `0x14069F520`, Reach
/// `0x1405D4CF0`, Halo 4 `0x14082D6A0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CollisionMaterialState {
    #[default]
    Present,
    /// On a seam whose two BSPs are both active: the opening between them.
    ConnectedSeam,
    /// Reach onward: marked `is seam` but on no seam of the level's.
    UnmappedSeam,
}

/// The [`CollisionMaterialState`] of each collision material of a structure
/// BSP in one level. Holds nothing while all are present.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CollisionMaterialStates(Option<Arc<[CollisionMaterialState]>>);

impl CollisionMaterialStates {
    pub fn new(states: impl Iterator<Item = CollisionMaterialState> + Clone) -> Self {
        let any = states.clone().any(|state| state != CollisionMaterialState::Present);
        Self(any.then(|| states.collect()))
    }

    pub fn all_present(&self) -> bool {
        self.0.is_none()
    }

    /// The state of a surface's `material`; one with none (−1) is present.
    pub fn state(&self, material: i16) -> CollisionMaterialState {
        let states = self.0.as_deref().unwrap_or_default();
        usize::try_from(material).ok().and_then(|at| states.get(at)).copied().unwrap_or_default()
    }

    pub fn is_present(&self, material: i16) -> bool {
        self.state(material) == CollisionMaterialState::Present
    }
}

/// Whether a game's leaf test also checks the vector's facing on its
/// two-sided path: Reach's does (`[read reach_tag_test 0x1404B8410]`), Halo
/// 3's does not (`[read halo3_cache_debug 0x82A92AD0]`); Halo 4 and Halo 2
/// Anniversary are taken to follow Reach.
fn checks_facing(game: GameId) -> bool {
    matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
}

/// Reach and Halo 4's surface flag `plane negated` (bit 7).
const PLANE_NEGATED: u32 = 0x80;

/// A surface ring longer than this is taken to be malformed (the game allows
/// eight edges a surface, `MAXIMUM_EDGES_PER_COLLISION_SURFACE`).
const MAXIMUM_RING_EDGES: usize = 256;

/// The deepest the vector and sphere walks recurse before giving up on the
/// branch (`MAXIMUM_BSP3D_DEPTH` is 128).
const MAXIMUM_WALK_DEPTH: usize = 512;

/// The leaves a vector result holds (`MAXIMUM_COLLISION_LEAVES_PER_TEST`).
const MAXIMUM_LEAVES_PER_TEST: usize = 256;

/// `collision_bsp_test_vector_recursive`'s state.
struct VectorWalk<'a> {
    bsp: &'a CollisionBspModel,
    materials: &'a CollisionMaterialStates,
    flags: CollisionTestFlags,
    p: [f32; 3],
    v: [f32; 3],
    last_leaf: i32,
    /// 0 none yet, 1 open, 2 open with two-sided surfaces, 3 solid.
    last_type: u8,
    plane: i32,
    best_t: f32,
    hit: Option<BspHit>,
    leaves: Option<Vec<u32>>,
}

impl VectorWalk<'_> {
    fn walk(&mut self, mut node: i32, mut t0: f32, t1: f32, depth: usize) -> bool {
        if depth > MAXIMUM_WALK_DEPTH {
            return false;
        }
        while node >= 0 {
            let Some((plane_index, back, front)) = self.bsp.nodes.node(node as usize) else {
                return false;
            };
            let Some(plane) = self.bsp.planes.get(plane_index as usize) else {
                return false;
            };
            let d = plane3d_distance(plane, self.p);
            let dn = plane.i * self.v[0] + plane.j * self.v[1] + plane.k * self.v[2];
            let front0 = d + dn * t0 >= 0.0;
            if front0 == (d + dn * t1 >= 0.0) {
                node = if front0 { front } else { back };
                continue;
            }
            let ts = -d / dn;
            if self.walk(if dn <= 0.0 { front } else { back }, t0, ts, depth + 1) {
                return true;
            }
            if self.best_t <= ts {
                return false;
            }
            self.plane = plane_index as i32;
            node = if dn > 0.0 { front } else { back };
            t0 = ts;
        }
        self.leaf(node, t0)
    }

    /// The kd supernode walk in front of the node walk: each split is an
    /// axis-aligned plane crossed as the node walk crosses a plane (both ends
    /// on one side: that child; else the near child up to the crossing, then
    /// the far child from it unless a hit is already nearer). A child that is
    /// another supernode continues there; a bsp3d node continues in the node
    /// walk with the clipped range; a leaf (or none) is a miss and leaves the
    /// leaf state as it was. Reach MCC `[read reach_tag_test 0x1404B4D00,
    /// 0x1404B2590]`: `n = 2n + 1 + side`, near child left when `v[axis] > 0`,
    /// `t_s = −(p[axis] − split) / v[axis]`, return when `best <= t_s`.
    fn super_walk(&mut self, index: usize, mut n: usize, mut level: usize, mut t0: f32, t1: f32, depth: usize) -> bool {
        let bsp = self.bsp;
        let Some(supernodes) = bsp.super_nodes() else {
            return false;
        };
        let large = matches!(self.bsp.nodes, Bsp3dNodes::Large(_));
        let mut index = index;
        let mut hops = 0;
        loop {
            if depth > MAXIMUM_WALK_DEPTH || hops > supernodes.len() {
                return false;
            }
            let Some(s) = supernodes.get(index) else {
                return false;
            };
            while level < 4 {
                let axis = s.axis(n);
                let d = self.p[axis] - s.planes[n];
                let dv = self.v[axis];
                let right0 = d + dv * t0 >= 0.0;
                if right0 == (d + dv * t1 >= 0.0) {
                    n = 2 * n + 1 + usize::from(right0);
                    level += 1;
                    continue;
                }
                let ts = -d / dv;
                let near = usize::from(dv <= 0.0);
                if self.super_walk(index, 2 * n + 1 + near, level + 1, t0, ts, depth + 1) {
                    return true;
                }
                if self.best_t <= ts {
                    return false;
                }
                n = 2 * n + 1 + (near ^ 1);
                level += 1;
                t0 = ts;
            }
            match bsp3d::super_node_child(s.child(n - 15), large) {
                bsp3d::SuperNodeChild::SuperNode(0) => return false,
                bsp3d::SuperNodeChild::SuperNode(next) => {
                    index = next;
                    n = 0;
                    level = 0;
                    hops += 1;
                }
                bsp3d::SuperNodeChild::Leaf(_) | bsp3d::SuperNodeChild::Outside => return false,
                bsp3d::SuperNodeChild::Node(node) => return self.walk(node, t0, t1, depth + 1),
            }
        }
    }

    fn leaf(&mut self, node: i32, t: f32) -> bool {
        let (leaf, kind) = if node == NONE {
            (NONE, 3)
        } else {
            let leaf = (node as u32 & 0x7FFF_FFFF) as i32;
            let flags = self.bsp.leaves.get(leaf as usize).map_or(0, |l| l.flags);
            (leaf, 1 + u8::from(flags & CollisionLeaf::CONTAINS_TWO_SIDED != 0))
        };
        let f = self.flags;
        let (search, check) = if f.has(CollisionTestFlags::FRONT_FACING) && matches!(self.last_type, 1 | 2) && kind == 3 {
            (self.last_leaf, false)
        } else if f.has(CollisionTestFlags::BACK_FACING) && self.last_type == 3 && matches!(kind, 1 | 2) {
            (leaf, false)
        } else if !f.has(CollisionTestFlags::IGNORE_TWO_SIDED) && self.last_type == 2 && kind == 2 {
            (if f.has(CollisionTestFlags::FRONT_FACING) { self.last_leaf } else { leaf }, true)
        } else {
            (NONE, false)
        };
        if search != NONE {
            let s = self.bsp.leaf_surface(search, self.plane, self.p, self.v, t, check, self.materials);
            if let Some(surface) = usize::try_from(s).ok().and_then(|i| self.bsp.surfaces.get(i)) {
                let invisible = surface.flags & CollisionSurface::INVISIBLE != 0 && f.has(CollisionTestFlags::IGNORE_INVISIBLE);
                let breakable = surface.flags & CollisionSurface::BREAKABLE != 0 && f.has(CollisionTestFlags::IGNORE_BREAKABLE);
                if !invisible && !breakable {
                    self.best_t = t;
                    self.hit = Some(BspHit {
                        t,
                        point: RealPoint3d { x: self.p[0] + self.v[0] * t, y: self.p[1] + self.v[1] * t, z: self.p[2] + self.v[2] * t },
                        plane: self.plane as u32,
                        surface: s as u32,
                        leaf: self.last_leaf as u32,
                    });
                    return true;
                }
            }
        }
        if leaf != NONE
            && let Some(leaves) = &mut self.leaves
        {
            if leaves.len() < MAXIMUM_LEAVES_PER_TEST {
                leaves.push(leaf as u32);
            } else if let Some(last) = leaves.last_mut() {
                *last = leaf as u32;
            }
        }
        self.last_leaf = leaf;
        self.last_type = kind;
        false
    }
}

/// `collision_bsp_test_sphere`'s state, for the geometry test.
struct SphereWalk<'a> {
    bsp: &'a CollisionBspModel,
    c: [f32; 3],
    r: f32,
    /// The straddled planes on the way down, flagged (bit 31) on the back
    /// side.
    stack: Vec<i32>,
    found: bool,
    /// Collecting every surface met rather than stopping at the first.
    collected: Option<Vec<u32>>,
}

impl SphereWalk<'_> {
    fn walk(&mut self, node: i32, depth: usize) {
        if self.found || depth > MAXIMUM_WALK_DEPTH {
            return;
        }
        if node < 0 {
            if node != NONE {
                self.leaf((node as u32 & 0x7FFF_FFFF) as usize, false);
            }
            return;
        }
        let Some((plane_index, back, front)) = self.bsp.nodes.node(node as usize) else {
            return;
        };
        let Some(plane) = self.bsp.planes.get(plane_index as usize) else {
            return;
        };
        let d = plane3d_distance(plane, self.c);
        let below = d < self.r;
        let above = d > -self.r;
        if below && above {
            self.stack.push((plane_index | 0x8000_0000) as i32);
            self.walk(back, depth + 1);
            self.stack.pop();
            if self.found {
                return;
            }
            self.stack.push(plane_index as i32);
            self.walk(front, depth + 1);
            self.stack.pop();
        } else {
            self.walk(if above { front } else { back }, depth + 1);
        }
    }

    /// The supernode walk in front of the node walk: every child whose side
    /// of an axis split the sphere reaches (`|c[axis] − split| < r` takes
    /// both), as the node walk below does with planes. Reach reads its
    /// supernodes so for its swept tests (`[read reach_tag_test 0x1404AF670]`,
    /// within `r` + 1/4096); its plain sphere test was not read `[inferred]`.
    fn super_walk(&mut self, index: usize, depth: usize) {
        let bsp = self.bsp;
        let Some(supernodes) = bsp.super_nodes() else {
            return;
        };
        let Some(s) = supernodes.get(index) else {
            return;
        };
        if self.found || depth > MAXIMUM_WALK_DEPTH {
            return;
        }
        let large = matches!(self.bsp.nodes, Bsp3dNodes::Large(_));
        let mut pending = vec![0usize];
        while let Some(n) = pending.pop() {
            if n >= 15 {
                match bsp3d::super_node_child(s.child(n - 15), large) {
                    bsp3d::SuperNodeChild::SuperNode(0) => {}
                    bsp3d::SuperNodeChild::SuperNode(next) => self.super_walk(next, depth + 1),
                    bsp3d::SuperNodeChild::Leaf(leaf) => self.leaf(leaf as usize, true),
                    bsp3d::SuperNodeChild::Outside => {}
                    bsp3d::SuperNodeChild::Node(node) => self.walk(node, depth + 1),
                }
                if self.found {
                    return;
                }
                continue;
            }
            let d = self.c[s.axis(n)] - s.planes[n];
            if d > -self.r {
                pending.push(2 * n + 2);
            }
            if d < self.r {
                pending.push(2 * n + 1);
            }
        }
    }

    /// A leaf's surfaces near the sphere. Reached through the node walk, a
    /// reference counts only on a plane the walk straddled (`[read
    /// halo3_cache_debug 0x82A91328]`); reached straight from a supernode,
    /// which straddles no plane, on any of the leaf's planes within the
    /// radius `[inferred]`.
    fn leaf(&mut self, leaf: usize, from_super_node: bool) {
        let Some(l) = self.bsp.leaves.get(leaf) else {
            return;
        };
        let first = l.first_bsp2d_reference as usize;
        for r in first..first.saturating_add(l.bsp2d_reference_count as usize) {
            let Some(&reference) = self.bsp.bsp2d_refs.get(r) else {
                break;
            };
            let Some(plane) = self.bsp.planes.get(reference.plane_index() as usize) else {
                continue;
            };
            let d = plane3d_distance(plane, self.c);
            if !(self.stack.contains(&reference.plane) || (from_super_node && d.abs() < self.r)) {
                continue;
            }
            let n = [plane.i, plane.j, plane.k];
            let on = [self.c[0] - n[0] * d, self.c[1] - n[1] * d, self.c[2] - n[2] * d];
            let axis = bsp2d::projection_axis(n);
            let sign = bsp2d::projection_sign(n, axis, reference.faces_back());
            let q = bsp2d::project_point(on, axis, sign);
            self.walk2d(reference.node, axis, sign, q, 0);
            if self.found {
                return;
            }
        }
    }

    fn walk2d(&mut self, child: i32, axis: usize, sign: bool, q: [f32; 2], depth: usize) {
        if self.found || depth > bsp2d::MAXIMUM_BSP2D_WALK {
            return;
        }
        if child < 0 {
            if child != NONE {
                self.surface(child as u32 & 0x7FFF_FFFF, axis, sign, q);
            }
            return;
        }
        let Some(&node) = self.bsp.bsp2d_nodes.get(child as usize) else {
            return;
        };
        let d = bsp2d::plane2d_distance(&node.plane, q);
        if d <= self.r {
            self.walk2d(node.left, axis, sign, q, depth + 1);
        }
        if d >= -self.r {
            self.walk2d(node.right, axis, sign, q, depth + 1);
        }
    }

    fn surface(&mut self, s: u32, axis: usize, sign: bool, q: [f32; 2]) {
        let ring = self.bsp.surface_polygon(s);
        if ring.is_empty() {
            return;
        }
        let r2 = self.r * self.r;
        let c = self.c;
        let near_vertex = ring.iter().any(|p| {
            let d = [p.x - c[0], p.y - c[1], p.z - c[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2
        });
        let near_edge = (0..ring.len()).any(|i| segment_touches_sphere(xyz(ring[i]), xyz(ring[(i + 1) % ring.len()]), c, r2));
        let inside = || {
            (0..ring.len()).all(|i| {
                let a = bsp2d::project_point(xyz(ring[i]), axis, sign);
                let b = bsp2d::project_point(xyz(ring[(i + 1) % ring.len()]), axis, sign);
                let qa = [a[0] - q[0], a[1] - q[1]];
                let qb = [b[0] - q[0], b[1] - q[1]];
                qa[0] * qb[1] - qa[1] * qb[0] >= 0.0
            })
        };
        if near_vertex || near_edge || inside() {
            match &mut self.collected {
                Some(list) => {
                    if !list.contains(&s) {
                        list.push(s);
                    }
                }
                None => self.found = true,
            }
        }
    }
}

/// Whether the segment `a`–`b` passes within the sphere (`fast_vector_intersects_sphere`,
/// read here as the segment's nearest point to the centre).
fn segment_touches_sphere(a: [f32; 3], b: [f32; 3], c: [f32; 3], r2: f32) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if len2 > 0.0 { ((ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let d = [ac[0] - ab[0] * t, ac[1] - ab[1] * t, ac[2] - ab[2] * t];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2
}

/// The structure BSP's collision struct and whether it is the large layout.
fn structure_collision_bsp(root: TagStruct<'_>, game: GameId) -> Result<(TagStruct<'_>, bool), CollisionError> {
    let first = |path: &str| root.field_path(path).and_then(|f| f.as_block()).filter(|b| !b.is_empty()).and_then(|b| b.element(0));
    match game {
        GameId::HaloCe | GameId::Halo2 => first("collision bsp").map(|b| (b, false)).ok_or_else(|| CollisionError::Missing("collision bsp[0]".into())),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            const RAW: &str = "resource interface/raw_resources[0]/raw_items";
            let small = root.field_path(&format!("{RAW}/collision bsp")).and_then(|f| f.as_block());
            if let Some(small) = small.filter(|b| b.len() == 1) {
                return small.element(0).map(|b| (b, false)).ok_or_else(|| CollisionError::Missing("collision bsp[0]".into()));
            }
            first(&format!("{RAW}/large collision bsp"))
                .map(|b| (b, true))
                .ok_or_else(|| CollisionError::Missing("collision bsp[0] and large collision bsp[0]".into()))
        }
        other => Err(CollisionError::Unsupported(other)),
    }
}

/// One integer field of a block's rows, at the width the layout stores it in.
#[derive(Clone, Copy)]
struct Integers<'a> {
    column: Column<'a>,
    /// Bytes a value takes.
    width: usize,
}

impl Integers<'_> {
    /// The value read unsigned (`0xFFFF` is 65,535, not −1): the game reads
    /// edge, vertex and reference indices as unsigned words.
    fn unsigned(&self, row: usize) -> u32 {
        let value = self.column.int(row);
        match self.width {
            1 => u32::from(value as u8),
            2 => u32::from(value as u16),
            _ => value as u32,
        }
    }

    /// A signed index, widened (`-1` stays none).
    fn signed(&self, row: usize) -> i32 {
        self.column.int(row) as i32
    }

    /// A flagged reference in the bit-31 convention: words through the
    /// codec's s15 transport, longs as they are.
    fn flagged(&self, row: usize) -> i32 {
        let value = self.column.int(row);
        if self.width == 2 { unpack_s15(value as i16) } else { value as i32 }
    }

    /// A flags field's bits.
    fn bits(&self, row: usize) -> u64 {
        self.column.bits(row)
    }
}

struct Bsp3dNodeFields;
impl Reads for Bsp3dNodeFields {
    const FIELDS: &'static [Want] = &[Want::new("node data designator"), Want::new("plane"), Want::new("back child"), Want::new("front child")];
}

struct PlaneFields;
impl Reads for PlaneFields {
    const FIELDS: &'static [Want] = &[Want::new("plane")];
}

/// The fifteen splits, the axes, then the sixteen children, in the order of
/// [`KdSupernode`].
struct SupernodeFields;
impl Reads for SupernodeFields {
    const FIELDS: &'static [Want] = &[
        Want::new("plane 0"),
        Want::new("plane 1"),
        Want::new("plane 2"),
        Want::new("plane 3"),
        Want::new("plane 4"),
        Want::new("plane 5"),
        Want::new("plane 6"),
        Want::new("plane 7"),
        Want::new("plane 8"),
        Want::new("plane 9"),
        Want::new("plane10"),
        Want::new("plane11"),
        Want::new("plane12"),
        Want::new("plane13"),
        Want::new("plane14"),
        Want::new("plane dimensions"),
        Want::new("child index 0"),
        Want::new("child index 1"),
        Want::new("child index 2"),
        Want::new("child index 3"),
        Want::new("child index 4"),
        Want::new("child index 5"),
        Want::new("child index 6"),
        Want::new("child index 7"),
        Want::new("child index 8"),
        Want::new("child index 9"),
        Want::new("child index10"),
        Want::new("child index11"),
        Want::new("child index12"),
        Want::new("child index13"),
        Want::new("child index14"),
        Want::new("child index15"),
    ];
}

struct LeafFields;
impl Reads for LeafFields {
    const FIELDS: &'static [Want] = &[Want::new("flags"), Want::new("bsp2d reference count"), Want::new("first bsp2d reference")];
}

struct Bsp2dReferenceFields;
impl Reads for Bsp2dReferenceFields {
    const FIELDS: &'static [Want] = &[Want::new("plane"), Want::new("bsp2d node")];
}

struct Bsp2dNodeFields;
impl Reads for Bsp2dNodeFields {
    const FIELDS: &'static [Want] = &[Want::new("plane"), Want::new("left child"), Want::new("right child")];
}

struct SurfaceFields;
impl Reads for SurfaceFields {
    const FIELDS: &'static [Want] = &[
        Want::new("flags"),
        Want::new("plane index"),
        Want::new("plane"),
        Want::new("first edge"),
        Want::new("breakable surface"),
        Want::new("material"),
    ];
}

struct EdgeFields;
impl Reads for EdgeFields {
    const FIELDS: &'static [Want] = &[
        Want::new("start vertex"),
        Want::new("end vertex"),
        Want::new("forward edge"),
        Want::new("reverse edge"),
        Want::new("left surface"),
        Want::new("right surface"),
    ];
}

struct VertexFields;
impl Reads for VertexFields {
    const FIELDS: &'static [Want] = &[Want::new("point")];
}

/// The columns of `R`'s fields; `None` for a field the layout has not. The
/// rows of a collision BSP's blocks are flat in every game, so all rows of a
/// block have one shape and a column serves them.
pub(super) fn columns<'a, R: Reads, const N: usize>(rows: &TagBlock<'a>) -> [Option<Column<'a>>; N] {
    let plan = rows.plan::<R>();
    std::array::from_fn(|field| rows.column(&plan, field))
}

/// [`columns`] as integers. Not for an empty block: the first row tells the
/// width.
fn integers<'a, R: Reads, const N: usize>(rows: &TagBlock<'a>) -> [Option<Integers<'a>>; N] {
    columns::<R, N>(rows).map(|column| column.map(|column| Integers { column, width: column.bytes(0).len() }))
}

fn block<'a>(bsp: &TagStruct<'a>, name: &str) -> Result<TagBlock<'a>, CollisionError> {
    bsp.field(name).and_then(|f| f.as_block()).ok_or_else(|| CollisionError::Missing(name.into()))
}

fn need<T>(v: Option<T>, what: &str) -> Result<T, CollisionError> {
    v.ok_or_else(|| CollisionError::Unreadable(what.into()))
}

/// Read a collision BSP struct in any layout. `large` picks the in-memory
/// enum for 12-byte nodes (the large block rather than a classic one).
pub(super) fn read_collision_bsp(bsp: TagStruct<'_>, game: GameId, large: bool) -> Result<CollisionBspModel, CollisionError> {
    Ok(CollisionBspModel {
        planes: read_planes(&bsp)?,
        nodes: read_nodes(&bsp, large)?,
        supernodes: read_supernodes(&bsp),
        leaves: read_leaves(&bsp)?,
        bsp2d_refs: read_bsp2d_references(&bsp)?,
        bsp2d_nodes: read_bsp2d_nodes(&bsp)?,
        surfaces: read_surfaces(&bsp)?,
        edges: read_edges(&bsp)?,
        vertices: read_vertices(&bsp)?,
        facing_checked: checks_facing(game),
    })
}

fn read_planes(bsp: &TagStruct<'_>) -> Result<Vec<RealPlane3d>, CollisionError> {
    let rows = block(bsp, "planes")?;
    let [plane] = columns::<PlaneFields, 1>(&rows);
    Ok((0..rows.len())
        .map(|row| {
            let [i, j, k, d] = plane.map_or([0.0; 4], |c| c.reals(row));
            RealPlane3d { i, j, k, d }
        })
        .collect())
}

/// The kd supernodes; `None` for a layout without the block.
pub(crate) fn read_supernodes(bsp: &TagStruct<'_>) -> Option<Vec<KdSupernode>> {
    let rows = bsp.field("bsp3d supernodes").and_then(|f| f.as_block())?;
    let columns = columns::<SupernodeFields, 32>(&rows);
    let (splits, rest) = columns.split_at(15);
    let (dimensions, children) = rest.split_at(1);
    Some(
        (0..rows.len())
            .map(|row| {
                let mut s = KdSupernode::default();
                for (plane, column) in s.planes.iter_mut().zip(splits) {
                    *plane = column.map_or(0.0, |c| c.real(row));
                }
                s.plane_dimensions = dimensions[0].map_or(0, |c| c.int(row) as u32);
                for (child, column) in s.children.iter_mut().zip(children) {
                    *child = column.map_or(NONE, |c| c.int(row) as i32);
                }
                s
            })
            .collect(),
    )
}

fn read_leaves(bsp: &TagStruct<'_>) -> Result<Vec<CollisionLeaf>, CollisionError> {
    let rows = block(bsp, "leaves")?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let [flags, count, first] = integers::<LeafFields, 3>(&rows);
    let count = need(count, "leaf bsp2d reference count")?;
    let first = need(first, "leaf first bsp2d reference")?;
    Ok((0..rows.len())
        .map(|row| CollisionLeaf {
            flags: flags.map_or(0, |f| f.bits(row) as u16),
            bsp2d_reference_count: count.unsigned(row),
            first_bsp2d_reference: first.unsigned(row),
        })
        .collect())
}

fn read_bsp2d_references(bsp: &TagStruct<'_>) -> Result<Vec<Bsp2dRef>, CollisionError> {
    let rows = block(bsp, "bsp2d references")?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let [plane, node] = integers::<Bsp2dReferenceFields, 2>(&rows);
    let plane = need(plane, "bsp2d reference plane")?;
    let node = need(node, "bsp2d reference node")?;
    Ok((0..rows.len()).map(|row| Bsp2dRef { plane: plane.flagged(row), node: node.flagged(row) }).collect())
}

fn read_bsp2d_nodes(bsp: &TagStruct<'_>) -> Result<Vec<Bsp2dNode>, CollisionError> {
    let rows = block(bsp, "bsp2d nodes")?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let [plane, left, right] = integers::<Bsp2dNodeFields, 3>(&rows);
    let left = need(left, "bsp2d node left child")?;
    let right = need(right, "bsp2d node right child")?;
    Ok((0..rows.len())
        .map(|row| {
            let [i, j, d] = plane.map_or([0.0; 3], |p| p.column.reals(row));
            Bsp2dNode { plane: RealPlane2d { i, j, d }, left: left.flagged(row), right: right.flagged(row) }
        })
        .collect())
}

/// Halo 2 and Halo 3 keep the facing in the plane designator's top bit.
/// Reach and Halo 4 store a plain `plane index` and say the surface faces the
/// plane's back with the surface flag `plane negated` (bit 7, the
/// definitions' `surface_flags` options).
fn read_surfaces(bsp: &TagStruct<'_>) -> Result<Vec<CollisionSurface>, CollisionError> {
    let rows = block(bsp, "surfaces")?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let [flags, plane_index, plane, first_edge, breakable_surface, material] = integers::<SurfaceFields, 6>(&rows);
    let first_edge = need(first_edge, "surface first edge")?;
    let designator = match plane_index {
        Some(index) => index,
        None => need(plane, "surface plane")?,
    };
    Ok((0..rows.len())
        .map(|row| {
            let flags = flags.map_or(0, |f| f.bits(row) as u32);
            let plane = if plane_index.is_some() {
                ((designator.unsigned(row) & 0x7FFF_FFFF) | if flags & PLANE_NEGATED != 0 { 0x8000_0000 } else { 0 }) as i32
            } else {
                designator.flagged(row)
            };
            CollisionSurface {
                plane,
                first_edge: first_edge.unsigned(row),
                flags: flags as u8,
                breakable_surface: breakable_surface.map_or(-1, |b| b.signed(row) as i16),
                material: material.map_or(-1, |m| m.signed(row) as i16),
            }
        })
        .collect())
}

fn read_edges(bsp: &TagStruct<'_>) -> Result<Vec<CollisionEdge>, CollisionError> {
    let rows = block(bsp, "edges")?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let [start_vertex, end_vertex, forward_edge, reverse_edge, left_surface, right_surface] = integers::<EdgeFields, 6>(&rows);
    let start_vertex = need(start_vertex, "edge start vertex")?;
    let end_vertex = need(end_vertex, "edge end vertex")?;
    let forward_edge = need(forward_edge, "edge forward edge")?;
    let reverse_edge = need(reverse_edge, "edge reverse edge")?;
    let left_surface = need(left_surface, "edge left surface")?;
    let right_surface = need(right_surface, "edge right surface")?;
    Ok((0..rows.len())
        .map(|row| CollisionEdge {
            start_vertex: start_vertex.unsigned(row),
            end_vertex: end_vertex.unsigned(row),
            forward_edge: forward_edge.unsigned(row),
            reverse_edge: reverse_edge.unsigned(row),
            left_surface: left_surface.signed(row),
            right_surface: right_surface.signed(row),
        })
        .collect())
}

fn read_vertices(bsp: &TagStruct<'_>) -> Result<Vec<RealPoint3d>, CollisionError> {
    let rows = block(bsp, "vertices")?;
    let [point] = columns::<VertexFields, 1>(&rows);
    Ok((0..rows.len())
        .map(|row| {
            let [x, y, z] = point.map_or([0.0; 3], |c| c.reals(row));
            RealPoint3d { x, y, z }
        })
        .collect())
}

/// The bsp3d nodes in whichever of the four stored forms the block holds.
fn read_nodes(bsp: &TagStruct<'_>, large: bool) -> Result<Bsp3dNodes, CollisionError> {
    let rows = block(bsp, "bsp3d nodes")?;
    if rows.is_empty() {
        return Ok(if large { Bsp3dNodes::Large(Vec::new()) } else { Bsp3dNodes::Small(Vec::new()) });
    }
    let [designator, plane, back, front] = integers::<Bsp3dNodeFields, 4>(&rows);
    // Halo 3 onward: the packed `node data designator`.
    if let Some(designator) = designator {
        return Ok(Bsp3dNodes::Small((0..rows.len()).map(|row| designator.column.int(row)).collect()));
    }
    // Halo CE, Halo 2 version 0 and the large block: three longs. Halo 2
    // version 1: three words.
    if let Some(back) = back {
        let plane = need(plane, "node plane")?;
        let front = need(front, "node front child")?;
        let child = |column: Integers<'_>, row: usize| if column.width == 2 { halo2_v1_child(column.signed(row) as i16) } else { column.signed(row) };
        let nodes = (0..rows.len()).map(|row| [plane.unsigned(row) as i32, child(back, row), child(front, row)]).collect();
        return Ok(if large { Bsp3dNodes::Large(nodes) } else { Bsp3dNodes::Classic(nodes) });
    }
    // Halo 2 (version 2): the node is an opaque eight bytes in the
    // definitions, the same packing as Halo 3's designator, little-endian:
    // `plane` the word at +0, `back` the signed 24 bits at +2, `front` at +5
    // (`collision_bsp_leaf_from_point` reads `*(int*)(node + 1) >> 8` and
    // `*(int*)(node + 4) >> 8`, H2 tag_test `0x4BFE90`).
    let mut nodes = Vec::with_capacity(rows.len());
    for row in rows.iter() {
        let bytes: [u8; 8] = need(row.raw().get(..8).and_then(|b| b.try_into().ok()), "bsp3d node bytes")?;
        nodes.push(i64::from_le_bytes(bytes));
    }
    Ok(Bsp3dNodes::Small(nodes))
}

/// A Halo 2 version-1 node child (a word) in the codec's convention: `-1`
/// none, another negative word a leaf in its low fifteen bits.
fn halo2_v1_child(word: i16) -> i32 {
    if word == -1 {
        NONE
    } else if word < 0 {
        ((word as u16 as u32 & 0x7FFF) | 0x8000_0000) as i32
    } else {
        word as i32
    }
}

// ---------------------------------------------------------------------------
// Collision planes (a debug view's own planes: Sapien keeps them in a prefs
// file, `map_editor_collision_planes`, format [U])

/// One collision plane: a square of `half_extent` about `point`, facing
/// `normal` (unit). Sapien's own record (`editor_collision_plane_block`,
/// kept in a prefs file) is \[U\]; this is Baboon's.
#[derive(Debug, Clone, PartialEq)]
pub struct CollisionPlane {
    pub name: String,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub half_extent: f32,
}

impl CollisionPlane {
    /// A level plane (facing up) about `point`.
    pub fn level_at(name: String, point: [f32; 3]) -> CollisionPlane {
        CollisionPlane { name, point, normal: [0.0, 0.0, 1.0], half_extent: 2.0 }
    }

    /// Its normal at unit length (up when it has none).
    pub fn unit_normal(&self) -> [f32; 3] {
        unit_above(self.normal, 1e-6).unwrap_or([0.0, 0.0, 1.0])
    }

    /// The square's four corners, in order around it.
    pub fn corners(&self) -> [[f32; 3]; 4] {
        let n = unit_above(self.normal, 1e-6).unwrap_or([0.0, 0.0, 1.0]);
        // Any vector not along the normal gives the square's axes.
        let helper = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = unit_above(blam_tags::math::real_math::cross(helper, n), 1e-6).unwrap_or([1.0, 0.0, 0.0]);
        let v = blam_tags::math::real_math::cross(n, u);
        let h = self.half_extent;
        let at = |a: f32, b: f32| std::array::from_fn(|i| self.point[i] + u[i] * a * h + v[i] * b * h);
        [at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn plane(i: f32, j: f32, k: f32, d: f32) -> RealPlane3d {
        RealPlane3d { i, j, k, d }
    }

    fn pt(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    fn leaf_ref(i: u32) -> i32 {
        (i | 0x8000_0000) as i32
    }

    /// A unit floor square at z = 0 over [0,1]², facing up: solid below,
    /// open above. One node (plane 0: z = 0), back = solid (none), front =
    /// leaf 0, whose one reference on plane 0 resolves straight to surface 0.
    pub(crate) fn floor() -> CollisionBspModel {
        let vertices = vec![pt(0.0, 0.0, 0.0), pt(1.0, 0.0, 0.0), pt(1.0, 1.0, 0.0), pt(0.0, 1.0, 0.0)];
        // Counter-clockwise seen from above; the surface is on each edge's
        // left, so the ring walks forward edges.
        let edges = (0..4u32)
            .map(|i| CollisionEdge {
                start_vertex: i,
                end_vertex: (i + 1) % 4,
                forward_edge: (i + 1) % 4,
                reverse_edge: 0,
                left_surface: 0,
                right_surface: NONE,
            })
            .collect();
        CollisionBspModel {
            planes: vec![plane(0.0, 0.0, 1.0, 0.0)],
            nodes: Bsp3dNodes::Classic(vec![[0, NONE, leaf_ref(0)]]),
            supernodes: None,
            leaves: vec![CollisionLeaf { flags: 0, bsp2d_reference_count: 1, first_bsp2d_reference: 0 }],
            bsp2d_refs: vec![Bsp2dRef { plane: 0, node: leaf_ref(0) }],
            bsp2d_nodes: Vec::new(),
            surfaces: vec![CollisionSurface { plane: 0, first_edge: 0, flags: 0, breakable_surface: -1, material: 0 }],
            edges,
            vertices,
            facing_checked: false,
        }
    }

    fn v(i: f32, j: f32, k: f32) -> RealVector3d {
        RealVector3d { i, j, k }
    }

    #[test]
    fn a_ray_down_onto_the_floor_hits_it_and_a_ray_up_does_not() {
        let bsp = floor();
        let hit = bsp.test_vector(pt(0.5, 0.5, 2.0), v(0.0, 0.0, -4.0), 1.0, CollisionTestFlags::front_facing()).expect("hit");
        assert!((hit.t - 0.5).abs() < 1e-6);
        assert_eq!(hit.surface, 0);
        assert_eq!(hit.leaf, 0);
        assert!((hit.point.z).abs() < 1e-6);
        let n = bsp.hit_normal(&hit);
        assert!(n.k > 0.99);
        // The disagreeing cases: upwards from below is a back face, so only
        // the back-facing flag reports it; a segment stopping short misses.
        assert!(bsp.test_vector(pt(0.5, 0.5, -2.0), v(0.0, 0.0, 4.0), 1.0, CollisionTestFlags::front_facing()).is_none());
        assert!(bsp.test_vector(pt(0.5, 0.5, -2.0), v(0.0, 0.0, 4.0), 1.0, CollisionTestFlags::new(CollisionTestFlags::BACK_FACING)).is_some());
        assert!(bsp.test_vector(pt(0.5, 0.5, 2.0), v(0.0, 0.0, -1.0), 1.0, CollisionTestFlags::front_facing()).is_none());
        assert!(bsp.test_vector(pt(0.5, 0.5, 2.0), v(0.0, 0.0, -4.0), 0.4, CollisionTestFlags::front_facing()).is_none());
    }

    /// The floor with two-sided leaves on both sides of it, each naming the
    /// floor: a crossing goes through the walk's checked path.
    fn two_sided_floor() -> CollisionBspModel {
        let mut bsp = floor();
        bsp.nodes = Bsp3dNodes::Classic(vec![[0, leaf_ref(1), leaf_ref(0)]]);
        let leaf = CollisionLeaf { flags: CollisionLeaf::CONTAINS_TWO_SIDED, bsp2d_reference_count: 1, first_bsp2d_reference: 0 };
        bsp.leaves = vec![leaf, leaf];
        bsp
    }

    #[test]
    fn from_reach_on_the_checked_path_needs_the_vector_to_face_the_surface() {
        let mut bsp = two_sided_floor();
        let f = CollisionTestFlags::front_facing();
        let down = |b: &CollisionBspModel| b.test_vector(pt(0.5, 0.5, 2.0), v(0.0, 0.0, -4.0), 1.0, f);
        let up = |b: &CollisionBspModel| b.test_vector(pt(0.5, 0.5, -2.0), v(0.0, 0.0, 4.0), 1.0, f);
        // Halo 3's walk takes the floor from either side between two-sided
        // leaves.
        assert!(down(&bsp).is_some());
        assert!(up(&bsp).is_some());
        // Reach's takes it only from the side it faces.
        bsp.facing_checked = true;
        assert!(down(&bsp).is_some());
        assert!(up(&bsp).is_none());
    }

    #[test]
    fn invisible_surfaces_are_skipped_only_when_asked() {
        let mut bsp = floor();
        bsp.surfaces[0].flags = CollisionSurface::INVISIBLE;
        let down = |f| bsp.test_vector(pt(0.5, 0.5, 2.0), v(0.0, 0.0, -4.0), 1.0, f);
        assert!(down(CollisionTestFlags::front_facing()).is_some());
        assert!(down(CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE)).is_none());
    }

    /// An absent material's surface does not answer on either path, and the
    /// leaf's next reference on the plane is asked instead.
    #[test]
    fn a_surface_of_an_absent_material_gives_way_to_the_next_reference() {
        use CollisionMaterialState::{ConnectedSeam, Present, UnmappedSeam};
        let f = CollisionTestFlags::front_facing();
        for mut bsp in [floor(), two_sided_floor()] {
            let down = |b: &CollisionBspModel, states: &[CollisionMaterialState]| {
                let materials = CollisionMaterialStates::new(states.iter().copied());
                b.test_vector_with_materials(pt(0.5, 0.5, 2.0), v(0.0, 0.0, -4.0), 1.0, f, &materials).map(|hit| hit.surface)
            };
            assert_eq!(down(&bsp, &[Present]), Some(0));
            assert_eq!(down(&bsp, &[ConnectedSeam]), None);
            assert_eq!(down(&bsp, &[UnmappedSeam]), None);
            assert_eq!(down(&bsp, &[Present, ConnectedSeam]), Some(0), "another material's state");
            // A second surface of material 1 behind the first reference.
            bsp.surfaces.push(CollisionSurface { material: 1, first_edge: 4, ..bsp.surfaces[0] });
            let ring: Vec<_> = bsp.edges.iter().map(|edge| CollisionEdge { forward_edge: edge.forward_edge + 4, left_surface: 1, ..*edge }).collect();
            bsp.edges.extend(ring);
            bsp.bsp2d_refs.push(Bsp2dRef { plane: 0, node: leaf_ref(1) });
            for leaf in &mut bsp.leaves {
                leaf.bsp2d_reference_count = 2;
            }
            assert_eq!(down(&bsp, &[Present, Present]), Some(0));
            assert_eq!(down(&bsp, &[ConnectedSeam, Present]), Some(1));
            assert_eq!(down(&bsp, &[ConnectedSeam, ConnectedSeam]), None);
            // No material at all is always present.
            bsp.surfaces[0].material = -1;
            assert_eq!(down(&bsp, &[ConnectedSeam, ConnectedSeam]), Some(0));
        }
    }

    #[test]
    fn a_point_locates_to_its_leaf() {
        let bsp = floor();
        assert_eq!(bsp.bsp3d_test_point(pt(3.0, 3.0, 1.0)), Some(0));
        assert_eq!(bsp.bsp3d_test_point(pt(0.5, 0.5, -1.0)), None);
    }

    #[test]
    fn the_ring_closes_and_the_projected_point_is_inside_only_within_it() {
        let bsp = floor();
        assert_eq!(bsp.surface_polygon(0).len(), 4);
        // Projection for +z with front facing: (x, y).
        assert!(bsp.surface_test_point(0, 2, true, [0.5, 0.5]));
        assert!(!bsp.surface_test_point(0, 2, true, [1.5, 0.5]));
    }

    #[test]
    fn a_sphere_touches_the_floor_only_within_its_radius() {
        let bsp = floor();
        assert!(bsp.sphere_touches_geometry(pt(0.5, 0.5, 0.2), 0.3));
        assert!(!bsp.sphere_touches_geometry(pt(0.5, 0.5, 0.5), 0.3));
        // Near an edge but off the polygon: the edge test catches it.
        assert!(bsp.sphere_touches_geometry(pt(1.1, 0.5, 0.0), 0.2));
        assert!(!bsp.sphere_touches_geometry(pt(1.5, 0.5, 0.0), 0.2));
    }

    /// `halo2_tag_test` `0x6001E0`: a sphere straddling a plane lists the
    /// back leaf before the front one; one clear of it lists its own side
    /// alone; NONE (solid) is never listed.
    #[test]
    fn sphere_leaves_list_the_back_side_first() {
        let bsp = two_sided_floor();
        assert_eq!(bsp.sphere_leaves(pt(0.5, 0.5, 0.2), 0.3), vec![1, 0]);
        assert_eq!(bsp.sphere_leaves(pt(0.5, 0.5, 0.5), 0.3), vec![0]);
        assert_eq!(bsp.sphere_leaves(pt(0.5, 0.5, -0.5), 0.3), vec![1]);
        // At exactly `r` in front of the plane: the front alone.
        assert_eq!(bsp.sphere_leaves(pt(0.5, 0.5, 0.25), 0.25), vec![0]);
        assert_eq!(floor().sphere_leaves(pt(0.5, 0.5, 0.2), 0.3), vec![0]);
    }

    #[test]
    fn halo2_version_1_children_widen_to_the_codec_convention() {
        assert_eq!(halo2_v1_child(-1), NONE);
        assert_eq!(halo2_v1_child(5), 5);
        assert_eq!(halo2_v1_child(0x8003u16 as i16), leaf_ref(3));
    }
}
