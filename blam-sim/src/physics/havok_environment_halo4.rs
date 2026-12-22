//! Halo 4's and Halo 2 Anniversary's environment collision: the structure
//! BSP's instances as Havok shapes, decoded from `Havok Data[0]/Serialized Per Collision Type Havok
//! Geometry[k]/Serialized Static Havok Data` (a [`crate::physics::havok_tagfile`]), and the
//! ray cast `PhysicsRayCast` makes against them.
//!
//! In Halo 4 the environment a ray meets is only these shapes: the game's
//! raycast output takes its BSP hit from a static compound body and nothing
//! else (`PopulateRaycastOutput` X `0x83397A88`, M `0x1405003D0`: category 1
//! bodies, `m_environmentShape` a `STATIC_COMPOUND`), and the geometry
//! sampler asserts that every BSP hit has an instance
//! (`geometry_test_collision_result` X `0x82B07138`: "collision instanced
//! geometry instance index != NONE"). The structure's own collision BSP is
//! not in the Havok world.
//!
//! Each blob holds one `HaloStaticCompoundMeshShape`. Its instances carry an
//! `hkQsTransform` (translation, rotation, scale), a shape, and `userData`,
//! which is the sbsp `instanced geometry instances` index. Each shape is a
//! `HaloMOPPShape` around a `HaloCompressedMeshShape`, whose subparts each
//! name a `HaloMeshSubpartStorage`:
//! - `VertexPool`: the definition-space points;
//! - `IndexPool`: per triangle `a, b, c, info`, with `info & 0x7FF` the
//!   collision material and `info >> 11` the collision type;
//! - `RenderMapping`: per triangle `count << 25 | offset` into
//!   `IORenderTriangleIndices`, which holds the definition mesh's render
//!   triangles.
//!
//! The game's reads of the hit (Sapien M, X the 360 `midnight_tag_debug`):
//! - instance: `GetIOIndexFromGlobalShapeKey` (M `0x140614600`), the
//!   compound instance's `userData` plus the subpart's `userData >> 16`;
//! - layer: M `0x140614400`, type 0 → 1 (environment default), 1 → 28
//!   (invisible wall), 2 → 29 (play collision), 3 → 30 (bullet collision),
//!   31 → the mesh's default filter, else 1;
//! - material: `GetMaterialIndexFromGlobalShapeKey` (M `0x140614730`),
//!   `info & 0x7FF`;
//! - render triangles: `GetRenderTriangleIndicesFromHaloMeshShapeKey`, as
//!   the `RenderMapping` entry above;
//! - storage: the subpart's `userData & 0xFFFF` indexes
//!   `meshStorageDefinitions` (M `0x140614470`).
//!
//! A ray is filtered per triangle by the group filter built from
//! `globals\collision_filter\havok_collision_filter` ([`HavokGroupFilter`]).
//! A triangle is hit as `hkpTriangleShape::castRay` hits it (M
//! `0x14168F410`, `ray_triangle` below): two-sided, with the normal turned
//! toward the ray's start. Of all the hits, the nearest is kept, and of two
//! at one distance the first in the blob's order. The MOPP is only Havok's
//! broad phase, so a [`BoxBvh`] stands in for it, over a mesh's triangles, a
//! compound's instances and the placed prefabs; it finds the same triangles.
//!
//! Not modelled: objects with Havok physics, which the game's
//! `PhysicsRayCast` also hits (crates, scenery). blam-sim holds no object
//! physics.

// Layers are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;
use std::fmt;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::real_math::{Aabb, cross, dot, minus as sub, quaternion_rotate};

use crate::physics::box_bvh::BoxBvh;
use crate::physics::havok_tagfile::{Object, Tagfile, TagfileError, Value};

/// The ray layer of the geometry sampler (`PhysicsRayCastInput(.., 16)`, X
/// `0x82AFAD18` `geometry_test_vector`; M `0x140598040`): `decal`.
pub const LAYER_DECAL: u8 = 16;

/// The ray layer of a particle's collision step (Sapien M `0x1406DC30C`:
/// `PhysicsRayCastInput.layer = 2` in the particle movement update that
/// asserts `&particle->m_position`; layer 2 is
/// `only_collide_with_environment`). With the kit's filter it meets
/// environment default, invisible walls and play collision, not bullet
/// collision.
pub const LAYER_PARTICLE: u8 = 2;

#[derive(Debug, Clone, PartialEq)]
pub enum HavokEnvironmentError {
    Tagfile(i32, TagfileError),
    /// Blob `k` holds no static compound shape.
    NoCompound(i32),
    /// A shape kind the reader does not take (blob, class).
    Unsupported(i32, String),
    Malformed(i32, &'static str),
}

impl fmt::Display for HavokEnvironmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HavokEnvironmentError::Tagfile(k, e) => write!(f, "havok collision type {k}: {e}"),
            HavokEnvironmentError::NoCompound(k) => write!(f, "havok collision type {k}: no static compound shape"),
            HavokEnvironmentError::Unsupported(k, c) => write!(f, "havok collision type {k}: unsupported shape {c}"),
            HavokEnvironmentError::Malformed(k, what) => write!(f, "havok collision type {k}: malformed {what}"),
        }
    }
}

impl std::error::Error for HavokEnvironmentError {}

/// The world's `hkpGroupFilter`, as Halo 4 builds it from the
/// `havok_collision_filter` tag: each group's mask is mirrored (M
/// `0x1406D55B0`: group 0 collides with all; bit `i` of group `v` sets bit
/// `v` of group `i`); then a filter whose layers all collide has every pair
/// of layers 1–30 disabled and each group `n` in 1..31 enabled with its mask
/// minus bits 0 and 31 (M `0x14050F7C0` through `disableCollisionsBetween`
/// M `0x14166D440` and `enableCollisionsBetween` M `0x14166D6C0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HavokGroupFilter {
    pub table: [u32; 32],
}

impl HavokGroupFilter {
    /// From the tag's `groups[].filter` masks.
    pub fn from_group_masks(groups: &[u32]) -> Self {
        let mut g = groups.to_vec();
        let n = g.len().min(32);
        if n > 0 {
            g[0] = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        }
        for v in 0..n {
            for i in 0..n {
                if g[v] >> i & 1 != 0 {
                    g[i] |= 1 << v;
                }
            }
        }
        let mut f = HavokGroupFilter { table: [u32::MAX; 32] };
        f.disable_between(0x7FFF_FFFE, 0x7FFF_FFFE);
        let mut bit = 2u32;
        for layer in 1..31usize {
            let mask = g.get(layer).copied().unwrap_or(0) & 0x7FFF_FFFE;
            if mask != 0 {
                f.enable_between(bit, mask);
            }
            bit = bit.rotate_left(1);
        }
        f
    }

    /// The `groups` block of a `havok_collision_filter` tag.
    pub fn from_tag(root: TagStruct<'_>) -> Option<Self> {
        let groups = root.field("groups")?.as_block()?;
        let masks: Vec<u32> = groups.iter().map(|g| g.field("filter").and_then(|f| f.flag_bits()).unwrap_or(0) as u32).collect();
        Some(Self::from_group_masks(&masks))
    }

    fn enable_between(&mut self, a: u32, b: u32) {
        for i in 0..32 {
            if a >> i & 1 != 0 {
                self.table[i] |= b;
            }
            if b >> i & 1 != 0 {
                self.table[i] |= a;
            }
        }
    }

    fn disable_between(&mut self, a: u32, b: u32) {
        for i in 0..32 {
            if a >> i & 1 != 0 {
                self.table[i] &= !b;
            }
            if b >> i & 1 != 0 {
                self.table[i] &= !a;
            }
        }
    }

    /// `hkpGroupFilter::isCollisionEnabled` for two filter infos in system
    /// group 0 (M `0x14166D880`).
    pub fn collides(&self, a: u8, b: u8) -> bool {
        self.table[usize::from(a & 31)] >> (b & 31) & 1 != 0
    }

    /// The layers a ray of layer `ray` collides with, as a mask.
    pub fn mask_for(&self, ray: u8) -> u32 {
        self.table[usize::from(ray & 31)]
    }
}

/// A triangle's layer from its `info` word (M `0x140614400`).
pub fn triangle_layer(info: u16, default_filter: u32) -> u8 {
    match info >> 11 {
        0 => 1,
        1 => 28,
        2 => 29,
        3 => 30,
        31 => (default_filter & 31) as u8,
        _ => 1,
    }
}

/// How far a box of the broad phase is grown: a triangle lying in a face of
/// its box is still met.
const BOX_PADDING: f32 = 1e-4;

/// The broad phase over `boxes`. A box that holds nothing (a shape without
/// triangles) becomes a point: the cast itself finds nothing there.
fn broad_phase(boxes: impl Iterator<Item = Aabb>) -> BoxBvh {
    let boxes: Vec<Aabb> = boxes.map(|b| if b.is_empty() { Aabb::default() } else { b }).collect();
    BoxBvh::build(&boxes)
}

/// The part of a cast's step `d` that a hit below the fraction `max` can lie
/// on: a hit's fraction is never above 1 either.
fn reach(d: [f32; 3], max: f32) -> [f32; 3] {
    // `min`/`max` (not `clamp`): a NaN limit reads as 1.
    #[allow(clippy::manual_clamp)]
    let t = max.min(1.0).max(0.0);
    d.map(|x| x * t)
}

/// One subpart storage: triangles in definition space.
#[derive(Debug, Clone, Default)]
pub struct HavokMesh {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub info: Vec<u16>,
    pub render_mapping: Vec<u32>,
    pub render_triangles: Vec<u16>,
    /// The mesh's `defaultCollisionFilterInfo` (for type 31).
    pub default_filter: u32,
    /// The layers its triangles are on, as a mask.
    pub layers: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Over `triangles`.
    bvh: BoxBvh,
}

impl HavokMesh {
    /// The render triangles of triangle `t` (indices into the definition
    /// mesh's triangles; the last index is `3i + 2`).
    pub fn render_triangles_of(&self, t: u32) -> &[u16] {
        let Some(&m) = self.render_mapping.get(t as usize) else { return &[] };
        let (count, offset) = ((m >> 25) as usize, (m & 0x1FF_FFFF) as usize);
        self.render_triangles.get(offset..offset + count).unwrap_or(&[])
    }

    /// Its box and its broad phase; every triangle's vertices exist.
    fn build(&mut self) {
        let boxes: Vec<Aabb> = self.triangles.iter().map(|t| Aabb::from_points(t.map(|i| self.vertices[i as usize]))).collect();
        let all = boxes.iter().fold(Aabb::EMPTY, |all, b| all.union(*b));
        (self.min, self.max) = (all.min, all.max);
        self.bvh = broad_phase(boxes.into_iter());
    }

    /// The nearest triangle hit along `from → to` (local space) with a
    /// fraction below `max`, among triangles whose layer is in `layers`.
    fn cast(&self, from: [f32; 3], to: [f32; 3], max: f32, layers: u32) -> Option<(u32, f32, [f32; 3])> {
        if self.triangles.is_empty() || self.layers & layers == 0 {
            return None;
        }
        thread_local! {
            static NEAR: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        }
        NEAR.with_borrow_mut(|near| {
            self.bvh.segment(from, reach(sub(to, from), max), BOX_PADDING, near);
            let mut best: Option<(u32, f32, [f32; 3])> = None;
            let mut best_t = max;
            for &t in near.iter() {
                let layer = triangle_layer(self.info[t as usize], self.default_filter);
                if layers >> layer & 1 == 0 {
                    continue;
                }
                let tri = self.triangles[t as usize].map(|v| self.vertices[v as usize]);
                if let Some((f, n)) = ray_triangle(tri, from, to, best_t) {
                    best_t = f;
                    best = Some((t, f, n));
                }
            }
            best
        })
    }

    fn heap_bytes(&self) -> usize {
        self.vertices.len() * 12 + self.triangles.len() * (12 + BVH_BYTES) + self.info.len() * 2 + self.render_mapping.len() * 4 + self.render_triangles.len() * 2
    }
}

/// About what a broad phase holds per box.
pub(super) const BVH_BYTES: usize = 40;

/// `hkpTriangleShape::castRay` (M `0x14168F410`): `n = (b − a) × (c − a)`,
/// `d₀ = (from − a)·n`, `d₁ = (to − from)·n`, fraction `−d₀/d₁`. No hit when
/// both ends lie on one side (`(d₀ + d₁ = 0 or d₀ ≠ 0) and (d₀ + d₁)·d₀ ≥ 0`)
/// or the fraction is not below `max`. The point must pass all three edge
/// tests `((a − p)×(b − p))·n ≥ −10⁻⁴·|n|²` (and the same for `b, c` and
/// `c, a`). The normal is `n/|n|`, turned toward `from`.
fn ray_triangle(t: [[f32; 3]; 3], from: [f32; 3], to: [f32; 3], max: f32) -> Option<(f32, [f32; 3])> {
    let [a, b, c] = t;
    let n = cross(sub(b, a), sub(c, a));
    let d = sub(to, from);
    let d0 = dot(sub(from, a), n);
    let d1 = dot(n, d);
    let end = d1 + d0;
    let f = -(1.0 / d1 * d0);
    let same_side = (end == 0.0 || d0 != 0.0) && 0.0 <= end * d0;
    if same_side || f.is_nan() || f >= max {
        return None;
    }
    let p = [from[0] + d[0] * f, from[1] + d[1] * f, from[2] + d[2] * f];
    let (ap, bp, cp) = (sub(a, p), sub(b, p), sub(c, p));
    let nn = dot(n, n);
    let e = [dot(cross(ap, bp), n), dot(cross(bp, cp), n), dot(cross(cp, ap), n)];
    if !e.iter().all(|&x| -nn * 1e-4 <= x) {
        return None;
    }
    let scale = if nn > 0.0 { 1.0 / nn.sqrt() } else { 0.0 };
    let s = if d0.is_sign_negative() { -scale } else { scale };
    Some((f, n.map(|x| x * s)))
}

/// An `hkQsTransform`: `world = t + q·(s ⊙ local)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsTransform {
    pub translation: [f32; 3],
    /// `x, y, z, w`.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl QsTransform {
    /// `hkQsTransform_from_matrix4x3`: the matrix's uniform scale, its
    /// basis (`forward`, `left`, `up` as the x, y, z columns) as a rotation.
    pub fn from_matrix(scale: f32, forward: [f32; 3], left: [f32; 3], up: [f32; 3], position: [f32; 3]) -> Self {
        // Columns x = forward, y = left, z = up: m[row][col].
        let m = [[forward[0], left[0], up[0]], [forward[1], left[1], up[1]], [forward[2], left[2], up[2]]];
        let trace = m[0][0] + m[1][1] + m[2][2];
        let q = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s]
        } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
            let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
            [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
        } else if m[1][1] > m[2][2] {
            let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
            [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
        } else {
            let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
            [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s]
        };
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        QsTransform { translation: position, rotation: q.map(|c| c / l), scale: [scale; 3] }
    }

    pub fn to_world(&self, p: [f32; 3]) -> [f32; 3] {
        let r = quaternion_rotate(self.rotation, [p[0] * self.scale[0], p[1] * self.scale[1], p[2] * self.scale[2]]);
        [r[0] + self.translation[0], r[1] + self.translation[1], r[2] + self.translation[2]]
    }

    pub fn to_local(&self, p: [f32; 3]) -> [f32; 3] {
        let q = self.rotation;
        let r = quaternion_rotate([-q[0], -q[1], -q[2], q[3]], sub(p, self.translation));
        [r[0] / self.scale[0], r[1] / self.scale[1], r[2] / self.scale[2]]
    }

    /// The box around `b`'s eight corners through the transform.
    fn box_to_world(&self, b: &Aabb) -> Aabb {
        if b.is_empty() {
            return *b;
        }
        Aabb::from_points((0..8u32).map(|corner| self.to_world(std::array::from_fn(|k| if corner >> k & 1 != 0 { b.max[k] } else { b.min[k] }))))
    }

    /// A local normal in world space (the inverse transpose: divided by the
    /// scale, then rotated), unit length.
    pub fn normal_to_world(&self, n: [f32; 3]) -> [f32; 3] {
        let r = quaternion_rotate(self.rotation, [n[0] / self.scale[0], n[1] / self.scale[1], n[2] / self.scale[2]]);
        let l = dot(r, r).sqrt();
        if l > 0.0 { r.map(|x| x / l) } else { r }
    }
}

/// A shape: its subparts' meshes and instance offsets.
#[derive(Debug, Clone, Default)]
pub struct HavokShape {
    /// `(mesh, instance offset)` per subpart.
    pub parts: Vec<(usize, u32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct HavokInstance {
    /// The compound instance's `userData`.
    pub user_data: u32,
    pub transform: QsTransform,
    pub shape: usize,
    /// World bounds of the shape through the transform.
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// One collision type's static compound.
#[derive(Debug, Clone, Default)]
pub struct HavokCompound {
    pub collision_type: i32,
    pub instances: Vec<HavokInstance>,
    pub shapes: Vec<HavokShape>,
    pub meshes: Vec<HavokMesh>,
    /// Over `instances`.
    bvh: BoxBvh,
}

/// Where a ray met the environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HavokHit {
    pub t: f32,
    pub point: [f32; 3],
    /// World normal, unit, toward the ray's start.
    pub normal: [f32; 3],
    /// The sbsp instance (`userData` + the subpart's offset).
    pub instance: u32,
    /// The prefab BSP (index into [`HavokEnvironment::prefabs`]) the hit
    /// shape belongs to, `None` for the level's own.
    pub prefab: Option<usize>,
    pub compound: usize,
    pub mesh: usize,
    pub triangle: u32,
    pub material: u16,
    pub layer: u8,
}

/// A prefab reference's place in the environment: what
/// `PrefabBuilder::AddHavokDataToBSP` / `AddHavokInstanceToBSP` (X
/// `0x82DE64E0`, `0x82DE5C90`) add for each `external references` element
/// whose `override flags` and `instance flags Mask` do not both set `render
/// only`: the prefab BSP's shapes per collision type, placed by the
/// reference's matrix (`hkQsTransform_from_matrix4x3`), with `userData` the
/// level's instance count when the reference was merged (its first merged
/// instance; X `0x82DE7B20` passes `structure_bsp + 628`).
#[derive(Debug, Clone, Copy)]
pub struct HavokPrefabPlacement {
    pub transform: QsTransform,
    pub user_data: u32,
    /// Index into [`HavokEnvironment::prefabs`].
    pub prefab: usize,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// A structure BSP's Havok environment: its own compounds, one per
/// collision type, then its prefabs' placed shapes. Cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct HavokEnvironment {
    pub compounds: Arc<[HavokCompound]>,
    /// Per distinct prefab BSP, its compounds per collision type.
    pub prefabs: Arc<[Arc<[HavokCompound]>]>,
    pub placements: Arc<[HavokPrefabPlacement]>,
    /// Over `placements`.
    placement_bvh: Arc<BoxBvh>,
}

impl HavokEnvironment {
    /// The BSP's `Serialized Per Collision Type Havok Geometry` blobs. A
    /// BSP without them gives an empty environment. A blob that cannot be
    /// read is left out, the others stay; the first such error is given
    /// beside them.
    pub(super) fn from_structure_bsp(root: TagStruct<'_>) -> (HavokEnvironment, Option<HavokEnvironmentError>) {
        let mut out = HavokEnvironment::default();
        let Some(block) = root
            .field_path("resource interface/raw_resources[0]/raw_items/Havok Data[0]/Serialized Per Collision Type Havok Geometry")
            .and_then(|f| f.as_block())
        else {
            return (out, None);
        };
        let mut compounds = Vec::with_capacity(block.len());
        let mut unreadable = None;
        for e in block.iter() {
            let k = e.read_int_any("collision type").unwrap_or(-1) as i32;
            // `Serialized Havok Data` (a MOPP) when present, else `Serialized
            // Static Havok Data` (a static compound), as `AddHavokDataToBSP`
            // tests them.
            let data = |name: &str| e.field(name).and_then(|f| f.as_data()).filter(|b| !b.is_empty());
            let Some(bytes) = data("Serialized Havok Data").or_else(|| data("Serialized Static Havok Data")) else { continue };
            match HavokCompound::from_bytes(k, bytes) {
                Ok(compound) => compounds.push(compound),
                Err(error) => unreadable = unreadable.or(Some(error)),
            }
        }
        out.compounds = compounds.into();
        (out, unreadable)
    }

    /// The same environment with prefab BSPs' shapes in it: `prefabs` is each
    /// distinct prefab's compounds, a placement the index of its prefab
    /// there, its transform and its `userData`.
    pub(super) fn with_prefabs(&self, prefabs: Vec<Arc<[HavokCompound]>>, placements: &[(usize, QsTransform, u32)]) -> HavokEnvironment {
        let placements: Vec<HavokPrefabPlacement> = placements
            .iter()
            .filter_map(|&(prefab, transform, user_data)| {
                let instances = prefabs.get(prefab)?.iter().flat_map(|c| &c.instances);
                let bounds = instances.fold(Aabb::EMPTY, |all, i| all.union(transform.box_to_world(&Aabb { min: i.min, max: i.max })));
                Some(HavokPrefabPlacement { transform, user_data, prefab, min: bounds.min, max: bounds.max })
            })
            .collect();
        HavokEnvironment {
            compounds: Arc::clone(&self.compounds),
            prefabs: prefabs.into(),
            placement_bvh: Arc::new(broad_phase(placements.iter().map(|p| Aabb { min: p.min, max: p.max }))),
            placements: placements.into(),
        }
    }

    /// The nearest hit along `from → to` with a fraction below `max`, for a
    /// ray whose layer collides with the triangle layers in `layers`.
    pub fn cast(&self, from: [f32; 3], to: [f32; 3], max: f32, layers: u32) -> Option<HavokHit> {
        let mut best: Option<HavokHit> = None;
        let mut best_t = max;
        for (ci, c) in self.compounds.iter().enumerate() {
            if let Some(h) = c.cast(from, to, best_t, layers) {
                best_t = h.t;
                best = Some(HavokHit { compound: ci, ..h });
            }
        }
        if self.placements.is_empty() {
            return best;
        }
        thread_local! {
            static NEAR: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        }
        let d = sub(to, from);
        NEAR.with_borrow_mut(|near| {
            self.placement_bvh.segment(from, reach(d, best_t), BOX_PADDING, near);
            for pl in near.iter().filter_map(|&i| self.placements.get(i as usize)) {
                let (lf, lt) = (pl.transform.to_local(from), pl.transform.to_local(to));
                for (ci, c) in self.prefabs[pl.prefab].iter().enumerate() {
                    if let Some(h) = c.cast(lf, lt, best_t, layers) {
                        best_t = h.t;
                        best = Some(HavokHit {
                            point: [from[0] + d[0] * h.t, from[1] + d[1] * h.t, from[2] + d[2] * h.t],
                            normal: pl.transform.normal_to_world(h.normal),
                            instance: pl.user_data.wrapping_add(h.instance),
                            prefab: Some(pl.prefab),
                            compound: ci,
                            ..h
                        });
                    }
                }
            }
        });
        best
    }

    /// The render triangles of a hit.
    pub fn render_triangles(&self, hit: &HavokHit) -> &[u16] {
        let compounds = match hit.prefab {
            Some(p) => self.prefabs.get(p).map_or(&[][..], |v| &v[..]),
            None => &self.compounds[..],
        };
        compounds.get(hit.compound).and_then(|c| c.meshes.get(hit.mesh)).map_or(&[], |m| m.render_triangles_of(hit.triangle))
    }

    pub fn is_empty(&self) -> bool {
        self.compounds.iter().all(|c| c.instances.is_empty()) && self.placements.is_empty()
    }

    /// The heap bytes of the BSP's own shapes; a prefab's count with its BSP.
    pub(super) fn heap_bytes(&self) -> usize {
        let instance = std::mem::size_of::<HavokInstance>() + BVH_BYTES;
        self.compounds.iter().map(|c| c.instances.len() * instance + c.meshes.iter().map(HavokMesh::heap_bytes).sum::<usize>()).sum::<usize>()
            + self.placements.len() * (std::mem::size_of::<HavokPrefabPlacement>() + BVH_BYTES)
    }
}

fn ints<'a>(o: &'a Object, name: &str) -> &'a [i64] {
    match o.get(name) {
        Some(Value::Ints(v)) => v,
        _ => &[],
    }
}

impl HavokCompound {
    /// The nearest hit in this compound (its own space), `compound` 0.
    pub fn cast(&self, from: [f32; 3], to: [f32; 3], max: f32, layers: u32) -> Option<HavokHit> {
        if self.instances.is_empty() {
            return None;
        }
        thread_local! {
            static NEAR: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        }
        let d = sub(to, from);
        NEAR.with_borrow_mut(|near| {
            self.bvh.segment(from, reach(d, max), BOX_PADDING, near);
            let mut best: Option<HavokHit> = None;
            let mut best_t = max;
            for inst in near.iter().filter_map(|&i| self.instances.get(i as usize)) {
                let (lf, lt) = (inst.transform.to_local(from), inst.transform.to_local(to));
                for &(mi, offset) in &self.shapes[inst.shape].parts {
                    let mesh = &self.meshes[mi];
                    if let Some((tri, f, n)) = mesh.cast(lf, lt, best_t, layers) {
                        best_t = f;
                        let info = mesh.info[tri as usize];
                        best = Some(HavokHit {
                            t: f,
                            point: [from[0] + d[0] * f, from[1] + d[1] * f, from[2] + d[2] * f],
                            normal: inst.transform.normal_to_world(n),
                            instance: inst.user_data.wrapping_add(offset),
                            prefab: None,
                            compound: 0,
                            mesh: mi,
                            triangle: tri,
                            material: info & 0x7FF,
                            layer: triangle_layer(info, mesh.default_filter),
                        });
                    }
                }
            }
            best
        })
    }

    /// A blob: a static compound (its instances), or a MOPP shape (one
    /// instance at the identity with `userData` 0).
    pub fn from_bytes(k: i32, bytes: &[u8]) -> Result<HavokCompound, HavokEnvironmentError> {
        let tf = Tagfile::read(bytes).map_err(|e| HavokEnvironmentError::Tagfile(k, e))?;
        let mut out = HavokCompound { collision_type: k, ..HavokCompound::default() };
        let mut shape_of: Vec<(u32, usize)> = Vec::new();
        let mut mesh_of: Vec<(u32, usize)> = Vec::new();
        let Some(compound) = tf.objects.iter().find(|o| tf.is_a(o, "hkpStaticCompoundShape")) else {
            // The first object is the root a MOPP blob was written from.
            if !tf.objects.first().is_some_and(|o| tf.is_a(o, "hkpMoppBvTreeShape")) {
                return Err(HavokEnvironmentError::NoCompound(k));
            }
            let shape = read_shape(&tf, k, 1, &mut out.meshes, &mut mesh_of)?;
            out.shapes.push(shape);
            let transform = QsTransform { translation: [0.0; 3], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3] };
            out.place(0, transform, 0);
            return Ok(out.with_broad_phase());
        };
        let instances = match compound.get("instances") {
            Some(Value::Structs(v)) => v.as_slice(),
            Some(Value::Struct(o)) => std::slice::from_ref(o),
            _ => &[],
        };
        for inst in instances {
            let t = inst.vector("transform").filter(|t| t.len() >= 12).ok_or(HavokEnvironmentError::Malformed(k, "instance transform"))?;
            let transform = QsTransform { translation: [t[0], t[1], t[2]], rotation: [t[4], t[5], t[6], t[7]], scale: [t[8], t[9], t[10]] };
            let shape_ref = inst.reference("shape").ok_or(HavokEnvironmentError::Malformed(k, "instance shape"))?;
            let shape = match shape_of.iter().find(|(r, _)| *r == shape_ref) {
                Some(&(_, s)) => s,
                None => {
                    let s = read_shape(&tf, k, shape_ref, &mut out.meshes, &mut mesh_of)?;
                    out.shapes.push(s);
                    shape_of.push((shape_ref, out.shapes.len() - 1));
                    out.shapes.len() - 1
                }
            };
            out.place(shape, transform, inst.int("userData").unwrap_or(0) as u32);
        }
        Ok(out.with_broad_phase())
    }

    /// One more instance: shape `shape` at `transform`.
    fn place(&mut self, shape: usize, transform: QsTransform, user_data: u32) {
        let meshes = self.shapes[shape].parts.iter().map(|&(mesh, _)| &self.meshes[mesh]);
        let bounds = meshes.fold(Aabb::EMPTY, |all, m| all.union(transform.box_to_world(&Aabb { min: m.min, max: m.max })));
        self.instances.push(HavokInstance { user_data, transform, shape, min: bounds.min, max: bounds.max });
    }

    /// All instances are placed: their broad phase.
    fn with_broad_phase(mut self) -> Self {
        self.bvh = broad_phase(self.instances.iter().map(|i| Aabb { min: i.min, max: i.max }));
        self
    }
}

/// A shape reference down to its meshes: MOPP → its single child; a
/// compressed mesh → its subparts.
fn read_shape(tf: &Tagfile, k: i32, r: u32, meshes: &mut Vec<HavokMesh>, mesh_of: &mut Vec<(u32, usize)>) -> Result<HavokShape, HavokEnvironmentError> {
    let mut o = tf.object(r).ok_or(HavokEnvironmentError::Malformed(k, "shape reference"))?;
    for _ in 0..4 {
        if tf.is_a(o, "hkpMoppBvTreeShape") {
            let child = o.object("child").and_then(|c| c.reference("childShape")).ok_or(HavokEnvironmentError::Malformed(k, "MOPP child"))?;
            o = tf.object(child).ok_or(HavokEnvironmentError::Malformed(k, "MOPP child"))?;
            continue;
        }
        if tf.is_a(o, "HaloCompressedMeshShape") {
            let storages: &[u32] = match o.get("meshStorageDefinitions") {
                Some(Value::Refs(v)) => v,
                _ => &[],
            };
            let subparts: &[Object] = match o.get("trianglesSubparts") {
                Some(Value::Structs(v)) => v,
                Some(Value::Struct(s)) => std::slice::from_ref(s),
                _ => &[],
            };
            if o.get("shapesSubparts").is_some_and(|v| !matches!(v, Value::Structs(s) if s.is_empty())) {
                return Err(HavokEnvironmentError::Unsupported(k, "HaloCompressedMeshShape shapesSubparts".into()));
            }
            if o.get("subpartIndices").is_some_and(|v| !matches!(v, Value::Ints(s) if s.is_empty())) && o.int("useOld") == Some(0) {
                return Err(HavokEnvironmentError::Unsupported(k, "HaloCompressedMeshShape subpartIndices".into()));
            }
            let default_filter = o.int("defaultCollisionFilterInfo").unwrap_or(0) as u32;
            let mut shape = HavokShape::default();
            for sp in subparts {
                let user = sp.int("userData").unwrap_or(0) as u64;
                let storage = storages.get((user & 0xFFFF) as usize).copied().ok_or(HavokEnvironmentError::Malformed(k, "subpart storage"))?;
                let index_stride = (sp.int("indexStriding").unwrap_or(8) / 2).max(4) as usize;
                if sp.int("vertexStriding").unwrap_or(12) != 12 {
                    return Err(HavokEnvironmentError::Unsupported(k, "vertex striding".into()));
                }
                let key = storage;
                let mi = match mesh_of.iter().find(|(s, _)| *s == key) {
                    Some(&(_, mi)) => mi,
                    None => {
                        let st = tf.object(storage).ok_or(HavokEnvironmentError::Malformed(k, "storage"))?;
                        let mesh = read_storage(st, k, index_stride, default_filter)?;
                        meshes.push(mesh);
                        mesh_of.push((key, meshes.len() - 1));
                        meshes.len() - 1
                    }
                };
                shape.parts.push((mi, (user >> 16) as u32));
            }
            return Ok(shape);
        }
        return Err(HavokEnvironmentError::Unsupported(k, tf.class_name(o).to_string()));
    }
    Err(HavokEnvironmentError::Malformed(k, "shape chain"))
}

fn read_storage(st: &Object, k: i32, stride: usize, default_filter: u32) -> Result<HavokMesh, HavokEnvironmentError> {
    let pool: &[f32] = match st.get("VertexPool") {
        Some(Value::Reals(v)) => v,
        _ => &[],
    };
    let vertices: Vec<[f32; 3]> = pool.as_chunks::<3>().0.to_vec();
    let index = ints(st, "IndexPool");
    let mut triangles = Vec::with_capacity(index.len() / stride);
    let mut info = Vec::with_capacity(index.len() / stride);
    for c in index.chunks_exact(stride) {
        let t = [c[0] as u16 as u32, c[1] as u16 as u32, c[2] as u16 as u32];
        if t.iter().any(|&v| v as usize >= vertices.len()) {
            return Err(HavokEnvironmentError::Malformed(k, "triangle index"));
        }
        triangles.push(t);
        info.push(c[3] as u16);
    }
    let render_mapping = ints(st, "RenderMapping").iter().map(|&v| v as u32).collect();
    let render_triangles = ints(st, "IORenderTriangleIndices").iter().map(|&v| v as u16).collect();
    let layers = info.iter().fold(0u32, |m, &i| m | 1 << triangle_layer(i, default_filter));
    let mut mesh = HavokMesh { vertices, triangles, info, render_mapping, render_triangles, default_filter, layers, ..HavokMesh::default() };
    mesh.build();
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_is_two_sided_and_faces_the_start() {
        let t = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (f, n) = ray_triangle(t, [0.2, 0.2, 1.0], [0.2, 0.2, -1.0], 1.0).unwrap();
        assert!((f - 0.5).abs() < 1e-6);
        assert_eq!(n, [0.0, 0.0, 1.0]);
        // From below: still a hit, the normal turned down.
        let (_, n) = ray_triangle(t, [0.2, 0.2, -1.0], [0.2, 0.2, 1.0], 1.0).unwrap();
        assert_eq!(n, [0.0, 0.0, -1.0]);
        // Control: outside the edges, or not reaching the plane.
        assert!(ray_triangle(t, [0.8, 0.8, 1.0], [0.8, 0.8, -1.0], 1.0).is_none());
        assert!(ray_triangle(t, [0.2, 0.2, 1.0], [0.2, 0.2, 0.5], 1.0).is_none());
        // A nearer hit already found wins.
        assert!(ray_triangle(t, [0.2, 0.2, 1.0], [0.2, 0.2, -1.0], 0.4).is_none());
    }

    /// Valhalla's filter masks for layers 1, 16, 28, 29 and 30 (the kit's
    /// tag): the decal ray reaches environment default and bullet
    /// collision only. Control: the play-collision layer 29 itself collides
    /// with 28 and 29.
    #[test]
    fn decal_rays_hit_default_and_bullet_layers() {
        let mut g = vec![0u32; 31];
        g[1] = 0x3F83_FC7D;
        g[16] = 0x4000_0003;
        g[28] = 0x3382_FC7F;
        g[29] = 0x3B82_FC7F;
        g[30] = 0x4401_0001;
        let f = HavokGroupFilter::from_group_masks(&g);
        let decal = f.mask_for(LAYER_DECAL);
        assert!(decal >> 1 & 1 != 0);
        assert!(decal >> 30 & 1 != 0);
        assert!(decal >> 28 & 1 == 0);
        assert!(decal >> 29 & 1 == 0);
        assert!(f.collides(29, 28) && f.collides(29, 29));
    }

    /// The particle layer (2) with the kit's masks for 1, 2, 28, 29, 30
    /// meets default, invisible-wall and play-collision triangles, not
    /// bullet collision. Control: the decal layer meets bullet collision.
    #[test]
    fn particle_rays_hit_play_collision_not_bullet() {
        let mut g = vec![0u32; 31];
        g[1] = 0x3F83_FC7D;
        g[2] = 0x3000_0003;
        g[16] = 0x4000_0003;
        g[28] = 0x3382_FC7F;
        g[29] = 0x3B82_FC7F;
        g[30] = 0x4401_0001;
        let f = HavokGroupFilter::from_group_masks(&g);
        let m = f.mask_for(LAYER_PARTICLE);
        assert!(m >> 1 & 1 != 0 && m >> 28 & 1 != 0 && m >> 29 & 1 != 0);
        assert!(m >> 30 & 1 == 0);
        assert!(f.mask_for(LAYER_DECAL) >> 30 & 1 != 0);
    }

    /// A floor of `n × n` squares of two triangles at height `z`, all on the
    /// environment's default layer.
    fn floor(n: u32, z: f32) -> HavokMesh {
        let mut mesh = HavokMesh::default();
        for y in 0..n {
            for x in 0..n {
                let first = mesh.vertices.len() as u32;
                let (x, y) = (x as f32, y as f32);
                mesh.vertices.extend([[x, y, z], [x + 1.0, y, z], [x, y + 1.0, z], [x + 1.0, y + 1.0, z]]);
                mesh.triangles.extend([[first, first + 1, first + 2], [first + 1, first + 3, first + 2]]);
                mesh.info.extend([0, 0]);
            }
        }
        mesh.layers = 1 << triangle_layer(0, 0);
        mesh.build();
        mesh
    }

    fn at(translation: [f32; 3]) -> QsTransform {
        QsTransform { translation, rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3] }
    }

    /// The broad phases find what a scan of every instance and triangle
    /// finds; of two instances at one place the first is hit; a placed
    /// prefab nearer than the BSP's own shapes wins, with its own instance
    /// numbers. Control: with the layer's bit off nothing is met.
    #[test]
    fn a_cast_meets_the_nearest_of_instances_and_prefabs() {
        let mut own = HavokCompound { shapes: vec![HavokShape { parts: vec![(0, 0)] }], meshes: vec![floor(8, 0.0)], ..HavokCompound::default() };
        for i in 0..40u32 {
            own.place(0, at([(i % 10) as f32 * 8.0, (i / 10) as f32 * 8.0, 0.0]), i);
        }
        own.place(0, at([0.0; 3]), 99);
        let own = own.with_broad_phase();
        let env = HavokEnvironment { compounds: [own.clone()].into(), ..HavokEnvironment::default() };
        let layers = 1u32 << 1;
        for k in 0..400u32 {
            let from = [(k % 20) as f32 * 4.0 + 0.3, (k / 20) as f32 * 1.6 + 0.2, 5.0];
            let to = [from[0] + 3.0, from[1] - 1.0, -5.0];
            let mut scan: Option<(f32, u32)> = None;
            for inst in &own.instances {
                let (lf, lt) = (inst.transform.to_local(from), inst.transform.to_local(to));
                for t in &own.meshes[0].triangles {
                    let tri = t.map(|v| own.meshes[0].vertices[v as usize]);
                    if let Some((f, _)) = ray_triangle(tri, lf, lt, scan.map_or(1.0, |s| s.0)) {
                        scan = Some((f, inst.user_data));
                    }
                }
            }
            assert_eq!(env.cast(from, to, 1.0, layers).map(|h| (h.t, h.instance)), scan, "cast {k}");
        }
        let hit = env.cast([0.4, 0.4, 5.0], [0.4, 0.4, -5.0], 1.0, layers).unwrap();
        assert_eq!((hit.instance, hit.prefab), (0, None), "not 99, which lies in the same place");
        assert!(env.cast([0.4, 0.4, 5.0], [0.4, 0.4, -5.0], 1.0, 1 << 30).is_none());

        let placed = env.with_prefabs(vec![Arc::clone(&env.compounds)], &[(0, at([0.0, 0.0, 2.0]), 1000)]);
        let hit = placed.cast([12.4, 0.4, 5.0], [12.4, 0.4, -5.0], 1.0, layers).unwrap();
        assert_eq!((hit.instance, hit.prefab), (1001, Some(0)));
        assert!((hit.point[2] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn qs_transform_round_trips() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let t = QsTransform { translation: [10.0, 20.0, 30.0], rotation: [0.0, 0.0, h, h], scale: [2.0, 2.0, 2.0] };
        let w = t.to_world([1.0, 0.0, 0.0]);
        assert!((w[0] - 10.0).abs() < 1e-5 && (w[1] - 22.0).abs() < 1e-5 && (w[2] - 30.0).abs() < 1e-5);
        let l = t.to_local(w);
        assert!((l[0] - 1.0).abs() < 1e-5 && l[1].abs() < 1e-5);
    }
}
