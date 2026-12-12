//! Halo 4's environment collision: the structure BSP's instances as Havok
//! shapes, decoded from `Havok Data[0]/Serialized Per Collision Type Havok
//! Geometry[k]/Serialized Static Havok Data` (a [`havok_tagfile`]), and the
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
//! `0x14168F410`, [`ray_triangle`]): two-sided, with the normal turned
//! toward the ray's start. Of all the hits, the nearest is kept. The MOPP is
//! only Havok's broad phase, so a bounding-volume tree built here stands in
//! for it; it finds the same triangles.
//!
//! Not modelled: objects with Havok physics, which the game's
//! `PhysicsRayCast` also hits (crates, scenery). blam-sim holds no object
//! physics.

// Layers are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::fmt;

use blam_tags::TagStruct;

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

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: [f32; 3],
    max: [f32; 3],
    /// Leaf: first triangle in `order` and count; inner: left child (right
    /// follows the left subtree) with `count` 0.
    first: u32,
    count: u32,
    right: u32,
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
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
}

impl HavokMesh {
    /// The render triangles of triangle `t` (indices into the definition
    /// mesh's triangles; the last index is `3i + 2`).
    pub fn render_triangles_of(&self, t: u32) -> &[u16] {
        let Some(&m) = self.render_mapping.get(t as usize) else { return &[] };
        let (count, offset) = ((m >> 25) as usize, (m & 0x1FF_FFFF) as usize);
        self.render_triangles.get(offset..offset + count).unwrap_or(&[])
    }

    fn build(&mut self) {
        let n = self.triangles.len();
        self.order = (0..n as u32).collect();
        let mut boxes = Vec::with_capacity(n);
        let mut centres = Vec::with_capacity(n);
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for t in &self.triangles {
            let p = t.map(|i| self.vertices[i as usize]);
            let mn: [f32; 3] = std::array::from_fn(|k| p[0][k].min(p[1][k]).min(p[2][k]));
            let mx: [f32; 3] = std::array::from_fn(|k| p[0][k].max(p[1][k]).max(p[2][k]));
            for k in 0..3 {
                lo[k] = lo[k].min(mn[k]);
                hi[k] = hi[k].max(mx[k]);
            }
            boxes.push((mn, mx));
            centres.push(std::array::from_fn::<f32, 3, _>(|k| (mn[k] + mx[k]) * 0.5));
        }
        (self.min, self.max) = (lo, hi);
        self.nodes.clear();
        if n > 0 {
            let mut order = std::mem::take(&mut self.order);
            build_node(&mut self.nodes, &mut order, 0, n, &boxes, &centres);
            self.order = order;
        }
    }

    /// The nearest triangle hit along `from → to` (local space) with a
    /// fraction below `max`, among triangles whose layer is in `layers`.
    fn cast(&self, from: [f32; 3], to: [f32; 3], max: f32, layers: u32) -> Option<(u32, f32, [f32; 3])> {
        if self.nodes.is_empty() || self.layers & layers == 0 {
            return None;
        }
        let d = sub(to, from);
        let inv = d.map(|c| 1.0 / c);
        let mut best: Option<(u32, f32, [f32; 3])> = None;
        let mut best_t = max;
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            let node = self.nodes[i as usize];
            if !slab(from, inv, node.min, node.max, best_t) {
                continue;
            }
            if node.count == 0 {
                stack.push(node.right);
                stack.push(node.first);
                continue;
            }
            for &t in &self.order[node.first as usize..(node.first + node.count) as usize] {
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
        }
        best
    }
}

fn build_node(nodes: &mut Vec<BvhNode>, order: &mut [u32], first: usize, count: usize, boxes: &[([f32; 3], [f32; 3])], centres: &[[f32; 3]]) -> u32 {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &t in &order[first..first + count] {
        let (a, b) = boxes[t as usize];
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(b[k]);
        }
    }
    let index = nodes.len() as u32;
    nodes.push(BvhNode { min: lo, max: hi, first: first as u32, count: count as u32, right: 0 });
    if count <= 4 {
        return index;
    }
    let ext = sub(hi, lo);
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
    let slice = &mut order[first..first + count];
    let mid = count / 2;
    slice.select_nth_unstable_by(mid, |a, b| centres[*a as usize][axis].total_cmp(&centres[*b as usize][axis]));
    let left = build_node(nodes, order, first, mid, boxes, centres);
    let right = build_node(nodes, order, first + mid, count - mid, boxes, centres);
    nodes[index as usize] = BvhNode { min: lo, max: hi, first: left, count: 0, right };
    index
}

fn slab(from: [f32; 3], inv: [f32; 3], min: [f32; 3], max: [f32; 3], max_t: f32) -> bool {
    // A small margin keeps triangles lying in a box face.
    let (mut t0, mut t1) = (0.0f32, max_t);
    for k in 0..3 {
        let (a, b) = ((min[k] - 1e-4 - from[k]) * inv[k], (max[k] + 1e-4 - from[k]) * inv[k]);
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        if a.is_nan() || b.is_nan() {
            // The ray runs along a face plane: inside when the start is.
            if from[k] < min[k] - 1e-4 || from[k] > max[k] + 1e-4 {
                return false;
            }
            continue;
        }
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 > t1 {
            return false;
        }
    }
    true
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `hkpTriangleShape::castRay` (M `0x14168F410`): `n = (b − a) × (c − a)`,
/// `d₀ = (from − a)·n`, `d₁ = (to − from)·n`, fraction `−d₀/d₁`. No hit when
/// both ends lie on one side (`(d₀ + d₁ = 0 or d₀ ≠ 0) and (d₀ + d₁)·d₀ ≥ 0`)
/// or the fraction is not below `max`. The point must pass all three edge
/// tests `((a − p)×(b − p))·n ≥ −10⁻⁴·|n|²` (and the same for `b, c` and
/// `c, a`). The normal is `n/|n|`, turned toward `from`.
pub fn ray_triangle(t: [[f32; 3]; 3], from: [f32; 3], to: [f32; 3], max: f32) -> Option<(f32, [f32; 3])> {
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

    fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
        let u = [q[0], q[1], q[2]];
        let t = cross(u, v).map(|x| 2.0 * x);
        let c = cross(u, t);
        [v[0] + q[3] * t[0] + c[0], v[1] + q[3] * t[1] + c[1], v[2] + q[3] * t[2] + c[2]]
    }

    pub fn to_world(&self, p: [f32; 3]) -> [f32; 3] {
        let r = Self::rotate(self.rotation, [p[0] * self.scale[0], p[1] * self.scale[1], p[2] * self.scale[2]]);
        [r[0] + self.translation[0], r[1] + self.translation[1], r[2] + self.translation[2]]
    }

    pub fn to_local(&self, p: [f32; 3]) -> [f32; 3] {
        let q = self.rotation;
        let r = Self::rotate([-q[0], -q[1], -q[2], q[3]], sub(p, self.translation));
        [r[0] / self.scale[0], r[1] / self.scale[1], r[2] / self.scale[2]]
    }

    /// A local normal in world space (the inverse transpose: divided by the
    /// scale, then rotated), unit length.
    pub fn normal_to_world(&self, n: [f32; 3]) -> [f32; 3] {
        let r = Self::rotate(self.rotation, [n[0] / self.scale[0], n[1] / self.scale[1], n[2] / self.scale[2]]);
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
/// collision type, then its prefabs' placed shapes.
#[derive(Debug, Clone, Default)]
pub struct HavokEnvironment {
    pub compounds: Vec<HavokCompound>,
    /// Per distinct prefab BSP, its compounds per collision type.
    pub prefabs: Vec<Vec<HavokCompound>>,
    pub placements: Vec<HavokPrefabPlacement>,
}

impl HavokEnvironment {
    /// The BSP's `Serialized Per Collision Type Havok Geometry` blobs. A
    /// BSP without them gives an empty environment.
    pub fn from_structure_bsp(root: TagStruct<'_>) -> Result<HavokEnvironment, HavokEnvironmentError> {
        let mut out = HavokEnvironment::default();
        let Some(block) = root
            .field_path("resource interface/raw_resources[0]/raw_items/Havok Data[0]/Serialized Per Collision Type Havok Geometry")
            .and_then(|f| f.as_block())
        else {
            return Ok(out);
        };
        for e in block.iter() {
            let k = e.read_int_any("collision type").unwrap_or(-1) as i32;
            // `Serialized Havok Data` (a MOPP) when present, else `Serialized
            // Static Havok Data` (a static compound), as `AddHavokDataToBSP`
            // tests them.
            let data = |name: &str| e.field(name).and_then(|f| f.as_data()).filter(|b| !b.is_empty());
            let Some(bytes) = data("Serialized Havok Data").or_else(|| data("Serialized Static Havok Data")) else { continue };
            out.compounds.push(HavokCompound::from_bytes(k, bytes)?);
        }
        Ok(out)
    }

    /// Place prefab BSP `prefab` (already in [`Self::prefabs`]) at
    /// `transform` with first instance `user_data`.
    pub fn place_prefab(&mut self, prefab: usize, transform: QsTransform, user_data: u32) {
        let Some(compounds) = self.prefabs.get(prefab) else { return };
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for c in compounds {
            for inst in &c.instances {
                if inst.min[0] > inst.max[0] {
                    continue;
                }
                for corner in 0..8 {
                    let p = [
                        if corner & 1 != 0 { inst.max[0] } else { inst.min[0] },
                        if corner & 2 != 0 { inst.max[1] } else { inst.min[1] },
                        if corner & 4 != 0 { inst.max[2] } else { inst.min[2] },
                    ];
                    let w = transform.to_world(p);
                    for j in 0..3 {
                        lo[j] = lo[j].min(w[j]);
                        hi[j] = hi[j].max(w[j]);
                    }
                }
            }
        }
        self.placements.push(HavokPrefabPlacement { transform, user_data, prefab, min: lo, max: hi });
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
        let d = sub(to, from);
        let inv = d.map(|x| 1.0 / x);
        for pl in &self.placements {
            if !slab(from, inv, pl.min, pl.max, best_t) {
                continue;
            }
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
        best
    }

    /// The render triangles of a hit.
    pub fn render_triangles(&self, hit: &HavokHit) -> &[u16] {
        let compounds = match hit.prefab {
            Some(p) => self.prefabs.get(p).map_or(&[][..], |v| v.as_slice()),
            None => self.compounds.as_slice(),
        };
        compounds.get(hit.compound).and_then(|c| c.meshes.get(hit.mesh)).map_or(&[], |m| m.render_triangles_of(hit.triangle))
    }

    pub fn is_empty(&self) -> bool {
        self.compounds.iter().all(|c| c.instances.is_empty()) && self.placements.is_empty()
    }
}

fn ints(o: &Object, name: &str) -> Vec<i64> {
    match o.get(name) {
        Some(Value::Ints(v)) => v.clone(),
        _ => Vec::new(),
    }
}

impl HavokCompound {
    /// The nearest hit in this compound (its own space), `compound` 0.
    pub fn cast(&self, from: [f32; 3], to: [f32; 3], max: f32, layers: u32) -> Option<HavokHit> {
        let mut best: Option<HavokHit> = None;
        let mut best_t = max;
        let d = sub(to, from);
        let inv = d.map(|x| 1.0 / x);
        for inst in &self.instances {
            if !slab(from, inv, inst.min, inst.max, best_t) {
                continue;
            }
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
            let (min, max) = out.bounds_of(0, &transform);
            out.instances.push(HavokInstance { user_data: 0, transform, shape: 0, min, max });
            return Ok(out);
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
            let (min, max) = out.bounds_of(shape, &transform);
            let user_data = inst.int("userData").unwrap_or(0) as u32;
            out.instances.push(HavokInstance { user_data, transform, shape, min, max });
        }
        Ok(out)
    }

    /// Shape `shape`'s box through `transform`.
    fn bounds_of(&self, shape: usize, transform: &QsTransform) -> ([f32; 3], [f32; 3]) {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &(mi, _) in &self.shapes[shape].parts {
            let m = &self.meshes[mi];
            if m.triangles.is_empty() {
                continue;
            }
            for corner in 0..8 {
                let p = [
                    if corner & 1 != 0 { m.max[0] } else { m.min[0] },
                    if corner & 2 != 0 { m.max[1] } else { m.min[1] },
                    if corner & 4 != 0 { m.max[2] } else { m.min[2] },
                ];
                let w = transform.to_world(p);
                for j in 0..3 {
                    lo[j] = lo[j].min(w[j]);
                    hi[j] = hi[j].max(w[j]);
                }
            }
        }
        (lo, hi)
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
            let storages: Vec<u32> = match o.get("meshStorageDefinitions") {
                Some(Value::Refs(v)) => v.clone(),
                _ => Vec::new(),
            };
            let subparts: Vec<Object> = match o.get("trianglesSubparts") {
                Some(Value::Structs(v)) => v.clone(),
                Some(Value::Struct(s)) => vec![s.clone()],
                _ => Vec::new(),
            };
            if o.get("shapesSubparts").is_some_and(|v| !matches!(v, Value::Structs(s) if s.is_empty())) {
                return Err(HavokEnvironmentError::Unsupported(k, "HaloCompressedMeshShape shapesSubparts".into()));
            }
            if o.get("subpartIndices").is_some_and(|v| !matches!(v, Value::Ints(s) if s.is_empty())) && o.int("useOld") == Some(0) {
                return Err(HavokEnvironmentError::Unsupported(k, "HaloCompressedMeshShape subpartIndices".into()));
            }
            let default_filter = o.int("defaultCollisionFilterInfo").unwrap_or(0) as u32;
            let mut shape = HavokShape::default();
            for sp in &subparts {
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
    let pool = match st.get("VertexPool") {
        Some(Value::Reals(v)) => v.clone(),
        _ => Vec::new(),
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
    let render_mapping = ints(st, "RenderMapping").into_iter().map(|v| v as u32).collect();
    let render_triangles = ints(st, "IORenderTriangleIndices").into_iter().map(|v| v as u16).collect();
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
