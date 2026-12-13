//! Halo 3's physics bounding sphere for a crate with more than one Havok
//! rigid body: the physics model's shapes, the Havok bodies the engine makes
//! of them, each body's broad-phase box (Havok 4.5.0.3-h3's `hk3AxisSweep`,
//! quantized), and the sphere round their union. Read in H3 MCC Sapien
//! (`halo3_sapien.exe`, S) and halo3.dll (G, through Ares).
//!
//! - **When.** `object_compute_bounding_sphere_recursive` (S `0x140946F90`):
//!   a crate (type 10) connected to physics (flag `0x80`, set by
//!   `object_reconnect_to_physics` S `0x140951980`, which `object_new` S
//!   `0x14094F080` calls for every object) asks
//!   `calculate_physics_bounding_sphere` (S `0x1404E6AF0`): the definition
//!   stores no radius (runtime flag 2, set by the object postprocess S
//!   `0x1409AB180` when the stored radius is above 0, is clear) and the Havok
//!   component holds **more than one** rigid body. Else the definition's sphere.
//! - **The sphere.** Centre the box's centre, radius `|half extents| + 0.001`
//!   ([`physics_bounding_sphere`]).
//! - **The box.** `calculate_physics_bounding_box` (S `0x1404E6840`): each
//!   Havok body's broad-phase box (vtable +80, S `0x140BFEC30`), every side
//!   grown by the largest `bounding sphere pad` of the physics-model bodies it
//!   holds; their union.
//! - **A body's broad-phase box.** Added in S `0x140BAC690`:
//!   `shape->getAabb(transform, 0.5 × collision tolerance)` ([`shape_aabb`]),
//!   then quantized by the 3-axis sweep ([`AxisSweep`]).
//! - **The bodies.** `build_physics_model_component` (S `0x1404E2030`, G
//!   `0x180328410`) and `build_physics_model_rigid_body_shape` (S
//!   `0x1404E2A50`, G `0x180328D50`): [`havok_bodies`].
//!
//! Where the bodies stand: a placed crate's Havok bodies are added at its
//! node matrices as placed. Sapien steps physics while its window is active
//! (`game_tick` S `0x140427520` → `havok_update` S `0x140447980`); islands
//! whose objects were all placed `create at rest` are made inactive at load
//! (`havok_set_initial_simulation_island_activity`, G `0x1802D59B0`) and keep
//! the boxes they were added with. Others simulate (gravity, constraints);
//! the caller decides what to do with those (the placed pose is their value
//! before the first step).

use blam_tags::TagStruct;

/// A point or vector.
pub type V3 = [f32; 3];

/// `k_havok_collision_tolerance` (G `g_havok_constants`, S `0x14134EB18`).
pub const HALO3_HAVOK_COLLISION_TOLERANCE: f32 = 0.0328;

/// Sapien's game tick rate: the vblank rate 60 over the interval 1
/// (S `0x1403BEDB0`).
pub const HALO3_SAPIEN_TICK_RATE: i32 = 60;

/// The world's collision tolerance (`havok_initialize_havok_world`, S
/// `0x140445B20`): `0.0328 × 1 / (int)(tick rate / 30)`.
pub fn halo3_world_collision_tolerance(tick_rate: i32) -> f32 {
    let divisor = (tick_rate / 30).max(1);
    HALO3_HAVOK_COLLISION_TOLERANCE * (1.0 / divisor as f32)
}

/// `hkWorldCinfo::m_broadPhaseWorldAabb` (S `0x140E9D1E0` / `0x140E9D1D0`):
/// ±(2000 + 64).
pub const HALO3_BROADPHASE_EXTENT: f32 = 2064.0;

/// The extra radius `calculate_physics_bounding_sphere` adds
/// (`_valid_real_epsilon`).
pub const PHYSICS_SPHERE_EPSILON: f32 = 0.001;

/// An axis-aligned box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: V3,
    pub max: V3,
}

impl Aabb {
    /// The smallest box holding both.
    pub fn union(&self, other: &Aabb) -> Aabb {
        Aabb { min: std::array::from_fn(|i| self.min[i].min(other.min[i])), max: std::array::from_fn(|i| self.max[i].max(other.max[i])) }
    }

    /// Grown by `pad` on every side.
    pub fn grown(&self, pad: f32) -> Aabb {
        if pad == 0.0 {
            return *self;
        }
        Aabb { min: self.min.map(|v| v - pad), max: self.max.map(|v| v + pad) }
    }
}

/// An `hkTransform`: rotation columns (forward, left, up) and a translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HkTransform {
    pub axes: [V3; 3],
    pub translation: V3,
}

impl HkTransform {
    pub const IDENTITY: HkTransform = HkTransform { axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], translation: [0.0; 3] };

    /// The rotation applied to `v`, Havok's lane order:
    /// `(c1·y + c0·x) + c2·z`.
    pub fn rotate(&self, v: V3) -> V3 {
        let [c0, c1, c2] = self.axes;
        std::array::from_fn(|i| (c1[i] * v[1] + c0[i] * v[0]) + c2[i] * v[2])
    }

    /// `v` placed: `(c1·y + c0·x) + (c2·z + t)`.
    pub fn apply(&self, v: V3) -> V3 {
        let [c0, c1, c2] = self.axes;
        std::array::from_fn(|i| (c1[i] * v[1] + c0[i] * v[0]) + (c2[i] * v[2] + self.translation[i]))
    }

    /// `self × other` (`hkTransform::setMul`).
    pub fn mul(&self, other: &HkTransform) -> HkTransform {
        HkTransform { axes: other.axes.map(|c| self.rotate(c)), translation: self.apply(other.translation) }
    }

    /// From a matrix with scaled axes (`[x axis, y axis, z axis, translation]`,
    /// column-major): the axes normalized, as `hkTransform_from_matrix4x3`
    /// keeps the rotation and drops the scale.
    pub fn from_scaled_columns(m: &[f32; 12]) -> HkTransform {
        let axis = |k: usize| {
            let v = [m[3 * k], m[3 * k + 1], m[3 * k + 2]];
            let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if length > 0.0 { v.map(|c| c / length) } else { v }
        };
        HkTransform { axes: [axis(0), axis(1), axis(2)], translation: [m[9], m[10], m[11]] }
    }
}

/// A physics model shape as the runtime builds it.
#[derive(Debug, Clone, PartialEq)]
pub enum HavokShape {
    /// `hkSphereShape` (`radius` the sphere's).
    Sphere { radius: f32 },
    /// `hkCapsuleShape`: its two end centres.
    Capsule { radius: f32, bottom: V3, top: V3 },
    /// `hkBoxShape`, centred on its origin.
    Box { radius: f32, half_extents: V3 },
    /// `hkConvexVerticesShape`: its cached local box.
    ConvexVertices { radius: f32, aabb_center: V3, aabb_half_extents: V3 },
    /// `hkConvexTranslateShape`.
    ConvexTranslate { child: Box<HavokShape>, translation: V3 },
    /// `hkConvexTransformShape`.
    ConvexTransform { child: Box<HavokShape>, transform: HkTransform },
    /// `hkTransformShape`.
    Transform { child: Box<HavokShape>, transform: HkTransform },
    /// `hkListShape`.
    List(Vec<HavokShape>),
    /// `hkMoppBvTreeShape`: its child.
    Mopp(Box<HavokShape>),
}

/// `getAabb(localToWorld, tolerance)` of each shape (vtable +48 in S):
/// box `0x140B67D40`, sphere `0x140B65F50`, capsule `0x140B5B990`, convex
/// vertices `0x140B68DE0`, convex translate `0x140B67600`, convex transform
/// `0x140B66C00`, transform `0x140B66120`, list `0x140B64F90`, MOPP
/// `0x140B65AB0`.
pub fn shape_aabb(shape: &HavokShape, t: &HkTransform, tolerance: f32) -> Aabb {
    let [c0, c1, c2] = t.axes;
    match shape {
        HavokShape::Sphere { radius } => {
            let r = tolerance + radius;
            Aabb { min: t.translation.map(|v| v - r), max: t.translation.map(|v| v + r) }
        }
        HavokShape::Capsule { radius, bottom, top } => {
            let r = tolerance + radius;
            let (a, b) = (t.apply(*top), t.apply(*bottom));
            Aabb { min: std::array::from_fn(|i| b[i].min(a[i]) - r), max: std::array::from_fn(|i| b[i].max(a[i]) + r) }
        }
        HavokShape::Box { radius, half_extents: h } => {
            let r = tolerance + radius;
            let e: V3 = std::array::from_fn(|i| ((c1[i] * h[1]).abs() + (c0[i] * h[0]).abs()) + ((c2[i] * h[2]).abs() + r));
            Aabb { min: std::array::from_fn(|i| -e[i] + t.translation[i]), max: std::array::from_fn(|i| t.translation[i] + e[i]) }
        }
        HavokShape::ConvexVertices { radius, aabb_center: c, aabb_half_extents: h } => {
            let r = tolerance + radius;
            let e: V3 = std::array::from_fn(|i| ((c0[i] * h[0]).abs() + (c1[i] * h[1]).abs()) + ((c2[i] * h[2]).abs() + r));
            let center: V3 = std::array::from_fn(|i| (c0[i] * c[0] + c1[i] * c[1]) + (c2[i] * c[2] + t.translation[i]));
            Aabb { min: std::array::from_fn(|i| -e[i] + center[i]), max: std::array::from_fn(|i| center[i] + e[i]) }
        }
        HavokShape::ConvexTranslate { child, translation } => {
            let a = shape_aabb(child, t, tolerance);
            let d = t.rotate(*translation);
            Aabb { min: std::array::from_fn(|i| a.min[i] + d[i]), max: std::array::from_fn(|i| a.max[i] + d[i]) }
        }
        HavokShape::ConvexTransform { child, transform } | HavokShape::Transform { child, transform } => shape_aabb(child, &t.mul(transform), tolerance),
        HavokShape::List(children) => {
            let mut iter = children.iter();
            let Some(first) = iter.next() else { return Aabb { min: t.translation, max: t.translation } };
            iter.fold(shape_aabb(first, t, tolerance), |acc, c| acc.union(&shape_aabb(c, t, tolerance)))
        }
        HavokShape::Mopp(child) => shape_aabb(child, t, tolerance),
    }
}

/// `hk3AxisSweep`'s 16-bit quantization (S constructor `0x140BF84F0`,
/// `addObject` `0x140BF9250`, `getAabb` `0x140BFEC30`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisSweep {
    pub scale: V3,
    pub offset_low: V3,
    pub offset_high: V3,
}

impl AxisSweep {
    /// `scale = 65532 / (max − min)`, `offsetLow = −min`, `offsetHigh =
    /// 1.5259720e-5·(max − min) + offsetLow`.
    pub fn new(min: V3, max: V3) -> Self {
        let span: V3 = std::array::from_fn(|i| max[i] - min[i]);
        let offset_low = min.map(|v| -v);
        Self {
            scale: span.map(|s| (1.0 / s) * 65532.0),
            offset_low,
            offset_high: std::array::from_fn(|i| 1.525_972e-5 * span[i] + offset_low[i]),
        }
    }

    /// Halo 3's world: ±[`HALO3_BROADPHASE_EXTENT`].
    pub fn halo3() -> Self {
        Self::new([-HALO3_BROADPHASE_EXTENT; 3], [HALO3_BROADPHASE_EXTENT; 3])
    }

    /// `addObject`'s integer box: `clamp(v·scale, 0, 65532) + 65536` taken
    /// as float bits shifted 7, the low 16 bits; the minimum made even, the
    /// maximum odd.
    pub fn quantize(&self, aabb: &Aabb) -> ([u16; 3], [u16; 3]) {
        let to_int = |v: f32| -> u16 {
            let x = (v.min(65532.0).max(0.0)) + 65536.0;
            (x.to_bits() >> 7) as u16
        };
        let lo = std::array::from_fn(|i| to_int((self.offset_low[i] + aabb.min[i]) * self.scale[i]) & 0xFFFE);
        let hi = std::array::from_fn(|i| to_int((aabb.max[i] + self.offset_high[i]) * self.scale[i]) | 1);
        (lo, hi)
    }

    /// `getAabb`: `int · (1 / scale) − offsetLow`.
    pub fn dequantize(&self, lo: [u16; 3], hi: [u16; 3]) -> Aabb {
        let inv = self.scale.map(|s| 1.0 / s);
        Aabb {
            min: std::array::from_fn(|i| inv[i] * f32::from(lo[i]) - self.offset_low[i]),
            max: std::array::from_fn(|i| inv[i] * f32::from(hi[i]) - self.offset_low[i]),
        }
    }

    /// The box the broad phase hands back for `aabb`.
    pub fn round_trip(&self, aabb: &Aabb) -> Aabb {
        let (lo, hi) = self.quantize(aabb);
        self.dequantize(lo, hi)
    }
}

/// `rigid_body_motion_type_to_havok_motion_type`, as far as the body
/// partition reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionType {
    Dynamic,
    Keyframed,
    Fixed,
}

/// One `rigid bodies` element.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsRigidBody {
    /// Physics model node; −1 for object space.
    pub node: i16,
    pub region: i16,
    pub permutation: i16,
    pub motion: MotionType,
    pub bounding_sphere_pad: f32,
    /// `has no phantom power version` and its `no phantom power alt`.
    pub no_phantom_power_alt: Option<usize>,
    /// `None`: a shape type the reader does not build (triangle, multi
    /// sphere) or a broken reference.
    pub shape: Option<HavokShape>,
}

/// One `node edges` element.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsNodeEdge {
    pub node_a: i16,
    pub node_b: i16,
    /// Its constraints' count, and whether one is flagged `is rigid`.
    pub constraints: usize,
    pub rigid_constraint: bool,
}

/// What the partition and the boxes read of a `physics_model`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhysicsModel {
    pub node_count: usize,
    /// Each region's name and its permutations' names.
    pub regions: Vec<(String, Vec<String>)>,
    pub rigid_bodies: Vec<PhysicsRigidBody>,
    pub edges: Vec<PhysicsNodeEdge>,
}

fn vec3(s: &TagStruct<'_>, name: &str) -> V3 {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

fn sub_struct<'a>(s: &TagStruct<'a>, name: &str) -> Option<TagStruct<'a>> {
    s.field(name).and_then(|f| f.as_struct())
}

fn radius_of(s: &TagStruct<'_>, name: &str) -> f32 {
    sub_struct(s, name).and_then(|h| h.read_real("radius")).unwrap_or(0.0)
}

/// A shape `(type, index)` of `root`, built as the runtime holds it:
/// spheres inside their `translate shape`, boxes inside their `convex
/// transform shape`, lists' children from the running slices of `list
/// shapes`, a MOPP's `list`.
fn read_shape(root: &TagStruct<'_>, kind: &str, index: i64, depth: u32) -> Option<HavokShape> {
    if depth > 8 || index < 0 {
        return None;
    }
    let element = |block: &str| root.field(block).and_then(|f| f.as_block()).and_then(|b| b.element(index as usize));
    match kind {
        "sphere" => {
            let s = element("spheres")?;
            let sphere = HavokShape::Sphere { radius: radius_of(&s, "sphere shape") };
            let translation = sub_struct(&s, "translate shape").map_or([0.0; 3], |t| vec3(&t, "translation"));
            Some(HavokShape::ConvexTranslate { child: Box::new(sphere), translation })
        }
        "pill" => {
            let p = element("pills")?;
            Some(HavokShape::Capsule { radius: radius_of(&p, "capsule shape"), bottom: vec3(&p, "bottom"), top: vec3(&p, "top") })
        }
        "box" => {
            let b = element("boxes")?;
            let shape = HavokShape::Box { radius: radius_of(&b, "box shape"), half_extents: vec3(&b, "half extents") };
            let placement = sub_struct(&b, "convex transform shape")?;
            let transform = HkTransform {
                axes: [vec3(&placement, "rotation i"), vec3(&placement, "rotation j"), vec3(&placement, "rotation k")],
                translation: vec3(&placement, "translation"),
            };
            Some(HavokShape::ConvexTransform { child: Box::new(shape), transform })
        }
        "polyhedron" => {
            let p = element("polyhedra")?;
            Some(HavokShape::ConvexVertices { radius: radius_of(&p, "polyhedron shape"), aabb_center: vec3(&p, "aabb center"), aabb_half_extents: vec3(&p, "aabb half extents") })
        }
        "list" => {
            let lists = root.field("lists").and_then(|f| f.as_block())?;
            let start: usize = (0..index as usize).map(|i| lists.element(i).and_then(|e| e.read_int_any("child shapes size")).unwrap_or(0).max(0) as usize).sum();
            let count = lists.element(index as usize)?.read_int_any("child shapes size").unwrap_or(0).max(0) as usize;
            let shapes = root.field("list shapes").and_then(|f| f.as_block())?;
            let mut children = Vec::with_capacity(count);
            for k in start..start + count {
                let reference = shapes.element(k).and_then(|e| sub_struct(&e, "shape reference"))?;
                children.push(read_reference(root, &reference, depth + 1)?);
            }
            Some(HavokShape::List(children))
        }
        "mopp" => {
            let list = element("mopps")?.read_block_index("list");
            Some(HavokShape::Mopp(Box::new(read_shape(root, "list", i64::from(list), depth + 1)?)))
        }
        _ => None,
    }
}

fn read_reference(root: &TagStruct<'_>, reference: &TagStruct<'_>, depth: u32) -> Option<HavokShape> {
    let kind = reference.read_enum_option("shape type")?;
    let index = reference.read_int_any("shape")? as i64;
    read_shape(root, &kind, index, depth)
}

fn has_flag(s: &TagStruct<'_>, field: &str, flag: &str) -> bool {
    s.read_flag_names(field).is_some_and(|names| names.iter().any(|(_, n)| n.split('#').next().unwrap_or("").trim() == flag))
}

/// The partition's and the boxes' view of a `physics_model` root.
pub fn read_physics_model(root: &TagStruct<'_>) -> PhysicsModel {
    let block = |name: &str| root.field(name).and_then(|f| f.as_block());
    let node_count = block("nodes").map_or(0, |b| b.len());
    let regions = block("regions").map_or_else(Vec::new, |b| {
        b.iter()
            .map(|r| {
                let permutations = r.field("permutations").and_then(|f| f.as_block()).map_or_else(Vec::new, |p| p.iter().map(|p| p.read_string_id("name").unwrap_or_default()).collect());
                (r.read_string_id("name").unwrap_or_default(), permutations)
            })
            .collect()
    });
    let count = block("rigid bodies").map_or(0, |b| b.len());
    let rigid_bodies = block("rigid bodies").map_or_else(Vec::new, |b| {
        b.iter()
            .map(|rb| {
                let motion = match rb.read_enum_option("motion type").as_deref() {
                    Some("fixed") => MotionType::Fixed,
                    Some("keyframed") => MotionType::Keyframed,
                    _ => MotionType::Dynamic,
                };
                let alt = rb.read_block_index("no phantom power alt");
                let no_phantom_power_alt = (has_flag(&rb, "flags", "has no phantom power version") && alt >= 0 && (alt as usize) < count).then_some(alt as usize);
                PhysicsRigidBody {
                    node: rb.read_block_index("node"),
                    region: rb.read_block_index("region"),
                    permutation: rb.read_int_any("permutattion").or_else(|| rb.read_int_any("permutation")).map_or(-1, |v| v as i16),
                    motion,
                    bounding_sphere_pad: rb.read_real("bounding sphere pad").unwrap_or(0.0),
                    no_phantom_power_alt,
                    shape: sub_struct(&rb, "shape reference").and_then(|r| read_reference(root, &r, 0)),
                }
            })
            .collect()
    });
    let edges = block("node edges").map_or_else(Vec::new, |b| {
        b.iter()
            .map(|e| {
                let constraints = e.field("constraints").and_then(|f| f.as_block());
                PhysicsNodeEdge {
                    node_a: e.read_block_index("node a"),
                    node_b: e.read_block_index("node b"),
                    constraints: constraints.as_ref().map_or(0, |c| c.len()),
                    rigid_constraint: constraints.is_some_and(|c| c.iter().any(|c| has_flag(&c, "flags", "is rigid"))),
                }
            })
            .collect()
    });
    PhysicsModel { node_count, regions, rigid_bodies, edges }
}

/// The Havok rigid bodies of an object: each the physics-model bodies it
/// holds (the first gives its node and motion), from
/// `build_physics_model_component` (G `0x180328410`): an object-space body
/// found first is the only one; else per node not yet in a graph, its mapped
/// bodies and those of the nodes rigid edges join
/// (`generate_rigid_edges_bit_vector` G `0x180329530`,
/// `generate_rigidly_constrained_shape_list_recursive` G `0x180329750`). At
/// creation no constraint is loosened nor broken, and phantom power was off
/// last update, so a body with a `no phantom power` version takes it
/// (`convert_rigid_body_index_to_alternate_no_phantom_version` G
/// `0x18032DD80`). `mapped(b)`: whether physics-model body `b` is the
/// object's current permutation's (the mapping G `0x180402480`).
pub fn havok_bodies(model: &PhysicsModel, mapped: impl Fn(usize) -> bool) -> Vec<Vec<usize>> {
    let node_bodies = |node: i16| -> Vec<usize> {
        (0..model.rigid_bodies.len()).filter(|&b| model.rigid_bodies[b].node == node && mapped(b)).collect()
    };
    let converted = |b: usize| model.rigid_bodies[b].no_phantom_power_alt.unwrap_or(b);
    let rigid_edge: Vec<bool> = model.edges.iter().map(|e| e.constraints == 0 || e.rigid_constraint).collect();
    let mut in_graph = vec![false; model.node_count];
    fn walk(
        model: &PhysicsModel,
        node: i16,
        node_bodies: &dyn Fn(i16) -> Vec<usize>,
        converted: &dyn Fn(usize) -> usize,
        rigid_edge: &[bool],
        in_graph: &mut [bool],
        out: &mut Vec<usize>,
    ) {
        let bodies = node_bodies(node);
        if bodies.is_empty() {
            return;
        }
        out.extend(bodies.iter().map(|&b| converted(b)));
        if node >= 0
            && let Some(slot) = in_graph.get_mut(node as usize)
        {
            *slot = true;
        }
        for (e, edge) in model.edges.iter().enumerate() {
            if !rigid_edge[e] || (edge.node_a != node && edge.node_b != node) {
                continue;
            }
            let alt = if edge.node_a == node { edge.node_b } else { edge.node_a };
            let first = bodies[0];
            let alt_bodies = if alt < 0 { Vec::new() } else { node_bodies(alt) };
            let alt_first = alt_bodies.first().copied();
            let alt_in_graph = alt >= 0 && in_graph.get(alt as usize).copied().unwrap_or(false);
            if alt_first.is_some_and(|b| model.rigid_bodies[b].motion == MotionType::Keyframed || alt_in_graph) {
                continue;
            }
            let is_rigid = if alt < 0 {
                // Rigid when a constraint is neither loosened nor broken: at
                // creation, any.
                edge.constraints > 0
            } else if alt_first.is_some() {
                if edge.constraints == 0 {
                    !(model.rigid_bodies[first].motion == MotionType::Fixed || alt_first.is_some_and(|b| model.rigid_bodies[b].motion == MotionType::Fixed))
                } else {
                    true
                }
            } else {
                true
            };
            if is_rigid && alt >= 0 && alt_first.is_some() {
                walk(model, alt, node_bodies, converted, rigid_edge, in_graph, out);
            }
        }
    }
    let mut out = Vec::new();
    let mut object_space = Vec::new();
    walk(model, -1, &node_bodies, &converted, &rigid_edge, &mut in_graph, &mut object_space);
    if !object_space.is_empty() {
        out.push(object_space);
        return out;
    }
    for node in 0..model.node_count {
        if in_graph[node] {
            continue;
        }
        let mut body = Vec::new();
        walk(model, node as i16, &node_bodies, &converted, &rigid_edge, &mut in_graph, &mut body);
        if !body.is_empty() {
            out.push(body);
        }
    }
    out
}

/// A Havok body's shape: its one physics-model body's shape, or the list
/// `build_physics_model_rigid_body_shape` makes of several
/// (`physics_model_rigid_body_shape_list_append_rigid_body`, G
/// `0x18032D110`): a body on the first one's node adds its shape (a list's
/// children flattened), another is placed by `inverse(first node's default
/// inverse) ⁻¹`-style `local = source_inverse × inverse(child_inverse)`; a
/// convex translate keeps only `local.t + t`. `default_inverse(node)`: the
/// render model node's `default inverse matrix` as an [`HkTransform`]
/// (`None` for −1: the identity).
pub fn havok_body_shape(model: &PhysicsModel, body: &[usize], inverse_of: impl Fn(i16) -> Option<HkTransform>, inverse_matrix: impl Fn(i16) -> Option<HkTransform>) -> Option<HavokShape> {
    let first = *body.first()?;
    if body.len() == 1 {
        return model.rigid_bodies[first].shape.clone();
    }
    let source = model.rigid_bodies[first].node;
    let mut children = Vec::new();
    for &b in body {
        let rb = &model.rigid_bodies[b];
        let shape = rb.shape.clone()?;
        let shape = match shape {
            HavokShape::Mopp(child) => *child,
            other => other,
        };
        if rb.node == source {
            match shape {
                HavokShape::List(list) => children.extend(list),
                other => children.push(other),
            }
            continue;
        }
        // child_transform = inverse(child default inverse);
        // local = source default inverse × child_transform.
        let child_transform = inverse_of(rb.node)?;
        let source_inverse = if source < 0 { HkTransform::IDENTITY } else { inverse_matrix(source)? };
        let local = source_inverse.mul(&child_transform);
        children.push(match shape {
            HavokShape::ConvexTranslate { child, translation } => {
                HavokShape::ConvexTranslate { child, translation: std::array::from_fn(|i| local.translation[i] + translation[i]) }
            }
            HavokShape::ConvexTransform { child, transform } => HavokShape::ConvexTransform { child, transform: local.mul(&transform) },
            HavokShape::Transform { child, transform } => HavokShape::Transform { child, transform: local.mul(&transform) },
            other => HavokShape::Transform { child: Box::new(other), transform: local },
        });
    }
    Some(HavokShape::List(children))
}

/// `calculate_physics_bounding_sphere` over the bodies' broad-phase boxes:
/// `bodies` each `(shape, world transform, pad)`; `None` with one body or
/// fewer (the definition's sphere stands).
pub fn physics_bounding_sphere(bodies: &[(HavokShape, HkTransform, f32)], tolerance: f32, sweep: &AxisSweep) -> Option<(V3, f32)> {
    if bodies.len() <= 1 {
        return None;
    }
    let mut union: Option<Aabb> = None;
    for (shape, transform, pad) in bodies {
        let aabb = sweep.round_trip(&shape_aabb(shape, transform, 0.5 * tolerance)).grown(*pad);
        union = Some(union.map_or(aabb, |u| u.union(&aabb)));
    }
    let b = union?;
    let center: V3 = std::array::from_fn(|i| 0.5 * (b.min[i] + b.max[i]));
    let half: V3 = std::array::from_fn(|i| 0.5 * (b.max[i] - b.min[i]));
    let h = half.map(|v| v * v);
    Some((center, (h[2] + (h[1] + h[0])).sqrt() + PHYSICS_SPHERE_EPSILON))
}

/// One state of a model variant permutation (`model_variant_state_block`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantState {
    pub permutation_name: String,
    pub property_flags: u8,
    pub state: u16,
}

/// One permutation of a model variant region (`model_variant_permutation_block`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantPermutation {
    pub name: String,
    pub states: Vec<VariantState>,
}

/// Global string id 776 (tool's table at `0x1411661F0`).
pub const WILDCARD_PERMUTATION: &str = "wildcard";

/// A model permutation's physics permutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicsPermutation {
    Index(usize),
    /// None (`-1`): its bodies are never mapped.
    None,
    /// `[divergence]` Decided by a sort record the game never writes (its
    /// value is stack memory): not defined, so not ported.
    Undefined,
}

/// `0x140A7AE40`'s sort records: per model permutation, `(state, property
/// flags)` from the model's **first** variant's region of this name (the
/// loop reads element 0 on every pass), or `None` where nothing writes it.
/// A variant permutation without states and of the permutation's name gives
/// `(0, 0)`; one with states: `(0, 0)` when none is in state 0 and its name
/// matches, else the first state whose permutation name matches gives its
/// own; a single state with an empty name ends the search writing nothing.
pub fn variant_sort_records(model_permutations: &[String], variant_region: Option<&[VariantPermutation]>) -> Vec<Option<(u16, u8)>> {
    model_permutations
        .iter()
        .map(|name| {
            let region = variant_region?;
            for permutation in region {
                if permutation.states.is_empty() {
                    if &permutation.name == name {
                        return Some((0, 0));
                    }
                    continue;
                }
                if permutation.states.len() == 1 && permutation.states[0].permutation_name.is_empty() {
                    // Found, nothing written.
                    return None;
                }
                if !permutation.states.iter().any(|s| s.state == 0) && &permutation.name == name {
                    return Some((0, 0));
                }
                if let Some(state) = permutation.states.iter().find(|s| &s.permutation_name == name) {
                    return Some((state.state, state.property_flags));
                }
            }
            None
        })
        .collect()
}

/// tool's sort `0x140829610` (an MSVC `qsort`: a max-selection sort under
/// nine elements, else a middle-pivot partition with an explicit stack) over
/// `order` with `greater(a, b)`.
pub fn tool_qsort(order: &mut [usize], greater: impl Fn(usize, usize) -> bool) {
    let n = order.len();
    if n < 2 {
        return;
    }
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let (mut lo, mut hi) = (0usize, n - 1);
    'outer: loop {
        loop {
            let size = hi - lo + 1;
            if size <= 8 {
                while hi > lo {
                    let mut max = lo;
                    for p in lo + 1..=hi {
                        if greater(order[p], order[max]) {
                            max = p;
                        }
                    }
                    order.swap(max, hi);
                    hi -= 1;
                }
                match stack.pop() {
                    Some((l, h)) => {
                        lo = l;
                        hi = h;
                        continue;
                    }
                    None => break 'outer,
                }
            }
            let mid = lo + size / 2;
            order.swap(mid, lo);
            let mut l = lo;
            let mut h = hi + 1;
            loop {
                loop {
                    l += 1;
                    if !(l <= hi && !greater(order[l], order[lo])) {
                        break;
                    }
                }
                loop {
                    h -= 1;
                    if !(h > lo && !greater(order[lo], order[h])) {
                        break;
                    }
                }
                if h < l {
                    break;
                }
                order.swap(l, h);
            }
            order.swap(lo, h);
            // Left part lo..h−1, right part l..hi.
            let left = (h as isize - 1) - lo as isize;
            let right = hi as isize - l as isize;
            if left >= right {
                if lo + 1 < h {
                    stack.push((lo, h - 1));
                }
                if l >= hi {
                    match stack.pop() {
                        Some((a, b)) => {
                            lo = a;
                            hi = b;
                        }
                        None => break 'outer,
                    }
                } else {
                    lo = l;
                }
            } else {
                if l < hi {
                    stack.push((l, hi));
                }
                if lo + 1 >= h {
                    match stack.pop() {
                        Some((a, b)) => {
                            lo = a;
                            hi = b;
                        }
                        None => break 'outer,
                    }
                } else {
                    hi = h - 1;
                }
            }
        }
    }
}

/// The model postprocess's physics permutation per model permutation of a
/// region (tool `0x140A7C300`): in the sorted order (`0x140A7AE40`'s records,
/// comparator `0x140A7A020`: `a` after `b` when `(state, flags)` of `a` ≥
/// `b`'s), the physics permutation of the same name; else the last match
/// before it, else (none before) the first after; a region with no match at
/// all takes the one named [`WILDCARD_PERMUTATION`], else none.
pub fn model_physics_permutations(model_permutations: &[String], variant_region: Option<&[VariantPermutation]>, physics_permutations: &[String]) -> Vec<PhysicsPermutation> {
    let n = model_permutations.len();
    let exact: Vec<Option<usize>> = model_permutations.iter().map(|m| physics_permutations.iter().position(|p| p == m)).collect();
    let wildcard = physics_permutations.iter().position(|p| p == WILDCARD_PERMUTATION);
    if exact.iter().all(Option::is_some) {
        return exact.into_iter().map(|e| PhysicsPermutation::Index(e.expect("all"))).collect();
    }
    if exact.iter().all(Option::is_none) {
        return vec![wildcard.map_or(PhysicsPermutation::None, PhysicsPermutation::Index); n];
    }
    let records = variant_sort_records(model_permutations, variant_region);
    if records.iter().any(Option::is_none) {
        // The sort reads records nothing wrote; each unmatched permutation's
        // pick then depends on undefined memory.
        return exact.into_iter().map(|e| e.map_or(PhysicsPermutation::Undefined, PhysicsPermutation::Index)).collect();
    }
    let key = |i: usize| records[i].expect("all written");
    let mut order: Vec<usize> = (0..n).collect();
    tool_qsort(&mut order, |a, b| {
        let (ka, kb) = (key(a), key(b));
        if kb.0 == ka.0 { kb.1 <= ka.1 } else { kb.0 <= ka.0 }
    });
    let mut out = vec![PhysicsPermutation::None; n];
    let mut last: Option<usize> = None;
    for (k, &m) in order.iter().enumerate() {
        match exact[m] {
            Some(p) => {
                if last.is_none() {
                    for &earlier in &order[..k] {
                        out[earlier] = PhysicsPermutation::Index(p);
                    }
                }
                out[m] = PhysicsPermutation::Index(p);
                last = Some(p);
            }
            None => {
                out[m] = match (last, wildcard) {
                    (Some(p), _) => PhysicsPermutation::Index(p),
                    (None, Some(w)) => PhysicsPermutation::Index(w),
                    (None, None) => PhysicsPermutation::None,
                };
            }
        }
    }
    out
}

/// A model's first variant's region `region` (`variants[0]/regions`), as
/// [`variant_sort_records`] reads it; `None` without variants or region.
pub fn read_first_variant_region(model_root: &TagStruct<'_>, region: &str) -> Option<Vec<VariantPermutation>> {
    let variant = model_root.field("variants").and_then(|f| f.as_block())?.element(0)?;
    let regions = variant.field("regions").and_then(|f| f.as_block())?;
    let r = regions.iter().find(|r| r.read_string_id("region name").as_deref() == Some(region))?;
    let permutations = r.field("permutations").and_then(|f| f.as_block())?;
    Some(
        permutations
            .iter()
            .map(|p| VariantPermutation {
                name: p.read_string_id("permutation name").unwrap_or_default(),
                states: p.field("states").and_then(|f| f.as_block()).map_or_else(Vec::new, |states| {
                    states
                        .iter()
                        .map(|s| VariantState {
                            permutation_name: s.read_string_id("permutation name").unwrap_or_default(),
                            property_flags: s.read_int_any("property flags").map_or(0, |v| v as u8),
                            state: s.read_int_any("state").map_or(0, |v| v as u16),
                        })
                        .collect()
                }),
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: V3, b: V3) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-5)
    }

    fn turned_z(t: V3) -> HkTransform {
        // +x → +y, +y → −x.
        HkTransform { axes: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], translation: t }
    }

    #[test]
    fn a_sphere_box_is_its_centre_plus_radius_and_tolerance() {
        let a = shape_aabb(&HavokShape::Sphere { radius: 0.5 }, &turned_z([1.0, 2.0, 3.0]), 0.1);
        assert!(close(a.min, [0.4, 1.4, 2.4]) && close(a.max, [1.6, 2.6, 3.6]), "{a:?}");
        // Translated: the offset turns with the transform.
        let t = HavokShape::ConvexTranslate { child: Box::new(HavokShape::Sphere { radius: 0.5 }), translation: [1.0, 0.0, 0.0] };
        let a = shape_aabb(&t, &turned_z([0.0; 3]), 0.0);
        assert!(close(a.min, [-0.5, 0.5, -0.5]) && close(a.max, [0.5, 1.5, 0.5]), "{a:?}");
    }

    #[test]
    fn a_capsule_box_spans_its_ends() {
        let c = HavokShape::Capsule { radius: 0.25, bottom: [0.0; 3], top: [2.0, 0.0, 0.0] };
        let a = shape_aabb(&c, &turned_z([0.0; 3]), 0.0);
        assert!(close(a.min, [-0.25, -0.25, -0.25]) && close(a.max, [0.25, 2.25, 0.25]), "{a:?}");
    }

    #[test]
    fn a_box_turned_and_moved_by_its_convex_transform() {
        let b = HavokShape::Box { radius: 0.1, half_extents: [1.0, 2.0, 3.0] };
        let local = HkTransform { translation: [0.0, 0.0, 5.0], ..HkTransform::IDENTITY };
        let s = HavokShape::ConvexTransform { child: Box::new(b), transform: local };
        let a = shape_aabb(&s, &turned_z([10.0, 0.0, 0.0]), 0.0);
        // Turned: x half 2, y half 1.
        assert!(close(a.min, [7.9, -1.1, 1.9]) && close(a.max, [12.1, 1.1, 8.1]), "{a:?}");
    }

    #[test]
    fn convex_vertices_use_their_cached_box_and_lists_unite() {
        let v = HavokShape::ConvexVertices { radius: 0.0, aabb_center: [1.0, 0.0, 0.0], aabb_half_extents: [0.5, 0.5, 0.5] };
        let a = shape_aabb(&v, &turned_z([0.0; 3]), 0.0);
        assert!(close(a.min, [-0.5, 0.5, -0.5]) && close(a.max, [0.5, 1.5, 0.5]), "{a:?}");
        let list = HavokShape::List(vec![v, HavokShape::Sphere { radius: 1.0 }]);
        let a = shape_aabb(&HavokShape::Mopp(Box::new(list)), &HkTransform::IDENTITY, 0.0);
        assert!(close(a.min, [-1.0, -1.0, -1.0]) && close(a.max, [1.5, 1.0, 1.0]), "{a:?}");
    }

    #[test]
    fn the_sweep_rounds_outward_by_its_cell() {
        let sweep = AxisSweep::halo3();
        let cell = 4128.0 / 65532.0;
        let b = Aabb { min: [1.0, -3.3, 7.77], max: [1.2, -3.1, 9.0] };
        let r = sweep.round_trip(&b);
        for i in 0..3 {
            assert!(r.min[i] <= b.min[i] && r.min[i] > b.min[i] - 2.0 * cell, "{r:?}");
            assert!(r.max[i] >= b.max[i] && r.max[i] < b.max[i] + 2.0 * cell, "{r:?}");
        }
        let (lo, hi) = sweep.quantize(&b);
        assert!(lo.iter().all(|v| v % 2 == 0) && hi.iter().all(|v| v % 2 == 1));
        // The world's corner clamps to the ends of the domain.
        let (lo, hi) = sweep.quantize(&Aabb { min: [-5000.0; 3], max: [5000.0; 3] });
        assert_eq!((lo, hi), ([0; 3], [65533; 3]));
    }

    #[test]
    fn the_tolerance_halves_at_60_ticks() {
        assert!((halo3_world_collision_tolerance(30) - 0.0328).abs() < 1e-7);
        assert!((halo3_world_collision_tolerance(60) - 0.0164).abs() < 1e-7);
    }

    fn body(node: i16, motion: MotionType) -> PhysicsRigidBody {
        PhysicsRigidBody { node, region: 0, permutation: 0, motion, bounding_sphere_pad: 0.0, no_phantom_power_alt: None, shape: Some(HavokShape::Sphere { radius: 0.1 }) }
    }

    #[test]
    fn bodies_split_at_non_rigid_edges_and_merge_on_a_node() {
        let edge = |a, b, constraints, rigid| PhysicsNodeEdge { node_a: a, node_b: b, constraints, rigid_constraint: rigid };
        // Two nodes, a ragdoll edge: two bodies. Two bodies on node 0: one.
        let model = PhysicsModel {
            node_count: 2,
            regions: vec![],
            rigid_bodies: vec![body(0, MotionType::Dynamic), body(0, MotionType::Dynamic), body(1, MotionType::Dynamic)],
            edges: vec![edge(0, 1, 1, false)],
        };
        assert_eq!(havok_bodies(&model, |_| true), vec![vec![0, 1], vec![2]]);
        // A rigid-flagged constraint joins them.
        let rigid = PhysicsModel { edges: vec![edge(0, 1, 1, true)], ..model.clone() };
        assert_eq!(havok_bodies(&rigid, |_| true), vec![vec![0, 1, 2]]);
        // An edge with no constraint joins too, unless a side is fixed.
        let bare = PhysicsModel { edges: vec![edge(0, 1, 0, false)], ..model.clone() };
        assert_eq!(havok_bodies(&bare, |_| true).len(), 1);
        let mut fixed = bare.clone();
        fixed.rigid_bodies[2].motion = MotionType::Fixed;
        assert_eq!(havok_bodies(&fixed, |_| true).len(), 2);
        // An object-space body is the only body.
        let mut world = model.clone();
        world.rigid_bodies.push(body(-1, MotionType::Dynamic));
        assert_eq!(havok_bodies(&world, |_| true), vec![vec![3]]);
        // Unmapped bodies make none.
        assert_eq!(havok_bodies(&model, |b| b == 2), vec![vec![2]]);
    }

    #[test]
    fn one_body_gives_no_sphere_and_two_give_their_union() {
        let sweep = AxisSweep::halo3();
        let s = |x: f32| (HavokShape::Sphere { radius: 0.5 }, HkTransform { translation: [x, 0.0, 0.0], ..HkTransform::IDENTITY }, 0.0);
        assert_eq!(physics_bounding_sphere(&[s(0.0)], 0.0, &sweep), None);
        let (c, r) = physics_bounding_sphere(&[s(0.0), s(4.0)], 0.0, &sweep).expect("two bodies");
        assert!((c[0] - 2.0).abs() < 0.07 && c[1].abs() < 0.07, "{c:?}");
        let exact = (2.5f32 * 2.5 + 0.5 * 0.5 * 2.0).sqrt() + PHYSICS_SPHERE_EPSILON;
        assert!(r >= exact && r < exact + 0.15, "{r} vs {exact}");
    }
    #[test]
    fn the_tool_qsort_sorts_ascending_by_greater() {
        for n in [0usize, 1, 2, 5, 8, 9, 17, 40] {
            let mut order: Vec<usize> = (0..n).rev().collect();
            let keys: Vec<u32> = (0..n).map(|i| ((i * 7919) % 13) as u32).collect();
            tool_qsort(&mut order, |a, b| keys[a] >= keys[b]);
            assert!(order.windows(2).all(|w| keys[w[0]] <= keys[w[1]]), "{n}: {order:?}");
        }
    }

    #[test]
    fn unmatched_permutations_take_their_sorted_neighbours() {
        let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
        let physics = s(&["base", "destroyed"]);
        // All match.
        assert_eq!(model_physics_permutations(&s(&["destroyed", "base"]), None, &physics), vec![PhysicsPermutation::Index(1), PhysicsPermutation::Index(0)]);
        // None match: wildcard, else none.
        assert_eq!(model_physics_permutations(&s(&["a"]), None, &s(&["x", "wildcard"])), vec![PhysicsPermutation::Index(1)]);
        assert_eq!(model_physics_permutations(&s(&["a"]), None, &s(&["x"])), vec![PhysicsPermutation::None]);
        // Some match, no variant: undefined records.
        assert_eq!(model_physics_permutations(&s(&["base", "minor"]), None, &physics), vec![PhysicsPermutation::Index(0), PhysicsPermutation::Undefined]);
        // Variant states order them: minor (state 1) after base (0) takes base;
        // `major` (state 3) after `destroyed` (2)? destroyed is state 4 here.
        let state = |name: &str, state: u16| VariantState { permutation_name: name.into(), property_flags: 0, state };
        let variant = vec![VariantPermutation { name: "base".into(), states: vec![state("base", 0), state("minor", 1), state("major", 3), state("destroyed", 4)] }];
        let models = s(&["major", "base", "minor", "destroyed"]);
        let got = model_physics_permutations(&models, Some(&variant), &physics);
        assert_eq!(got, vec![PhysicsPermutation::Index(0), PhysicsPermutation::Index(0), PhysicsPermutation::Index(0), PhysicsPermutation::Index(1)]);
        // An unmatched one sorted before every match takes the first match after.
        let variant = vec![VariantPermutation { name: "x".into(), states: vec![state("early", 0), state("base", 2)] }];
        let got = model_physics_permutations(&s(&["base", "early"]), Some(&variant), &physics);
        assert_eq!(got, vec![PhysicsPermutation::Index(0), PhysicsPermutation::Index(0)]);
    }
}
