//! Halo 4 and Halo 2 Anniversary project scenario decals onto the static
//! Havok environment at load (Sapien 0x14050B030).
//!
//! Addresses: X = the 360 `midnight_tag_debug.xex` (2013-01-14, symbolled),
//! M = MCC `halo4_tag_test.exe`.
//!
//! # Placement (`DecalManager::CreateFromScenario` X `0x830BBED0`, M `sub_14025C250`)
//!
//! At most 2,048 static decals a level; a decal with no palette entry or a
//! palette entry with no tag is skipped. `ScenarioDecalToDecalInput` (X
//! `0x830BBDC0`) turns a `scenario.decals` element (60 bytes) into the
//! creation message: M = the rotation's 3×3 (forward, left, up), the origin
//! `position + 0.1·up`, the direction `−up`, the tangent `left`, the scale
//! (`scale x`, `scale y`), the `cull angle`, and the placement's flag bit 0
//! `force planar`. `CreateFromMessage` (X `0x830BAE80`) drops a decal whose
//! `manual bsp flags` are set and name no active BSP, and turns a direction
//! of exactly (0, 0, 1) into (0, 0, −1) with the origin 0.001 higher.
//!
//! # The hit (`DecalManager::ProcessProtoDecal` X `0x830BAF88`)
//!
//! A ray from the origin, 1 wu along the normalized direction
//! (`PhysicsRayCast`); with no hit the same ray reversed, which marks the
//! decal *reversed* (runtime flag 2). Each decal of the system (`decals[i]`, a decal system of
//! its own in the manager) takes the radius `min_i + (max_0 − min_0)·(rand()
//! % 100)·0.01` (the range's span is decal 0's: `get_radius_max` and the
//! second `get_radius_min` read the definition fetched before the loop) and
//! the half-extents `radius · scale`, then `BuildDecalGeometry`.
//!
//! # The geometry (`DecalManager::BuildDecalGeometry` X `0x830BA518`)
//!
//! `up = safe_generate_orthogonal_vector_up(normal, left)` (X `0x82B09868`:
//! `normalize(normal × left)`, `normal × (−1, 0, 0)` when `|left · normal| ≥
//! 0.9`, world up when that fails). The cull angle is the placement's when
//! above 1e−4, else the decal definition's. A decal whose half-extents
//! multiply to under 0.0006, of a `force planar` system (system flag bit 1,
//! `get_force_planar` X `0x830BACB8`) or placed `force planar` is the
//! **cheap quad** (`BuildCheapQuadGeometry` X `0x830B7180`): four corners at
//! `±ex` along left and `±ey` along up, on the hit moved `depth bias` along
//! the normal; UVs (1, 0), (0, 0), (0, 1), (1, 1); triangles (0 1 2) (0 2 3).
//!
//! Otherwise `CollectHavokTriangles` (X `0x830B86F8`): the static
//! environment's triangles penetrating a sphere of radius `√(ex² + ey²)` at
//! the hit, each kept when the angle between its normal and the hit's is
//! under the cull angle, at most 3,333 points in the editor.
//! `ClipAndSubmitMesh` (X `0x830B9398`) clips each to the box `|d · left| ≤
//! ex`, `|d · up| ≤ ey`, `|d · normal| ≤ min(ex, ey)` about the hit;
//! `SubmitPolygonFan` (X `0x830B9F50`) fans the polygon. Each triangle
//! (`SetupTriangle` X `0x830B9858`): rejected under 1e−4 of area; `T =
//! normalize(n × up)` (`n × left` when that fails), `B = normalize(T × n)`;
//! a vertex at `d` from the hit takes `u = ½(d·T / ex + 1)`, `v = ½(d·B / ey
//! + 1)`, each clamped to the sprite rectangle (`GenerateUVCoords` X
//! `0x830B6FF8`: the whole bitmap, (0, 0)–(1, 1), without sprites), and moves
//! `bias` along the hit normal, where `bias` is decal 0's `depth bias`, the
//! scenario's `decal depth bias override` when above 0, negated for a
//! reversed decal. The vertex keeps the triangle's normal and `T` as its
//! tangent (`BuildTangentFrame` X `0x830B6EA0`).
//!
//! Definitions (`c_decal_definition::postprocess_block_proc` X
//! `0x831D1DF8`): the cull angle at least 1° (X `0x86DCA688`), the clamp
//! angle at most 89° (X `0x86DCA68C`) and the cull angle, the depth bias at
//! least 0.001, a radius whose upper bound is not above 0 is (0.1, 0.1). A
//! decal of the `render in transparents pass` flag (bit 0,
//! `getRenderTransparents` X `0x830B58F0`) draws in `RenderDecals(true)`,
//! after the lighting (M `0x14025EC50`); the rest in the albedo stage.
//!
//! # What the decals project onto
//!
//! `CollectHavokTriangles` (X `0x830B86F8`) walks the five static
//! environment bodies of the hit's BSP (`getHavokWorldStaticEnvironment
//! RigidBody(bsp, 0..4)`, X `0x82DDF580`: one per collision type), those of
//! collision types 0, 3 and 4 (`ShouldCheckBodyForDecalHit` X `0x830B8CF8`,
//! the body's property 0xFF00), each a `HaloStaticCompoundMeshShape` the
//! prefab builder made from the BSP's serialized Havok data: the level and
//! its instances through `AddHavokInstanceToBSP` (X `0x82DE5C90`), whose
//! warning says instances marked `render only` are kept out of the Havok
//! world. So render-only instances take no decal (kept out here too).
//!
//! # Visibility (`DecalManager::RenderDecals` X `0x82A46458`)
//!
//! The game draws every decal system of its two tables, with no cluster,
//! volume or frustum test (`DecalSystem::Render` X `0x82ACCE48`; Halo 4
//! Sapien 0x14050BEC0, H2AMP Sapien 0x14050A050), and so does the renderer.
//! A mesh still names the cluster it lies in, for what lists the level by
//! cluster: the one holding a point 5 cm off the hit along its normal
//! ([`decal_hit_cluster`]). The hit itself lies on the surface, where the
//! point test may answer the cluster behind the wall or none.
//!
//! The `rand()` stream is seeded per scenario decal for repeatable previews.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::{Aabb, BoundingSphere, cross, dot, unit_or_unchanged};
use blam_tags::math::matrix_math::quaternion_basis;
use crate::physics::box_bvh::BoxBvh;
use crate::physics::collision_instanced_geometry::to_local;
use crate::physics::collisions::LeafLocator;
use crate::physics::havok_environment_halo4::{HavokCompound, HavokMesh, QsTransform};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario::ScenarioDecal;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_layers::{Category, LayerKind};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use super::structure_runtime_decals::{DecalMesh, DecalSystemDefinition, DecalVertex, placement_scale};
use crate::tag_files::Tags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::minus;
use blam_tags::math::real_math::{distance, length, plus_scaled};

/// `CreateFromScenario`'s limit on a level's static decals.
pub const MAXIMUM_STATIC_DECALS: usize = 2048;
/// The origin's lift along the rotation's up (`ScenarioDecalToDecalInput`).
pub const ORIGIN_LIFT: f32 = 0.1;
/// The ray's length (`ProcessProtoDecal`: `point_from_line3d(.., 1.0)`).
pub const RAY_LENGTH: f32 = 1.0;
/// Half-extents multiplying to less than this make the cheap quad.
pub const CHEAP_QUAD_AREA: f32 = 0.000_6;
/// `CollectHavokTriangles`' point stack (`c_static_stack<real_point3d, 3333>`).
pub const MAXIMUM_POINTS: usize = 3333;
/// How far off its surface, along the hit normal, a decal's cluster is
/// looked up (module doc, *Visibility*).
pub const HIT_CLUSTER_OFFSET: f32 = 0.05;
/// `SetupTriangle`'s smallest triangle area.
pub const MINIMUM_TRIANGLE_AREA: f32 = 0.000_1;
/// The definition's least depth bias.
pub const DEPTH_BIAS_MIN: f32 = 0.001;

// ---------------------------------------------------------------- placement

/// What `scenario.decals` holds that the scenario model does not keep: the
/// placement's `force planar` flag and its `cull angle`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4DecalPlacementExtras {
    pub force_planar: bool,
    pub cull_angle: f32,
}

/// `s_create_decal_system`: one scenario decal's creation message.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4DecalInput {
    /// Its index in `level.scenario.decals`.
    pub scenario_decal: u32,
    pub definition: TagReference,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub left: [f32; 3],
    pub scale: [f32; 2],
    pub cull_angle: f32,
    pub force_planar: bool,
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// `ScenarioDecalToDecalInput` then `CreateFromMessage`'s direction rule
/// (module doc); `None` without a definition or rotation.
pub fn scenario_decal_to_decal_input(index: u32, decal: &ScenarioDecal, extras: Halo4DecalPlacementExtras) -> Option<Halo4DecalInput> {
    let definition = decal.definition.clone()?;
    let rotation = decal.rotation?;
    let [_, left, up] = quaternion_basis(rotation);
    let p = xyz(decal.position);
    let mut origin = [p[0] + ORIGIN_LIFT * up[0], p[1] + ORIGIN_LIFT * up[1], p[2] + ORIGIN_LIFT * up[2]];
    let mut direction = [-up[0], -up[1], -up[2]];
    if direction == [0.0, 0.0, 1.0] {
        origin[2] += 0.001;
        direction[2] = -1.0;
    }
    Some(Halo4DecalInput {
        scenario_decal: index,
        definition,
        origin,
        direction,
        left,
        scale: placement_scale(decal.scale),
        cull_angle: extras.cull_angle,
        force_planar: extras.force_planar,
    })
}

/// `CreateFromMessage`'s BSP test: no manual BSPs, or one of them active.
pub fn manual_bsps_admit(manual: BspMask, active: BspMask) -> bool {
    manual.is_empty() || manual.0 & active.0 != 0
}

/// The scenario layers hold the placement-dependent flags and cull angles.
fn decal_inputs(tags: &Tags, level: &Level) -> (Vec<Halo4DecalInput>, f32) {
    let mut extras: Vec<Halo4DecalPlacementExtras> = Vec::new();
    let mut depth_bias_override = 0.0;
    for layer in level.scenario.layers.iter() {
        if layer.kind != LayerKind::Scenario && !layer.categories.contains(&Category::Decals) {
            continue;
        }
        let Some(tag) = tags.noted(tags.tag(&layer.key)) else { continue };
        let root = tag.root();
        if layer.kind == LayerKind::Scenario {
            depth_bias_override = root.field_containing("decal depth bias override").and_then(|f| root.read_real(&f.clean_name())).unwrap_or(0.0);
        }
        if layer.categories.contains(&Category::Decals)
            && let Some(block) = root.field("decals").and_then(|f| f.as_block())
        {
            extras.extend(block.iter().map(|e| Halo4DecalPlacementExtras { force_planar: e.read_int_any("flags").unwrap_or(0) & 1 != 0, cull_angle: e.read_real("cull angle").unwrap_or(0.0) }));
        }
    }
    if extras.len() != level.scenario.decals.len() {
        tags.note(format!("decal extras: {} read over the layers for {} scenario decals", extras.len(), level.scenario.decals.len()));
        extras = vec![Halo4DecalPlacementExtras::default(); level.scenario.decals.len()];
    }
    let inputs = level.scenario.decals.iter().zip(extras).enumerate()
        .filter(|(_, (decal, _))| manual_bsps_admit(decal.manual_bsps, level.active))
        .filter_map(|(i, (decal, extra))| scenario_decal_to_decal_input(i as u32, decal, extra))
        .take(MAXIMUM_STATIC_DECALS)
        .collect();
    (inputs, depth_bias_override)
}

// ---------------------------------------------------------------- triangles

/// One triangle of the level, world space, with its normal (module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalSourceTriangle {
    pub points: [[f32; 3]; 3],
    pub normal: [f32; 3],
    pub bsp: BspIndex,
    instance: Option<u16>,
}

/// A placed Havok subpart. Prefabs add a second transform outside the compound.
struct Chunk {
    bsp: BspIndex,
    mesh: usize,
    instance: Option<u16>,
    collision_type: i32,
    transform: QsTransform,
    prefab: Option<QsTransform>,
}

impl Chunk {
    fn point(&self, p: [f32; 3]) -> [f32; 3] {
        let point = self.transform.to_world(p);
        self.prefab.map_or(point, |prefab| prefab.to_world(point))
    }

    fn local_sphere(&self, mut sphere: BoundingSphere) -> BoundingSphere {
        for transform in self.prefab.iter().chain(std::iter::once(&self.transform)) {
            sphere.center = transform.to_local(sphere.center);
            sphere.radius /= transform.scale.into_iter().map(f32::abs).fold(f32::INFINITY, f32::min);
        }
        sphere
    }
}

/// Havok's collision triangles, indexed by placed subpart and then within the
/// underlying mesh. All placements of a subpart share its triangle tree.
pub struct Halo4DecalGeometry<'a> {
    level: &'a Level,
    chunks: Vec<Chunk>,
    meshes: Vec<(&'a HavokMesh, BoxBvh)>,
    tree: BoxBvh,
}

fn triangle_points(mesh: &HavokMesh, triangle: [u32; 3]) -> Option<[[f32; 3]; 3]> {
    let [a, b, c] = triangle;
    Some([*mesh.vertices.get(a as usize)?, *mesh.vertices.get(b as usize)?, *mesh.vertices.get(c as usize)?])
}

impl<'a> Halo4DecalGeometry<'a> {
    /// Every active BSP's cluster meshes and placed instances (module doc).
    pub fn new(level: &'a Level) -> Self {
        let mut chunks = Vec::new();
        let mut boxes = Vec::new();
        let mut meshes = Vec::new();
        let mut numbers = HashMap::new();
        for (index, bsp) in level.collision.bsps.iter().filter(|(index, _)| level.active.contains(*index)) {
            let instance_count = level.bsp(*index).map_or(0, |bsp| bsp.structure.instances.len());
            let mut add = |compound: &'a HavokCompound, prefab: Option<QsTransform>, offset: u32| {
                for instance in &compound.instances {
                    let Some(shape) = compound.shapes.get(instance.shape) else { continue };
                    for &(part, part_offset) in &shape.parts {
                        let Some(mesh) = compound.meshes.get(part) else { continue };
                        let mesh_index = *numbers.entry(std::ptr::from_ref(mesh)).or_insert_with(|| {
                            let index = meshes.len();
                            let bounds: Vec<_> = mesh.triangles.iter().map(|&triangle| {
                                triangle_points(mesh, triangle).map_or(Aabb::EMPTY, Aabb::from_points)
                            }).collect();
                            meshes.push((mesh, BoxBvh::build(&bounds)));
                            index
                        });
                        let id = offset.wrapping_add(instance.user_data).wrapping_add(part_offset);
                        let instance_id = u16::try_from(id).ok().filter(|&id| usize::from(id) < instance_count);
                        let chunk = Chunk {
                            bsp: *index, mesh: mesh_index, instance: instance_id,
                            collision_type: compound.collision_type, transform: instance.transform, prefab,
                        };
                        let bounds = Aabb::from_points((0..8u32).map(|i| {
                            chunk.point(std::array::from_fn(|axis| if i >> axis & 1 != 0 { mesh.max[axis] } else { mesh.min[axis] }))
                        }));
                        chunks.push(chunk);
                        boxes.push(bounds);
                    }
                }
            };
            let havok = &bsp.instances.havok;
            for compound in havok.compounds.iter() {
                add(compound, None, 0);
            }
            for placement in havok.placements.iter() {
                let Some(compounds) = havok.prefabs.get(placement.prefab) else { continue };
                for compound in compounds.iter() {
                    add(compound, Some(placement.transform), placement.user_data);
                }
            }
        }
        Self { level, chunks, meshes, tree: BoxBvh::build(&boxes) }
    }

    /// Placed meshes in the soup.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Enumerate nearby collision triangles in stable BSP, compound and shape order.
    fn for_each_near(&self, center: [f32; 3], radius: f32, clip_bsp: Option<BspIndex>, visit: &mut dyn FnMut(DecalSourceTriangle) -> bool) {
        let sphere = BoundingSphere { center, radius };
        let mut chunks = Vec::new();
        let mut triangles = Vec::new();
        self.tree.sphere(&sphere, &mut chunks);
        for index in chunks {
            let chunk = &self.chunks[index as usize];
            if let Some(bsp) = clip_bsp
                && (chunk.bsp != bsp || !matches!(chunk.collision_type, 0 | 3 | 4))
            {
                continue;
            }
            let (mesh, tree) = &self.meshes[chunk.mesh];
            tree.sphere(&chunk.local_sphere(sphere), &mut triangles);
            for &index in &triangles {
                let Some(points) = triangle_points(mesh, mesh.triangles[index as usize]) else { continue };
                let Some(mut triangle) = source_triangle(points.map(|point| chunk.point(point)), [[0.0; 3]; 3], chunk.bsp) else { continue };
                triangle.instance = chunk.instance;
                if closest_distance(&triangle.points, center) <= radius && !visit(triangle) {
                    return;
                }
            }
        }
    }
}

/// A triangle with its geometric normal turned to agree with its vertex
/// normals; `None` when degenerate.
pub fn source_triangle(points: [[f32; 3]; 3], normals: [[f32; 3]; 3], bsp: BspIndex) -> Option<DecalSourceTriangle> {
    let g = cross(minus(points[1], points[0]), minus(points[2], points[0]));
    let length = length(g);
    if length <= 1e-12 || !length.is_finite() {
        return None;
    }
    let mut normal = [g[0] / length, g[1] / length, g[2] / length];
    let s = [normals[0][0] + normals[1][0] + normals[2][0], normals[0][1] + normals[1][1] + normals[2][1], normals[0][2] + normals[1][2] + normals[2][2]];
    if dot(normal, s) < 0.0 {
        normal = [-normal[0], -normal[1], -normal[2]];
    }
    Some(DecalSourceTriangle { points, normal, bsp, instance: None })
}

/// The distance from `p` to the nearest point of triangle `t` (Ericson's
/// closest point on a triangle).
pub fn closest_distance(t: &[[f32; 3]; 3], p: [f32; 3]) -> f32 {
    let [a, b, c] = *t;
    let (ab, ac, ap) = (minus(b, a), minus(c, a), minus(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return distance(p, a);
    }
    let bp = minus(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return distance(p, b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return distance(p, plus_scaled(a, ab, v));
    }
    let cp = minus(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return distance(p, c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return distance(p, plus_scaled(a, ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return distance(p, plus_scaled(b, minus(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    distance(p, plus_scaled(plus_scaled(a, ab, v), ac, w))
}

/// Where along `origin + t·segment` (t in [0, 1]) the segment crosses the
/// front of `triangle` (its normal against the segment), if it does.
pub fn segment_hits_front(triangle: &DecalSourceTriangle, origin: [f32; 3], segment: [f32; 3]) -> Option<f32> {
    if dot(triangle.normal, segment) >= 0.0 {
        return None;
    }
    let [a, b, c] = triangle.points;
    let (e1, e2) = (minus(b, a), minus(c, a));
    let h = cross(segment, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / det;
    let s = minus(origin, a);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = f * dot(segment, q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * dot(e2, q);
    (0.0..=1.0).contains(&t).then_some(t)
}

/// A ray's hit: the point, the triangle's normal, its BSP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalHit {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub bsp: BspIndex,
    instance: Option<u16>,
}

impl Halo4DecalGeometry<'_> {
    /// The nearest front-face hit along `origin + t·segment`.
    pub fn cast(&self, origin: [f32; 3], segment: [f32; 3]) -> Option<DecalHit> {
        let half = length(segment) / 2.0;
        let middle = plus_scaled(origin, segment, 0.5);
        let mut best: Option<(f32, DecalHit)> = None;
        self.for_each_near(middle, half, None, &mut |triangle| {
            if let Some(t) = segment_hits_front(&triangle, origin, segment)
                && best.is_none_or(|(b, _)| t < b)
            {
                best = Some((t, DecalHit { point: plus_scaled(origin, segment, t), normal: triangle.normal, bsp: triangle.bsp, instance: triangle.instance }));
            }
            true
        });
        best.map(|(_, hit)| hit)
    }
}

// ---------------------------------------------------------------- the mesh

/// One decal vertex (`rasterizer_vertex_world` as the decal manager fills
/// it: position, UV, normal, tangent; the creation time in `position.w` is
/// the renderer's).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4DecalVertex {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
}

/// MSVC's `rand()` (`214013·s + 2531011`, bits 16–30), seeded per decal.
#[derive(Debug, Clone, Copy)]
pub struct DecalRand(pub u32);

impl DecalRand {
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
        (self.0 >> 16) & 0x7FFF
    }
}

/// `safe_generate_orthogonal_vector_up` (X `0x82B09868`).
pub fn safe_generate_orthogonal_vector_up(forward: [f32; 3], hint: [f32; 3]) -> [f32; 3] {
    let up = if dot(hint, forward).abs() >= 0.9 { cross(forward, [-1.0, 0.0, 0.0]) } else { cross(forward, hint) };
    let up = unit_or_unchanged(up);
    if length(up) <= 0.995 || !up.iter().all(|v| v.is_finite()) { [0.0, 0.0, 1.0] } else { up }
}

/// The box a decal clips to: its centre, axes and half-sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalBox {
    pub centre: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    pub normal: [f32; 3],
    pub extents: [f32; 2],
}

impl DecalBox {
    /// `ClipAndSubmitMesh`'s six planes, as (axis, half-size).
    fn planes(&self) -> [([f32; 3], f32); 3] {
        let [ex, ey] = self.extents;
        [(self.left, ex), (self.up, ey), (self.normal, ex.min(ey))]
    }

    /// `ClipPolygon`: `polygon` inside the box (Sutherland–Hodgman), empty
    /// when nothing is.
    pub fn clip(&self, polygon: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut out: Vec<[f32; 3]> = polygon.to_vec();
        for (axis, half) in self.planes() {
            for sign in [1.0f32, -1.0] {
                // Keep `sign·(p − c)·axis ≤ half`.
                let side = |p: [f32; 3]| half - sign * dot(minus(p, self.centre), axis);
                let input = std::mem::take(&mut out);
                for (i, &p) in input.iter().enumerate() {
                    let q = input[(i + 1) % input.len()];
                    let (sp, sq) = (side(p), side(q));
                    if sp >= 0.0 {
                        out.push(p);
                    }
                    if (sp >= 0.0) != (sq >= 0.0) {
                        let t = sp / (sp - sq);
                        out.push(plus_scaled(p, minus(q, p), t));
                    }
                }
                if out.len() < 3 {
                    return Vec::new();
                }
            }
        }
        out
    }
}

/// `SetupTriangle` for one fanned triangle (module doc); `None` when it is
/// rejected.
pub fn setup_triangle(points: [[f32; 3]; 3], bx: &DecalBox, bias: f32) -> Option<[Halo4DecalVertex; 3]> {
    let [p0, p1, p2] = points;
    let c = cross(minus(p2, p0), minus(p1, p0));
    if 0.5 * length(c) < MINIMUM_TRIANGLE_AREA {
        return None;
    }
    // The fan keeps the source triangle's winding reversed (`CollectHavokTriangles`
    // pushes v2, v1, v0), so this cross product is the source's normal.
    let n = unit_or_unchanged(c);
    let mut t = cross(n, bx.up);
    if dot(t, t) < 0.000_1 {
        t = cross(n, bx.left);
        if dot(t, t) < 0.000_1 {
            return None;
        }
    }
    let t = unit_or_unchanged(t);
    let b = cross(t, n);
    if dot(b, b) < 0.000_1 {
        return None;
    }
    let b = unit_or_unchanged(b);
    let [ex, ey] = bx.extents;
    let vertex = |p: [f32; 3]| {
        let d = minus(p, bx.centre);
        let u = (0.5 * (dot(d, t) / ex + 1.0)).clamp(0.0, 1.0);
        let v = (0.5 * (dot(d, b) / ey + 1.0)).clamp(0.0, 1.0);
        Halo4DecalVertex { position: plus_scaled(p, bx.normal, bias), texcoord: [u, v], normal: n, tangent: t }
    };
    Some([vertex(p0), vertex(p1), vertex(p2)])
}

/// `BuildCheapQuadGeometry` (module doc): two triangles.
pub fn cheap_quad(bx: &DecalBox, bias: f32) -> Vec<Halo4DecalVertex> {
    let centre = plus_scaled(bx.centre, bx.normal, bias);
    let [ex, ey] = bx.extents;
    // The matrix (forward = normal, up = up) has left = up × normal.
    let left = unit_or_unchanged(cross(bx.up, bx.normal));
    let tangent = unit_or_unchanged(cross(bx.normal, bx.up));
    let corner = |l: f32, u: f32, uv: [f32; 2]| Halo4DecalVertex { position: plus_scaled(plus_scaled(centre, left, l), bx.up, u), texcoord: uv, normal: bx.normal, tangent };
    let q = [corner(-ex, -ey, [1.0, 0.0]), corner(ex, -ey, [0.0, 0.0]), corner(ex, ey, [0.0, 1.0]), corner(-ex, ey, [1.0, 1.0])];
    vec![q[0], q[1], q[2], q[0], q[2], q[3]]
}

/// A decal's radius (`ProcessProtoDecal` X `0x830BAF88`): decal `i`'s lower
/// bound plus decal 0's span times `(rand() % 100) · 0.01`.
pub fn decal_radius(lower: f32, span: f32, rand: u32) -> f32 {
    lower + span * (rand % 100) as f32 * 0.01
}

/// The cluster a decal lies in (module doc, *Visibility*): the one
/// holding a point [`HIT_CLUSTER_OFFSET`] off the hit along its normal, on
/// the side the decal faces; the hit's own, then the far side's, when that
/// point is in none.
fn decal_hit_cluster(level: &Level, bsp: BspIndex, point: [f32; 3], normal: [f32; 3]) -> Option<ClusterReference> {
    let at = |k: f32| {
        let p = plus_scaled(point, normal, k);
        level.collision.cluster_at(BspMask::single(bsp), RealPoint3d { x: p[0], y: p[1], z: p[2] })
    };
    at(HIT_CLUSTER_OFFSET).or_else(|| at(0.0)).or_else(|| at(-HIT_CLUSTER_OFFSET))
}

/// The meshes of one creation message (`ProcessProtoDecal`, 0x14050B030).
fn project(
    geometry: &Halo4DecalGeometry<'_>,
    system: &DecalSystemDefinition,
    system_index: u16,
    input: &Halo4DecalInput,
    depth_bias_override: f32,
) -> Vec<DecalMesh> {
    let direction = unit_or_unchanged(input.direction);
    let forward = [direction[0] * RAY_LENGTH, direction[1] * RAY_LENGTH, direction[2] * RAY_LENGTH];
    let (hit, reversed) = match geometry.cast(input.origin, forward) {
        Some(hit) => (hit, false),
        None => {
            let Some(hit) = geometry.cast(input.origin, forward.map(|x| -x)) else { return Vec::new() };
            (hit, true)
        }
    };
    let scale = if input.scale.iter().any(|scale| scale.abs() < 0.000_1) { [1.0, 1.0] } else { input.scale };
    let left = if length(input.left) > 0.000_1 { input.left } else { safe_generate_orthogonal_vector_up(hit.normal, [0.0, 1.0, 0.0]) };
    let up = safe_generate_orthogonal_vector_up(hit.normal, left);
    let hit_cluster = decal_hit_cluster(geometry.level, hit.bsp, hit.point, hit.normal);
    let fan_bias = {
        let base = system.decals.first().map_or(DEPTH_BIAS_MIN, |d| d.depth_bias);
        let base = if depth_bias_override > 0.0 { depth_bias_override } else { base };
        if reversed { -base } else { base }
    };
    let mut rand = DecalRand(input.scenario_decal);
    let mut out = Vec::new();
    // 0x14050B572 rolls on decal 0's first bitmap before the radius loop.
    let count = system.decals.first().map_or(0, |decal| decal.first_sequence_sprites());
    let sprite_index = if count == 0 { 0 } else { roll_sprite_index(&mut rand, count, system.sprite_bounds) };
    // `ProcessProtoDecal` reads the radius range of decal 0 (the system's
    // first, fetched before the loop) and the lower bound of decal `i`.
    let span = system.decals.first().map_or(0.0, |d| d.radius.1 - d.radius.0);
    for (i, decal) in system.decals.iter().enumerate() {
        let radius = decal_radius(decal.radius.0, span, rand.next_u32());
        let (sprite, _) = decal.sprite(0, sprite_index, false);
        let extents = [radius * scale[0], radius * scale[1]];
        if extents.iter().any(|&extent| !extent.is_finite() || extent <= 0.0) {
            continue;
        }
        let bx = DecalBox { centre: hit.point, left, up, normal: hit.normal, extents };
        let cull = if input.cull_angle.abs() > 0.000_1 { input.cull_angle } else { decal.cull_angle };
        let cheap = extents[0] * extents[1] < CHEAP_QUAD_AREA || system.flags.force_planar || input.force_planar;
        let mut pieces = BTreeMap::new();
        if cheap {
            pieces.insert((hit.bsp, hit.instance), cheap_quad(&bx, decal.depth_bias));
        } else {
            let reach = extents[0].hypot(extents[1]);
            let mut points = 0;
            geometry.for_each_near(hit.point, reach, Some(hit.bsp), &mut |triangle| {
                if dot(triangle.normal, hit.normal).clamp(-1.0, 1.0).acos().to_degrees() >= cull {
                    return true;
                }
                points += 3;
                // CollectHavokTriangles stores v2, v1, v0 (0x830B86F8).
                let [a, b, c] = triangle.points;
                let polygon = bx.clip(&[c, b, a]);
                for k in 2..polygon.len() {
                    if let Some(made) = setup_triangle([polygon[0], polygon[k - 1], polygon[k]], &bx, fan_bias) {
                        pieces.entry((triangle.bsp, triangle.instance)).or_default().extend_from_slice(&made);
                    }
                }
                points < MAXIMUM_POINTS
            });
        }
        let primary_key = (hit.bsp, hit.instance);
        let primary = pieces.remove(&primary_key).map(|vertices| (primary_key, vertices));
        for ((bsp, instance), vertices) in primary.into_iter().chain(pieces).take(16) {
            let Some(first) = vertices.first() else { continue };
            let cluster = if bsp == hit.bsp { hit_cluster } else { decal_hit_cluster(geometry.level, bsp, first.position, first.normal) };
            let Some(cluster) = cluster else { continue };
            let transform = instance.and_then(|id| geometry.level.bsp(bsp)?.structure.instances.get(usize::from(id)).map(|i| &i.transform));
            let vertices: Vec<_> = vertices.into_iter().map(|v| {
                let (position, normal, tangent) = match transform {
                    Some(transform) => {
                        let (p, n) = to_local(transform, v.position, v.normal);
                        let (_, t) = to_local(transform, v.position, v.tangent);
                        (p, unit_or_unchanged([n.i, n.j, n.k]), unit_or_unchanged([t.i, t.j, t.k]))
                    }
                    None => (RealPoint3d { x: v.position[0], y: v.position[1], z: v.position[2] }, v.normal, v.tangent),
                };
                DecalVertex { position, texcoord: v.texcoord, normal, tangent, binormal: cross(tangent, normal) }
            }).collect();
            let indices = (0..vertices.len() as u16).collect();
            out.push(DecalMesh {
                scenario_decal: input.scenario_decal, system: system_index, decal: i as u16, cluster, instance,
                vertices, indices, sprite, texture_scale: extents, radius, extents, center: hit.point,
                pass: decal.pass, specular: 1.0, floating: cheap,
            });
        }
    }
    out
}

fn roll_sprite_index(random: &mut DecalRand, count: usize, (lo, hi): (i16, i16)) -> usize {
    let rolled = random.next_u32() as usize % count;
    if i32::from(lo) + i32::from(hi) == 0 || lo < 0 || hi < lo {
        return rolled;
    }
    let span = usize::from((hi - lo) as u16) + 1;
    usize::from((lo as u8).wrapping_add((rolled as u8 as usize % span) as u8))
}

pub(super) fn place(
    level: &Level,
    tags: &Tags,
    threads: usize,
    numbers: &HashMap<String, u16>,
    systems: &[(TagReference, Option<Arc<DecalSystemDefinition>>)],
) -> Vec<DecalMesh> {
    let (inputs, depth_bias) = decal_inputs(tags, level);
    if inputs.is_empty() || tags.is_cancelled() {
        return Vec::new();
    }
    let geometry = Halo4DecalGeometry::new(level);
    par_map(&inputs, threads, |input| {
        let system = *numbers.get(&input.definition.path.to_ascii_lowercase())?;
        let definition = systems.get(usize::from(system))?.1.as_deref()?;
        (!tags.is_cancelled()).then(|| project(&geometry, definition, system, input, depth_bias))
    }).into_iter().flatten().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::RealQuaternion;

    fn floor_box(extents: [f32; 2]) -> DecalBox {
        DecalBox { centre: [0.0; 3], left: [0.0, 1.0, 0.0], up: [-1.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], extents }
    }

    /// The identity rotation's decal looks down: origin 0.1 above, direction
    /// −z, left +y; a decal turned to look straight up takes the engine's
    /// special case (the control: any other direction is kept).
    #[test]
    fn the_input_lifts_the_origin_and_looks_down_the_rotation() {
        let decal = ScenarioDecal {
            definition: Some(TagReference { group: Some(u32::from_be_bytes(*b"decs")), path: "d".into() }),
            position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            rotation: Some(RealQuaternion::IDENTITY),
            yaw_pitch: None,
            scale: (2.0, 3.0),
            manual_bsps: BspMask::EMPTY,
        };
        let input = scenario_decal_to_decal_input(7, &decal, Halo4DecalPlacementExtras { force_planar: true, cull_angle: 45.0 }).unwrap();
        assert!((input.origin[2] - 3.1).abs() < 1e-6 && input.direction == [0.0, 0.0, -1.0] && input.left == [0.0, 1.0, 0.0]);
        assert_eq!((input.scale, input.cull_angle, input.force_planar, input.scenario_decal), ([2.0, 3.0], 45.0, true, 7));
        // Half a turn about x: up is −z, so the direction is exactly +z.
        let flipped = ScenarioDecal { rotation: Some(RealQuaternion { i: 1.0, j: 0.0, k: 0.0, w: 0.0 }), ..decal.clone() };
        let input = scenario_decal_to_decal_input(0, &flipped, Halo4DecalPlacementExtras::default()).unwrap();
        assert_eq!(input.direction, [0.0, 0.0, -1.0], "(0, 0, 1) becomes (0, 0, −1)");
        assert!((input.origin[2] - (3.0 - 0.1 + 0.001)).abs() < 1e-5);
        assert!(scenario_decal_to_decal_input(0, &ScenarioDecal { rotation: None, ..decal }, Halo4DecalPlacementExtras::default()).is_none());
    }

    #[test]
    fn manual_bsps_gate_only_when_set() {
        assert!(manual_bsps_admit(BspMask::EMPTY, BspMask::single(0)));
        assert!(manual_bsps_admit(BspMask::single(1).with(2), BspMask::single(2)));
        assert!(!manual_bsps_admit(BspMask::single(1), BspMask::single(0)), "the control: a decal for another BSP");
    }

    /// The orthogonal up: perpendicular to the forward and the hint; a hint
    /// along the forward takes the backward axis instead.
    #[test]
    fn the_orthogonal_up_is_the_engines() {
        assert_eq!(safe_generate_orthogonal_vector_up([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0]);
        let along = safe_generate_orthogonal_vector_up([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
        assert_eq!(along, [0.0, -1.0, 0.0], "z × −x");
        assert_eq!(safe_generate_orthogonal_vector_up([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], "x × −x fails: world up");
    }

    /// A floor triangle larger than the box clips to the box's square; one
    /// wholly outside clips to nothing (the control).
    #[test]
    fn the_box_clips_to_its_extents() {
        let bx = floor_box([1.0, 0.5]);
        let big = [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]];
        let clipped = bx.clip(&big);
        assert!(clipped.len() >= 4);
        for p in &clipped {
            assert!(p[1].abs() <= 1.0 + 1e-5 && p[0].abs() <= 0.5 + 1e-5, "{p:?}");
        }
        assert!(bx.clip(&[[5.0, 5.0, 0.0], [6.0, 5.0, 0.0], [5.0, 6.0, 0.0]]).is_empty());
        // Past the depth half-size (min(ex, ey) = 0.5) along the normal.
        assert!(bx.clip(&[[0.0, 0.0, 0.6], [0.1, 0.0, 0.6], [0.0, 0.1, 0.6]]).is_empty());
    }

    /// `SetupTriangle`'s UVs: the box's corners map to the unit square's,
    /// u running against left (T = n × up = −left), v along up; the vertex
    /// moves the bias along the normal; a sliver is rejected (the control).
    #[test]
    fn setup_maps_the_box_onto_the_unit_square() {
        let bx = floor_box([1.0, 2.0]);
        // Wound so that (p2 − p0) × (p1 − p0) is +z.
        let made = setup_triangle([[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &bx, 0.01).unwrap();
        assert_eq!(made[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(made[0].tangent, [0.0, -1.0, 0.0], "T = n × up = −left");
        assert_eq!(made[0].texcoord, [0.5, 0.5]);
        assert_eq!(made[1].texcoord, [0.5, 1.0], "a step along up (−x) raises v");
        assert_eq!(made[2].texcoord, [0.0, 0.5], "a step along left lowers u");
        assert!((made[0].position[2] - 0.01).abs() < 1e-7);
        assert!(setup_triangle([[0.0; 3], [0.001, 0.0, 0.0], [0.0, 0.001, 0.0]], &bx, 0.0).is_none());
    }

    /// The cheap quad: its corners at ±ex along left and ±ey along up with
    /// the engine's UVs, and the same UV rule `SetupTriangle` gives (the
    /// two paths agree on a point).
    #[test]
    fn the_cheap_quad_agrees_with_the_clipped_rule() {
        let bx = floor_box([1.0, 2.0]);
        let quad = cheap_quad(&bx, 0.0);
        assert_eq!(quad.len(), 6);
        assert_eq!(quad[0].position, [2.0, -1.0, 0.0], "−ex left, −ey up");
        assert_eq!(quad[0].texcoord, [1.0, 0.0]);
        let clipped = setup_triangle([quad[0].position, quad[2].position, quad[1].position], &bx, 0.0).unwrap();
        assert_eq!(clipped[0].texcoord, quad[0].texcoord);
        assert_eq!(clipped[0].tangent, quad[0].tangent);
    }

    /// A segment crosses a triangle's front only: the same segment from
    /// behind misses (the control).
    #[test]
    fn segments_hit_front_faces_only() {
        let t = source_triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]; 3], 0).unwrap();
        assert_eq!(t.normal, [0.0, 0.0, 1.0]);
        assert_eq!(segment_hits_front(&t, [0.0, 0.0, 0.5], [0.0, 0.0, -1.0]), Some(0.5));
        assert_eq!(segment_hits_front(&t, [0.0, 0.0, -0.5], [0.0, 0.0, 1.0]), None);
        assert_eq!(segment_hits_front(&t, [0.0, 0.0, 2.0], [0.0, 0.0, -1.0]), None, "short of it");
        // The vertex normals turn a clockwise triangle's normal.
        let turned = source_triangle([[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0]], [[0.0, 0.0, 1.0]; 3], 0).unwrap();
        assert_eq!(turned.normal, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn closest_distance_reaches_faces_edges_and_corners() {
        let t = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!((closest_distance(&t, [0.2, 0.2, 3.0]) - 3.0).abs() < 1e-6);
        assert!((closest_distance(&t, [-1.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((closest_distance(&t, [1.0, 1.0, 0.0]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    /// MSVC's sequence from seed 1 (41, 18467, 6334): the radius draw is
    /// `rand() % 100`.
    #[test]
    fn the_radius_span_is_decal_zeros() {
        // rand() % 100 = 50: half of decal 0's span over decal i's lower bound.
        assert!((decal_radius(0.1, 0.2, 150) - 0.2).abs() < 1e-6);
        assert_eq!(decal_radius(0.3, 0.0, 77), 0.3, "no span: the lower bound alone");
        assert_ne!(decal_radius(0.1, 0.2, 150), decal_radius(0.1, 0.4, 150), "the span decides");
    }

    #[test]
    fn rand_is_msvcs() {
        let mut r = DecalRand(1);
        assert_eq!([r.next_u32(), r.next_u32(), r.next_u32()], [41, 18467, 6334]);
    }

    #[test]
    fn the_havok_decal_rolls_the_atlas_before_its_radius() {
        let mut r = DecalRand(1);
        // 41 modulo 5 is 1, then bounds [1, 3] remap that to 2.
        assert_eq!(roll_sprite_index(&mut r, 5, (1, 3)), 2);
        assert_eq!(r.next_u32(), 18_467);
    }
}
