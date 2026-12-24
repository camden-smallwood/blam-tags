//! What is under the mouse: a ray against the drawn triangles ([`pick`]) and
//! against shapes that are no mesh ([`pick_analytic`]), and what a pick names
//! ([`Picked`]). No Ares counterpart.
//!
//! The ray meets what the view draws: the instances of its visible set, the
//! parts chosen there, posed vertices where they stand now. A face that its
//! material culls lets the ray through, so what is seen behind a one-sided
//! wall is what gets picked. That is the rule of the games' own editors, whose
//! rays take front faces only (Halo CE's mask 0x61, `0x450280`; Halo 2
//! `0x42EA2F`; Halo 3 `0x1400616E0`). The alpha of a cutout is never read
//! there, and it is not here: a leaf card is picked whole.
//!
//! The hit names the instance (and so its cluster or placed instance), its mesh
//! and part, and the part's material.

use std::collections::HashMap;
use std::ops::Range;

use blam_sim::animations::animation_pose::{WeightRule, skin_point};
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::math::intersections::{line_box, line_triangle, point_in_polygon};
use blam_tags::math::matrix_math::{affine_inverse, transform_point, transform_vector};
use blam_tags::math::real_math::{Aabb, cross, dot, minus as sub, plus as add3, scaled as scale3};

use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexAttribute, VertexFormat, VertexLayout, location};
use crate::render::render_debug_commands::DebugMarker;
use crate::render::render_instance::{DrawableTags, PartChoice};
use crate::render::render_frame_ids::StageId;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_stages::{DrawOverrides, StageKind};
use crate::render::render_structure::{InstanceOrigin, MeshOrigin};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::render_world::WorldRef;
use crate::render::views::render_view_frame::{GameView, ViewFrame};
use crate::render_methods::render_method_submit::{MaterialId, MaterialPasses};

/// What a [`PickId`](crate::render::render_instance::PickId) names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Picked {
    Nothing,
    Instance(u32),
    /// By `ObjectIndex`.
    Object(u32),
    /// Something an object's effect draws, by the object's `Level::objects`
    /// index (not [`Self::Object`]'s).
    Effect(u32),
    Other(u8, u32),
}

/// A ray's nearest triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit {
    /// The instance's slot.
    pub instance: u32,
    pub origin: InstanceOrigin,
    /// The instance's cluster, or where its object is.
    pub cluster: Option<ClusterReference>,
    pub mesh: MeshOrigin,
    /// The part's index in its mesh.
    pub part: u16,
    pub material: MaterialId,
    pub point: [f32; 3],
    /// The hit triangle's posed corners in world space, in mesh winding order.
    pub corners: [[f32; 3]; 3],
    pub distance: f32,
}

/// Whether the unit ray `(o, d)` passes within `r` of `c`, ahead of `o`.
pub fn ray_meets_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], r: f32) -> bool {
    let to = sub(c, o);
    let along = dot(to, d);
    let closest = dot(to, to) - along * along;
    closest <= r * r && (along >= 0.0 || dot(to, to) <= r * r)
}

/// How far a bound is widened, against rounding and for flat boxes.
const SLACK: f32 = 1e-3;

/// Which faces of a material are drawn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Faces {
    front: bool,
    back: bool,
}

impl Faces {
    const BOTH: Self = Self { front: true, back: true };

    /// A face shows when a pass that writes color does not cull it. A material
    /// without such a pass is drawn in a way only its feature knows: both.
    fn of(material: &dyn MaterialPasses) -> Self {
        let mut faces = Self::default();
        material.passes(&mut |_, _, pass| faces.add(&pass.state));
        if faces == Self::default() { Self::BOTH } else { faces }
    }

    fn add(&mut self, pass: &PassState) {
        if pass.write_mask.iter().all(|mask| *mask == 0) {
            return;
        }
        self.front |= pass.cull != CullKey::FRONT;
        self.back |= pass.cull != CullKey::BACK;
    }

    fn show(self, front: bool) -> bool {
        if front { self.front } else { self.back }
    }
}

/// The nearest drawn triangle among `visible` along the ray from `origin` in
/// `direction`, which has length 1. Of two at one distance (a surface drawn
/// twice) the instance with the higher slot is taken, and its first part.
///
/// `_view` could say more in Halo CE alone, whose walk leaves out single
/// surfaces of a cluster. The structure is picked whole: what the walk left
/// out is hidden behind what it did not.
pub fn pick(world: WorldRef<'_>, visible: &VisibleLevel, _view: &GameView, origin: [f32; 3], direction: [f32; 3]) -> Option<PickHit> {
    pick_drawn(world, &visible.set, origin, direction, &mut material_faces(world))
}

/// Picks the decorator rows and index prefixes submitted in this frame,
/// alongside the geometry of its main visible set.
pub fn pick_frame(world: WorldRef<'_>, frame: &ViewFrame, origin: [f32; 3], direction: [f32; 3]) -> Option<PickHit> {
    let mut batches = vec![PickBatch { visible: &frame.visible.set, group: PickGroup::Geometry, overrides: None }];
    for stage in frame.stages.stages.iter().filter(|stage| stage.id == StageId::Decorators) {
        let (StageKind::Draw(draw), Some(visible)) = (&stage.kind, stage.view.as_ref().and_then(|view| view.visible.as_ref())) else { continue };
        batches.push(PickBatch { visible, group: PickGroup::InstancedDecorators, overrides: draw.overrides.as_deref() });
    }
    pick_batches(world, &batches, origin, direction, &mut material_faces(world))
}

fn material_faces<'a>(world: WorldRef<'a>) -> impl FnMut(MaterialId) -> Faces + 'a {
    let mut known: HashMap<MaterialId, Faces> = HashMap::new();
    let materials = &world.assets.materials;
    move |id| {
        *known.entry(id).or_insert_with(|| materials.get(id.0 as usize).map_or(Faces::BOTH, |material| Faces::of(&*material.passes)))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PickGroup {
    All,
    Geometry,
    InstancedDecorators,
}

struct PickBatch<'a> {
    visible: &'a VisibleSet,
    group: PickGroup,
    overrides: Option<&'a DrawOverrides>,
}

/// A triangle of an instance.
#[derive(Clone, Copy)]
struct TriangleHit {
    slot: u32,
    part: u16,
    material: MaterialId,
    corners: [[f32; 3]; 3],
    distance: f32,
}

/// [`pick`] with `faces` as the materials' answer.
fn pick_drawn(
    world: WorldRef<'_>,
    visible: &VisibleSet,
    origin: [f32; 3],
    direction: [f32; 3],
    faces: &mut dyn FnMut(MaterialId) -> Faces,
) -> Option<PickHit> {
    let batches = [PickBatch { visible, group: PickGroup::All, overrides: None }];
    pick_batches(world, &batches, origin, direction, faces)
}

fn pick_batches(
    world: WorldRef<'_>,
    batches: &[PickBatch<'_>],
    origin: [f32; 3],
    direction: [f32; 3],
    faces: &mut dyn FnMut(MaterialId) -> Faces,
) -> Option<PickHit> {
    let mut reached = Vec::new();
    for batch in batches {
        for &(slot, _) in &batch.visible.instances {
            if let Some(from) = entry_distance(world, slot, origin, direction, batch.group) {
                reached.push((from, slot, batch));
            }
        }
    }
    // By where the ray enters their bounds: the meshes behind the hit are never
    // walked.
    reached.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut best: Option<TriangleHit> = None;
    for (from, slot, batch) in reached {
        if best.is_some_and(|best| best.distance < from) {
            break;
        }
        let Some(hit) = nearest_triangle(world, batch, slot, origin, direction, faces) else { continue };
        if best.is_none_or(|best| hit.distance < best.distance || (hit.distance == best.distance && hit.slot > best.slot)) {
            best = Some(hit);
        }
    }
    best.map(|hit| named(world, hit, origin, direction))
}

fn named(world: WorldRef<'_>, hit: TriangleHit, origin: [f32; 3], direction: [f32; 3]) -> PickHit {
    let row = world.instance(hit.slot);
    let origins = &world.assets.origins;
    let own = row.cluster.map(|(bsp, cluster)| ClusterReference { bsp, cluster });
    PickHit {
        instance: hit.slot,
        // What an edit added has no origin; its pick names it.
        origin: origins.instances.get(hit.slot as usize).copied().unwrap_or(InstanceOrigin::Layer { layer: u16::MAX, pick: row.pick }),
        cluster: own.or_else(|| world.object_of(hit.slot)?.cluster),
        mesh: origins.meshes.get(row.mesh.0 as usize).copied().unwrap_or(MeshOrigin { bsp: 0, mesh: 0, layer: None }),
        part: hit.part,
        material: hit.material,
        point: add3(origin, scale3(direction, hit.distance)),
        corners: hit.corners.map(|corner| transform_point(&row.transform, corner)),
        distance: hit.distance,
    }
}

/// Where the ray enters the bounds of instance `slot` at the earliest. `None`:
/// it misses them, or the instance is not picked.
fn entry_distance(world: WorldRef<'_>, slot: u32, origin: [f32; 3], direction: [f32; 3], group: PickGroup) -> Option<f32> {
    if slot as usize >= world.instances.len() || world.instances.resolve(world.instances.handle(slot)).is_none() {
        return None;
    }
    let row = world.instance(slot);
    // The rig's mirrors, boxes, volumes and quads are drawn only by its own
    // stages; patchy fog is a quad over the screen.
    if row.tags.intersects(DrawableTags::RIG.union(DrawableTags::PATCHY_FOG).union(DrawableTags::SHIELD)) {
        return None;
    }
    let desc = &world.mesh(row.mesh).desc;
    let decorator = desc.streams.iter().any(|stream| stream.decorator.is_some());
    if desc.bounds.is_empty()
        || match group {
            PickGroup::All => false,
            PickGroup::Geometry => decorator,
            PickGroup::InstancedDecorators => !decorator,
        }
        || !decorator && desc.stream_instances().is_some()
    {
        return None;
    }
    if pose_of(world, slot, desc).is_some() {
        // Neither the box of the default pose nor the object's sphere is sure
        // to hold a posed mesh; one that misses both is not near the ray.
        let sphere = world.sphere(slot);
        let at_rest = grown(&desc.bounds.transformed(&row.transform));
        let near = ray_meets_sphere(origin, direction, sphere.center, sphere.radius + SLACK) || line_box(origin, direction, 0.0, &at_rest).is_some();
        return near.then_some(0.0);
    }
    let (from, along) = in_space_of(&row.transform, origin, direction);
    line_box(from, along, 0.0, &grown(&desc.bounds))
}

fn grown(bounds: &Aabb) -> Aabb {
    Aabb { min: bounds.min.map(|axis| axis - SLACK), max: bounds.max.map(|axis| axis + SLACK) }
}

/// The ray in the space of `transform`. Distances along it stay those of the
/// world.
fn in_space_of(transform: &[f32; 12], origin: [f32; 3], direction: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let inverse = affine_inverse(transform);
    (transform_point(&inverse, origin), transform_vector(&inverse, direction))
}

/// The skinning rows that move the vertices of instance `slot`. `None`: they
/// are drawn as they are stored.
fn pose_of<'a>(world: WorldRef<'a>, slot: u32, desc: &MeshDesc) -> Option<&'a [[f32; 4]]> {
    if desc.nodes.is_empty() {
        return None;
    }
    world.object_of(slot)?.pose.as_deref()
}

/// The nearest triangle of instance `slot` that shows its drawn face to the
/// ray.
fn nearest_triangle(
    world: WorldRef<'_>,
    batch: &PickBatch<'_>,
    slot: u32,
    origin: [f32; 3],
    direction: [f32; 3],
    faces: &mut dyn FnMut(MaterialId) -> Faces,
) -> Option<TriangleHit> {
    let row = world.instance(slot);
    let desc = &world.mesh(row.mesh).desc;
    let rule = world.assets.game.map_or(WeightRule::Normalized, WeightRule::of);
    let vertices = Vertices::of(desc, pose_of(world, slot, desc), rule)?;
    let own: Option<&[u16]> = match &row.parts {
        PartChoice::All => None,
        PartChoice::Some(parts) => Some(&parts[..]),
        PartChoice::None => Some(&[]),
    };
    // The view's choice of parts wins over the instance's own.
    let chosen = batch.visible.parts_of(slot).map(|parts| &parts[..]).or(own);
    let (from, along) = in_space_of(&row.transform, origin, direction);
    // A mirroring placement turns the winding of every triangle.
    let [xx, xy, xz, yx, yy, yz, zx, zy, zz, ..] = row.transform;
    let mirrored = dot([xx, xy, xz], cross([yx, yy, yz], [zx, zy, zz])) < 0.0;
    let decorator = desc.streams.iter().find_map(|stream| Some((stream.decorator?, stream.data.as_ref()?.bytes())));
    let plant_bounds = decorator.map(|_| {
        let count = vertices.bytes.len() / (desc.layout.stride as usize).max(1);
        grown(&Aabb::from_points((0..count as u32).filter_map(|vertex| vertices.position(vertex))))
    });
    let mut nearest: Option<TriangleHit> = None;
    for (index, part) in (0u16..).zip(&desc.parts) {
        if chosen.is_some_and(|chosen| !chosen.contains(&index)) {
            continue;
        }
        let range = part_indices(batch.overrides, slot, index, part);
        let shown = faces(part.material);
        let mut try_part = |from, along, plant: Option<[f32; 12]>| {
            let limit = nearest.map_or(f32::INFINITY, |hit| hit.distance);
            if let Some((distance, corners)) = vertices.hit(range.clone(), from, along, shown, mirrored, limit) {
                let corners = plant.map_or(corners, |plant| corners.map(|corner| transform_point(&plant, corner)));
                nearest = Some(TriangleHit { slot, part: index, material: part.material, corners, distance });
            }
        };
        if let Some(((space, bytes), bounds)) = decorator.zip(plant_bounds.as_ref()) {
            let Some(count) = desc.stream_instances() else { continue };
            let plants = part.instances.clone().unwrap_or(0..count);
            for plant in plants.start..plants.end.min(count) {
                let Some(transform) = space.transform(bytes, plant) else { continue };
                let (from, along) = in_space_of(&transform, from, along);
                if line_box(from, along, 0.0, bounds).is_some() {
                    try_part(from, along, Some(transform));
                }
            }
        } else if desc.stream_instances().is_none() {
            try_part(from, along, None);
        }
    }
    nearest
}

fn part_indices(overrides: Option<&DrawOverrides>, slot: u32, index: u16, part: &MeshPart) -> Range<u32> {
    if let Some(overrides) = overrides
        && let Ok(at) = overrides.indices.binary_search_by_key(&(slot, index), |&(slot, part, _)| (slot, part))
    {
        return overrides.indices[at].2.clone();
    }
    part.index_start..part.index_start.saturating_add(part.index_count)
}

/// The vertices of a mesh as they are drawn, before the instance's transform.
struct Vertices<'a> {
    desc: &'a MeshDesc,
    bytes: &'a [u8],
    /// Where a vertex holds its position.
    position: usize,
    skin: Option<Skin<'a>>,
}

struct Skin<'a> {
    /// Three rows a node of the model.
    rows: &'a [[f32; 4]],
    slots: VertexAttribute,
    weights: VertexAttribute,
    rule: WeightRule,
}

/// The attribute of `semantic`, if `layout` has it.
fn attribute_of(layout: &VertexLayout, semantic: &str) -> Option<VertexAttribute> {
    let at = location(semantic);
    layout.attributes.iter().copied().find(|attribute| attribute.location == at)
}

/// `N` floats of a vertex.
fn floats<const N: usize>(vertex: &[u8], at: usize) -> Option<[f32; N]> {
    let (values, _) = vertex.get(at..at + N * 4)?.as_chunks::<4>();
    Some(std::array::from_fn(|k| f32::from_le_bytes(values[k])))
}

/// An attribute of four floats, whole or half. `None`: no layout with bones has
/// another format.
fn four_floats(vertex: &[u8], attribute: VertexAttribute) -> Option<[f32; 4]> {
    let at = attribute.offset as usize;
    if attribute.format == VertexFormat::Float16x4 {
        let (values, _) = vertex.get(at..at + 8)?.as_chunks::<2>();
        return Some(std::array::from_fn(|k| half_to_f32(u16::from_le_bytes(values[k]))));
    }
    if attribute.format == VertexFormat::Float32x4 { floats(vertex, at) } else { None }
}

impl<'a> Vertices<'a> {
    /// `None`: the mesh holds no places (corners of a quad on the screen,
    /// vertices that their shader makes).
    fn of(desc: &'a MeshDesc, pose: Option<&'a [[f32; 4]]>, rule: WeightRule) -> Option<Self> {
        let position = attribute_of(&desc.layout, "POSITION0")?;
        if !matches!(position.format, VertexFormat::Float32x3 | VertexFormat::Float32x4) {
            return None;
        }
        let skin = pose.and_then(|rows| {
            let (slots, weights) = (attribute_of(&desc.layout, "BLENDINDICES0")?, attribute_of(&desc.layout, "BLENDWEIGHT0")?);
            Some(Skin { rows, slots, weights, rule })
        });
        Some(Self { desc, bytes: desc.vertices.bytes(), position: position.offset as usize, skin })
    }

    /// `None`: past the end.
    fn position(&self, vertex: u32) -> Option<[f32; 3]> {
        let stride = self.desc.layout.stride as usize;
        let start = (vertex as usize).checked_mul(stride)?;
        let vertex = self.bytes.get(start..start.checked_add(stride)?)?;
        let stored = floats(vertex, self.position)?;
        let Some(skin) = &self.skin else { return Some(stored) };
        let (slots, weights) = (four_floats(vertex, skin.slots)?, four_floats(vertex, skin.weights)?);
        let mut nodes = [0u16; 4];
        for (k, (slot, weight)) in slots.into_iter().zip(weights).enumerate() {
            let node = self.desc.nodes.get(slot as usize).copied().filter(|node| (usize::from(*node) + 1) * 3 <= skin.rows.len());
            match node {
                Some(node) => nodes[k] = node,
                // The slot of vertices without weights, which follow no node.
                None if weight > 0.0 => return Some(stored),
                None => {}
            }
        }
        Some(skin_point(skin.rows, nodes, weights, stored, skin.rule))
    }

    fn hit(
        &self,
        range: Range<u32>,
        from: [f32; 3],
        along: [f32; 3],
        faces: Faces,
        mirrored: bool,
        mut limit: f32,
    ) -> Option<(f32, [[f32; 3]; 3])> {
        let mut nearest = None;
        for triangle in 0..range.end.saturating_sub(range.start) / 3 {
            let first = range.start + triangle * 3;
            let corner = |at: u32| self.position(self.desc.indices.get(first.checked_add(at)?)?);
            let (Some(a), Some(b), Some(c)) = (corner(0), corner(1), corner(2)) else { break };
            let corners = [a, b, c];
            let Some((distance, front)) = line_triangle(from, along, corners) else { continue };
            if distance > 0.0 && distance < limit && faces.show(front != mirrored) {
                nearest = Some((distance, corners));
                limit = distance;
            }
        }
        nearest
    }
}

/// Two triangles at x, y in 0..1, one at z 0 in cluster 3 and one in front
/// of it at z 2 in cluster 7, one mesh (origin BSP 0, mesh 4) whose one part
/// is material 5, seen from above on their front: the picking tests' world,
/// here and in a host's.
#[cfg(any(test, feature = "test-support"))]
pub fn stacked_test_scene() -> crate::render::render_world::RenderWorld {
    use std::sync::Arc;

    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::translation;

    use crate::render::render_instance::{Instance, InstanceLighting, PickId};
    use crate::render::render_layer_filter::Layer;
    use crate::render::render_mesh::{MeshEntry, MeshId, MeshPart};
    use crate::render::render_scene::Scene;
    use crate::render::render_structure::SceneOrigins;
    use crate::render::render_world::{LevelAssets, RenderWorld};

    // `VertexLayout::plain`: position, normal, texture coordinate.
    let mut vertices = Vec::new();
    for [x, y] in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
        for value in [x, y, 0.0, 0.0, 0.0, 1.0, x, y] {
            vertices.extend_from_slice(&value.to_le_bytes());
        }
    }
    let bounds = Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0] };
    let desc = MeshDesc::new(VertexLayout::plain(), vertices, vec![0u32, 1, 2], vec![MeshPart::new(0, 3, MaterialId(5))], bounds);
    let at = |z: f32, cluster: u16| Instance {
        mesh: MeshId(0),
        transform: translation([0.0, 0.0, z]),
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: Some((0, cluster)),
        tags: DrawableTags::STRUCTURE,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::All,
        layer: Layer::Structure,
    };
    let scene = Scene { meshes: vec![MeshEntry { desc }], instances: vec![at(0.0, 3), at(2.0, 7)], ..Scene::default() };
    let origins = SceneOrigins {
        instances: vec![InstanceOrigin::Cluster { bsp: 0, cluster: 3 }, InstanceOrigin::Cluster { bsp: 0, cluster: 7 }],
        meshes: vec![MeshOrigin { bsp: 0, mesh: 4, layer: None }],
        ..SceneOrigins::default()
    };
    let mut world = RenderWorld::of_scene(GameId::Halo3, scene);
    world.assets = Arc::new(LevelAssets { origins: Arc::new(origins), ..LevelAssets::clone(&world.assets) });
    world
}

// ---------------------------------------------------------------------------
// Analytic shapes: elements that are not meshes (markers, volumes, AI points)

/// The shape an element that is not a mesh is picked and boxed by (a marker,
/// volume or AI point), placed in world space by whoever converts the row.
#[derive(Debug, Clone, PartialEq)]
pub enum MarkerShape {
    /// A point, picked within `radius` (a screen-sized handle in world units).
    Point { radius: f32 },
    /// A sphere about the origin.
    Sphere { radius: f32 },
    /// A box about the origin: half extents along `axes` (unit, world space).
    Box { half: [f32; 3], axes: [[f32; 3]; 3] },
    /// An upright cylinder from `origin.z + lower` to `origin.z + upper`.
    Cylinder { radius: f32, lower: f32, upper: f32 },
    /// A polygon's outline (world points) extruded up by `height`.
    Polygon { points: Vec<[f32; 3]>, height: f32 },
    /// A segment from the origin to `to`, picked within `radius`.
    Segment { to: [f32; 3], radius: f32 },
}

/// One analytically picked element.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyticSubject {
    pub subject: SubjectRef,
    pub origin: [f32; 3],
    pub shape: MarkerShape,
}

/// The distance along the unit ray to the sphere `(c, r)`, the near side,
/// or 0 from inside.
fn analytic_ray_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], r: f32) -> Option<f32> {
    let to = sub(c, o);
    let along = dot(to, d);
    let closest = dot(to, to) - along * along;
    if closest > r * r {
        return None;
    }
    let half = (r * r - closest).sqrt();
    let near = along - half;
    if near >= 0.0 {
        Some(near)
    } else if along + half >= 0.0 {
        Some(0.0)
    } else {
        None
    }
}

/// The closest distances between the ray `(o, d)` and the segment `a..b`:
/// `(along the ray, gap)`.
fn ray_segment(o: [f32; 3], d: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, f32) {
    let u = sub(b, a);
    let w = sub(o, a);
    let (uu, ud, uw, dw) = (dot(u, u), dot(u, d), dot(u, w), dot(d, w));
    let denom = uu - ud * ud;
    let s = if uu < 1e-12 || denom.abs() < 1e-9 { 0.0 } else { ((uw - ud * dw) / denom).clamp(0.0, 1.0) };
    let on_segment = add3(a, scale3(u, s));
    let t = dot(sub(on_segment, o), d).max(0.0);
    let gap = sub(add3(o, scale3(d, t)), on_segment);
    (t, dot(gap, gap).sqrt())
}

impl AnalyticSubject {
    /// Its world box.
    pub fn bounds(&self) -> Aabb {
        let o = self.origin;
        match &self.shape {
            MarkerShape::Point { radius } | MarkerShape::Sphere { radius } => Aabb { min: o.map(|v| v - radius), max: o.map(|v| v + radius) },
            MarkerShape::Box { half, axes } => {
                let reach: [f32; 3] = std::array::from_fn(|k| (0..3).map(|a| (axes[a][k] * half[a]).abs()).sum());
                Aabb { min: std::array::from_fn(|k| o[k] - reach[k]), max: std::array::from_fn(|k| o[k] + reach[k]) }
            }
            MarkerShape::Cylinder { radius, lower, upper } => {
                Aabb { min: [o[0] - radius, o[1] - radius, o[2] + lower.min(*upper)], max: [o[0] + radius, o[1] + radius, o[2] + upper.max(*lower)] }
            }
            MarkerShape::Polygon { points, height } => {
                let base = Aabb::from_points(points.iter().copied());
                if base.is_empty() { Aabb { min: o, max: o } } else { base.with_point([base.max[0], base.max[1], base.max[2] + height.max(0.0)]) }
            }
            MarkerShape::Segment { to, radius } => Aabb::from_points([o, *to]).union(Aabb { min: o.map(|v| v - radius), max: o.map(|v| v + radius) }).union(Aabb { min: to.map(|v| v - radius), max: to.map(|v| v + radius) }),
        }
    }

    /// The distance along the unit ray `(o, d)` to it.
    pub fn ray(&self, o: [f32; 3], d: [f32; 3]) -> Option<f32> {
        let c = self.origin;
        match &self.shape {
            MarkerShape::Point { radius } | MarkerShape::Sphere { radius } => analytic_ray_sphere(o, d, c, *radius),
            MarkerShape::Box { half, axes } => {
                let rel = sub(o, c);
                let lo = [dot(rel, axes[0]), dot(rel, axes[1]), dot(rel, axes[2])];
                let ld = [dot(d, axes[0]), dot(d, axes[1]), dot(d, axes[2])];
                line_box(lo, ld, 0.0, &Aabb { min: half.map(|h| -h), max: *half })
            }
            MarkerShape::Cylinder { radius, lower, upper } => {
                let (z0, z1) = (c[2] + lower.min(*upper), c[2] + upper.max(*lower));
                // Side: the 2D circle; caps: the z slab.
                let (ox, oy, dx, dy) = (o[0] - c[0], o[1] - c[1], d[0], d[1]);
                let a = dx * dx + dy * dy;
                let b = ox * dx + oy * dy;
                let k = ox * ox + oy * oy - radius * radius;
                let (t_in, t_out) = if a < 1e-12 {
                    if k > 0.0 {
                        return None;
                    }
                    (f32::NEG_INFINITY, f32::INFINITY)
                } else {
                    let disc = b * b - a * k;
                    if disc < 0.0 {
                        return None;
                    }
                    let root = disc.sqrt();
                    ((-b - root) / a, (-b + root) / a)
                };
                let (z_in, z_out) = if d[2].abs() < 1e-12 {
                    if o[2] < z0 || o[2] > z1 {
                        return None;
                    }
                    (f32::NEG_INFINITY, f32::INFINITY)
                } else {
                    let (p, q) = ((z0 - o[2]) / d[2], (z1 - o[2]) / d[2]);
                    (p.min(q), p.max(q))
                };
                let near = t_in.max(z_in);
                let far = t_out.min(z_out);
                (near <= far && far >= 0.0).then_some(near.max(0.0))
            }
            MarkerShape::Polygon { points, height } => ray_prism(points, *height, o, d),
            MarkerShape::Segment { to, radius } => {
                let (t, gap) = ray_segment(o, d, c, *to);
                (gap <= *radius).then_some(t)
            }
        }
    }
}

/// The distance along the unit ray `(o, d)` to the prism of outline
/// `points` (world points) extruded up by `height`: an area's volume.
pub fn ray_prism(points: &[[f32; 3]], height: f32, o: [f32; 3], d: [f32; 3]) -> Option<f32> {
    if points.len() < 3 {
        return None;
    }
    // The box first, then the hit's footprint inside the outline (at the
    // entry point, or where the ray crosses the base or the top).
    let base = Aabb::from_points(points.iter().copied());
    let b = base.with_point([base.max[0], base.max[1], base.max[2] + height.max(0.0)]);
    let t = line_box(o, d, 0.0, &b)?;
    let floor = points.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    let top = floor + height.max(0.0);
    let candidates = [Some(t), (d[2].abs() > 1e-12).then(|| (floor - o[2]) / d[2]), (d[2].abs() > 1e-12).then(|| (top - o[2]) / d[2])];
    candidates
        .into_iter()
        .flatten()
        .filter(|&s| s >= 0.0)
        .filter(|&s| {
            let p = add3(o, scale3(d, s));
            point_in_polygon([p[0], p[1]], points.iter().map(|q| [q[0], q[1]])) && p[2] >= floor - 1e-3 && p[2] <= top + 1e-3
        })
        .reduce(f32::min)
}

/// The nearest of `subjects` along the unit ray, and its distance; the first of
/// equals. What stands before it is not asked: only the level's collision can
/// hide an element, never a drawn wall, and the caller asks that (Halo CE
/// `0x450280`, Halo 2 `0x42E986`).
pub fn pick_analytic(subjects: &[AnalyticSubject], origin: [f32; 3], direction: [f32; 3]) -> Option<(SubjectRef, f32)> {
    subjects
        .iter()
        .filter_map(|s| s.ray(origin, direction).map(|t| (s.subject, t)))
        .fold(None, |best: Option<(SubjectRef, f32)>, hit| match best {
            Some(b) if b.1 <= hit.1 => Some(b),
            _ => Some(hit),
        })
}

/// The debug builders' pickable shapes are these ([`DebugMarker`]).
impl DebugMarker for AnalyticSubject {
    fn point(subject: SubjectRef, origin: [f32; 3], radius: f32) -> Self {
        AnalyticSubject { subject, origin, shape: MarkerShape::Point { radius } }
    }
    fn sphere(subject: SubjectRef, origin: [f32; 3], radius: f32) -> Self {
        AnalyticSubject { subject, origin, shape: MarkerShape::Sphere { radius } }
    }
    fn oriented_box(subject: SubjectRef, origin: [f32; 3], half: [f32; 3], axes: [[f32; 3]; 3]) -> Self {
        AnalyticSubject { subject, origin, shape: MarkerShape::Box { half, axes } }
    }
    fn cylinder(subject: SubjectRef, origin: [f32; 3], radius: f32, lower: f32, upper: f32) -> Self {
        AnalyticSubject { subject, origin, shape: MarkerShape::Cylinder { radius, lower, upper } }
    }
    fn polygon(subject: SubjectRef, origin: [f32; 3], points: Vec<[f32; 3]>, height: f32) -> Self {
        AnalyticSubject { subject, origin, shape: MarkerShape::Polygon { points, height } }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, translation};

    use super::*;
    use crate::rasterizer::rasterizer_vertex_definitions::attribute;
    use crate::render::render_instance::{Instance, InstanceTable, PickId};
    use crate::render::render_world::RenderWorld;

    const DOWN: [f32; 3] = [0.0, 0.0, -1.0];
    const UP: [f32; 3] = [0.0, 0.0, 1.0];
    const ONE_SIDED: Faces = Faces { front: true, back: false };

    /// The hit among `slots`, every material with `faces`.
    fn pick_among(world: &RenderWorld, slots: &[u32], faces: Faces, origin: [f32; 3], direction: [f32; 3]) -> Option<PickHit> {
        let mut visible = VisibleSet::default();
        visible.instances.extend(slots.iter().map(|slot| (*slot, 1.0)));
        let world = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        pick_drawn(world, &visible, origin, direction, &mut |_| faces)
    }

    fn rows(world: &mut RenderWorld) -> &mut InstanceTable {
        Arc::make_mut(&mut world.instances)
    }

    #[test]
    fn the_nearest_visible_triangle_is_named() {
        let world = stacked_test_scene();
        let hit = pick_among(&world, &[0, 1], Faces::BOTH, [0.25, 0.25, 10.0], DOWN).expect("a hit");
        assert_eq!((hit.instance, hit.part), (1, 0));
        assert_eq!(hit.cluster, Some(ClusterReference { bsp: 0, cluster: 7 }));
        assert_eq!(hit.mesh, MeshOrigin { bsp: 0, mesh: 4, layer: None });
        assert_eq!(hit.material, MaterialId(5));
        assert_eq!(hit.corners, [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]]);
        assert!((hit.distance - 8.0).abs() < 1e-5);
        assert!((hit.point[2] - 2.0).abs() < 1e-5);
        // With the near one not visible, the far one is named instead.
        let hidden = pick_among(&world, &[0], Faces::BOTH, [0.25, 0.25, 10.0], DOWN).expect("a hit");
        assert_eq!(hidden.cluster, Some(ClusterReference { bsp: 0, cluster: 3 }));
        // Beside both, nothing.
        assert!(pick_among(&world, &[0, 1], Faces::BOTH, [5.0, 5.0, 10.0], DOWN).is_none());
        // Nor behind the ray's start.
        assert!(pick_among(&world, &[0, 1], Faces::BOTH, [0.25, 0.25, 10.0], UP).is_none());
    }

    /// From below, the ray goes through the back of a one-sided surface to
    /// what stands behind it (Halo 2 `0x42EA2F`, Halo 3 `0x1400616E0`). A
    /// mirroring placement turns its triangles over.
    #[test]
    fn the_back_of_a_one_sided_surface_lets_the_ray_through() {
        let mut world = stacked_test_scene();
        let (below, above) = ([0.4, 0.25, -10.0], [0.4, 0.25, 10.0]);
        assert_eq!(pick_among(&world, &[0, 1], Faces::BOTH, below, UP).map(|hit| hit.instance), Some(0));
        assert!(pick_among(&world, &[0, 1], ONE_SIDED, below, UP).is_none());
        assert_eq!(pick_among(&world, &[0, 1], ONE_SIDED, above, DOWN).map(|hit| hit.instance), Some(1));
        let mut mirrored = translation([1.0, 0.0, 2.0]);
        mirrored[0] = -1.0;
        rows(&mut world).set_transform(1, mirrored);
        assert_eq!(pick_among(&world, &[0, 1], ONE_SIDED, below, UP).map(|hit| hit.instance), Some(1), "through the lower one");
        assert_eq!(pick_among(&world, &[0, 1], ONE_SIDED, above, DOWN).map(|hit| hit.instance), Some(0));
    }

    #[test]
    fn a_material_shows_the_faces_its_color_passes_do_not_cull() {
        let pass = |cull| PassState { cull, ..PassState::opaque() };
        let of = |passes: &[PassState]| {
            let mut faces = Faces::default();
            passes.iter().for_each(|pass| faces.add(pass));
            faces
        };
        assert_eq!(of(&[pass(CullKey::BACK)]), ONE_SIDED);
        assert_eq!(of(&[pass(CullKey::NONE)]), Faces::BOTH);
        assert_eq!(of(&[pass(CullKey::BACK), pass(CullKey::FRONT)]), Faces::BOTH);
        let depth_only = PassState { write_mask: [0; 4], ..pass(CullKey::NONE) };
        assert_eq!(of(&[pass(CullKey::FRONT), depth_only]), Faces { front: false, back: true });
    }

    #[test]
    fn halo2_pick_vertices_use_the_pose_and_the_remainder_weight() {
        let layout = VertexLayout {
            stride: 44,
            attributes: vec![
                attribute("POSITION0", VertexFormat::Float32x3, 0),
                attribute("BLENDINDICES0", VertexFormat::Float32x4, 12),
                attribute("BLENDWEIGHT0", VertexFormat::Float32x4, 28),
            ],
        };
        let vertex: [f32; 11] = [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0];
        let bytes: Vec<_> = vertex.into_iter().flat_map(f32::to_le_bytes).collect();
        let mesh = MeshDesc::new(layout, bytes, Vec::<u32>::new(), Vec::new(), Aabb::default()).with_nodes(Arc::from([1, 0]));
        let pose = [
            [1.0, 0.0, 0.0, 4.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let vertex = |pose: Option<&[[f32; 4]]>| Vertices::of(&mesh, pose, WeightRule::FirstIsRest).and_then(|vertices| vertices.position(0));
        assert_eq!(vertex(Some(&pose)), Some([4.0, 2.0, 3.0]));
        assert_eq!(vertex(None), Some([1.0, 2.0, 3.0]));
    }

    #[test]
    fn decorator_hits_use_the_block_rows_and_the_drawn_index_prefix() {
        use blam_sim::decorators::decorator_rules::InstanceEncoding;
        use blam_tags::render_geometry::VertexRange;

        use crate::decorators::decorator_layer::PlacementSpace;
        use crate::rasterizer::rasterizer_vertex_definitions::StreamStep;
        use crate::render::render_mesh::{MeshEntry, MeshId, StreamDesc};

        let mut world = stacked_test_scene();
        let mut mesh = world.assets.meshes[0].desc.clone();
        let mut placements = [[0u8; 16]; 2];
        for placement in &mut placements {
            placement[8..12].copy_from_slice(&[127, 127, 127, 217]);
        }
        placements[1][0..2].copy_from_slice(&32768u16.to_le_bytes());
        let layout = VertexLayout { stride: 16, attributes: Vec::new() };
        let data = VertexRange::from(placements.as_flattened().to_vec());
        let mut stream = StreamDesc::own(layout, Some(data), StreamStep::Instance);
        stream.decorator = Some(PlacementSpace { encoding: InstanceEncoding::Halo3, min: [0.0, 0.0, 3.0], size: [16.0, 1.0, 1.0] });
        mesh.streams = vec![stream];
        mesh.bounds = Aabb { min: [0.0, 0.0, 3.0], max: [10.0, 2.0, 4.0] };
        mesh.parts[0].instances = Some(1..2);
        Arc::make_mut(&mut Arc::make_mut(&mut world.assets).meshes).push(MeshEntry { desc: mesh });
        let row = Instance { mesh: MeshId(1), transform: IDENTITY_TRANSFORM, tags: DrawableTags::DECORATOR, ..world.instances.get(1).clone() };
        rows(&mut world).replace(1, row);
        let world = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        let visible = VisibleSet::new(vec![(1, 1.0)], Vec::new());
        let pick = |x, overrides: Option<&DrawOverrides>| {
            let batches = [PickBatch { visible: &visible, group: PickGroup::InstancedDecorators, overrides }];
            pick_batches(world, &batches, [x, 0.25, 10.0], DOWN, &mut |_| Faces::BOTH)
        };
        let hit = pick(8.25, None).expect("the drawn placement");
        assert_eq!(hit.instance, 1);
        assert!((hit.point[2] - 3.0).abs() < 1e-5);
        assert!((hit.corners[0][0] - 8.0).abs() < 0.001);
        assert!(pick(0.25, None).is_none(), "the first packed row belongs to a different draw");
        let thinned = DrawOverrides { indices: vec![(1, 0, 0..0)], ..DrawOverrides::default() };
        assert!(pick(8.25, Some(&thinned)).is_none());
    }

    /// Of two surfaces in one place the higher slot is taken, in whatever order
    /// the walk reached them; a part that does not show is not there.
    #[test]
    fn a_tie_goes_to_the_higher_slot_and_hidden_parts_are_passed() {
        let mut world = stacked_test_scene();
        rows(&mut world).set_transform(1, IDENTITY_TRANSFORM);
        let above = [0.25, 0.25, 10.0];
        for slots in [[0, 1], [1, 0]] {
            assert_eq!(pick_among(&world, &slots, Faces::BOTH, above, DOWN).map(|hit| hit.instance), Some(1));
        }
        rows(&mut world).set_parts(1, PartChoice::None);
        assert_eq!(pick_among(&world, &[0, 1], Faces::BOTH, above, DOWN).map(|hit| hit.instance), Some(0));
    }

    /// A layer's drawable is named by its layer and pick id; a rig mirror in
    /// front of it is passed over, as is patchy fog's screen quad. Control:
    /// the same mirror tagged as an object is the hit.
    #[test]
    fn layer_drawables_are_named_and_the_rigs_are_passed_over() {
        let mut world = stacked_test_scene();
        let pick = PickId::object(9);
        let extra = [
            (4.0, DrawableTags::OBJECT, pick),
            (6.0, DrawableTags::SHADOW_CASTER, pick),
            (7.0, DrawableTags::PATCHY_FOG.union(DrawableTags::SKY), PickId::new(6, 0)),
            (8.0, DrawableTags::SHIELD, PickId::NONE),
        ];
        for (z, tags, pick) in extra {
            let row = Instance { transform: translation([0.0, 0.0, z]), tags, pick, cluster: None, ..world.instances.get(0).clone() };
            rows(&mut world).push(row, &[]);
        }
        let all = [0, 1, 2, 3, 4, 5];
        let hit = pick_among(&world, &all, Faces::BOTH, [0.25, 0.25, 10.0], DOWN).expect("a hit");
        assert_eq!((hit.instance, hit.cluster), (2, None), "the object, not the mirror above it nor the fog");
        assert_eq!(hit.origin, InstanceOrigin::Layer { layer: u16::MAX, pick });
        let mirror = Instance { tags: DrawableTags::OBJECT, ..world.instances.get(3).clone() };
        rows(&mut world).replace(3, mirror);
        let hit = pick_among(&world, &all, Faces::BOTH, [0.25, 0.25, 10.0], DOWN).expect("a hit");
        assert_eq!(hit.instance, 3, "control: an object there is the hit");
    }

    /// With `BLAM_TEST_HCEEK`: a10's `tubewire` scenery loops its animation on
    /// the level clock (`object_update` makes its nodes each tick, and the
    /// picking reads them): a pick along the posed triangle that moved the
    /// most hits the wire there. Control: that triangle's bind-pose center
    /// lies elsewhere. A still barricade has no pose.
    #[test]
    fn animated_scenery_is_bounded_picked_and_shadowed_posed() {
        use crate::harness::world_shot::WorldShot;
        use blam_tags::game::GameId;

        let game = GameId::HaloCe;
        let Some(mut shot) = WorldShot::level(game, r"levels\a10\a10", None) else { return };
        shot.advance_to(1.0);
        let world = WorldRef { assets: &shot.preview.world.assets, instances: &shot.preview.world.instances, objects: &shot.preview.world.objects };
        let objects = world.objects.objects();
        let instance_of = |path: &str| {
            world.instances.iter().find_map(|(slot, row)| {
                let object = row.object?;
                let named = objects.definition_of(object).is_some_and(|definition| definition.tag.path.eq_ignore_ascii_case(path));
                (named && row.tags.intersects(DrawableTags::OBJECT) && !world.mesh(row.mesh).desc.nodes.is_empty()).then_some(slot)
            })
        };
        let wire = instance_of(r"scenery\tubewire\tubewire").expect("a10's tubewire");
        let row = world.instance(wire);
        let desc = &world.mesh(row.mesh).desc;
        let pose = pose_of(world, wire, desc).expect("the wire is posed");
        let barricade = instance_of(r"scenery\h_barricade_large\h_barricade_large").expect("a barricade");
        assert!(pose_of(world, barricade, &world.mesh(world.instance(barricade).mesh).desc).is_none(), "control: a still object has no pose");

        let rule = WeightRule::of(game);
        let posed = Vertices::of(desc, Some(pose), rule).expect("posed vertices");
        let rest = Vertices::of(desc, None, rule).expect("bind-pose vertices");
        let corners = |vertices: &Vertices<'_>, first: u32| -> Option<[[f32; 3]; 3]> {
            let mut out = [[0.0; 3]; 3];
            for (k, corner) in out.iter_mut().enumerate() {
                *corner = transform_point(&row.transform, vertices.position(desc.indices.get(first + k as u32)?)?);
            }
            Some(out)
        };
        let center = |c: [[f32; 3]; 3]| std::array::from_fn::<f32, 3, _>(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0);
        let distance = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
        let (first, now, then) = (0..desc.indices.count / 3)
            .filter_map(|triangle| {
                let first = triangle * 3;
                Some((first, corners(&posed, first)?, corners(&rest, first)?))
            })
            .max_by(|a, b| distance(center(a.1), center(a.2)).total_cmp(&distance(center(b.1), center(b.2))))
            .expect("a triangle");
        let gap = distance(center(now), center(then));
        assert!(gap > 0.01, "control: the triangle's bind-pose center is elsewhere ({gap}, triangle at {first})");

        let normal = cross(sub(now[1], now[0]), sub(now[2], now[0]));
        let length = dot(normal, normal).sqrt();
        let normal = normal.map(|v| v / length);
        let origin = std::array::from_fn(|k| center(now)[k] + 2.0 * normal[k]);
        let mut visible = VisibleSet::default();
        visible.instances.push((wire, 1.0));
        let hit = pick_drawn(world, &visible, origin, normal.map(|v| -v), &mut |_| Faces::BOTH).expect("a pick at the posed triangle hits the wire");
        assert_eq!(hit.instance, wire);
        assert!(hit.distance <= 2.0 + 1e-3, "it hits at or before the posed triangle: {}", hit.distance);
    }
}
