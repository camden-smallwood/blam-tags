//! Halo 2's light sampler: what a ray of the object lighting finds on the
//! level (`object_lights_cast_ray` M `0x52AF60`, `object_lights_sample_surface`
//! M `0x8FDB70`). No Ares counterpart.
//!
//! 1. The ray hits the structure's or an instance's collision (flags
//!    `0x0480090D`).
//! 2. `structure_hit_find_render_triangle` (M `0x52A910`) walks the hit leaf's
//!    `surface references` (instance hits: the definition's `render leaves` and
//!    `surface references`), keeps those whose collision `bsp3d node` lies on
//!    the hit plane, and takes the first render triangle (`strip index`, three
//!    indices of the section) that holds the hit point (M `0x41F0B0`), with its
//!    barycentric `(s, t)`.
//! 3. A transparent part fails. The lightmap color is the cluster's or a
//!    per-pixel instance's lightmap page texel at the triangle's interpolated
//!    lightmap UV (`lightmap triangle index` × 3,
//!    `section_triangle_interpolate_lightmap_texcoord` M `0x8FBF00`; texel
//!    fetch M `0x9288F0`), or a per-vertex instance's interpolated bucket color
//!    (M `0x8FFF90`); the diffuse color is the part's shader's diffuse map
//!    (`runtime properties[0].diffuse map`, M `0x5D9EE0`) at the interpolated
//!    texcoord, (0.5, 0.5, 0.5) when unavailable; the incident vector is the
//!    interpolated per-vertex incident radiosity (M `0x900A10`). Colors are
//!    stored as pixel32 (8 bits a channel).

use std::collections::{BTreeMap, HashMap};

use blam_tags::math::real_math::{cross, dot, minus};
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::render_geometry::{RenderMeshView, VertexStream};
use blam_tags::render_model::GeometryPartType;
use blam_tags::{Reads, TagKey, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_sampling::{SampledBsp, StoredTexels, int_rows, shade, vertices_of};
use crate::physics::bsp2d::{project_point, projection_axis, projection_sign};
use crate::physics::collision_bsp::{BspHit, CollisionBspModel, CollisionTestFlags};
use crate::render::render_objects_static_lighting_halo2::{Halo2Radiosity, pixel32_round_trip};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapKind, LightmapRecordKind};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::{Halo2Structure, LightmappingPolicy, StructureOwn};
use crate::tag_files::Tags;

// ---------------------------------------------------------------- one BSP

/// The render surfaces of a structure or of an instance definition by the leaf
/// they are in.
#[derive(Debug, Clone, Default)]
pub struct RenderLeaves {
    /// A leaf's run of [`Self::references`]: `(first, count)`.
    pub leaves: Vec<(u32, u32)>,
    /// `(strip index, lightmap triangle index, bsp node index)`.
    pub references: Vec<(u16, u16, i32)>,
}

struct LeafFields;

impl Reads for LeafFields {
    const FIELDS: &'static [Want] = &[Want::new("first surface reference index"), Want::new("surface reference count")];
}

struct ReferenceFields;

impl Reads for ReferenceFields {
    const FIELDS: &'static [Want] = &[Want::new("strip index"), Want::new("lightmap triangle index"), Want::new("bsp node index")];
}

impl RenderLeaves {
    /// The sbsp's `leaves` and `surface references`, or an instance
    /// definition's `render leaves` and `surface references`.
    pub fn read(s: &TagStruct<'_>, leaves: &str) -> RenderLeaves {
        let whole = |value: i64| u32::try_from(value).unwrap_or(0);
        RenderLeaves {
            leaves: int_rows::<LeafFields, 2>(s, leaves).into_iter().map(|[first, count]| (whole(first), whole(count))).collect(),
            references: int_rows::<ReferenceFields, 3>(s, "surface references")
                .into_iter()
                .map(|[strip, triangle, node]| (strip as u16, triangle as u16, node as i32))
                .collect(),
        }
    }
}

/// One active BSP with the pixels its samples read.
#[derive(Debug, Clone)]
pub struct Halo2BspSampling {
    pub level: SampledBsp,
    /// Of the lightmap's `bitmap group`, the images its records name.
    pages: BTreeMap<u32, StoredTexels>,
    /// The diffuse map of each structure material's shader.
    diffuse: Vec<Option<StoredTexels>>,
}

/// What the sampler holds of a level.
#[derive(Debug, Clone, Default)]
pub struct Halo2Sampling {
    pub bsps: Vec<Halo2BspSampling>,
}

impl Halo2Sampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo2BspSampling> {
        self.bsps.iter().find(|bsp| bsp.level.index == index)
    }
}

/// Reads the pixels under each BSP's surfaces: its lightmap pages and its
/// shaders' diffuse maps, one that several BSPs use once.
pub fn halo2_sampling_load(bsps: Vec<SampledBsp>, tags: &Tags) -> Halo2Sampling {
    let mut by_shader: HashMap<TagKey, Option<StoredTexels>> = HashMap::new();
    let bsps = bsps.into_iter().map(|level| {
        let mut diffuse = |shader: &TagReference| {
            let key = tags.noted(tags.key(shader))?;
            by_shader.entry(key).or_insert_with(|| shader_diffuse_map(tags, shader)).clone()
        };
        Halo2BspSampling {
            pages: level.lightmap.as_deref().map(|lightmap| lightmap_pages(lightmap, tags)).unwrap_or_default(),
            diffuse: level.structure.materials.iter().map(&mut diffuse).collect(),
            level,
        }
    });
    Halo2Sampling { bsps: bsps.collect() }
}

fn lightmap_pages(lightmap: &LightmapBsp, tags: &Tags) -> BTreeMap<u32, StoredTexels> {
    let mut pages = BTreeMap::new();
    let LightmapKind::Halo2 { bitmaps, .. } = &lightmap.kind else { return pages };
    for record in lightmap.clusters.iter().chain(&lightmap.instances) {
        if let Some(image) = record.bitmap_index.and_then(|image| u32::try_from(image).ok())
            && !pages.contains_key(&image)
            && let Some(texels) = StoredTexels::load(tags, bitmaps, image)
        {
            pages.insert(image, texels);
        }
    }
    pages
}

/// Whether a BSP's lightmaps are available (`render_lightmaps_available` M
/// `0x91F550`): the reader marks every cluster record per-pixel exactly when
/// the lightmap swapped in and names a bitmap group.
pub fn lightmaps_available(lightmap: Option<&LightmapBsp>) -> bool {
    lightmap.is_some_and(|l| l.clusters.iter().any(|c| c.kind == LightmapRecordKind::PerPixel))
}

/// A shader's diffuse map (`runtime properties[0].diffuse map`, else the
/// parameter named `base_map` `[inferred]`), image 0.
pub fn shader_diffuse_map(tags: &Tags, shader: &TagReference) -> Option<StoredTexels> {
    let tag = tags.noted(tags.tag(shader))?;
    let root = tag.root();
    let from_runtime = root.elements("runtime properties").first().and_then(|properties| properties.reference("diffuse map"));
    let bitmap = from_runtime.or_else(|| {
        let parameters = root.elements("parameters");
        parameters.iter().find(|parameter| parameter.string_id("name").eq_ignore_ascii_case("base_map"))?.reference("bitmap")
    })?;
    StoredTexels::load(tags, bitmap, 0)
}

/// The game's texel fetch (M `0x9288F0`): `trunc(size × uv − 0.5)`, wrapped,
/// mip 0.
pub fn halo2_texel(t: &StoredTexels, uv: [f32; 2]) -> Option<[f32; 4]> {
    if t.width == 0 || t.height == 0 || !uv[0].is_finite() || !uv[1].is_finite() {
        return None;
    }
    let pick = |c: f32, n: u32| -> u32 {
        let i = (n as f32 * c - 0.5) as i64;
        i.rem_euclid(i64::from(n)) as u32
    };
    t.texel(0, pick(uv[0], t.width), pick(uv[1], t.height))
}

// ---------------------------------------------------------------- the triangle

/// The render triangle under a collision hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2TriangleHit {
    pub bsp: BspIndex,
    pub cluster: Option<u16>,
    pub instance: Option<u16>,
    /// The mesh in the level's geometry.
    pub mesh: u16,
    pub part: u16,
    /// The `strip index` (first of three indices) and the `lightmap triangle
    /// index`.
    pub strip_index: u32,
    pub lightmap_triangle: u32,
    /// Barycentric weights of vertices 1 and 2.
    pub s: f32,
    pub t: f32,
    /// The collision hit point, in the mesh's space (the instance
    /// definition's for an instance).
    pub point: [f32; 3],
}

impl Halo2TriangleHit {
    /// Blends a value of the vertices of triangle `triangle`.
    fn blend<const N: usize>(&self, view: RenderMeshView<'_>, triangle: u32, value: impl Fn(u32) -> Option<[f32; N]>) -> Option<[f32; N]> {
        let [a, b, c] = vertices_of(view, triangle)?.map(value);
        let (a, b, c) = (a?, b?, c?);
        Some(std::array::from_fn(|k| shade(a[k], b[k], c[k], self.s, self.t)))
    }

    /// Its number in the mesh. A level's parts are triangle lists.
    fn triangle(&self) -> u32 {
        self.strip_index / 3
    }
}

/// The point-in-triangle test of M `0x41F0B0` (Sapien `0x586000`): on the axis
/// where the triangle's normal is largest; `(s, t)` the weights of `b` and
/// `c`. `None` when the point lies 0.01 or more off the plane or outside the
/// triangle, or the triangle is too small. Every tolerance is the game's: an
/// amount of area, not a share of the triangle's.
pub fn point_in_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<(f32, f32)> {
    const TOLERANCE: f32 = 1e-4;
    let (ab, ac, ap) = (minus(b, a), minus(c, a), minus(p, a));
    let normal = cross(ab, ac);
    let off = dot(normal, ap);
    if off * off >= dot(normal, normal) * TOLERANCE {
        return None;
    }
    let axis = projection_axis(normal);
    let sign = projection_sign(normal, axis, false);
    let [ab, ac, ap] = [ab, ac, ap].map(|edge| project_point(edge, axis, sign));
    let area = |e: [f32; 2], f: [f32; 2]| e[0] * f[1] - e[1] * f[0];
    let (s, t, whole) = (area(ap, ac), area(ab, ap), area(ab, ac));
    let inside = s > -TOLERANCE && t > -TOLERANCE && whole.abs() > TOLERANCE && s + t <= whole + TOLERANCE;
    inside.then_some((s / whole, t / whole))
}

/// `structure_hit_find_render_triangle` (M `0x52A910`) for one BSP hit:
/// `point` and `hit` in the space of `collision` (the instance definition's
/// for an instance hit); `cluster` is the hit leaf's cluster for a
/// structure hit.
pub fn find_render_triangle(
    bsp: &SampledBsp,
    leaves: &RenderLeaves,
    collision: &CollisionBspModel,
    hit: &BspHit,
    point: [f32; 3],
    instance: Option<u16>,
    cluster: Option<u16>,
) -> Option<Halo2TriangleHit> {
    let &(first, count) = leaves.leaves.get(hit.leaf as usize)?;
    let mesh = match instance {
        None => bsp.structure.clusters.get(usize::from(cluster?))?.mesh?,
        Some(instance) => {
            let definition = bsp.structure.instances.get(usize::from(instance))?.definition?;
            bsp.structure.definitions.get(usize::from(definition))?.mesh?
        }
    };
    let view = bsp.mesh(mesh)?;
    for reference in first..first.saturating_add(count) {
        let Some(&(strip, lightmap_triangle, node)) = leaves.references.get(reference as usize) else { break };
        let Some((plane, _, _)) = usize::try_from(node).ok().and_then(|node| collision.nodes.node(node)) else { continue };
        if plane != hit.plane {
            continue;
        }
        let strip_index = u32::from(strip);
        let triangle = strip_index / 3;
        let Some(vertices) = vertices_of(view, triangle) else { continue };
        let [a, b, c] = vertices.map(|vertex| view.position(vertex));
        if let Some((s, t)) = point_in_triangle(point, a, b, c) {
            return Some(Halo2TriangleHit {
                bsp: bsp.index,
                cluster: if instance.is_none() { cluster } else { None },
                instance,
                mesh,
                part: view.part_of(triangle)?,
                strip_index,
                lightmap_triangle: u32::from(lightmap_triangle),
                s,
                t,
                point,
            });
        }
    }
    None
}

// ---------------------------------------------------------------- the sample

/// What one ray found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RaySample {
    /// A render triangle with its radiosity.
    Hit(Halo2TriangleHit, Halo2Radiosity),
    /// The ray hit a transparent part.
    Transparent,
    /// The ray hit nothing, or no render triangle held the hit.
    Miss,
}

/// Cast one ray (`start`, `v`) into the active BSPs and sample the surface
/// it hits (`object_lights_cast_ray` + `object_lights_sample_surface`).
pub fn sample_ray(level: &Level, sampling: &Halo2Sampling, start: RealPoint3d, v: RealVector3d) -> RaySample {
    hit_triangle(level, sampling, start, v).and_then(|(bsp, hit)| bsp.surface_sample(hit)).unwrap_or(RaySample::Miss)
}

/// The render triangle under the nearest hit over the active BSPs, structure or
/// instance.
fn hit_triangle<'a>(level: &Level, sampling: &'a Halo2Sampling, start: RealPoint3d, v: RealVector3d) -> Option<(&'a Halo2BspSampling, Halo2TriangleHit)> {
    let flags = CollisionTestFlags::halo2_light_sample();
    let mut best: Option<(BspIndex, Option<u16>, BspHit)> = None;
    let mut best_t = 1.0f32;
    for (index, bsp) in level.collision.bsps.iter().filter(|(index, _)| level.active.contains(*index)) {
        if let Some(hit) = bsp.structure.test_vector(start, v, best_t, flags) {
            best_t = hit.t;
            best = Some((*index, None, hit));
        }
        if let Some(hit) = bsp.instances.test_vector(start, v, best_t, flags) {
            best_t = hit.local.t;
            best = Some((*index, Some(hit.instance), hit.local));
        }
    }
    let (index, instance, hit) = best?;
    let bsp = sampling.bsp(index)?;
    let collision = level.collision.bsp(index)?;
    let StructureOwn::Halo2(Halo2Structure { leaves, definition_leaves, .. }) = &bsp.level.structure.own else { return None };
    let (leaves, model) = match instance {
        None => (&**leaves, &*collision.structure),
        Some(instance) => {
            let placed = collision.instances.instances.iter().find(|placed| placed.instance == instance)?;
            let definition = usize::from(placed.definition);
            (definition_leaves.get(definition)?, collision.instances.definitions.get(definition)?.as_ref()?)
        }
    };
    let cluster = if instance.is_none() { collision.cluster_of_leaf(hit.leaf) } else { None };
    Some((bsp, find_render_triangle(&bsp.level, leaves, model, &hit, hit.point.to_array(), instance, cluster)?))
}

impl Halo2BspSampling {
    /// `None` for a triangle that the mesh does not have.
    fn surface_sample(&self, hit: Halo2TriangleHit) -> Option<RaySample> {
        let view = self.level.mesh(hit.mesh)?;
        let part = view.piece.parts.get(usize::from(hit.part))?;
        if matches!(part.part_type, GeometryPartType::Transparent | GeometryPartType::LightmapOnly) {
            return Some(RaySample::Transparent);
        }
        let incident = hit.blend(view, hit.triangle(), |vertex| incident(view, vertex)).unwrap_or_default();
        let lightmap = self.lightmap_color(&hit, view).unwrap_or_default();
        let diffuse = self.diffuse_color(&hit, view, part.material_index).unwrap_or([0.5; 3]);
        Some(RaySample::Hit(hit, Halo2Radiosity { incident, diffuse: pixel32_round_trip(diffuse), lightmap: pixel32_round_trip(lightmap) }))
    }

    fn lightmap_color(&self, hit: &Halo2TriangleHit, view: RenderMeshView<'_>) -> Option<[f32; 3]> {
        let lightmap = self.level.lightmap.as_deref()?;
        let record = match hit.instance {
            None => lightmap.clusters.get(usize::from(hit.cluster?))?,
            Some(instance) => {
                let instance = usize::from(instance);
                let record = lightmap.instances.get(instance)?;
                if self.level.structure.instances.get(instance)?.lightmapping_policy == LightmappingPolicy::PerVertex {
                    // The bucket's color at the instance's section offset.
                    let (bucket, offset) = record.bucket?;
                    let block = lightmap.per_vertex.get(usize::from(bucket))?;
                    return hit.blend(view, hit.triangle(), |vertex| {
                        let words = block.words::<6>(usize::from(offset) + vertex as usize)?;
                        let real = |k: usize| f32::from_bits(u32::from(words[2 * k]) | u32::from(words[2 * k + 1]) << 16);
                        Some([real(0), real(1), real(2)])
                    });
                }
                record
            }
        };
        let page = self.pages.get(&u32::try_from(record.bitmap_index?).ok()?)?;
        let uv = hit.blend(view, hit.lightmap_triangle, |vertex| Some(view.lightmap_texcoord(vertex)))?;
        let [red, green, blue, _] = halo2_texel(page, uv)?;
        Some([red, green, blue])
    }

    /// The part's shader's diffuse map at the texcoord.
    fn diffuse_color(&self, hit: &Halo2TriangleHit, view: RenderMeshView<'_>, material: u16) -> Option<[f32; 3]> {
        let map = self.diffuse.get(usize::from(material))?.as_ref()?;
        let uv = hit.blend(view, hit.triangle(), |vertex| Some(view.texcoord(vertex)))?;
        let [red, green, blue, _] = halo2_texel(map, uv)?;
        Some([red, green, blue])
    }
}

/// The incident radiosity of a vertex, which the mesh's light stream holds.
fn incident(view: RenderMeshView<'_>, vertex: u32) -> Option<[f32; 3]> {
    let table = VertexStream::Halo2Light.table();
    let element = table.elements.iter().find(|element| element.semantic == "TEXCOORD2")?;
    let start = (vertex as usize).checked_mul(table.stride as usize)? + element.offset as usize;
    let bytes = view.piece.stream(VertexStream::Halo2Light)?.bytes().get(start..start + 12)?;
    let (reals, _) = bytes.as_chunks::<4>();
    Some(std::array::from_fn(|k| f32::from_le_bytes(reals[k])))
}

#[cfg(test)]
mod tests {
    use blam_tags::bitmap::BitmapFormat;

    use super::*;

    #[test]
    fn point_in_triangle_weights() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let (s, t) = point_in_triangle([0.25, 0.5, 0.0], a, b, c).unwrap();
        assert!((s - 0.25).abs() < 1e-6 && (t - 0.5).abs() < 1e-6);
        assert!(point_in_triangle([0.75, 0.5, 0.0], a, b, c).is_none());
        assert!(point_in_triangle([0.25, 0.5, 0.011], a, b, c).is_none(), "off the plane");
        assert!(point_in_triangle([0.25, 0.5, 0.009], a, b, c).is_some());
        let small = |edge: f32| point_in_triangle([0.0; 3], a, [edge, 0.0, 0.0], [0.0, edge, 0.0]);
        assert!(small(0.011).is_some() && small(0.009).is_none(), "twice its area against 1e-4");
    }

    #[test]
    fn texel_fetch_truncates_and_wraps() {
        // Four texels in a row, their blue 0, 51, 102, 153.
        let bytes = [0u8, 51, 102, 153].into_iter().flat_map(|blue| [blue, 0, 0, 255]).collect();
        let row = StoredTexels::from_raw(BitmapFormat::A8r8g8b8, 4, 1, 1, bytes).unwrap();
        let pick = |u: f32| (halo2_texel(&row, [u, 0.0]).unwrap()[2] * 5.0).round() as u32;
        // trunc(4 × 0.1 − 0.5) = trunc(−0.1) = 0; trunc(4 × 1.2 − 0.5) = 4 → 0.
        assert_eq!(pick(0.1), 0);
        assert_eq!(pick(1.2), 0);
        assert_eq!(pick(0.9), 3);
        // trunc(4 × −0.3 − 0.5) = trunc(−1.7) = −1; the game masks with
        // `& (size − 1)` (power of two) or `(size + a % size) % size`: 3.
        assert_eq!(pick(-0.3), 3);
    }
}
