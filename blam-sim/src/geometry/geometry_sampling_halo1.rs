//! Halo CE's light sampler: what a ray onto the structure finds there, the
//! render triangle under the hit with its lightmap texel and its base map's.
//! Objects light from it (`lights_distant_lighting_at_point`, MCC `0x7FA2E0`)
//! and so do particles ([`light_particle`]). No Ares counterpart.
//!
//! A ray finds a collision surface and the leaf it was last in. The leaf's
//! render surfaces on the same plane are searched for the one that holds the
//! point (`structure_render_surface_from_point_and_leaf`, MCC `0x897AC0`). Its
//! three vertices are those of the mesh that draws it.

use std::collections::HashMap;

use blam_tags::bitmap::{BitmapHeader, BitmapType, PastEnd};
use blam_tags::math::real_math::{minus, normalize3d};
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::render_geometry::RenderMeshView;
use blam_tags::{Reads, TagKey, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_definitions_halo1::Halo1Vertices;
use crate::geometry::geometry_sampling::{SampledBsp, StoredTexels, int_rows, shade, vertices_of};
use crate::physics::bsp2d::project_point;
use crate::physics::collision_bsp::{Bsp3dNodes, CollisionSurface, CollisionTestFlags};
use crate::physics::collisions::BspCollision;
use crate::render::render_objects_static_lighting_halo1::{DEFAULT_OBJECT_LIGHTING, RenderLighting};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::LightmapKind;
use crate::structures::structures::StructureOwn;
use crate::tag_files::{TagAddress, Tags};

/// How far past a refused hit [`structure_test_vector`] restarts, as a
/// fraction of the ray.
const RESTART_FRACTION: f32 = 0.000_244_140_62;
/// The level of detail the samples read a base map at.
const BASE_MAP_LOD: f32 = 0.3;
/// The group of `shader_environment`, the one shader a lit surface has.
const SHADER_ENVIRONMENT: u32 = u32::from_be_bytes(*b"senv");

// ---------------------------------------------------------------- texels

/// One mip level of one bitmap image, fetched as `bitmap_2d_get_pixel` (MCC
/// `0x4E73A0`) fetches it.
#[derive(Debug, Clone)]
pub struct MipTexels {
    pub width: u32,
    pub height: u32,
    texels: StoredTexels,
}

impl MipTexels {
    /// Image `image` at the level `bitmap_2d_get_pixel` takes for `lod`:
    /// `(int)((1 − lod) × mipmap count)`, 0 for a lod of 1 or no mips.
    /// `None` for an image that is not 2D or whose pixels can't be read.
    pub fn load<'a>(tags: &Tags, bitmap: impl Into<TagAddress<'a>>, image: u32, lod: f32) -> Option<MipTexels> {
        let bitmap = tags.noted(tags.key(bitmap))?;
        let header = tags.noted(tags.runtime::<BitmapHeader>(&bitmap, &()))?;
        Self::of_image(tags, &bitmap, &header, image, lod)
    }

    fn of_image(tags: &Tags, bitmap: &TagKey, header: &BitmapHeader, image: u32, lod: f32) -> Option<MipTexels> {
        let (image, definition) = header.image(image, PastEnd::None)?;
        if definition.bitmap_type.get() != BitmapType::TwoDimensional {
            return None;
        }
        let levels = header.levels(image);
        let count = levels.len().checked_sub(1)?;
        let mip = if lod >= 1.0 { 0 } else { (((1.0 - lod) * count as f32) as usize).min(count) };
        Some(StoredTexels::load_level(tags, bitmap, levels.get(mip)?)?.into())
    }

    /// The texel under `uv`, RGB in `[0, 1]`: `int(size × uv − 0.5)`, masked
    /// for a power-of-two size and wrapped by remainder otherwise.
    pub fn pixel(&self, uv: [f32; 2]) -> [f32; 3] {
        let wrap = |c: f32, n: u32| -> u32 {
            let n = n.max(1) as i32;
            let i = (n as f32 * c - 0.5) as i32;
            if n & (n - 1) == 0 { (i & (n - 1)) as u32 } else { ((n + i % n) % n) as u32 }
        };
        let texel = self.texels.texel(0, wrap(uv[0], self.width), wrap(uv[1], self.height));
        texel.map_or([0.0; 3], |[red, green, blue, _]| [red, green, blue])
    }
}

impl From<StoredTexels> for MipTexels {
    fn from(texels: StoredTexels) -> Self {
        MipTexels { width: texels.width, height: texels.height, texels }
    }
}

// ---------------------------------------------------------------- one BSP

/// One structure material as the light sampler reads it.
#[derive(Debug, Clone)]
struct SampleMaterial {
    /// The `lightmaps` element's `bitmap` (−1: none, or no lightmap group).
    lightmap_bitmap: i16,
    first_surface: usize,
    surface_count: usize,
    /// `None` when the material is not a `shader_environment` with a base map
    /// that reads.
    base_map: Option<MipTexels>,
}

/// Where a render surface's three vertices are.
#[derive(Debug, Clone, Copy, Default)]
enum SurfaceCorners {
    #[default]
    None,
    /// The triangle that draws it.
    Drawn { mesh: u16, triangle: u32 },
    /// Into [`Halo1LightingBsp::undrawn`].
    Undrawn(u32),
}

/// A vertex of a render surface, as the samples read it.
#[derive(Debug, Clone, Copy, Default)]
struct SurfaceVertex {
    position: [f32; 3],
    normal: [f32; 3],
    /// Not of unit length: its length is the accuracy.
    radiosity: [f32; 3],
    texcoord: [f32; 2],
    lightmap_texcoord: [f32; 2],
}

impl SurfaceVertex {
    fn of(view: RenderMeshView<'_>, vertex: u32) -> Self {
        Self {
            position: view.position(vertex),
            normal: view.normal(vertex),
            radiosity: view.color(vertex).unwrap_or_default(),
            texcoord: view.texcoord(vertex),
            lightmap_texcoord: view.lightmap_texcoord(vertex),
        }
    }
}

/// What `lights_distant_lighting_at_point` reads from one BSP: its default
/// lighting, render surfaces, leaves and the textures under them.
#[derive(Debug)]
pub struct Halo1LightingBsp {
    pub bsp: BspIndex,
    /// The BSP's `default *` block with its count forced to 2, when its
    /// `default ambient color` red is not 0.
    pub default_lighting: Option<RenderLighting>,
    /// Keeps the meshes that hold the surfaces' vertices.
    level: SampledBsp,
    /// By render surface.
    surfaces: Vec<SurfaceCorners>,
    /// The surfaces no cluster names. The game never draws them, but a leaf
    /// can name them and a ray land on them.
    undrawn: Vec<[SurfaceVertex; 3]>,
    materials: Vec<SampleMaterial>,
    /// Per render leaf: `(first leaf surface, count)`.
    leaves: Vec<[i64; 2]>,
    /// `(surface, collision bsp3d node)`.
    leaf_surfaces: Vec<[i64; 2]>,
    /// Lightmap page per `lightmaps[].bitmap`.
    lightmap_pages: HashMap<i16, MipTexels>,
}

/// The lit BSPs of a Halo CE level.
#[derive(Debug, Default)]
pub struct Halo1Sampling {
    pub bsps: Vec<Halo1LightingBsp>,
}

impl Halo1Sampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo1LightingBsp> {
        self.bsps.iter().find(|bsp| bsp.bsp == index)
    }
}

/// Reads what the samples need beside the level's meshes: from each BSP's tag
/// its leaves and surface runs, and the pixels of its lightmap pages and base
/// maps.
pub fn halo1_sampling_load(bsps: Vec<SampledBsp>, tags: &Tags) -> Halo1Sampling {
    let mut base_maps = BaseMaps { tags, by_shader: HashMap::new(), texels: HashMap::new() };
    Halo1Sampling { bsps: bsps.into_iter().filter_map(|level| Halo1LightingBsp::load(level, &mut base_maps)).collect() }
}

/// The run of surfaces and the vertices of one `lightmaps[i]/materials[j]`.
struct MaterialSurfaces<'a> {
    first: usize,
    count: usize,
    permutation: i16,
    vertices: Halo1Vertices<'a>,
}

fn read_material_surfaces<'a>(root: &TagStruct<'a>) -> Vec<MaterialSurfaces<'a>> {
    let whole = |s: &TagStruct<'_>, name: &str| usize::try_from(s.int(name)).unwrap_or(0);
    let read = |material: &TagStruct<'a>| MaterialSurfaces {
        first: whole(material, "surfaces"),
        count: whole(material, "surface count"),
        permutation: material.int("shader permutation") as i16,
        vertices: Halo1Vertices::new(
            material.elements("vertex buffers").first().map_or(0, |buffer| whole(buffer, "count")),
            material.field("uncompressed vertices").and_then(|field| field.as_data()).unwrap_or_default(),
        ),
    };
    root.elements("lightmaps").iter().flat_map(|lightmap| lightmap.elements("materials")).map(|material| read(&material)).collect()
}

struct LeafFields;

impl Reads for LeafFields {
    const FIELDS: &'static [Want] = &[Want::new("surface references"), Want::new("surface reference count")];
}

struct LeafSurfaceFields;

impl Reads for LeafSurfaceFields {
    const FIELDS: &'static [Want] = &[Want::new("surface"), Want::new("node")];
}

impl Halo1LightingBsp {
    fn load(level: SampledBsp, base_maps: &mut BaseMaps<'_>) -> Option<Halo1LightingBsp> {
        let tags = base_maps.tags;
        let named = level.scenario.bsps.get(usize::from(level.index))?.structure.as_ref()?;
        let tag = tags.noted(tags.tag(named))?;
        let root = tag.root();
        let default_lighting = (root.read_rgb("default ambient color").red != 0.0)
            .then(|| RenderLighting { distant_light_count: 2, ..RenderLighting::read(&root, "default ") });

        let runs = read_material_surfaces(&root);
        let page = |material: usize| level.lightmap.as_ref().and_then(|lightmap| lightmap.material_bitmaps.get(material)).copied().unwrap_or(-1);
        let materials: Vec<SampleMaterial> = runs
            .iter()
            .enumerate()
            .map(|(index, run)| SampleMaterial {
                lightmap_bitmap: page(index),
                first_surface: run.first,
                surface_count: run.count,
                base_map: level.structure.materials.get(index).and_then(|shader| base_maps.of_shader(shader, run.permutation)),
            })
            .collect();

        let (surfaces, undrawn) = surface_corners(&level, &root, &runs);
        let lightmap_pages = lightmap_pages(&level, &materials, tags);
        Some(Halo1LightingBsp {
            bsp: level.index,
            default_lighting,
            surfaces,
            undrawn,
            materials,
            leaves: int_rows::<LeafFields, 2>(&root, "leaves"),
            leaf_surfaces: int_rows::<LeafSurfaceFields, 2>(&root, "leaf surfaces"),
            lightmap_pages,
            level,
        })
    }

    /// The material whose surface run holds `surface` (MCC `0x891220`).
    fn material_of_surface(&self, surface: usize) -> Option<usize> {
        material_of_surface(&self.materials, |material| (material.first_surface, material.surface_count), surface)
    }

    fn corners(&self, surface: usize) -> Option<[SurfaceVertex; 3]> {
        match *self.surfaces.get(surface)? {
            SurfaceCorners::None => None,
            SurfaceCorners::Drawn { mesh, triangle } => {
                let view = self.level.mesh(mesh)?;
                Some(vertices_of(view, triangle)?.map(|vertex| SurfaceVertex::of(view, vertex)))
            }
            SurfaceCorners::Undrawn(place) => self.undrawn.get(place as usize).copied(),
        }
    }

    fn base_map(&self, material: usize) -> Option<&MipTexels> {
        self.materials.get(material)?.base_map.as_ref()
    }

    fn lightmap_page(&self, material: usize) -> Option<&MipTexels> {
        self.lightmap_pages.get(&self.materials.get(material)?.lightmap_bitmap)
    }

    /// The lighting a sample starts from: the BSP's default, else the global
    /// one.
    pub fn starting_lighting(&self) -> RenderLighting {
        self.default_lighting.unwrap_or(DEFAULT_OBJECT_LIGHTING)
    }

    /// What `lights_distant_lighting_at_point` (MCC `0x7FA2E0`, read) gives
    /// `build_distant_lights` from a hit. `None` where the surface's shader has
    /// no base map or its lightmap no page.
    pub fn surface_sample(&self, hit: &RenderSurfaceHit) -> Option<Halo1SurfaceSample> {
        let (base, page) = (self.base_map(hit.material)?, self.lightmap_page(hit.material)?);
        let corners = self.corners(hit.surface)?;
        let radiosity = corners.map(|corner| normalize3d(corner.radiosity));
        let [a, b, c] = radiosity.map(|(_, length)| length);
        Some(Halo1SurfaceSample {
            normal: normalize3d(blend(corners.map(|corner| corner.normal), hit)).0,
            diffuse: base.pixel(blend(corners.map(|corner| corner.texcoord), hit)),
            radiosity: normalize3d(blend(radiosity.map(|(direction, _)| direction), hit)).0,
            accuracy: shade(a, b, c, hit.s, hit.t),
            light: page.pixel(blend(corners.map(|corner| corner.lightmap_texcoord), hit)),
        })
    }
}

/// The structure's light at a [`RenderSurfaceHit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1SurfaceSample {
    /// The vertices' blended, of unit length.
    pub normal: [f32; 3],
    /// The base map's color.
    pub diffuse: [f32; 3],
    /// The vertices' incident radiosity directions blended, of unit length.
    pub radiosity: [f32; 3],
    /// Their lengths blended.
    pub accuracy: f32,
    /// The lightmap's color.
    pub light: [f32; 3],
}

fn blend<const N: usize>([a, b, c]: [[f32; N]; 3], hit: &RenderSurfaceHit) -> [f32; N] {
    std::array::from_fn(|k| shade(a[k], b[k], c[k], hit.s, hit.t))
}

/// The material whose `(first surface, count)` holds `surface`; their runs
/// follow one another.
fn material_of_surface<M>(materials: &[M], run: impl Fn(&M) -> (usize, usize), surface: usize) -> Option<usize> {
    let index = materials.partition_point(|material| {
        let (first, count) = run(material);
        first.saturating_add(count) <= surface
    });
    let (first, _) = run(materials.get(index)?);
    (first <= surface).then_some(index)
}

/// The root `surfaces`: three vertex indices local to their material.
fn read_surface_triangles(root: &TagStruct<'_>) -> Vec<[u16; 3]> {
    let vertices = |surface: &TagStruct<'_>| {
        let mut triangle = [u16::MAX; 3];
        for (vertex, corner) in triangle.iter_mut().zip(surface.elements("vertices")) {
            *vertex = corner.int_or("a", -1) as u16;
        }
        triangle
    };
    root.elements("surfaces").iter().map(vertices).collect()
}

/// Every surface's vertices: the triangle that draws it, else its own copy.
fn surface_corners(level: &SampledBsp, root: &TagStruct<'_>, runs: &[MaterialSurfaces<'_>]) -> (Vec<SurfaceCorners>, Vec<[SurfaceVertex; 3]>) {
    let StructureOwn::Halo1(own) = &level.structure.own else { return Default::default() };
    let mut surfaces = vec![SurfaceCorners::None; own.visibility.surface_count];
    for (mesh, triangles) in own.visibility.mesh_triangles.iter().enumerate() {
        for (triangle, drawn) in triangles.iter().enumerate() {
            if let Some(surface) = surfaces.get_mut(drawn.surface_id as usize) {
                *surface = SurfaceCorners::Drawn { mesh: mesh as u16, triangle: triangle as u32 };
            }
        }
    }
    let mut undrawn = Vec::new();
    if surfaces.iter().any(|surface| matches!(surface, SurfaceCorners::None)) {
        let triangles = read_surface_triangles(root);
        for (index, (surface, triangle)) in surfaces.iter_mut().zip(triangles).enumerate() {
            if !matches!(surface, SurfaceCorners::None) {
                continue;
            }
            let run = material_of_surface(runs, |run| (run.first, run.count), index).and_then(|material| runs.get(material));
            let Some(MaterialSurfaces { vertices, .. }) = run else { continue };
            if triangle.iter().all(|&vertex| usize::from(vertex) < vertices.len()) {
                *surface = SurfaceCorners::Undrawn(undrawn.len() as u32);
                undrawn.push(triangle.map(|vertex| undrawn_vertex(vertices, vertex)));
            }
        }
    }
    (surfaces, undrawn)
}

fn undrawn_vertex(vertices: &Halo1Vertices<'_>, vertex: u16) -> SurfaceVertex {
    let read = vertices.vertex(usize::from(vertex));
    SurfaceVertex {
        position: read.position,
        normal: read.normal,
        radiosity: read.color,
        texcoord: read.texcoord,
        lightmap_texcoord: read.lightmap_texcoord,
    }
}

/// The lightmap pages the materials name.
fn lightmap_pages(level: &SampledBsp, materials: &[SampleMaterial], tags: &Tags) -> HashMap<i16, MipTexels> {
    let mut pages = HashMap::new();
    let Some(LightmapKind::Halo1Pages { bitmap }) = level.lightmap.as_deref().map(|lightmap| &lightmap.kind) else { return pages };
    let mut wanted: Vec<i16> = materials.iter().map(|material| material.lightmap_bitmap).filter(|&page| page >= 0).collect();
    wanted.sort_unstable();
    wanted.dedup();
    for page in wanted {
        if let Some(texels) = MipTexels::load(tags, bitmap, page as u32, 1.0) {
            pages.insert(page, texels);
        }
    }
    pages
}

/// The base maps of the level's `shader_environment`s, each loaded once.
struct BaseMaps<'a> {
    tags: &'a Tags,
    by_shader: HashMap<TagKey, Option<TagKey>>,
    /// By bitmap and image. A copy shares the pixels.
    texels: HashMap<(TagKey, u32), Option<MipTexels>>,
}

impl BaseMaps<'_> {
    /// `shader`'s base map: image `permutation mod bitmap count`, which
    /// `bitmap_group_try_and_get_bitmap` refuses when negative.
    fn of_shader(&mut self, shader: &TagReference, permutation: i16) -> Option<MipTexels> {
        if shader.group != Some(SHADER_ENVIRONMENT) {
            return None;
        }
        let tags = self.tags;
        let shader = tags.noted(tags.key(shader))?;
        let base = self.by_shader.entry(shader).or_insert_with_key(|shader| {
            let tag = tags.noted(tags.tag(shader))?;
            tags.noted(tags.key(tag.root().reference("base map")?))
        });
        let base = base.clone()?;
        let header = tags.noted(tags.runtime::<BitmapHeader>(&base, &()))?;
        let count = i32::try_from(header.images.len()).ok()?;
        let image = u32::try_from(i32::from(permutation).checked_rem(count)?).ok()?;
        let texels = self.texels.entry((base, image));
        texels.or_insert_with_key(|(base, image)| MipTexels::of_image(tags, base, &header, *image, BASE_MAP_LOD)).clone()
    }
}

// ---------------------------------------------------------------- the test

/// `sub_7B9330` (MCC, read), the point-in-triangle test the render surface
/// lookup uses: `p` must lie within 0.01 of the triangle's plane, then inside
/// it in the projection along the normal's dominant axis. `(s, t)` weigh `p1`
/// and `p2`.
pub fn point_in_render_triangle(p: [f32; 3], p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> Option<(f32, f32)> {
    let v = minus(p, p0);
    let e0 = minus(p1, p0);
    let e1 = minus(p2, p0);
    let n = [e1[2] * e0[1] - e1[1] * e0[2], e1[0] * e0[2] - e1[2] * e0[0], e1[1] * e0[0] - e1[0] * e0[1]];
    let dist = n[1] * v[1] + n[0] * v[0] + n[2] * v[2];
    if (n[1] * n[1] + n[0] * n[0] + n[2] * n[2]) * 0.0001 <= dist * dist {
        return None;
    }
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    let axis = if az < ay || az < ax { usize::from(ay >= ax) } else { 2 };
    let sign = n[axis] > 0.0;
    let u = project_point(e0, axis, sign);
    let q = project_point(v, axis, sign);
    let a = u[0] * q[1] - u[1] * q[0];
    if a < 0.0 {
        return None;
    }
    let w = project_point(e1, axis, sign);
    let b = w[1] * q[0] - w[0] * q[1];
    if b < 0.0 {
        return None;
    }
    let c = w[1] * u[0] - w[0] * u[1];
    if c < b + a {
        return None;
    }
    Some(((1.0 / c) * b, (1.0 / c) * a))
}

/// Where a light sample landed on a render triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSurfaceHit {
    pub material: usize,
    pub surface: usize,
    pub s: f32,
    pub t: f32,
    pub point: [f32; 3],
}

/// `structure_render_surface_from_point_and_leaf` (MCC `0x897AC0`, read):
/// the leaf's surface references whose collision node has plane `plane`
/// and whose render triangle holds `point`.
pub fn render_surface_from_point_and_leaf(bsp: &Halo1LightingBsp, collision: &BspCollision, point: [f32; 3], leaf: u32, plane: i32) -> Option<RenderSurfaceHit> {
    let Bsp3dNodes::Classic(nodes) = &collision.structure.nodes else { return None };
    let &[first, count] = bsp.leaves.get(leaf as usize)?;
    if first < 0 {
        return None;
    }
    for reference in first..first.saturating_add(count) {
        let Some(&[surface, node]) = usize::try_from(reference).ok().and_then(|reference| bsp.leaf_surfaces.get(reference)) else { continue };
        if usize::try_from(node).ok().and_then(|node| nodes.get(node)).is_none_or(|node| node[0] != plane) {
            continue;
        }
        let Ok(surface) = usize::try_from(surface) else { continue };
        let (Some(corners), Some(material)) = (bsp.corners(surface), bsp.material_of_surface(surface)) else { continue };
        let [p0, p1, p2] = corners.map(|corner| corner.position);
        if let Some((s, t)) = point_in_render_triangle(point, p0, p1, p2) {
            return Some(RenderSurfaceHit { material, surface, s, t, point });
        }
    }
    None
}

/// `structure_test_vector` (MCC `0x897E40`, read): cast `ray` (the whole
/// segment) from `start` at front faces; the render surface under the hit
/// must be found and its lightmap must have a page, else the cast restarts
/// 1/4096 of the ray past the hit when the hit surface is two-sided (the
/// collision result's flags byte at +76, which `collision_test_vector`
/// `0x81EE60` fills from the surface's flags `[inferred]`), and fails
/// otherwise.
pub fn structure_test_vector(bsp: &Halo1LightingBsp, collision: &BspCollision, start: [f32; 3], ray: [f32; 3]) -> Option<RenderSurfaceHit> {
    let mut p = start;
    let v = RealVector3d { i: ray[0], j: ray[1], k: ray[2] };
    for _ in 0..256 {
        let at = RealPoint3d { x: p[0], y: p[1], z: p[2] };
        let hit = collision.structure.test_vector(at, v, 1.0, CollisionTestFlags::front_facing())?;
        p = hit.point.to_array();
        let surface = collision.structure.surfaces.get(hit.surface as usize).copied().unwrap_or_default();
        let plane = surface.plane & 0x7FFF_FFFF;
        if let Some(found) = render_surface_from_point_and_leaf(bsp, collision, p, hit.leaf, plane)
            && bsp.materials[found.material].lightmap_bitmap != -1
        {
            return Some(found);
        }
        if surface.flags & CollisionSurface::TWO_SIDED == 0 {
            return None;
        }
        p = [0, 1, 2].map(|k| ray[k] * RESTART_FRACTION + p[k]);
    }
    None
}

/// What `light_particle` (MCC tag_test `0x7F9BE0`, read; called by
/// `particle_new` `0x52BE40` and by `particle_system_new` `0x529D90`)
/// finds for a particle at `point`: `(light, diffuse)`, each starting as
/// `global_real_rgb_grey` (0.5, `0xA4782C`). A cast 10 units straight down
/// (`0xB2850C`: 0, 0, −10) through [`structure_test_vector`] onto a lit
/// `shader_environment` with a base map gives the lightmap's color there
/// plus 0.1 a channel, held to 1 (`sample_lightmap`), and the base map's
/// (`sample_diffuse_texture`, lod 0.3). The game returns before either
/// sample when the hit surface's shader has no base map.
pub fn light_particle(bsp: &Halo1LightingBsp, collision: &BspCollision, point: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    const GREY: [f32; 3] = [0.5; 3];
    let Some(hit) = structure_test_vector(bsp, collision, point, [0.0, 0.0, -10.0]) else { return (GREY, GREY) };
    let (Some(base), Some(corners)) = (bsp.base_map(hit.material), bsp.corners(hit.surface)) else { return (GREY, GREY) };
    let light = bsp
        .lightmap_page(hit.material)
        .map_or(GREY, |page| page.pixel(blend(corners.map(|corner| corner.lightmap_texcoord), &hit)).map(|c| (c + 0.1).min(1.0)));
    (light, base.pixel(blend(corners.map(|corner| corner.texcoord), &hit)))
}

#[cfg(test)]
mod tests {
    use blam_tags::bitmap::BitmapFormat;

    use super::*;

    #[test]
    fn the_render_triangle_test_needs_the_point_on_the_plane() {
        let (p0, p1, p2) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let (s, t) = point_in_render_triangle([0.25, 0.5, 0.0], p0, p1, p2).unwrap();
        assert!((s - 0.25).abs() < 1e-6 && (t - 0.5).abs() < 1e-6);
        // Within 0.01 of the plane still counts; farther does not.
        assert!(point_in_render_triangle([0.25, 0.25, 0.005], p0, p1, p2).is_some());
        assert!(point_in_render_triangle([0.25, 0.25, 0.02], p0, p1, p2).is_none());
        // Outside the triangle.
        assert!(point_in_render_triangle([0.75, 0.75, 0.0], p0, p1, p2).is_none());
    }

    #[test]
    fn texels_are_fetched_nearest_and_wrapped() {
        // 2×2, as BGRA: red, green / blue, white.
        let bytes = vec![0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255];
        let t = MipTexels::from(StoredTexels::from_raw(BitmapFormat::A8r8g8b8, 2, 2, 1, bytes).unwrap());
        assert_eq!(t.pixel([0.25, 0.25]), [1.0, 0.0, 0.0]);
        // int(2 × 0.9 − 0.5) = 1.
        assert_eq!(t.pixel([0.9, 0.25]), [0.0, 1.0, 0.0]);
        assert_eq!(t.pixel([0.9, 0.9]), [1.0, 1.0, 1.0]);
        // int(2 × 1.6 − 0.5) = 2, wrapped to 0.
        assert_eq!(t.pixel([1.6, 0.25]), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_surface_belongs_to_the_run_that_holds_it() {
        let runs = [(0, 3), (3, 0), (3, 2), (7, 1)];
        let material = |surface| material_of_surface(&runs, |&run| run, surface);
        assert_eq!([0, 2, 3, 4, 7].map(material), [Some(0), Some(0), Some(2), Some(2), Some(3)]);
        assert_eq!([5, 8].map(material), [None, None], "between two runs, and past the last");
    }
}
