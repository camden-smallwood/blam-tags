//! Halo CE object lighting in a level, and which objects cast shadows.
//! Package CE-E (no Ares counterpart: Halo CE's `object_lights.c`).
//!
//! An object's lighting is a `render_lighting` (116 bytes: ambient, two
//! distant lights, reflection tint, shadow vector and colour), sampled from
//! the lightmap under the object (2-ce §2):
//!
//! - `lights_distant_lighting_at_point` (MCC `0x7FA2E0`, read): start from
//!   the BSP's `default *` block with its count forced to 2 when `default
//!   ambient color` red is not 0, else the global default; cast 10 wu down
//!   (four sideways rays for elevator machines) through
//!   `structure_test_vector` (MCC `0x897E40`, read); the render surface under
//!   the hit (`structure_render_surface_from_point_and_leaf` MCC `0x897AC0`,
//!   read) must be a `shader_environment` with a base map, in a lightmap with
//!   a page; then the lightmap texel and the base map's 0.3-lod texel
//!   (`bitmap_2d_get_pixel` MCC `0x4E73A0`, read: nearest, wrapped), the
//!   blended normal and incident radiosity go to `build_distant_lights` (MCC
//!   `0x7F8EF0`, read).
//! - `lights_prepare_for_object_static` (MCC `0x7FAEE0`, read): objects
//!   without object flag `0x4000` (scenery, light fixtures, controls, sound
//!   scenery, machines that are not elevators) average the centre and four
//!   corner samples; the others take the centre alone.
//!
//! Shadows (2-ce §3.1): only objects whose flag `0x40000` is clear cast,
//! which in a level is bipeds, vehicles and weapons (scenery, sound scenery,
//! devices and placed equipment set it; `cast shadow by default` clears it).

use std::collections::HashMap;
use blam_tags::math::color_math::rgb_brightness_halo1;
use std::f32::consts::FRAC_1_SQRT_2;

use blam_tags::bitmap::decode::decode_to_rgba8;
use blam_tags::bitmap::format::mip_extent;
use blam_tags::bitmap::{Bitmap, BitmapType, subresource_offset};
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::math::RealPoint3d;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::fold;

use blam_tags::render_model::RenderVertex;
use crate::geometry::geometry_definitions_halo1::{BlobLayout, blob_layout, blob_vertex};
use crate::geometry::geometry_sampling::{object_struct, read_tag};
use crate::objects::object_placement::{CreatedObject, ObjectType};
use crate::physics::bsp2d::project_point;
use crate::physics::collision_bsp::{Bsp3dNodes, CollisionSurface, CollisionTestFlags};
use crate::physics::collisions::BspCollision;
use crate::render::render_objects_static_lighting::bounding_sphere;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// `object_light_ambient_base` (MCC `0xC4FD58`).
const AMBIENT_BASE: f32 = 0.03;
/// `object_light_ambient_scale` (MCC `0xC4FD5C`).
const AMBIENT_SCALE: f32 = 0.4;
/// `object_light_secondary_scale` (MCC `0xC4FD60`).
const SECONDARY_SCALE: f32 = 1.0;
/// `lightmap_sample_raycast_down` (MCC `0xB2850C`).
const RAY_DOWN: [[f32; 3]; 1] = [[0.0, 0.0, -10.0]];
/// `lightmap_sample_raycast_sideways` (MCC `0xB28518`), tried in order.
const RAY_SIDEWAYS: [[f32; 3]; 4] = [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, 10.0, 0.0]];
/// How far past a refused hit `structure_test_vector` restarts, as a
/// fraction of the ray.
const RESTART_FRACTION: f32 = 0.000_244_140_62;
/// The one object MCC dims after its static lighting.
const HALO_CLOSEUP: &str = "cinematics\\scenery\\planets\\halo_closeup\\halo_closeup";

/// One distant light: its colour and the direction it travels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DistantLight {
    pub color: [f32; 3],
    pub direction: [f32; 3],
}

/// `render_lighting` without its point lights (2-ce §2.1): what the model
/// shaders read as c21–c25, the reflection tint and the shadow.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RenderLighting {
    pub ambient: [f32; 3],
    pub distant_light_count: u16,
    pub distant: [DistantLight; 2],
    /// `(a, r, g, b)`.
    pub reflection_tint: [f32; 4],
    pub shadow_vector: [f32; 3],
    pub shadow_color: [f32; 3],
}

/// `default_object_lighting` (MCC `0xB28498`, 2-ce §2.5): the lighting of an
/// object with no sample and no BSP default.
pub const DEFAULT_OBJECT_LIGHTING: RenderLighting = RenderLighting {
    ambient: [0.2, 0.2, 0.2],
    distant_light_count: 2,
    distant: [
        DistantLight { color: [1.0, 1.0, 1.0], direction: [-0.577, -0.577, -0.577] },
        DistantLight { color: [0.4, 0.4, 0.5], direction: [0.0, 0.0, 1.0] },
    ],
    reflection_tint: [0.5, 1.0, 1.0, 1.0],
    shadow_vector: [0.0, 0.0, -1.0],
    shadow_color: [0.0, 0.0, 0.0],
};

impl RenderLighting {
    /// A `render_lighting` block as stored in a tag: the sbsp's `default *`
    /// fields with `prefix` `"default "`, a material's with `""`.
    pub fn read(s: &TagStruct<'_>, prefix: &str) -> RenderLighting {
        let rgb = |name: &str| {
            let c = s.read_rgb(&format!("{prefix}{name}"));
            [c.red, c.green, c.blue]
        };
        let vec = |name: &str| {
            let v = s.read_vec3(&format!("{prefix}{name}"));
            [v.i, v.j, v.k]
        };
        let tint = match s.field(&format!("{prefix}reflection tint")).and_then(|f| f.value()) {
            Some(TagFieldData::RealArgbColor(c)) => [c.alpha, c.red, c.green, c.blue],
            _ => [0.0; 4],
        };
        RenderLighting {
            ambient: rgb("ambient color"),
            distant_light_count: s.read_int_any(&format!("{prefix}distant light count")).map_or(0, |v| v.clamp(0, 2) as u16),
            distant: [
                DistantLight { color: rgb("distant light 0 color"), direction: vec("distant light 0 direction") },
                DistantLight { color: rgb("distant light 1 color"), direction: vec("distant light 1 direction") },
            ],
            reflection_tint: tint,
            shadow_vector: vec("shadow vector"),
            shadow_color: rgb("shadow color"),
        }
    }
}

fn saturate(v: f32) -> f32 {
    if v >= 0.0 { v.min(1.0) } else { 0.0 }
}

/// The `brighter than it should be` boost of `build_distant_lights`: the
/// colour is scaled by `1 + f`, by `1/m` when that passes 1, or by `f/m`
/// when it stays under `f` (`m` its largest component; nothing when `m` is
/// 0).
pub fn brighten(c: [f32; 3], f: f32) -> [f32; 3] {
    let m = c[0].max(c[1]).max(c[2]);
    let scale = if m == 0.0 {
        1.0
    } else if m * (1.0 + f) > 1.0 {
        1.0 / m
    } else if m * (1.0 + f) < f {
        f / m
    } else {
        1.0 + f
    };
    c.map(|v| v * scale)
}

/// `normalize3d` (MCC `0x480500`): the length; a vector shorter than 0.0001
/// is left as it is.
fn normalize3d(v: &mut [f32; 3]) -> f32 {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len >= 0.0001 {
        let k = 1.0 / len;
        *v = v.map(|x| x * k);
    }
    len
}

/// `build_distant_lights` (MCC `0x7F8EF0`, 2-ce §2.4): the lighting of a
/// sample with normal `n`, surface colour `d`, incident radiosity direction
/// `r` of accuracy `a`, and lightmap colour `l`. `flags` bit 2 is the object
/// tag's `brighter than it should be`.
pub fn build_distant_lights(flags: u8, n: [f32; 3], d: [f32; 3], r: [f32; 3], a: f32, l: [f32; 3]) -> RenderLighting {
    let b = rgb_brightness_halo1(l);
    let secondary = SECONDARY_SCALE * b;
    let dir0 = r.map(|v| -v);
    let tint_rgb = [0, 1, 2].map(|k| saturate(d[k] * 3.0 + 0.5) * saturate(l[k] + l[k] + 0.25));
    let k = a.powf(0.25);
    let (mut sx, mut sy) = (dir0[0] * k, dir0[1] * k);
    let len = (sx * sx + sy * sy).sqrt();
    let sz = if len >= 0.707 {
        sx *= 0.707 / len;
        sy *= 0.707 / len;
        -0.707
    } else {
        -(1.0 - len * len).sqrt()
    };
    let shadow_term = (1.0 - a) * 0.5;
    let shadow = [0, 1, 2].map(|c| {
        let v = (1.0 - l[c] * 1.3) + shadow_term;
        if AMBIENT_BASE <= v { v.min(1.0) } else { AMBIENT_BASE }
    });
    let mut out = RenderLighting {
        ambient: l.map(|c| c * AMBIENT_SCALE + AMBIENT_BASE),
        distant_light_count: 2,
        distant: [DistantLight { color: l, direction: dir0 }, DistantLight { color: d.map(|c| secondary * c), direction: n }],
        reflection_tint: [saturate(b * 1.5 + 0.25), tint_rgb[0], tint_rgb[1], tint_rgb[2]],
        shadow_vector: [sx, sy, sz],
        shadow_color: shadow,
    };
    if flags & 4 != 0 {
        out.ambient = brighten(out.ambient, 0.2);
        out.distant[0].color = brighten(out.distant[0].color, 0.3);
        out.distant[1].color = brighten(out.distant[1].color, 0.2);
        let tint = brighten([out.reflection_tint[1], out.reflection_tint[2], out.reflection_tint[3]], 0.5);
        out.reflection_tint = [1.0, tint[0], tint[1], tint[2]];
    }
    out
}

// ---------------------------------------------------------------- texels

/// One mip level of one bitmap image, decoded, fetched as
/// `bitmap_2d_get_pixel` (MCC `0x4E73A0`) fetches it.
#[derive(Debug, Clone)]
pub struct MipTexels {
    pub width: u32,
    pub height: u32,
    rgba: Vec<u8>,
}

impl MipTexels {
    /// Image `image` at the level `bitmap_2d_get_pixel` takes for `lod`:
    /// `(int)((1 − lod) × mipmap count)`, 0 for a lod of 1 or no mips.
    /// `None` for an image that is not 2D or whose pixels can't be read.
    pub fn from_tag(tag: &TagFile, image: usize, lod: f32) -> Option<MipTexels> {
        let bitmap = Bitmap::new(tag).ok()?;
        let palette = bitmap.p8_palette();
        let img = bitmap.image(image)?;
        if img.texture_type().unwrap_or_default() != BitmapType::TwoDimensional {
            return None;
        }
        let format = img.format().ok()?;
        let levels = img.mipmap_levels().max(1);
        let count = levels - 1;
        let mip = if lod >= 1.0 || count == 0 { 0 } else { (((1.0 - lod) * count as f32) as u32).min(count) };
        let (width, height) = (mip_extent(img.width(), mip), mip_extent(img.height(), mip));
        let pixels = img.pixel_bytes().ok()?;
        let at = subresource_offset(format, img.width(), img.height(), levels, img.layer_count(), img.subresource_order(), 0, mip) as usize;
        let size = format.level_bytes(width, height) as usize;
        let raw = pixels.get(at..at + size)?;
        let rgba = decode_to_rgba8(format, width, height, raw, palette).ok()?;
        Some(MipTexels { width, height, rgba })
    }

    /// The texel under `uv`, RGB in `[0, 1]`: `int(size × uv − 0.5)`, masked
    /// for a power-of-two size and wrapped by remainder otherwise.
    pub fn pixel(&self, uv: [f32; 2]) -> [f32; 3] {
        let wrap = |c: f32, n: u32| -> usize {
            let n = n.max(1) as i32;
            let i = (n as f32 * c - 0.5) as i32;
            if n & (n - 1) == 0 { (i & (n - 1)) as usize } else { ((n + i % n) % n) as usize }
        };
        let (x, y) = (wrap(uv[0], self.width), wrap(uv[1], self.height));
        let at = (y * self.width as usize + x) * 4;
        match self.rgba.get(at..at + 3) {
            Some(p) => [p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0),
            None => [0.0; 3],
        }
    }
}

// ---------------------------------------------------------------- one BSP

/// One structure material as the light sampler reads it.
#[derive(Debug, Clone)]
struct SampleMaterial {
    /// The `lightmaps` element's `bitmap` (−1: none, or no lightmap group).
    lightmap_bitmap: i16,
    shader: Option<TagReference>,
    permutation: i16,
    first_surface: usize,
    surface_count: usize,
    vertices: Vec<RenderVertex>,
}

/// What `lights_distant_lighting_at_point` reads from one BSP: its default
/// lighting, render surfaces, leaves and the textures under them.
#[derive(Debug, Clone)]
pub struct Halo1LightingBsp {
    pub bsp: BspIndex,
    /// The BSP's `default *` block with its count forced to 2, when its
    /// `default ambient color` red is not 0.
    pub default_lighting: Option<RenderLighting>,
    surfaces: Vec<[u16; 3]>,
    materials: Vec<SampleMaterial>,
    /// Per render leaf: `(first leaf surface, count)`.
    leaves: Vec<(i32, i16)>,
    /// `(surface, collision bsp3d node)`.
    leaf_surfaces: Vec<(i32, i32)>,
    /// Lightmap page per `lightmaps[].bitmap`.
    lightmap_pages: HashMap<i16, MipTexels>,
    /// Base map texels per material (0.3 lod); `None` when the material is
    /// not a `shader_environment` with a base map that reads.
    base_maps: Vec<Option<usize>>,
    textures: Vec<MipTexels>,
    pub warnings: Vec<String>,
}

/// The sbsp `surfaces` block: three vertex indices local to their material.
pub(crate) fn read_surface_triangles(root: &TagStruct<'_>) -> Vec<[u16; 3]> {
    let Some(block) = root.field("surfaces").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|s| {
            let mut tri = [u16::MAX; 3];
            if let Some(corners) = s.field("vertices").and_then(|f| f.as_array()) {
                for (slot, c) in tri.iter_mut().zip(corners.iter()) {
                    *slot = c.read_int_any("a").map_or(u16::MAX, |v| v as u16);
                }
            }
            tri
        })
        .collect()
}

impl Halo1LightingBsp {
    /// Read from BSP `bsp`'s tag (its root), reading the lightmap page and
    /// base maps through `p`.
    pub fn load(p: &BackendTags, bsp: BspIndex, root: &TagStruct<'_>) -> Halo1LightingBsp {
        let mut warnings = Vec::new();
        let default_lighting = (root.read_rgb("default ambient color").red != 0.0).then(|| RenderLighting {
            distant_light_count: 2,
            ..RenderLighting::read(root, "default ")
        });
        let lightmap_group = tag_ref_field(root, "lightmap bitmaps");
        let mut materials = Vec::new();
        if let Some(lightmaps) = root.field("lightmaps").and_then(|f| f.as_block()) {
            for lm in lightmaps.iter() {
                let bitmap = lm.read_int_any("bitmap").map_or(-1, |v| v as i16);
                let Some(block) = lm.field("materials").and_then(|f| f.as_block()) else { continue };
                for m in block.iter() {
                    let count = m
                        .field("vertex buffers")
                        .and_then(|f| f.as_array())
                        .and_then(|a| a.element(0))
                        .and_then(|b| b.read_int_any("count"))
                        .unwrap_or(0)
                        .max(0) as usize;
                    let blob = m.field("uncompressed vertices").and_then(|f| f.as_data()).unwrap_or(&[]);
                    let layout = blob_layout(count, blob.len());
                    let vertices = if layout == BlobLayout::Refused { Vec::new() } else { (0..count).map(|v| blob_vertex(blob, count, layout, v)).collect() };
                    materials.push(SampleMaterial {
                        lightmap_bitmap: if lightmap_group.is_some() { bitmap } else { -1 },
                        shader: tag_ref_field(&m, "shader"),
                        permutation: m.read_int_any("shader permutation").map_or(0, |v| v as i16),
                        first_surface: m.read_int_any("surfaces").unwrap_or(0).max(0) as usize,
                        surface_count: m.read_int_any("surface count").unwrap_or(0).max(0) as usize,
                        vertices,
                    });
                }
            }
        }
        let leaves = root
            .field("leaves")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|l| {
                        (
                            l.read_int_any("surface references").map_or(-1, |v| v as i32),
                            l.read_int_any("surface reference count").map_or(0, |v| v as i16),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let leaf_surfaces = root
            .field("leaf surfaces")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|s| (s.read_int_any("surface").map_or(-1, |v| v as i32), s.read_int_any("node").map_or(-1, |v| v as i32)))
                    .collect()
            })
            .unwrap_or_default();

        // The lightmap pages the materials name.
        let mut lightmap_pages = HashMap::new();
        if let Some(group) = &lightmap_group {
            let mut wanted: Vec<i16> = materials.iter().map(|m| m.lightmap_bitmap).filter(|&b| b >= 0).collect();
            wanted.sort_unstable();
            wanted.dedup();
            if !wanted.is_empty()
                && let Some(tag) = read_tag(p, group, &mut warnings)
            {
                for b in wanted {
                    if let Some(t) = MipTexels::from_tag(&tag, b as usize, 1.0) {
                        lightmap_pages.insert(b, t);
                    }
                }
            }
        }

        // Each `shader_environment`'s base map, image `permutation mod
        // bitmap count`, at lod 0.3.
        let mut base_maps = vec![None; materials.len()];
        let mut textures = Vec::new();
        let mut base_of_shader: HashMap<String, Option<TagReference>> = HashMap::new();
        let mut texel_slot: HashMap<(String, usize), Option<usize>> = HashMap::new();
        for (mi, m) in materials.iter().enumerate() {
            let Some(shader) = m.shader.as_ref().filter(|s| s.group == Some(u32::from_be_bytes(*b"senv"))) else { continue };
            let base = base_of_shader
                .entry(shader.path.to_ascii_lowercase())
                .or_insert_with(|| read_tag(p, shader, &mut warnings).and_then(|t| tag_ref_field(&t.root(), "base map")))
                .clone();
            let Some(base) = base else { continue };
            let Some(tag) = read_tag(p, &base, &mut warnings) else { continue };
            let count = Bitmap::new(&tag).map_or(0, |b| b.len());
            if count == 0 {
                continue;
            }
            // `bitmap_group_try_and_get_bitmap` refuses a negative index.
            let Ok(image) = usize::try_from(i32::from(m.permutation) % count as i32) else { continue };
            let slot = *texel_slot.entry((base.path.to_ascii_lowercase(), image)).or_insert_with(|| {
                MipTexels::from_tag(&tag, image, 0.3).map(|t| {
                    textures.push(t);
                    textures.len() - 1
                })
            });
            base_maps[mi] = slot;
        }
        Halo1LightingBsp {
            bsp,
            default_lighting,
            surfaces: read_surface_triangles(root),
            materials,
            leaves,
            leaf_surfaces,
            lightmap_pages,
            base_maps,
            textures,
            warnings,
        }
    }

    /// The material whose surface run holds `surface` (MCC `0x891220`).
    fn material_of_surface(&self, surface: usize) -> Option<usize> {
        let i = self.materials.partition_point(|m| m.first_surface + m.surface_count <= surface);
        self.materials.get(i).filter(|m| (m.first_surface..m.first_surface + m.surface_count).contains(&surface)).map(|_| i)
    }

    /// The lighting a sample starts from: the BSP's default, else the global
    /// one.
    pub fn starting_lighting(&self) -> RenderLighting {
        self.default_lighting.unwrap_or(DEFAULT_OBJECT_LIGHTING)
    }
}

/// `sub_7B9330` (MCC, read), the point-in-triangle test the render surface
/// lookup uses: `p` must lie within 0.01 of the triangle's plane, then inside
/// it in the projection along the normal's dominant axis. `(s, t)` weigh `p1`
/// and `p2`.
pub fn point_in_render_triangle(p: [f32; 3], p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> Option<(f32, f32)> {
    use blam_tags::math::real_math::minus as sub;
    let v = sub(p, p0);
    let e0 = sub(p1, p0);
    let e1 = sub(p2, p0);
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
fn render_surface_from_point_and_leaf(bsp: &Halo1LightingBsp, collision: &BspCollision, point: [f32; 3], leaf: u32, plane: i32) -> Option<RenderSurfaceHit> {
    let Bsp3dNodes::Classic(nodes) = &collision.structure.nodes else { return None };
    let &(first, count) = bsp.leaves.get(leaf as usize)?;
    if first < 0 {
        return None;
    }
    for k in first..first + i32::from(count) {
        let Some(&(surface, node)) = bsp.leaf_surfaces.get(k as usize) else { continue };
        if node == -1 || nodes.get(node as usize).is_none_or(|n| n[0] != plane) {
            continue;
        }
        let Ok(surface) = usize::try_from(surface) else { continue };
        let (Some(tri), Some(mi)) = (bsp.surfaces.get(surface), bsp.material_of_surface(surface)) else { continue };
        let m = &bsp.materials[mi];
        let corner = |i: u16| m.vertices.get(usize::from(i)).map(|v| [v.position.x, v.position.y, v.position.z]);
        let (Some(p0), Some(p1), Some(p2)) = (corner(tri[0]), corner(tri[1]), corner(tri[2])) else { continue };
        if let Some((s, t)) = point_in_render_triangle(point, p0, p1, p2) {
            return Some(RenderSurfaceHit { material: mi, surface, s, t, point });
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
    let v = blam_tags::math::RealVector3d { i: ray[0], j: ray[1], k: ray[2] };
    for _ in 0..256 {
        let at = RealPoint3d { x: p[0], y: p[1], z: p[2] };
        let hit = collision.structure.test_vector(at, v, 1.0, CollisionTestFlags::front_facing())?;
        p = [hit.point.x, hit.point.y, hit.point.z];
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

/// `lights_distant_lighting_at_point` (MCC `0x7FA2E0`, read): `(hit,
/// lighting)`. `flags` bit 0 casts the four sideways rays (elevator
/// machines), bit 2 brightens (`brighter than it should be`). Without a
/// usable sample the lighting is the starting one.
pub fn lights_distant_lighting_at_point(bsp: &Halo1LightingBsp, collision: &BspCollision, flags: u8, point: [f32; 3]) -> (bool, RenderLighting) {
    let start = bsp.starting_lighting();
    let rays: &[[f32; 3]] = if flags & 1 != 0 { &RAY_SIDEWAYS } else { &RAY_DOWN };
    let Some(hit) = rays.iter().find_map(|&ray| structure_test_vector(bsp, collision, point, ray)) else { return (false, start) };
    let m = &bsp.materials[hit.material];
    let (Some(base), Some(page)) = (bsp.base_maps[hit.material].and_then(|i| bsp.textures.get(i)), bsp.lightmap_pages.get(&m.lightmap_bitmap)) else {
        return (false, start);
    };
    let Some(tri) = bsp.surfaces.get(hit.surface) else { return (false, start) };
    let Some(v) = tri.iter().map(|&i| m.vertices.get(usize::from(i))).collect::<Option<Vec<_>>>() else { return (false, start) };
    let (s, t) = (hit.s, hit.t);
    let blend = |a: f32, b: f32, c: f32| (b - a) * s + a + (c - a) * t;
    let blend2 = |f: &dyn Fn(&RenderVertex) -> [f32; 2]| {
        let (a, b, c) = (f(v[0]), f(v[1]), f(v[2]));
        [blend(a[0], b[0], c[0]), blend(a[1], b[1], c[1])]
    };
    let d = base.pixel(blend2(&|x: &RenderVertex| [x.texcoord.x, x.texcoord.y]));
    let l = page.pixel(blend2(&|x: &RenderVertex| [x.lightmap_texcoord.x, x.lightmap_texcoord.y]));
    let normal = |x: &RenderVertex| [x.normal.i, x.normal.j, x.normal.k];
    let (n0, n1, n2) = (normal(v[0]), normal(v[1]), normal(v[2]));
    let mut n = [0, 1, 2].map(|k| blend(n0[k], n1[k], n2[k]));
    normalize3d(&mut n);
    let radiosity = |x: &RenderVertex| {
        let mut r = [x.vert_color.i, x.vert_color.j, x.vert_color.k];
        let len = normalize3d(&mut r);
        (r, len)
    };
    let ((r0, a0), (r1, a1), (r2, a2)) = (radiosity(v[0]), radiosity(v[1]), radiosity(v[2]));
    let mut r = [0, 1, 2].map(|k| blend(r0[k], r1[k], r2[k]));
    let a = blend(a0, a1, a2);
    normalize3d(&mut r);
    (true, build_distant_lights(flags, n, d, r, a, l))
}

fn add_lighting(sum: &mut RenderLighting, x: &RenderLighting) {
    let add3 = |a: &mut [f32; 3], b: [f32; 3]| {
        for (s, v) in a.iter_mut().zip(b) {
            *s += v;
        }
    };
    add3(&mut sum.ambient, x.ambient);
    for (s, v) in sum.reflection_tint.iter_mut().zip(x.reflection_tint) {
        *s += v;
    }
    for (s, v) in sum.distant.iter_mut().zip(x.distant) {
        add3(&mut s.color, v.color);
        add3(&mut s.direction, v.direction);
    }
    add3(&mut sum.shadow_color, x.shadow_color);
    add3(&mut sum.shadow_vector, x.shadow_vector);
}

/// How an object's lighting was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo1LightingSource {
    /// This many of the samples hit lit structure (1 for a centre-only
    /// object).
    Sampled(u8),
    /// No sample hit: the BSP's default.
    BspDefault,
    /// No sample hit and the BSP has no default.
    GlobalDefault,
    /// The object is in no loaded BSP.
    NoBsp,
}

/// What `lights_prepare_for_object_static` needs to know of an object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1LightingSubject {
    /// The bounding sphere.
    pub center: [f32; 3],
    pub radius: f32,
    /// Object flag `0x4000`: units, items and elevator machines take one
    /// sample.
    pub centre_only: bool,
    /// Object flag `0x8000`: elevator machines cast sideways.
    pub elevator: bool,
    /// Object tag flag `brighter than it should be`.
    pub brighter: bool,
    /// The definition is `halo_closeup` (MCC dims it).
    pub halo_closeup: bool,
}

/// `lights_prepare_for_object_static` (MCC `0x7FAEE0`, read).
pub fn lights_prepare_for_object_static(bsp: &Halo1LightingBsp, collision: &BspCollision, o: &Halo1LightingSubject) -> (RenderLighting, Halo1LightingSource) {
    let flags = u8::from(o.elevator) | if o.brighter { 4 } else { 0 };
    let fallback = if bsp.default_lighting.is_some() { Halo1LightingSource::BspDefault } else { Halo1LightingSource::GlobalDefault };
    let (centre_hit, mut out) = lights_distant_lighting_at_point(bsp, collision, flags, o.center);
    if o.centre_only {
        return (out, if centre_hit { Halo1LightingSource::Sampled(1) } else { fallback });
    }
    let mut hits = u8::from(centre_hit);
    if !centre_hit {
        out = RenderLighting { distant_light_count: 2, ..RenderLighting::default() };
    }
    let mut last = out;
    for n in 0..4u8 {
        let dx = if n & 1 != 0 { FRAC_1_SQRT_2 } else { -FRAC_1_SQRT_2 };
        let dy = if n & 2 != 0 { FRAC_1_SQRT_2 } else { -FRAC_1_SQRT_2 };
        let at = [o.radius * dx + o.center[0], o.radius * dy + o.center[1], o.center[2]];
        let (hit, sample) = lights_distant_lighting_at_point(bsp, collision, flags, at);
        last = sample;
        if hit {
            hits += 1;
            add_lighting(&mut out, &sample);
        }
    }
    let source = if hits == 0 { fallback } else { Halo1LightingSource::Sampled(hits) };
    if hits == 0 {
        out = last;
    } else if hits > 1 {
        let k = 1.0 / f32::from(hits);
        let scale = |v: &mut [f32; 3]| *v = v.map(|x| x * k);
        scale(&mut out.ambient);
        out.reflection_tint = out.reflection_tint.map(|x| x * k);
        for d in &mut out.distant {
            scale(&mut d.color);
            scale(&mut d.direction);
            normalize3d(&mut d.direction);
        }
        scale(&mut out.shadow_color);
        scale(&mut out.shadow_vector);
        normalize3d(&mut out.shadow_vector);
    }
    if o.halo_closeup {
        out.distant[0].color = [0.15; 3];
    }
    (out, source)
}

// ---------------------------------------------------------------- objects

/// What the lighting and shadow rules read from an object definition.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo1DefinitionFlags {
    /// Object tag flag `does not cast shadow`.
    pub does_not_cast_shadow: bool,
    /// Object tag flag `cast shadow by default`.
    pub cast_shadow_by_default: bool,
    /// Object tag flag `brighter than it should be`.
    pub brighter: bool,
    /// Machine flag `elevator`.
    pub elevator: bool,
    /// The object struct's `bounding offset` (+8) through the root node at
    /// rest ([`halo1_root_node_point`]), in the placement's frame, and its
    /// `bounding radius` (+4): Halo CE's level load reads no placement
    /// bounds (only Halo 3 on does), and every rule over an object's sphere
    /// (the lighting samples, the shadow matrix, the dynamic lights' reach,
    /// 2-ce §2.2, §3.1, §2.7) takes this one, carried by the placement's
    /// rotation and position.
    pub bounds: Option<(RealPoint3d, f32)>,
}

/// The definition flags of every created object's tag, read once each.
pub fn halo1_definition_flags_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> HashMap<String, Halo1DefinitionFlags> {
    let mut out: HashMap<String, Halo1DefinitionFlags> = HashMap::new();
    for o in &level.objects {
        let Some(def) = level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()) else { continue };
        let key = def.path.to_ascii_lowercase();
        if out.contains_key(&key) {
            continue;
        }
        let flags = halo1_definition_flags_read(p, def, warnings);
        out.insert(key, flags);
    }
    out
}

/// One object definition's flags (an entry of [`halo1_definition_flags_load`]); the default when it
/// will not read (a warning says why).
pub fn halo1_definition_flags_read(p: &BackendTags, def: &TagReference, warnings: &mut Vec<String>) -> Halo1DefinitionFlags {
    read_tag(p, def, warnings).map_or_else(Halo1DefinitionFlags::default, |t| {
        let root = t.root();
        let has = |s: &TagStruct<'_>, field: &str, name: &str| s.read_flag_names(field).unwrap_or_default().iter().any(|(_, n)| fold(n) == fold(name));
        let object = object_struct(root, 0);
        let obj = |name: &str| object.as_ref().is_some_and(|s| has(s, "flags", name));
        Halo1DefinitionFlags {
            does_not_cast_shadow: obj("does not cast shadow"),
            cast_shadow_by_default: obj("cast shadow by default"),
            brighter: obj("brighter than it should be"),
            elevator: def.group == Some(u32::from_be_bytes(*b"mach")) && has(&root, "flags", "elevator"),
            bounds: object.as_ref().and_then(|s| {
                let radius = s.read_real("bounding radius")?;
                Some((halo1_root_node_point(p, s, s.read_point3d("bounding offset"), warnings), radius))
            }),
        }
    })
}

/// Where `point`, given in an object's root node, sits in the frame of the
/// object's placement, the model at rest: `object_compute_node_matrices`
/// (MCC tag_test `0x800F70`, read; HCEX `0x836EFE58`) builds node 0's matrix
/// as the object's position and axes × a translation by minus the `physics`
/// tag's `center of mass` (when the object has one) × a translation by the
/// `origin offset` × node 0's orientation, and puts the object's bounding
/// centre (MCC object +92) at that matrix × `bounding offset`. With no
/// animation set the orientation is the model's (`model_get_node_orientations`,
/// MCC `0x7DBC70`, read: each node's `default translation`, `default
/// rotation`, scale 1); the matrix's axes come from the quaternion as
/// `matrix4x3_from_orientation` (MCC `0x7B28A0`, read) lays them out. A
/// model or physics tag that will not read counts as identity / zero.
pub fn halo1_root_node_point(p: &BackendTags, object: &TagStruct<'_>, point: RealPoint3d, warnings: &mut Vec<String>) -> RealPoint3d {
    let origin = object.read_point3d("origin offset");
    let com = tag_ref_field(object, "physics")
        .and_then(|r| read_tag(p, &r, warnings))
        .map_or(RealPoint3d::default(), |t| t.root().read_point3d("center of mass"));
    // The object's `model` names a `gbxmodel` (some references keep the
    // older `model` group tag; MCC's tags are all `gbxmodel`).
    let root_node = tag_ref_field(object, "model")
        .and_then(|r| read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"mod2")), path: r.path }, warnings))
        .and_then(|t| {
            let nodes = t.root().field("nodes")?.as_block()?;
            let node = nodes.element(0)?;
            Some((node.read_point3d("default translation"), node.read_quat("default rotation")))
        });
    let (translation, q) = root_node.unwrap_or_default();
    let rotated = orientation_rotate([q.i, q.j, q.k, q.w], [point.x, point.y, point.z]);
    let at = |k: usize, o: f32, c: f32, t: f32| o - c + t + rotated[k];
    RealPoint3d {
        x: at(0, origin.x, com.x, translation.x),
        y: at(1, origin.y, com.y, translation.y),
        z: at(2, origin.z, com.z, translation.z),
    }
}

/// `v` through the rotation `matrix4x3_from_orientation` (MCC `0x7B28A0`,
/// read) makes of the quaternion `(i, j, k, w)`: normalised by `2 / |q|²`
/// (a zero quaternion gives the identity), forward `(1 − 2(j² + k²),
/// 2(ij − wk), 2(ik + wj))`, left `(2(ij + wk), 1 − 2(k² + i²), 2(jk − wi))`,
/// up `(2(ik − wj), 2(jk + wi), 1 − 2(i² + j²))`, and `v` lands at
/// `forward·v.x + left·v.y + up·v.z` (`matrix4x3_transform_point` MCC
/// `0x7B3020`, read).
pub fn orientation_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [i, j, k, w] = q;
    let norm = i * i + j * j + k * k + w * w;
    let s = if norm != 0.0 { 2.0 / norm } else { 0.0 };
    let forward = [1.0 - s * (j * j + k * k), s * (i * j - w * k), s * (i * k + w * j)];
    let left = [s * (i * j + w * k), 1.0 - s * (k * k + i * i), s * (j * k - w * i)];
    let up = [s * (i * k - w * j), s * (j * k + w * i), 1.0 - s * (i * i + j * j)];
    std::array::from_fn(|n| forward[n] * v[0] + left[n] * v[1] + up[n] * v[2])
}

/// Whether an object of type `kind` takes one sample (object flag `0x4000`:
/// `unit_new`, `item_new`, and `machine_new` for elevators; 2-ce §2.2).
pub fn halo1_centre_only(kind: ObjectType, f: &Halo1DefinitionFlags) -> bool {
    matches!(kind, ObjectType::Biped | ObjectType::Vehicle | ObjectType::Weapon | ObjectType::Equipment) || (kind == ObjectType::Machine && f.elevator)
}

/// Whether a placed object may cast a shadow (object flag `0x40000` clear,
/// 2-ce §3.1): the tag's `does not cast shadow` sets it, as do scenery, sound
/// scenery, devices and placed equipment; `cast shadow by default` clears it
/// again (MCC). Whether a frame draws it also needs its size on screen and
/// the shadow colour ([`halo1_shadow_fade`]).
pub fn halo1_casts_shadow(kind: ObjectType, f: &Halo1DefinitionFlags) -> bool {
    let set = f.does_not_cast_shadow
        || matches!(
            kind,
            ObjectType::Scenery | ObjectType::SoundScenery | ObjectType::Machine | ObjectType::Control | ObjectType::LightFixture | ObjectType::Equipment
        );
    !set || f.cast_shadow_by_default
}

/// The shadow's strength (2-ce §3.1): `clamp01((lod_pixels − 30)/15) ×
/// clamp01((1 − rgb_brightness_halo1(shadow colour) − 0.19)/0.11)`; 0 means none.
pub fn halo1_shadow_fade(lod_pixels: f32, shadow_color: [f32; 3]) -> f32 {
    let darkness = 1.0 - rgb_brightness_halo1(shadow_color);
    if lod_pixels <= 30.0 || darkness <= 0.19 {
        return 0.0;
    }
    saturate((lod_pixels - 30.0) / 15.0) * saturate((darkness - 0.19) / 0.11)
}

/// One created object's lighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1ObjectLight {
    pub lighting: RenderLighting,
    pub source: Halo1LightingSource,
    /// [`halo1_casts_shadow`].
    pub casts_shadow: bool,
    /// [`halo1_object_sphere`]: the centre and radius every per-object rule
    /// reads.
    pub sphere: ([f32; 3], f32),
}

/// Every created object's lighting, in [`Level::objects`] order, from the
/// first loaded BSP the object belongs to (Halo CE draws one BSP).
pub fn halo1_object_lighting(level: &Level, bsps: &[&Halo1LightingBsp], flags: &HashMap<String, Halo1DefinitionFlags>) -> Vec<Halo1ObjectLight> {
    level.objects.iter().map(|o| halo1_object_light(level, bsps, flags, o)).collect()
}

/// One created object's lighting (an entry of [`halo1_object_lighting`]).
pub fn halo1_object_light(level: &Level, bsps: &[&Halo1LightingBsp], flags: &HashMap<String, Halo1DefinitionFlags>, o: &CreatedObject) -> Halo1ObjectLight {
    match level.scenario.placements.get(o.placement as usize) {
        Some(placement) => halo1_object_light_at(level, bsps, flags, placement, o),
        None => Halo1ObjectLight { lighting: DEFAULT_OBJECT_LIGHTING, source: Halo1LightingSource::NoBsp, casts_shadow: false, sphere: ([0.0; 3], 0.0) },
    }
}

/// The lighting of the object `o` creates from `placement` (an editor's copy of the placement, or
/// the level's own: [`halo1_object_light`]); only `o.bsps` is read of `o`.
pub fn halo1_object_light_at(level: &Level, bsps: &[&Halo1LightingBsp], flags: &HashMap<String, Halo1DefinitionFlags>, placement: &Placement, o: &CreatedObject) -> Halo1ObjectLight {
    let f = placement.definition.as_ref().and_then(|d| flags.get(&d.path.to_ascii_lowercase())).copied().unwrap_or_default();
    let casts_shadow = halo1_casts_shadow(placement.kind, &f);
    let sphere = halo1_object_sphere(placement, &f);
    let found = bsps.iter().find(|b| o.bsps.contains(b.bsp)).and_then(|b| level.collision.bsp(b.bsp).map(|c| (b, c)));
    let Some((bsp, collision)) = found else {
        return Halo1ObjectLight { lighting: DEFAULT_OBJECT_LIGHTING, source: Halo1LightingSource::NoBsp, casts_shadow, sphere };
    };
    let subject = Halo1LightingSubject {
        center: sphere.0,
        radius: sphere.1,
        centre_only: halo1_centre_only(placement.kind, &f),
        elevator: placement.kind == ObjectType::Machine && f.elevator,
        brighter: f.brighter,
        halo_closeup: placement.definition.as_ref().is_some_and(|d| d.path.eq_ignore_ascii_case(HALO_CLOSEUP)),
    };
    let (lighting, source) = lights_prepare_for_object_static(bsp, collision, &subject);
    Halo1ObjectLight { lighting, source, casts_shadow, sphere }
}

/// A placed object's bounding sphere `(centre, radius)`: the definition's
/// `bounding offset` through the root node ([`Halo1DefinitionFlags::bounds`])
/// carried by the placement's rotation and position, its `bounding radius`
/// (a Halo CE placement has no scale, so it reads 1). [`Placement::bounds`]
/// is not read: for Halo CE it holds the raw definition offset the BSP
/// membership test uses (`halo1_bsps`), not the object's centre. A
/// definition with no object struct gives the origin and radius 0.
pub fn halo1_object_sphere(placement: &Placement, f: &Halo1DefinitionFlags) -> ([f32; 3], f32) {
    let (c, r) = bounding_sphere(placement.position, placement.rotation, placement.scale_or_one(), f.bounds);
    ([c.x, c.y, c.z], r)
}

/// What `light_particle` (MCC tag_test `0x7F9BE0`, read; called by
/// `particle_new` `0x52BE40` and by `particle_system_new` `0x529D90`)
/// finds for a particle at `point`: `(light, diffuse)`, each starting as
/// `global_real_rgb_grey` (0.5, `0xA4782C`). A cast 10 units straight down
/// (`0xB2850C`: 0, 0, −10) through [`structure_test_vector`] onto a lit
/// `shader_environment` with a base map gives the lightmap's colour there
/// plus 0.1 a channel, held to 1 (`sample_lightmap`), and the base map's
/// (`sample_diffuse_texture`, lod 0.3). The game returns before either
/// sample when the hit surface's shader has no base map.
pub fn light_particle(bsp: &Halo1LightingBsp, collision: &BspCollision, point: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    const GREY: [f32; 3] = [0.5; 3];
    let Some(hit) = structure_test_vector(bsp, collision, point, [0.0, 0.0, -10.0]) else { return (GREY, GREY) };
    let m = &bsp.materials[hit.material];
    let Some(base) = bsp.base_maps[hit.material].and_then(|i| bsp.textures.get(i)) else { return (GREY, GREY) };
    let Some(tri) = bsp.surfaces.get(hit.surface) else { return (GREY, GREY) };
    let Some(v) = tri.iter().map(|&i| m.vertices.get(usize::from(i))).collect::<Option<Vec<_>>>() else { return (GREY, GREY) };
    let (s, t) = (hit.s, hit.t);
    let blend = |a: f32, b: f32, c: f32| (b - a) * s + a + (c - a) * t;
    let blend2 = |f: &dyn Fn(&RenderVertex) -> [f32; 2]| {
        let (a, b, c) = (f(v[0]), f(v[1]), f(v[2]));
        [blend(a[0], b[0], c[0]), blend(a[1], b[1], c[1])]
    };
    let light = bsp
        .lightmap_pages
        .get(&m.lightmap_bitmap)
        .map_or(GREY, |page| page.pixel(blend2(&|x: &RenderVertex| [x.lightmap_texcoord.x, x.lightmap_texcoord.y])).map(|c| (c + 0.1).min(1.0)));
    let diffuse = base.pixel(blend2(&|x: &RenderVertex| [x.texcoord.x, x.texcoord.y]));
    (light, diffuse)
}

/// A Halo CE level's object-lighting context (`Send`): each placed
/// definition's flags, read once (a definition an edit brings in is read
/// on demand). [`Self::sample`] is the engine's own per-object rule, so it
/// equals the assembly's `object_lights[index]` for the level it built.
pub struct CeObjectLighting {
    flags: HashMap<String, Halo1DefinitionFlags>,
    pub warnings: Vec<String>,
}

impl CeObjectLighting {
    /// The flags of every created object's definition in `level`.
    pub fn new(level: &Level, provider: &BackendTags) -> Self {
        let mut warnings = Vec::new();
        let flags = halo1_definition_flags_load(provider, level, &mut warnings);
        Self { flags, warnings }
    }

    /// The lighting of the object `object` creates from `placement`
    /// (`halo1_object_light_at`, as `halo1_object_lighting` runs it over the
    /// assembly's BSP samplers): its record from the first loaded BSP it
    /// belongs to. For the level's own (`level.scenario.placements[o.placement]`,
    /// `level.objects[i]`) it is the assembly's `object_lights[i]`.
    pub fn sample(&mut self, level: &Level, assembly: &crate::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly, provider: &BackendTags, placement: &Placement, object: &CreatedObject) -> Halo1ObjectLight {
        if let Some(definition) = placement.definition.as_ref() {
            let key = definition.path.to_ascii_lowercase();
            if !self.flags.contains_key(&key) {
                let read = halo1_definition_flags_read(provider, definition, &mut self.warnings);
                self.flags.insert(key, read);
            }
        }
        let samplers: Vec<&Halo1LightingBsp> = assembly.bsps.iter().map(|b| &b.lighting).collect();
        halo1_object_light_at(level, &samplers, &self.flags, placement, object)
    }

    /// [`Self::sample`] for the level's own object `index`; `None` past the
    /// level's objects or for an object whose placement is missing.
    #[cfg(any(test, feature = "test-support"))]
    pub fn sample_level_object(&mut self, level: &Level, assembly: &crate::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly, provider: &BackendTags, index: usize) -> Option<Halo1ObjectLight> {
        let object = level.objects.get(index)?;
        let placement = level.scenario.placements.get(object.placement as usize)?;
        Some(self.sample(level, assembly, provider, placement, object))
    }
}

/// Whether an object may cast a shadow by its object flags, as `render_object`
/// (MCC `0x82FDE0`) tests them before its size and darkness: `0x40000` clear
/// (`casts_shadow`, `halo1_casts_shadow`), and not hidden (flag bit 0,
/// which `object_set_visibility`, X360 `HCEX_Release` `0x836EF1F0`, sets
/// while the object is not visible; `object_new` hides an object whose
/// definition has no model) unless it has a parent (object + 212 in MCC
/// is not NONE). Not ported: the first-person player unit's skip.
pub fn object_may_cast_shadow(casts_shadow: bool, hidden: bool, has_parent: bool) -> bool {
    casts_shadow && (!hidden || has_parent)
}

/// Whether a caster may ever cast: its shadow colour is dark enough
/// (`1 − brightness > 0.19`).
pub fn dark_enough(shadow_color: [f32; 3]) -> bool {
    1.0 - rgb_brightness_halo1(shadow_color) > 0.19
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bright lighting under an object never casts; a dark one does.
    /// `render_object`'s flag gate: a hidden object with no parent casts
    /// nothing; the control, the same object attached to a parent, or
    /// shown, casts; flag `0x40000` stops either.
    #[test]
    fn a_hidden_object_without_a_parent_casts_no_shadow() {
        assert!(!object_may_cast_shadow(true, true, false), "hidden, no parent");
        assert!(object_may_cast_shadow(true, true, true), "control: hidden with a parent casts");
        assert!(object_may_cast_shadow(true, false, false), "control: shown casts");
        assert!(!object_may_cast_shadow(false, false, true), "flag 0x40000 set");
    }

    #[test]
    fn only_dark_shadow_colours_cast() {
        assert!(!dark_enough([1.0; 3]));
        assert!(!dark_enough([0.85; 3]));
        assert!(dark_enough([0.5; 3]));
    }

    /// The cryotube's root node, `(−0.707107, 0, 0, 0.707107)`, carries its
    /// `bounding offset` (−0.1, 0.45, 0) to (−0.1, 0, 0.45): up, as the
    /// game's `matrix4x3_from_orientation` lays the axes out. Control: the
    /// textbook rotation by the same quaternion sends it down, and the zero
    /// quaternion is the identity.
    #[test]
    fn a_root_node_rotation_carries_the_offset_as_the_game_does() {
        let q = [-std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2];
        let v = orientation_rotate(q, [-0.1, 0.45, 0.0]);
        assert!((v[0] + 0.1).abs() < 1e-5 && v[1].abs() < 1e-5 && (v[2] - 0.45).abs() < 1e-5, "{v:?}");
        let conjugate = orientation_rotate([std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2], [-0.1, 0.45, 0.0]);
        assert!((conjugate[2] + 0.45).abs() < 1e-5, "the other handedness goes down: {conjugate:?}");
        assert_eq!(orientation_rotate([0.0; 4], [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn brighten_follows_its_three_cases() {
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        // Scaled by 1 + f inside the band.
        assert!(near(brighten([0.5, 0.25, 0.0], 0.2), [0.6, 0.3, 0.0]));
        // Capped at 1.
        assert!(near(brighten([0.9, 0.45, 0.0], 0.2), [1.0, 0.5, 0.0]));
        // Lifted to f.
        assert!(near(brighten([0.1, 0.05, 0.0], 0.2), [0.2, 0.1, 0.0]));
        assert_eq!(brighten([0.0; 3], 0.2), [0.0; 3]);
    }

    #[test]
    fn a_white_lightmap_gives_a_faint_shadow_and_a_dark_one_a_strong_one() {
        let up = [0.0, 0.0, 1.0];
        let lit = build_distant_lights(0, up, [0.5; 3], [0.0, 0.0, 1.0], 1.0, [1.0; 3]);
        assert!(lit.ambient.iter().all(|&c| (c - 0.43).abs() < 1e-6));
        // The key light travels down into the surface.
        assert_eq!(lit.distant[0].direction, [-0.0, -0.0, -1.0]);
        assert_eq!(lit.shadow_color, [0.03; 3]);
        let dark = build_distant_lights(0, up, [0.5; 3], [0.0, 0.0, 1.0], 1.0, [0.0; 3]);
        assert_eq!(dark.shadow_color, [1.0; 3]);
        // A grazing radiosity direction is held at 45 degrees.
        let grazing = build_distant_lights(0, up, [0.5; 3], [1.0, 0.0, 0.0], 1.0, [1.0; 3]);
        assert!((grazing.shadow_vector[0] + 0.707).abs() < 1e-6 && grazing.shadow_vector[2] == -0.707);
        // The disagreeing case: an inaccurate direction (a = 0) lightens the
        // shadow by 0.5.
        let vague = build_distant_lights(0, up, [0.5; 3], [0.0, 0.0, 1.0], 0.0, [0.5; 3]);
        assert!((vague.shadow_color[0] - 0.85).abs() < 1e-6);
    }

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
        // 2×2: red, green / blue, white.
        let t = MipTexels { width: 2, height: 2, rgba: vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255] };
        assert_eq!(t.pixel([0.25, 0.25]), [1.0, 0.0, 0.0]);
        // int(2 × 0.9 − 0.5) = 1.
        assert_eq!(t.pixel([0.9, 0.25]), [0.0, 1.0, 0.0]);
        assert_eq!(t.pixel([0.9, 0.9]), [1.0, 1.0, 1.0]);
        // int(2 × 1.6 − 0.5) = 2, wrapped to 0.
        assert_eq!(t.pixel([1.6, 0.25]), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn only_units_and_weapons_cast_in_a_level() {
        let none = Halo1DefinitionFlags::default();
        assert!(halo1_casts_shadow(ObjectType::Biped, &none));
        assert!(halo1_casts_shadow(ObjectType::Weapon, &none));
        assert!(!halo1_casts_shadow(ObjectType::Scenery, &none));
        assert!(!halo1_casts_shadow(ObjectType::Equipment, &none));
        let by_default = Halo1DefinitionFlags { cast_shadow_by_default: true, ..none };
        assert!(halo1_casts_shadow(ObjectType::Scenery, &by_default));
        let never = Halo1DefinitionFlags { does_not_cast_shadow: true, ..none };
        assert!(!halo1_casts_shadow(ObjectType::Vehicle, &never));
        assert_eq!(halo1_shadow_fade(100.0, [1.0; 3]), 0.0);
        assert_eq!(halo1_shadow_fade(100.0, [0.0; 3]), 1.0);
    }
}
