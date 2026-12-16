//! The CPU lightmap sampler (Ares `geometry/geometry_sampling.cpp`, MCC
//! `halo3.dll` `c_geometry_sampler`). Package E-G.
//!
//! A ray onto the level's structure finds a collision surface. The sbsp's
//! `structure surface to triangle mapping` names that surface's render
//! triangles; the one holding the hit gives the lightmap UV, and one lightmap
//! texel (no filtering) decodes into four SH terms and a dominant light,
//! rebuilt into nine. A bounce lobe from the hit material's albedo is added.
//! Objects light from it (2-h3 §2.2) and so does the tools' decorator bake
//! (§5.3).
//!
//! Every rule cites the function it ports: Ares and G (`halo3.dll`)
//! addresses from 2-h3 §2.1–2.3.
//!
//! # What is not modelled
//!
//! - Objects are not in the level's collision, so a ray never hits a
//!   scenery, machine or giant (`_collision_test_objects_*`, Ares `:466`):
//!   such rays go on to the structure behind.
//! - Instances flagged `render only` are left out of the level's collision
//!   (E-C), where the sampler's flags include render-only BSPs.
//! - Albedo textures are sampled without their texture transforms
//!   `[inferred]`.

// SH terms are indexed by channel and term, as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use blam_tags::bitmap::decode::decode_to_rgba8;
use blam_tags::bitmap::{Bitmap, BitmapFormat, P8Palette, subresource_offset};
use blam_tags::game::GameId;
use blam_tags::math::{RealMatrix4x3, RealPoint2d, RealPoint3d, RealVector3d};
use blam_tags::render_method::{ParameterSource, RenderMethod, RenderMethodDefinition, RenderMethodOption, ResolvedRenderMethod, ResolvedValue};
use blam_tags::{TagFile, TagStruct};

use crate::geometry::geometry_definitions::{GeometrySource, LevelMesh};
use blam_tags::math::half_to_f32;
use crate::geometry::lightprobe_definitions::{HalfSh9Probe, Sh9Rgb, StoredProbe};
use crate::physics::collision_bsp::{CollisionLayout, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::to_local;
use crate::physics::collisions::LevelHit;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_lightmap::{AirProbe, LightmapBsp, LightmapKind, LightmapRecordKind, PerVertexBlock, PerVertexEncoding};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::structures::{LightmappingPolicy, tag_ref_field};
use crate::tag_files::{BackendTags, TagRef};

// ---------------------------------------------------------------- lighting state

/// One lighting state: nine SH terms a channel, world space, and the dominant
/// light (`s_geometry_sample`'s probe, dominant direction, intensity and
/// contrast). Nothing is subtracted on the CPU: the SH keeps the dominant
/// light, the shader splits it (2-h3 §2.3).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sh9Light {
    pub sh: Sh9Rgb,
    pub dominant_direction: [f32; 3],
    pub dominant_intensity: [f32; 3],
    pub contrast: f32,
}

/// `c_geometry_sampler::m_default_lightprobe_sample`'s nine terms a channel
/// (Ares `geometry_sampling.cpp:220`, G `0x18116FE10`).
pub const DEFAULT_LIGHTPROBE: [[f32; 9]; 3] = [
    [1.89376, -1.44314, 0.19557, 0.51599, -0.30808, -0.04173, -0.46665, 0.29195, 0.10501],
    [2.13512, -1.79217, 0.15439, 0.51479, -0.27409, 0.07048, -0.62705, 0.25751, -0.01816],
    [2.25851, -2.07371, 0.05633, 0.44103, -0.19508, 0.23114, -0.7642, 0.18839, -0.22193],
];

/// The bounce lobe's scale (`g_bounce_light_scale`, Ares `:249`; 1.5 ✓ G).
pub const BOUNCE_LIGHT_SCALE: f32 = 1.5;

impl Sh9Light {
    /// The default sample: the default probe, dominant direction straight
    /// down with **zero** intensity, contrast 0 (`m_default_lightprobe_sample`;
    /// G `0x1802779B0`).
    pub fn default_sample() -> Sh9Light {
        Sh9Light { sh: Sh9Rgb(DEFAULT_LIGHTPROBE), dominant_direction: [0.0, 0.0, -1.0], dominant_intensity: [0.0; 3], contrast: 0.0 }
    }

    /// A stored probe as a sample: its own dominant direction and intensity,
    /// contrast 10 (`convert_probe_to_lighting_sample`, Ares
    /// `object_lights.cpp`, `0x1808A40B0`).
    pub fn from_half_probe(p: &HalfSh9Probe) -> Sh9Light {
        Sh9Light { sh: p.sh9(), dominant_direction: p.dominant_direction(), dominant_intensity: p.dominant_intensity(), contrast: 10.0 }
    }

    /// A stored probe of any family as a sample; `None` for the families
    /// without the Halo 3 probe layout.
    pub fn from_stored_probe(p: &StoredProbe) -> Option<Sh9Light> {
        match p {
            StoredProbe::Halo3(h) => Some(Sh9Light::from_half_probe(h)),
            _ => None,
        }
    }

    /// A nine-term probe with the dominant light derived from it
    /// (`calculate_dominant_light_from_lightprobe`, Ares `:1220`, G
    /// `0x18022B560` ✓).
    pub fn from_sh(sh: Sh9Rgb) -> Sh9Light {
        let (dominant_direction, dominant_intensity, contrast) = calculate_dominant_light_from_lightprobe(&sh);
        Sh9Light { sh, dominant_direction, dominant_intensity, contrast }
    }

    /// The luminance of term 0.
    pub fn luminance0(&self) -> f32 {
        luminance([self.sh.0[0][0], self.sh.0[1][0], self.sh.0[2][0]])
    }
}

/// `0.212656 R + 0.715158 G + 0.0721856 B`.
pub fn luminance(c: [f32; 3]) -> f32 {
    0.212656 * c[0] + 0.715158 * c[1] + 0.0721856 * c[2]
}

// ---------------------------------------------------------------- SH math

pub(crate) fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 { [v[0] / len, v[1] / len, v[2] / len] } else { v }
}

pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// A quaternion's forward, left and up, normalized by its squared length as
/// the engine's `matrix3x3_rotation_from_quaternion` does (Ares
/// `math/matrix_math.cpp:328`, `0x1802C64C0`).
pub fn quaternion_basis(q: blam_tags::math::RealQuaternion) -> [[f32; 3]; 3] {
    let n = q.i * q.i + q.j * q.j + q.k * q.k + q.w * q.w;
    let s = if n > 0.0001 { 2.0 / n } else { 0.0 };
    let (xs, ys, zs) = (q.i * s, q.j * s, q.k * s);
    let (wx, wy, wz) = (q.w * xs, q.w * ys, q.w * zs);
    let (xx, xy, xz) = (q.i * xs, q.i * ys, q.i * zs);
    let (yy, yz, zz) = (q.j * ys, q.j * zs, q.k * zs);
    [[1.0 - (yy + zz), xy + wz, xz - wy], [xy - wz, 1.0 - (xx + zz), yz + wx], [xz + wy, yz - wx, 1.0 - (xx + yy)]]
}

/// The order-3 basis at a direction (`sh_eval_direction`, Ares
/// `math/spherical_harmonics.cpp:22`).
pub fn sh_eval_direction(d: [f32; 3]) -> [f32; 9] {
    let (x, y, z) = (d[0], d[1], d[2]);
    let t2 = 1.0 / std::f32::consts::PI.sqrt();
    let t5 = 3f32.sqrt() * t2;
    let t13 = 15f32.sqrt() * t2;
    [
        t2 / 2.0,
        -t5 * y / 2.0,
        t5 * z / 2.0,
        -t5 * x / 2.0,
        t13 * (y * x) / 2.0,
        -t13 * y * z / 2.0,
        5f32.sqrt() * (3.0 * z * z - 1.0) * t2 / 4.0,
        -t13 * (x * z) / 2.0,
        15f32.sqrt() * (x * x - y * y) * t2 / 4.0,
    ]
}

/// Irradiance along a normal from nine terms (`ravi_order_3`, Ares
/// `math/spherical_harmonics.cpp:859`).
pub fn ravi_order_3(n: [f32; 3], c: &[f32; 9]) -> f32 {
    let (x, y, z) = (n[0], n[1], n[2]);
    let quadratic = x * y * c[4] - y * z * c[5] - x * z * c[7];
    let linear = -x * c[3] - y * c[1] + z * c[2];
    0.282095 * c[0] + 0.32573527 * linear + 0.2731369 * quadratic + 0.078847975 * ((3.0 * z * z - 1.0) * c[6]) + 0.13656846 * ((x * x - y * y) * c[8])
}

/// A directional light of colour `rgb` from `d` as nine terms a channel:
/// `(π / 1.0625) · rgb · Y(d)` (`sh_eval_directional_light`, Ares
/// `spherical_harmonics.cpp:500`; `cos_wt_int(3) = 1.0625`, and the engine's
/// π is the float one ulp above `f32::consts::PI`).
pub fn sh_eval_directional_light(d: [f32; 3], rgb: [f32; 3]) -> Sh9Rgb {
    let basis = sh_eval_direction(d);
    let fnorm = f32::from_bits(0x4049_0FDC) / 1.0625;
    let mut out = [[0.0f32; 9]; 3];
    for (channel, &c) in out.iter_mut().zip(&rgb) {
        for (o, b) in channel.iter_mut().zip(&basis) {
            *o = b * (fnorm * c);
        }
    }
    Sh9Rgb(out)
}

/// The luminance-weighted linear terms as a direction
/// (`find_dominant_light_direction`, Ares `:1137`, G `0x18022AAD8` ✓).
pub fn find_dominant_light_direction(sh: &Sh9Rgb) -> [f32; 3] {
    let [r, g, b] = &sh.0;
    let l = |i: usize| 0.212656 * r[i] + 0.715158 * g[i] + 0.0721856 * b[i];
    normalize3([-l(3), -l(1), l(2)])
}

/// `10 · (1 − Σ(I_g·Y_i − g_i)² / Σ 2g_i²)⁴`, 10 when the denominator is at
/// most 1e-4: the contrast both dominant-light builders end with.
fn contrast_of(intensity_green: f32, eval: &[f32; 9], green: &[f32; 9]) -> f32 {
    let mut error_sq = 0.0f32;
    let mut error_max = 0.0f32;
    for (y, g) in eval.iter().zip(green) {
        let diff = intensity_green * y - g;
        error_sq += diff * diff;
        error_max += g * g * 2.0;
    }
    if error_max > 0.0001 {
        let a = 1.0 - error_sq / error_max;
        a * a * a * a * 10.0
    } else {
        10.0
    }
}

/// The dominant direction, intensity and contrast of a nine-term probe
/// (`calculate_dominant_light_from_lightprobe`, Ares `:1220`, G
/// `0x18022B560` ✓).
pub fn calculate_dominant_light_from_lightprobe(sh: &Sh9Rgb) -> ([f32; 3], [f32; 3], f32) {
    let dir = find_dominant_light_direction(sh);
    let eval = sh_eval_direction(dir);
    let denominator = eval.iter().map(|y| y * y).sum::<f32>().max(0.0001);
    let mut intensity = [0.0f32; 3];
    for (out, channel) in intensity.iter_mut().zip(&sh.0) {
        *out = eval.iter().zip(channel).map(|(y, c)| y * c).sum::<f32>().max(0.0) / denominator;
    }
    let contrast = contrast_of(intensity[1], &eval, &sh.0[1]);
    (dir, intensity, contrast)
}

/// Terms 4..8 rebuilt from the dominant light, `I_c · Y_4..8(d)` with `d`
/// from the linear terms; returns `d` and the contrast
/// (`reconstruct_quadratic_lightprobe_from_linear_and_intensity`, Ares
/// `:1160`, G `0x18022B3EC` ✓).
pub fn reconstruct_quadratic_lightprobe_from_linear_and_intensity(sh: &mut Sh9Rgb, intensity: [f32; 3]) -> ([f32; 3], f32) {
    let dir = find_dominant_light_direction(sh);
    let eval = sh_eval_direction(dir);
    for (channel, &i) in sh.0.iter_mut().zip(&intensity) {
        for t in 4..9 {
            channel[t] = eval[t] * i;
        }
    }
    let contrast = contrast_of(intensity[1], &eval, &sh.0[1]);
    (dir, contrast)
}

// ---------------------------------------------------------------- texels

/// One image's top level, every layer, kept as stored (compressed), with a
/// texel fetch that decodes only the block it needs: a level's lightmaps and
/// albedo maps stay at their file size.
#[derive(Debug, Clone)]
pub struct StoredTexels {
    pub format: BitmapFormat,
    pub width: u32,
    pub height: u32,
    /// Layers of an array, slices of a volume, else 1.
    pub layers: u32,
    /// Level 0 of each layer, one after another.
    bytes: Vec<u8>,
    layer_bytes: usize,
    palette: P8Palette,
}

impl StoredTexels {
    /// Image `image` of a bitmap tag; `None` when it has no such image or its
    /// pixels can't be read.
    pub fn from_tag(tag: &TagFile, image: usize) -> Option<StoredTexels> {
        let bitmap = Bitmap::new(tag).ok()?;
        let palette = bitmap.p8_palette();
        let img = bitmap.image(image)?;
        let format = img.format().ok()?;
        format.block_dims_and_size()?;
        let (width, height) = (img.width(), img.height());
        let levels = img.mipmap_levels();
        let pixels = img.pixel_bytes().ok()?;
        let layer_bytes = format.level_bytes(width, height) as usize;
        let (layers, offsets): (u32, Vec<usize>) = if img.is_volume() {
            // A volume's top level holds its slices one after another.
            let d = img.depth();
            (d, (0..d).map(|s| s as usize * layer_bytes).collect())
        } else {
            let n = img.layer_count();
            let order = img.subresource_order();
            (n, (0..n).map(|l| subresource_offset(format, width, height, levels, n, order, l, 0) as usize).collect())
        };
        let mut bytes = Vec::with_capacity(layer_bytes * offsets.len());
        for o in offsets {
            bytes.extend_from_slice(pixels.get(o..o + layer_bytes)?);
        }
        Some(StoredTexels { format, width, height, layers, bytes, layer_bytes, palette })
    }

    /// Texel `(x, y)` of `layer`, RGBA in `[0, 1]`.
    pub fn texel(&self, layer: u32, x: u32, y: u32) -> Option<[f32; 4]> {
        Some(self.texel_rgba8(layer, x, y, self.format)?.map(|v| f32::from(v) / 255.0))
    }

    /// Texel `(x, y)` of `layer` as a shader reads a signed texture, each
    /// channel in `[-1, 1]`.
    ///
    /// - BC5 (`dxn`, either variant) decodes as BC5_SNORM: the endpoints are
    ///   signed bytes and the block interpolates between them in signed
    ///   space, as a GPU sampling a `DXGI_FORMAT_BC5_SNORM` view does (Halo
    ///   4's MCC upload makes `dxn` BC5_SNORM, `halo4_tag_test`
    ///   `0x1408D93B0`). A remap after an unsigned decode would differ: the
    ///   unsigned block interpolates across the sign wrap.
    /// - The other signed formats (`v8u8`, `q8w8v8u8`) read their bytes as
    ///   two's complement.
    /// - Signed bytes map as D3D's SNORM: `v / 127`, `-128` clamped to `-1`.
    ///   Only red and green carry data for the two-channel formats (blue is
    ///   the decoder's rebuilt normal z, alpha 1).
    /// - Unsigned formats read `2·v − 1`.
    pub fn texel_signed(&self, layer: u32, x: u32, y: u32) -> Option<[f32; 4]> {
        let decode = match self.format {
            BitmapFormat::Dxn | BitmapFormat::DxnSnorm => BitmapFormat::DxnSnorm,
            BitmapFormat::V8u8 | BitmapFormat::Q8w8v8u8 => self.format,
            _ => return Some(self.texel(layer, x, y)?.map(|v| v * 2.0 - 1.0)),
        };
        // The decoder stores a signed byte `s` as `s + 128`.
        let snorm = |b: u8| ((f32::from(b) - 128.0) / 127.0).max(-1.0);
        Some(self.texel_rgba8(layer, x, y, decode)?.map(snorm))
    }

    /// The one texel under `uv` as [`Self::texel_signed`] reads it,
    /// point sampled as [`Self::texel_at`].
    pub fn texel_at_signed(&self, layer: u32, uv: [f32; 2], wrap: bool) -> Option<[f32; 4]> {
        let (x, y) = self.texel_coordinates(uv, wrap)?;
        self.texel_signed(layer, x, y)
    }

    /// Texel `(x, y)` of `layer` decoded as `format` (the stored format or
    /// its signed twin, which share the block layout), RGBA8.
    fn texel_rgba8(&self, layer: u32, x: u32, y: u32, format: BitmapFormat) -> Option<[u8; 4]> {
        if layer >= self.layers || x >= self.width || y >= self.height {
            return None;
        }
        let (bw, bh, bb) = self.format.block_dims_and_size()?;
        let blocks_x = self.width.div_ceil(bw) as usize;
        let block = (y / bh) as usize * blocks_x + (x / bw) as usize;
        let start = layer as usize * self.layer_bytes + block * bb as usize;
        let raw = self.bytes.get(start..start + bb as usize)?;
        let rgba = decode_to_rgba8(format, bw, bh, raw, self.palette).ok()?;
        let at = (((y % bh) * bw + (x % bw)) * 4) as usize;
        let p = rgba.get(at..at + 4)?;
        Some([p[0], p[1], p[2], p[3]])
    }

    /// The texel whose square holds `uv` (see [`Self::texel_at`]).
    fn texel_coordinates(&self, uv: [f32; 2], wrap: bool) -> Option<(u32, u32)> {
        if self.width == 0 || self.height == 0 || !uv[0].is_finite() || !uv[1].is_finite() {
            return None;
        }
        let pick = |c: f32, n: u32| -> u32 {
            let i = (c * n as f32).floor() as i64;
            if wrap { i.rem_euclid(i64::from(n)) as u32 } else { i.clamp(0, i64::from(n) - 1) as u32 }
        };
        Some((pick(uv[0], self.width), pick(uv[1], self.height)))
    }

    /// Stored texels from raw level-0 bytes, `layers` layers one after
    /// another (tests build blocks by hand with it).
    pub fn from_raw(format: BitmapFormat, width: u32, height: u32, layers: u32, bytes: Vec<u8>) -> Option<StoredTexels> {
        format.block_dims_and_size()?;
        let layer_bytes = format.level_bytes(width, height) as usize;
        if bytes.len() < layer_bytes * layers as usize {
            return None;
        }
        Some(StoredTexels { format, width, height, layers, bytes, layer_bytes, palette: P8Palette::Halo2 })
    }

    /// The one texel under `uv` (point sampling: the texel whose square holds
    /// it). `wrap` repeats the image, else coordinates clamp to its edge
    /// `[inferred: G 0x180246C70 not read]`.
    pub fn texel_at(&self, layer: u32, uv: [f32; 2], wrap: bool) -> Option<[f32; 4]> {
        let (x, y) = self.texel_coordinates(uv, wrap)?;
        self.texel(layer, x, y)
    }
}

// ---------------------------------------------------------------- per-BSP data

/// A collision BSP's `structure surfaces` and their `surface to triangle
/// mapping`: per surface the run of render triangles it was built from. A
/// mapping element is `(last index, section)`: the triangle's last index in
/// its mesh's index buffer and, for the structure, the cluster whose mesh it
/// is (Ares `structure_bsp_definitions.h:174–185`; the tag names the first
/// field `triangle_index`).
#[derive(Debug, Clone, Default)]
pub struct SurfaceMapping {
    pub surfaces: Vec<(u32, u32)>,
    pub mappings: Vec<(u32, u16)>,
}

/// A Reach-layout `structure_surface_to_triangle_mapping` dword as `(last
/// triangle index, section)`: the triangle from bits 12–31, the section
/// from bits 0–11 (0xFFF none → 0xFFFF).
pub fn unpack_surface_triangle_mapping(dword: u32) -> (u32, u16) {
    let section = (dword & 0xFFF) as u16;
    (dword >> 12, if section == 0xFFF { 0xFFFF } else { section })
}

/// Reach's remap of surface-to-triangle mappings onto the lightmap's
/// imported geometry (`reach_tag_test` `0x14016D900`, called by
/// `structure_bsp_connect_to_scenario_resources_locked` `0x140128A20` before
/// the decorators are built): when the BSP's lightmap matches the structure's
/// import checksum, has a `per mesh triangle mapping` and is not marked
/// remapped, each mapping's triangle `t = (last + 1)/3 − 1` (unsigned) of
/// mesh `m` becomes `last = 3·table[m][t] + 2`, the section kept; a mesh or
/// triangle past the table is left alone ("lightmapper: invalid triangle
/// index"). The imported geometry reorders each mesh's triangles, and the
/// sampler reads its triangles (`scenario_structure_bsp_get_render_geometry`
/// `0x14016D710`), so an unmapped `last` lands on another triangle.
/// `mesh_of(section)` is the mesh a mapping's triangle belongs to. Returns
/// how many mappings changed.
pub fn remap_surface_triangles(mapping: &mut SurfaceMapping, mesh_of: impl Fn(u16) -> Option<usize>, table: &[Vec<u32>]) -> usize {
    let mut changed = 0;
    for (last, section) in &mut mapping.mappings {
        let Some(mesh) = mesh_of(*section).and_then(|m| table.get(m)) else { continue };
        let Some(t) = (last.wrapping_add(1) / 3).checked_sub(1) else { continue };
        let Some(&imported) = mesh.get(t as usize) else { continue };
        *last = imported.wrapping_mul(3).wrapping_add(2);
        changed += 1;
    }
    changed
}

impl SurfaceMapping {
    /// From `s`'s surfaces block (the large one when the collision is in the
    /// large layout) and its mapping block.
    fn read(s: &TagStruct<'_>, surfaces: &str, large_surfaces: &str, mappings: &str, large: bool) -> SurfaceMapping {
        let block = |name: &str| s.field(name).and_then(|f| f.as_block()).filter(|b| !b.is_empty());
        let (small, big) = (block(surfaces), block(large_surfaces));
        let chosen = if large { big.or(small) } else { small.or(big) };
        let read_u = |e: &TagStruct<'_>, name: &str, wide: bool| -> u32 {
            let v = e.read_int_any(name).unwrap_or(0);
            if wide { v.max(0) as u32 } else { u32::from(v as i16 as u16) }
        };
        let surfaces = chosen
            .map(|b| {
                let wide = b.element_size() >= 8;
                b.iter()
                    .map(|e| {
                        (
                            read_u(&e, "first_structure_surface_to_triangle_mapping_index", wide),
                            read_u(&e, "structure_surface_to_triangle_mapping_count", wide),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mappings = block(mappings)
            .map(|b| {
                b.iter()
                    .map(|e| match e.read_int_any("triangle_index") {
                        Some(last) => (u32::from(last as i16 as u16), e.read_int_any("section_index").unwrap_or(-1) as i16 as u16),
                        // Reach and later: one dword, the triangle in its high
                        // 20 bits and the section in its low 12
                        // (`convert_structure_surface_to_triangle_mapping_v1_to_v2`,
                        // X `0x82FF3F20`: `triangle << 12 | section & 0xFFF`);
                        // a section of 0xFFF is none.
                        None => unpack_surface_triangle_mapping(e.read_int_any("manual byteswarp1").unwrap_or(-1) as u32),
                    })
                    .collect()
            })
            .unwrap_or_default();
        SurfaceMapping { surfaces, mappings }
    }

    /// The mapping run of collision surface `surface`.
    pub fn triangles(&self, surface: u32) -> &[(u32, u16)] {
        let Some(&(first, count)) = self.surfaces.get(surface as usize) else { return &[] };
        let (a, b) = (first as usize, first as usize + count as usize);
        self.mappings.get(a..b.min(self.mappings.len())).unwrap_or(&[])
    }
}

/// One instance definition's sampling data.
#[derive(Debug, Clone, Default)]
pub struct InstanceDefinitionSampling {
    pub mapping: SurfaceMapping,
    /// The definition has a `render bsp`: its surfaces are not decalable
    /// (Ares `decals.cpp:1336`).
    pub has_render_bsp: bool,
}

/// A structure `collision materials` element.
#[derive(Debug, Clone, Default)]
pub struct CollisionMaterialInfo {
    pub render_method: Option<TagRef>,
    pub runtime_global_material: i16,
    pub seam_mapping: Option<u16>,
}

/// What the sampler reads of a material's albedo (`sample_diffuse_textures`,
/// Ares `:2114`): a terrain's blend map and up to four base maps, or one base
/// map and its albedo colour. Indices are into [`LevelSampling::textures`].
#[derive(Debug, Clone)]
pub enum MaterialAlbedo {
    Single { base: Option<usize>, color: [f32; 3] },
    Blend { blend: usize, bases: [Option<usize>; 4] },
}

/// A sky's lighting: its render model's `default lightprobe` and its last
/// `sky lights` element (`lights_sky_lighing_at_point_new` Ares
/// `objects/object_lights.cpp:688`; `get_sun_constants_from_sky` Ares
/// `sky_atm/atmosphere.cpp:353`).
#[derive(Debug, Clone, Default)]
pub struct SkyLighting {
    pub probe: Option<Sh9Rgb>,
    /// Direction and colour (`intensity × solid angle × 0.2`; the
    /// `g_render_light_intensity` factor taken as 1 `[inferred]`).
    pub sun: Option<([f32; 3], [f32; 3])>,
}

impl SkyLighting {
    /// The sun, default white and straight down (`get_sun_constants_from_sky`).
    pub fn sun_or_default(&self) -> ([f32; 3], [f32; 3]) {
        self.sun.unwrap_or(([0.0, 0.0, -1.0], [1.0; 3]))
    }
}

/// One active BSP's sampling data, read from its sbsp beside what the level
/// already holds.
#[derive(Debug, Clone, Default)]
pub struct BspSampling {
    pub index: BspIndex,
    pub structure: SurfaceMapping,
    pub definitions: Vec<InstanceDefinitionSampling>,
    pub collision_materials: Vec<CollisionMaterialInfo>,
    pub lightprobe: Option<StoredTexels>,
    pub intensity: Option<StoredTexels>,
    /// Per structure material.
    pub albedo: Vec<Option<MaterialAlbedo>>,
}

/// What the sampler reads beyond the [`Level`].
#[derive(Debug, Clone, Default)]
pub struct LevelSampling {
    pub bsps: Vec<BspSampling>,
    /// Per scenario sky.
    pub skies: Vec<SkyLighting>,
    /// Albedo maps, shared by materials.
    pub textures: Vec<StoredTexels>,
    /// The sampler's rays test instances against their definitions' `render
    /// bsp` ([`CollisionTestFlags::RENDER_ONLY_BSPS`]): Halo 3's
    /// `geometry_test_vector` (halo3.dll `0x1802289E4`) builds its flags as
    /// `0x4809 | (scenario flag 7 clear ? 0x10 : 0)`, flag 7 being `use
    /// eldo-like objects lighting sampling`. With that flag set the game
    /// takes the collision shell and searches the instance mesh's triangles
    /// instead ([`Self::eldo_instance_triangles`]). Halo 3 only: ODST's is
    /// not read.
    pub render_only_bsps: bool,
    /// Halo 3's `use eldo-like objects lighting sampling` is set: an
    /// instance hit takes its triangle from a search of the instance mesh
    /// ([`eldo_instance_triangle`]), not from the definition's surface to
    /// triangle mapping (which such levels' instance definitions leave
    /// empty), and no render method (`geometry_test_collision_result`
    /// halo3.dll `0x180228CD0`, the branch at `0x18022910B`;
    /// `find_render_method_index_from_collision` `0x1802286C0` returns NONE
    /// for an instance under the flag).
    pub eldo_instance_triangles: bool,
    pub warnings: Vec<String>,
}

/// What [`level_sampling_load`] reads.
#[derive(Debug, Clone, Copy)]
pub struct SamplingOptions {
    /// Read the materials' albedo maps for the bounce lobe. Without them
    /// every structure sample's bounce is zero.
    pub albedo: bool,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        SamplingOptions { albedo: true }
    }
}

impl LevelSampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&BspSampling> {
        self.bsps.iter().find(|b| b.index == index)
    }
}

pub(crate) fn read_tag(p: &BackendTags, r: &TagRef, warnings: &mut Vec<String>) -> Option<std::sync::Arc<TagFile>> {
    match p.read_tag_shared(&r.group, &r.path) {
        Ok(t) => Some(t),
        Err(e) => {
            warnings.push(format!("{} {}: {e}", r.group, r.path));
            None
        }
    }
}

/// The object struct a definition embeds: `s` when it holds `model` and
/// `bounding radius`, else its first struct field (`scenery` → `object`,
/// `biped` → `unit` → `object`).
pub fn object_struct(s: TagStruct<'_>, depth: u32) -> Option<TagStruct<'_>> {
    if s.field("model").is_some() && s.field("bounding radius").is_some() {
        return Some(s);
    }
    if depth >= 4 {
        return None;
    }
    let inner = s.fields().find(|f| f.field_type() == blam_tags::tag_files::tag_fields::TagFieldType::Struct)?.as_struct()?;
    object_struct(inner, depth + 1)
}

/// An object definition's model's render model, read through the provider.
pub fn render_model_of(p: &BackendTags, definition: &TagRef, warnings: &mut Vec<String>) -> Option<std::sync::Arc<TagFile>> {
    let model = {
        let tag = read_tag(p, definition, warnings)?;
        object_struct(tag.root(), 0).and_then(|o| tag_ref_field(&o, "model"))?
    };
    let render = {
        let tag = read_tag(p, &model, warnings)?;
        tag_ref_field(&tag.root(), "render model")?
    };
    read_tag(p, &render, warnings)
}

/// A render model's `default lightprobe r/g/b` (nine of their coefficients).
pub fn render_model_default_lightprobe(root: &TagStruct<'_>) -> Option<Sh9Rgb> {
    let mut out = [[0.0f32; 9]; 3];
    for (channel, name) in out.iter_mut().zip(["default lightprobe r", "default lightprobe g", "default lightprobe b"]) {
        let array = root.field(name)?.as_array()?;
        for (o, e) in channel.iter_mut().zip(array.iter()) {
            *o = e.read_real("coefficient").unwrap_or(0.0);
        }
    }
    Some(Sh9Rgb(out))
}

/// A sky's lighting from its scenery.
fn sky_lighting(p: &BackendTags, sky: Option<&TagRef>, warnings: &mut Vec<String>) -> SkyLighting {
    let Some(rm) = sky.and_then(|s| render_model_of(p, s, warnings)) else { return SkyLighting::default() };
    let root = rm.root();
    let sun = root.field("sky lights").and_then(|f| f.as_block()).and_then(|b| b.element(b.len().checked_sub(1)?)).map(|l| {
        let d = l.read_vec3("direction");
        let i = l.read_vec3("intensity");
        let k = l.read_real("solid angle").unwrap_or(0.0) * 0.2;
        ([d.i, d.j, d.k], [i.i * k, i.j * k, i.k * k])
    });
    SkyLighting { probe: render_model_default_lightprobe(&root), sun }
}

/// Everything the sampler reads beyond the [`Level`]: per active BSP the
/// surface-to-triangle mappings, collision materials, the two lightmap
/// bitmaps and the materials' albedo; per scenario sky its probe and sun.
/// Each sbsp is read once and dropped.
pub fn level_sampling_load(p: &BackendTags, level: &Level, options: SamplingOptions) -> LevelSampling {
    let mut out = LevelSampling::default();
    let mut warnings = Vec::new();
    let mut texture_index: HashMap<(String, i16), Option<usize>> = HashMap::new();
    let mut rmops: HashMap<String, Option<RenderMethodOption>> = HashMap::new();
    for loaded in &level.bsps {
        let Some(r) = level.scenario.bsps.get(loaded.index as usize).and_then(|b| b.structure.clone()) else { continue };
        let Some(sbsp) = read_tag(p, &r, &mut warnings) else { continue };
        let root = sbsp.root();
        let large = level.collision.bsp(loaded.index).is_some_and(|c| c.structure.layout() == CollisionLayout::Large);
        let structure = SurfaceMapping::read(&root, "structure surfaces", "large structure surfaces", "structure surface to triangle mapping", large);
        let definitions: Vec<InstanceDefinitionSampling> = root
            .field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|d| InstanceDefinitionSampling {
                        mapping: SurfaceMapping::read(&d, "surfaces", "large surfaces", "surface to triangle mapping", false),
                        has_render_bsp: d.field("render bsp").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty()),
                    })
                    .collect()
            })
            .unwrap_or_default();
        // Reach, Halo 4 and H2AMP: onto the lightmap's imported geometry, as
        // the BSP's connect remaps them ([`remap_surface_triangles`]; Halo 4
        // `halo4_tag_test` `0x14018EFF0` and H2AMP `halo2a_tag_test`
        // `0x14018A610` remap the structure's mappings only, Reach the
        // instance definitions' too).
        let (mut structure, mut definitions) = (structure, definitions);
        let game = level.scenario.game;
        if matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
            && let Some(lightmap) = loaded.lightmap.as_ref().filter(|l| l.import_checksum == loaded.structure.import_checksum && !l.triangle_mapping.is_empty())
            && !root.read_flag_names("flags").unwrap_or_default().iter().any(|(bit, _)| *bit == 1)
        {
            let clusters = &loaded.structure.clusters;
            remap_surface_triangles(&mut structure, |section| clusters.get(usize::from(section)).and_then(|c| c.mesh).map(usize::from), &lightmap.triangle_mapping);
            if game == GameId::HaloReach {
                for (d, info) in definitions.iter_mut().zip(&loaded.structure.definitions) {
                    remap_surface_triangles(&mut d.mapping, |_| info.mesh.map(usize::from), &lightmap.triangle_mapping);
                }
            }
        }
        let collision_materials = root
            .field("collision materials")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|m| CollisionMaterialInfo {
                        render_method: tag_ref_field(&m, "render method"),
                        runtime_global_material: m.read_int_any("runtime global material index").unwrap_or(-1) as i16,
                        seam_mapping: m.read_int_any("seam mapping index").and_then(|v| u16::try_from(v).ok()).filter(|&v| v != u16::MAX),
                    })
                    .collect()
            })
            .unwrap_or_default();
        drop(sbsp);

        let (lightprobe, intensity) = match loaded.lightmap.as_ref().map(|l| &l.kind) {
            Some(LightmapKind::Halo3Sh { lightprobe, intensity, .. }) => {
                let a = read_tag(p, lightprobe, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
                let b = read_tag(p, intensity, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
                (a, b)
            }
            _ => (None, None),
        };

        let mut albedo = Vec::new();
        if options.albedo {
            for material in &loaded.structure.materials {
                albedo.push(material_albedo(p, material, &mut out.textures, &mut texture_index, &mut rmops, &mut warnings));
            }
        }
        out.bsps.push(BspSampling { index: loaded.index, structure, definitions, collision_materials, lightprobe, intensity, albedo });
    }
    for sky in &level.scenario.skies {
        out.skies.push(sky_lighting(p, sky.sky.as_ref(), &mut warnings));
    }
    if level.scenario.game == GameId::Halo3 {
        let eldo = read_tag(p, &TagRef { group: "scenario".into(), path: level.scenario.path.clone() }, &mut warnings)
            .and_then(|t| t.root().read_flag_names("flags"))
            .is_some_and(|f| f.iter().any(|(_, n)| n.contains("use eldo-like objects lighting sampling")));
        out.render_only_bsps = !eldo;
        out.eldo_instance_triangles = eldo;
    }
    out.warnings = warnings;
    out
}

/// A render method's definition and its parameters resolved against the
/// definition's options (the rmop defaults fill what it leaves unset),
/// option tags read once through `rmops`.
pub(crate) fn resolve_render_method(
    p: &BackendTags,
    rm: &RenderMethod,
    rmops: &mut HashMap<String, Option<RenderMethodOption>>,
) -> Option<(RenderMethodDefinition, ResolvedRenderMethod)> {
    let rmdf = {
        let tag = p.read_tag_shared("render_method_definition", &rm.definition_path).ok()?;
        RenderMethodDefinition::from_tag(&tag).ok()?
    };
    let resolved = ResolvedRenderMethod::resolve(rm, &rmdf, |path| {
        rmops
            .entry(path.to_owned())
            .or_insert_with(|| p.read_tag_shared("render_method_option", path).ok().and_then(|t| RenderMethodOption::from_tag(&t).ok()))
            .clone()
    });
    Some((rmdf, resolved))
}

/// A material's albedo inputs through its render method's resolved
/// parameters: `blend_map` with `base_map_m_0..3` (terrain), else `base_map`
/// and `albedo_color` (what the postprocess's `_query_blend_map`,
/// `_query_albedo_base_map_0..3` and `_query_albedo_color` name `[inferred:
/// by parameter name]`).
fn material_albedo(
    p: &BackendTags,
    material: &TagRef,
    textures: &mut Vec<StoredTexels>,
    index: &mut HashMap<(String, i16), Option<usize>>,
    rmops: &mut HashMap<String, Option<RenderMethodOption>>,
    warnings: &mut Vec<String>,
) -> Option<MaterialAlbedo> {
    let rm = {
        let tag = p.read_tag_shared(&material.group, &material.path).ok()?;
        RenderMethod::from_tag(&tag).ok()?
    };
    let (_, resolved) = resolve_render_method(p, &rm, rmops)?;
    let mut bitmap = |name: &str| -> Option<usize> {
        let binding = match &resolved.find(name)?.source {
            ParameterSource::Inline(ResolvedValue::Bitmap(b)) => b,
            _ => return None,
        };
        let key = (binding.bitmap_path.to_ascii_lowercase(), binding.bitmap_index);
        if let Some(&slot) = index.get(&key) {
            return slot;
        }
        let r = TagRef { group: "bitmap".into(), path: binding.bitmap_path.clone() };
        let slot = read_tag(p, &r, warnings).and_then(|t| StoredTexels::from_tag(&t, binding.bitmap_index.max(0) as usize)).map(|t| {
            textures.push(t);
            textures.len() - 1
        });
        index.insert(key, slot);
        slot
    };
    if let Some(blend) = bitmap("blend_map") {
        let bases = [bitmap("base_map_m_0"), bitmap("base_map_m_1"), bitmap("base_map_m_2"), bitmap("base_map_m_3")];
        return Some(MaterialAlbedo::Blend { blend, bases });
    }
    let base = bitmap("base_map");
    let color = match resolved.find("albedo_color").map(|p| &p.source) {
        Some(ParameterSource::Inline(ResolvedValue::Color(c))) => [c[0], c[1], c[2]],
        _ => [1.0; 3],
    };
    Some(MaterialAlbedo::Single { base, color })
}

// ---------------------------------------------------------------- the test

/// What a sampling ray found (`s_geometry_test_result`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GeometryTestResult {
    pub bsp: BspIndex,
    pub instance: Option<u16>,
    pub cluster: Option<u16>,
    pub surface: u32,
    pub point: RealPoint3d,
    /// The structure material of the hit's part (`m_render_method_index`).
    pub material: Option<u16>,
    pub lightmap_uv: [f32; 2],
    pub surface_uv: [f32; 2],
    /// Interpolated vertex normal, in the instance's space for an instance.
    pub surface_normal: [f32; 3],
    pub has_per_pixel: bool,
    /// Interpolated per-vertex probe: dominant intensity, then four terms a
    /// channel.
    pub per_vertex: Option<([f32; 3], [[f32; 4]; 3])>,
    pub single_probe: Option<Sh9Rgb>,
    /// The best triangle's point-in-triangle error (about zero or above when
    /// the hit lies in it).
    pub epsilon: f32,
}

/// How a test ended (`e_geometry_test_vector_outcome`).
#[derive(Debug, Clone, Copy)]
pub enum TestOutcome {
    HitNothing,
    Success(GeometryTestResult),
    HitInstanceButFailed(LevelHit),
    HitBspButFailed(LevelHit),
}

/// `geometry_sampling_point_in_triangle3d` (Ares `:1906`, `0x18048F480`):
/// `(epsilon, s, t)`, `s` and `t` the weights of `p1` and `p2`, `epsilon`
/// above −1e-4 inside.
pub fn point_in_triangle3d(point: [f32; 3], p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> (f32, f32, f32) {
    use crate::physics::bsp2d::{project_point, projection_axis, projection_sign};
    const EPS: f32 = 0.0001;
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let v3 = sub(point, p0);
    let e0 = sub(p1, p0);
    let e1 = sub(p2, p0);
    let n = cross3(e0, e1);
    let axis = projection_axis(n);
    let sign = projection_sign(n, axis, false);
    let cross2 = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let u = project_point(e0, axis, sign);
    let p = project_point(v3, axis, sign);
    let up = cross2(u, p);
    let mut epsilon = up;
    if up <= -EPS {
        return (epsilon, 0.0, 0.0);
    }
    let v = project_point(e1, axis, sign);
    let pv = cross2(p, v);
    epsilon = epsilon.min(pv);
    if pv <= -EPS {
        return (epsilon, 0.0, 0.0);
    }
    let uv = cross2(u, v);
    epsilon = epsilon.min(uv - (up + pv));
    if !(-EPS..=EPS).contains(&uv) && (up + pv) <= uv + EPS { (epsilon, pv / uv, up / uv) } else { (epsilon, 0.0, 0.0) }
}

/// `(v1 − v0)·s + v0 + (v2 − v0)·t` (`shade_scalar`, Ares
/// `math/real_math.inl:151`).
pub fn shade(v0: f32, v1: f32, v2: f32, s: f32, t: f32) -> f32 {
    (v1 - v0) * s + v0 + (v2 - v0) * t
}

/// The vertex indices of the triangle whose last index is `last`.
fn triangle(mesh: &LevelMesh, last: u32) -> Option<[usize; 3]> {
    let l = last as usize;
    let i = mesh.indices.get(l.checked_sub(2)?..=l)?;
    let tri = [i[0] as usize, i[1] as usize, i[2] as usize];
    tri.iter().all(|&v| v < mesh.vertices.len()).then_some(tri)
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// The material of the part holding index `last`
/// (`find_render_method_index_from_collision`, Ares `:392`).
pub(crate) fn part_material(mesh: &LevelMesh, last: u32) -> Option<u16> {
    let l = last;
    mesh.parts.iter().find(|p| l >= p.index_start && l < p.index_start + p.index_count).map(|p| p.material_index)
}

/// One per-vertex probe: dominant intensity, then four terms a channel.
fn per_vertex_probe(block: &PerVertexBlock, vertex: usize) -> Option<([f32; 3], [[f32; 4]; 3])> {
    if block.encoding != PerVertexEncoding::Halo3Halves || block.stride < 15 {
        return None;
    }
    let s = block.stride as usize;
    let w = block.halves.get(vertex * s..vertex * s + s)?;
    let intensity = [half_to_f32(w[0]), half_to_f32(w[1]), half_to_f32(w[2])];
    // Red, green and blue terms are the element's last twelve words, after
    // the intensity and its pad.
    let base = s - 12;
    let mut terms = [[0.0f32; 4]; 3];
    for c in 0..3 {
        for t in 0..4 {
            terms[c][t] = half_to_f32(w[base + c * 4 + t]);
        }
    }
    Some((intensity, terms))
}

/// The triangle sample: lightmap UV, surface UV and normal, and the
/// per-vertex or single probe (`geometry_test_triangle`, Ares `:1030`, G
/// `0x18048D290`).
#[allow(clippy::too_many_arguments)]
fn test_triangle(
    result: &mut GeometryTestResult,
    mesh: &LevelMesh,
    tri: [usize; 3],
    s: f32,
    t: f32,
    lightmap_uvs: Option<&dyn Fn(usize) -> Option<[f32; 2]>>,
    per_vertex: Option<&PerVertexBlock>,
    single_probe: Option<Sh9Rgb>,
) {
    let v = tri.map(|i| mesh.vertices[i]);
    if let Some(uvs) = lightmap_uvs
        && let [Some(a), Some(b), Some(c)] = tri.map(uvs)
    {
        result.lightmap_uv = [shade(a[0], b[0], c[0], s, t), shade(a[1], b[1], c[1], s, t)];
    }
    result.surface_uv = [shade(v[0].texcoord.x, v[1].texcoord.x, v[2].texcoord.x, s, t), shade(v[0].texcoord.y, v[1].texcoord.y, v[2].texcoord.y, s, t)];
    result.surface_normal = [
        shade(v[0].normal.i, v[1].normal.i, v[2].normal.i, s, t),
        shade(v[0].normal.j, v[1].normal.j, v[2].normal.j, s, t),
        shade(v[0].normal.k, v[1].normal.k, v[2].normal.k, s, t),
    ];
    if let Some(block) = per_vertex
        && let [Some(a), Some(b), Some(c)] = tri.map(|i| per_vertex_probe(block, i))
    {
        let mut intensity = [0.0f32; 3];
        let mut terms = [[0.0f32; 4]; 3];
        for k in 0..3 {
            intensity[k] = shade(a.0[k], b.0[k], c.0[k], s, t);
            for j in 0..4 {
                terms[k][j] = shade(a.1[k][j], b.1[k][j], c.1[k][j], s, t);
            }
        }
        result.per_vertex = Some((intensity, terms));
    }
    result.single_probe = single_probe;
}

/// The instance triangle `geometry_test_collision_result` takes under `use
/// eldo-like objects lighting sampling` (halo3.dll `0x18022910B`): every
/// triangle of every part of the instance mesh, in order, is tested by
/// `0x18022A198` against `point` (the hit in the mesh's space); the last
/// one that passes is kept, and the search stops at one whose plane lies
/// under 0.001 from the point. A triangle passes when the point lies within
/// its box grown by 0.1 on each axis (`0x180228C64`), its three vertex
/// normals have z ≥ 0.7 (an upward face: `0.7 > z` rejects), the point lies
/// within 0.1 of its plane and inside its three edges (`0x180229C30`), and
/// its weights are not both zero (`0x180229F50`). Returns the triangle's
/// last index.
pub fn eldo_instance_triangle(mesh: &LevelMesh, point: [f32; 3]) -> Option<u32> {
    let mut found = None;
    'parts: for part in &mesh.parts {
        for first in (part.index_start..part.index_start + part.index_count).step_by(3) {
            let Some(tri) = triangle(mesh, first + 2) else { continue };
            let p = tri.map(|v| xyz(mesh.vertices[v].position));
            let in_box = (0..3).all(|a| {
                let (lo, hi) = (p[0][a].min(p[1][a]).min(p[2][a]), p[0][a].max(p[1][a]).max(p[2][a]));
                point[a] >= lo - 0.1 && point[a] <= hi + 0.1
            });
            if !in_box || tri.iter().any(|&v| mesh.vertices[v].normal.k < 0.7) {
                continue;
            }
            let Some(distance) = eldo_plane_distance_inside(point, p) else { continue };
            let (_, s, t) = point_in_triangle3d(point, p[0], p[1], p[2]);
            if s != 0.0 || t != 0.0 {
                found = Some(first + 2);
                if distance < 0.001 {
                    break 'parts;
                }
            }
        }
    }
    found
}

/// `0x180229C30`: the point's distance from the triangle's plane (unit
/// normal `n = (p1 − p0) × (p2 − p0)`) when it is within 0.1 and the point
/// passes the three edge tests as written there, `(n × (p1 − p0))·(q − p0)`,
/// `((p2 − p0) × n)·(q − p0)` and `(n × (p2 − p1))·(q − p1)` all ≥ 0; else
/// `None`.
fn eldo_plane_distance_inside(q: [f32; 3], p: [[f32; 3]; 3]) -> Option<f32> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (e1, e2, e3) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[2], p[1]));
    let n = cross(e1, e2);
    let length = dot(n, n).sqrt();
    let n = if length > 0.0 { n.map(|c| c / length) } else { n };
    let distance = dot(n, sub(q, p[0])).abs();
    let inside = dot(cross(n, e1), sub(q, p[0])) >= 0.0 && dot(cross(e2, n), sub(q, p[0])) >= 0.0 && dot(cross(n, e3), sub(q, p[1])) >= 0.0;
    (distance <= 0.1 && inside).then_some(distance)
}

/// The best triangle of a surface's run for `point` in the mesh's space:
/// the first whose error is above −1e-4, else the one with the largest error
/// (Ares `:223–258`). Returns the run index, error and weights.
fn best_triangle<'m>(runs: &[(u32, u16)], mesh_of: &dyn Fn(u16) -> Option<&'m LevelMesh>, point: [f32; 3]) -> Option<(usize, f32, f32, f32)> {
    let mut best: Option<(usize, f32, f32, f32)> = None;
    for (k, &(last, section)) in runs.iter().enumerate() {
        let Some(mesh) = mesh_of(section) else { continue };
        let Some(tri) = triangle(mesh, last) else { continue };
        let p = tri.map(|i| xyz(mesh.vertices[i].position));
        let (epsilon, s, t) = point_in_triangle3d(point, p[0], p[1], p[2]);
        if best.is_none_or(|b| epsilon > b.1) {
            best = Some((k, epsilon, s, t));
            if epsilon > -0.0001 {
                break;
            }
        }
    }
    best
}

/// Whether an instance has lighting samples (`instance_has_lighting_samples`,
/// Ares `:277`): a per-vertex block with data, else a texture array index,
/// else a probe.
fn instance_has_lighting_samples(lightmap: &LightmapBsp, instance: usize) -> bool {
    let Some(r) = lightmap.instances.get(instance) else { return false };
    match r.pervertex_block {
        Some(b) => lightmap.per_vertex.get(b as usize).is_some_and(|p| p.vertex_buffer_index >= 0 && p.vertex_count() > 0),
        None => r.lightprobe_texture_array_index >= 0 || r.probe_block.is_some(),
    }
}

/// The BSP draws its lightmap's geometry with lightmap data
/// (`scenario_structure_bsp_has_valid_lightmap_geometry`).
fn has_valid_lightmap_geometry(bsp: &LoadedBsp) -> bool {
    bsp.lightmap.is_some() && bsp.geometry.source != GeometrySource::Structure
}

/// The structure flags `geometry_test_vector` tests with: front faces,
/// `invisible` surfaces skipped, and the render-only BSPs under the scenario's
/// `use eldo-like objects lighting sampling` (halo3.dll `0x1802289E4`).
pub fn geometry_test_flags(sampling: &LevelSampling) -> CollisionTestFlags {
    let render_only = if sampling.render_only_bsps { CollisionTestFlags::RENDER_ONLY_BSPS } else { 0 };
    CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE | render_only)
}

/// `geometry_test_vector` (Ares `:466`, G `0x18048C300`) with
/// `geometry_test_collision_result` (`:559`, `0x18048C620`): structure and
/// instances, front faces, invisible surfaces ignored; the hit's triangle and
/// its samples. `ignore_lightmap_samples` takes the triangle without the
/// lightmap data.
pub fn geometry_test_vector(level: &Level, sampling: &LevelSampling, start: RealPoint3d, v: RealVector3d, ignore_lightmap_samples: bool) -> TestOutcome {
    let Some(hit) = level.collision.test_vector(level.active, start, v, geometry_test_flags(sampling)) else { return TestOutcome::HitNothing };
    let failed = if hit.instance.is_some() { TestOutcome::HitInstanceButFailed(hit) } else { TestOutcome::HitBspButFailed(hit) };
    let Some(loaded) = level.bsps.iter().find(|b| b.index == hit.bsp) else { return failed };
    let Some(bs) = sampling.bsp(hit.bsp) else { return failed };
    let lightmap = loaded.lightmap.as_ref();
    if lightmap.is_none() && !ignore_lightmap_samples {
        return failed;
    }
    let mut result = GeometryTestResult { bsp: hit.bsp, surface: hit.surface, point: hit.point, ..GeometryTestResult::default() };
    let sbsp = &loaded.structure;
    let meshes = &loaded.geometry.meshes;
    match hit.instance {
        Some(ii) => {
            let i = ii as usize;
            let Some(info) = sbsp.instances.get(i) else { return failed };
            let Some(def) = info.definition else { return failed };
            let Some(mesh) = sbsp.definitions.get(def as usize).and_then(|d| d.mesh).and_then(|m| meshes.get(m as usize)) else { return failed };
            let Some(d) = bs.definitions.get(def as usize) else { return failed };
            let mut uvs: Option<&[RealPoint2d]> = None;
            let mut per_vertex = None;
            let mut probe = None;
            let mut ok = false;
            if let Some(lm) = lightmap.filter(|_| !ignore_lightmap_samples) {
                if !instance_has_lighting_samples(lm, i) {
                    return failed;
                }
                let record = lm.instances.get(i);
                match info.lightmapping_policy {
                    LightmappingPolicy::PerPixelSeparate | LightmappingPolicy::PerPixelShared => {
                        if let Some(u) = info.lightmap_texcoord_block.and_then(|b| lm.per_instance_uvs.get(b as usize)).filter(|u| !u.uvs.is_empty()) {
                            uvs = Some(u.uvs.as_slice());
                            result.has_per_pixel = true;
                            ok = true;
                        }
                    }
                    LightmappingPolicy::PerVertex => {
                        if let Some(block) = record.and_then(|r| r.pervertex_block).and_then(|b| lm.per_vertex.get(b as usize)) {
                            per_vertex = Some(block);
                            ok = true;
                        }
                    }
                    LightmappingPolicy::SingleProbe => {
                        if let Some(p) = record.and_then(|r| r.probe_block).and_then(|b| lm.probes.get(b as usize)) {
                            probe = Some(*p);
                            ok = true;
                        }
                    }
                    _ => {}
                }
            }
            if !(ok || ignore_lightmap_samples) {
                return failed;
            }
            result.instance = Some(ii);
            let (local, _) = to_local(&info.transform, xyz(hit.point), [0.0; 3]);
            let (tri, epsilon, s, t) = if sampling.eldo_instance_triangles {
                let Some(last) = eldo_instance_triangle(mesh, xyz(local)) else { return failed };
                let Some(tri) = triangle(mesh, last) else { return failed };
                let p = tri.map(|v| xyz(mesh.vertices[v].position));
                let (epsilon, s, t) = point_in_triangle3d(xyz(local), p[0], p[1], p[2]);
                (tri, epsilon, s, t)
            } else {
                let runs = d.mapping.triangles(hit.surface);
                result.material = runs.iter().find_map(|&(last, _)| part_material(mesh, last));
                let Some((k, epsilon, s, t)) = best_triangle(runs, &|_: u16| Some(mesh), xyz(local)) else { return failed };
                let Some(tri) = triangle(mesh, runs[k].0) else { return failed };
                (tri, epsilon, s, t)
            };
            result.epsilon = epsilon;
            let lookup = |vi: usize| uvs.and_then(|u| u.get(vi)).map(|p| [p.x, p.y]);
            let lookup: Option<&dyn Fn(usize) -> Option<[f32; 2]>> = if uvs.is_some() { Some(&lookup) } else { None };
            test_triangle(&mut result, mesh, tri, s, t, lookup, per_vertex, probe);
            TestOutcome::Success(result)
        }
        None => {
            let runs = bs.structure.triangles(hit.surface);
            let mesh_of = |section: u16| sbsp.clusters.get(section as usize).and_then(|c| c.mesh).and_then(|m| meshes.get(m as usize));
            result.material = runs.iter().find_map(|&(last, section)| mesh_of(section).and_then(|m| part_material(m, last)));
            let Some((k, epsilon, s, t)) = best_triangle(runs, &mesh_of, xyz(hit.point)) else { return failed };
            let (last, section) = runs[k];
            let Some(mesh) = mesh_of(section) else { return failed };
            let Some(tri) = triangle(mesh, last) else { return failed };
            result.cluster = Some(section);
            result.epsilon = epsilon;
            // The cluster mesh's lightmap UV stream is in the lightmap's copy
            // of the geometry.
            let has_uvs = loaded.geometry.source == GeometrySource::LightmapCopy;
            result.has_per_pixel = has_uvs;
            // MCC's per-vertex cluster state (1-h3 §2.1): the cluster's
            // per-vertex block instead of the texels.
            let per_vertex = lightmap.filter(|_| !ignore_lightmap_samples).and_then(|lm| {
                lm.clusters
                    .get(section as usize)
                    .filter(|r| r.kind == LightmapRecordKind::PerVertex)
                    .and_then(|r| r.pervertex_block)
                    .and_then(|b| lm.per_vertex.get(b as usize))
            });
            let lookup = |vi: usize| mesh.vertices.get(vi).map(|v| [v.lightmap_texcoord.x, v.lightmap_texcoord.y]);
            let lookup: Option<&dyn Fn(usize) -> Option<[f32; 2]>> = if has_uvs { Some(&lookup) } else { None };
            test_triangle(&mut result, mesh, tri, s, t, lookup, per_vertex, None);
            TestOutcome::Success(result)
        }
    }
}

// ---------------------------------------------------------------- the sample

/// How a sample ended (`e_geometry_sampler_outcome`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleOutcome {
    Success,
    NoHit,
    HitButFailure,
    NoLightmaps,
    NoLightmapForBsp,
    NoClusterOrInstance,
}

/// A sample: the lighting, the hit's albedo and world normal, the hit point.
#[derive(Debug, Clone, Copy, Default)]
pub struct GeometrySample {
    pub light: Sh9Light,
    pub diffuse: [f32; 3],
    pub normal: [f32; 3],
    pub point: RealPoint3d,
    /// What the triangle test reported.
    pub test: Option<GeometryTestResult>,
}

/// A DXT lightmap layer pair: `L = a0·a1·range`, `rgb = ((c0 + c1 − 0.5)·2
/// − 1)·L` (`decode_bpp16_luvw`, Ares `:1993`; the HLSL's
/// `((c0 + c1)·2 − 2)·L` is the same).
pub fn decode_bpp16_luvw(v0: [f32; 4], v1: [f32; 4], range: f32) -> [f32; 3] {
    let l = v0[3] * v1[3] * range;
    [0, 1, 2].map(|c| ((v0[c] + v1[c] - 0.5) * 2.0 - 1.0) * l)
}

/// One lightmap texel as four SH terms and the dominant intensity, rebuilt to
/// nine terms (`sample_lightprobe_textures`, Ares `:2012`, G `0x18048FC60`;
/// one texel, no filtering, G `0x18018F3C0` → `0x180246C70`). The cluster's
/// or instance's `lightprobe texture array index` must be set; the texels are
/// image 0 of the two bitmaps (MCC binds image 0 and the index is a "has
/// per-pixel data" marker, 2-odst §3.5).
pub fn sample_lightprobe_textures(bs: &BspSampling, lightmap: &LightmapBsp, array_index: i16, uv: [f32; 2]) -> Option<Sh9Light> {
    let LightmapKind::Halo3Sh { compression, .. } = &lightmap.kind else { return None };
    if array_index < 0 {
        return None;
    }
    let (lp, di) = (bs.lightprobe.as_ref()?, bs.intensity.as_ref()?);
    let mut sh = Sh9Rgb::default();
    match lp.layers {
        8 => {
            for si in 0..4usize {
                let c0 = lp.texel_at(2 * si as u32, uv, false)?;
                let c1 = lp.texel_at(2 * si as u32 + 1, uv, false)?;
                let rgb = decode_bpp16_luvw(c0, c1, compression[si][0]);
                for c in 0..3 {
                    sh.0[c][si] = rgb[c];
                }
            }
        }
        4 => {
            for si in 0..4usize {
                let c = lp.texel_at(si as u32, uv, false)?;
                sh.0[0][si] = c[3];
                sh.0[1][si] = c[2];
                sh.0[2][si] = c[1];
            }
        }
        _ => return None,
    }
    let intensity = match di.layers {
        2 => decode_bpp16_luvw(di.texel_at(0, uv, false)?, di.texel_at(1, uv, false)?, compression[4][0]),
        1 => {
            let c = di.texel_at(0, uv, false)?;
            [c[3], c[2], c[1]]
        }
        _ => return None,
    };
    let (dominant_direction, contrast) = reconstruct_quadratic_lightprobe_from_linear_and_intensity(&mut sh, intensity);
    Some(Sh9Light { sh, dominant_direction, dominant_intensity: intensity, contrast })
}

/// The hit material's albedo at the hit's UV (`sample_diffuse_textures`,
/// Ares `:2114`): a terrain's base maps weighted by its blend map, else the
/// base map × albedo colour; zero without a material.
pub fn sample_diffuse_textures(bs: &BspSampling, textures: &[StoredTexels], material: Option<u16>, uv: [f32; 2]) -> [f32; 3] {
    let Some(albedo) = material.and_then(|m| bs.albedo.get(m as usize)).and_then(Option::as_ref) else { return [0.0; 3] };
    let fetch = |i: Option<usize>| i.and_then(|i| textures.get(i)).and_then(|t| t.texel_at(0, uv, true));
    match albedo {
        MaterialAlbedo::Blend { blend, bases } => {
            let Some(w) = fetch(Some(*blend)) else { return [0.0; 3] };
            let mut sum = [0.0f32; 3];
            let mut total = 0.0f32;
            for (k, base) in bases.iter().enumerate() {
                if w[k] > 0.0
                    && let Some(c) = fetch(*base)
                {
                    total += w[k];
                    for j in 0..3 {
                        sum[j] += w[k] * c[j];
                    }
                }
            }
            let scale = 1.0 / total.max(0.0001);
            sum.map(|v| v * scale)
        }
        MaterialAlbedo::Single { base, color } => {
            let c = fetch(*base).unwrap_or([1.0; 4]);
            [c[0] * color[0], c[1] * color[1], c[2] * color[2]]
        }
    }
}

/// The default sky probe (`c_lighting_interface::get_default_sky_lightprobe`,
/// Ares `render/lighting_interface.cpp:496`): the first scenario sky with a
/// probe, its dominant light derived; else the default probe with a white
/// light straight down. `[inferred]` "the frame's first sky" is taken as the
/// first scenario sky.
pub fn default_sky_lightprobe(sampling: &LevelSampling) -> Sh9Light {
    match sampling.skies.iter().find_map(|s| s.probe) {
        Some(sh) => Sh9Light::from_sh(sh),
        None => Sh9Light { dominant_direction: [0.0, 0.0, -1.0], dominant_intensity: [1.0; 3], ..Sh9Light::default_sample() },
    }
}

pub(crate) fn transform_normal(m: &RealMatrix4x3, n: [f32; 3]) -> [f32; 3] {
    [
        m.forward.i * n[0] + m.left.i * n[1] + m.up.i * n[2],
        m.forward.j * n[0] + m.left.j * n[1] + m.up.j * n[2],
        m.forward.k * n[0] + m.left.k * n[1] + m.up.k * n[2],
    ]
}

/// `c_geometry_sampler::sample` (Ares `:1526`, G `0x18048A450`): a ray from
/// `start` along `v` (the whole segment) onto structure and instances, the
/// hit's lighting (per-vertex probe, else one lightmap texel, else the
/// single probe) and, when `diffuse`, its albedo with the bounce lobe.
pub fn sample(level: &Level, sampling: &LevelSampling, start: RealPoint3d, v: RealVector3d, light_probe: bool, diffuse: bool) -> (SampleOutcome, GeometrySample) {
    let mut out = GeometrySample { light: Sh9Light::default_sample(), ..GeometrySample::default() };
    if level.scenario.lightmap.is_none() {
        return (SampleOutcome::NoLightmaps, out);
    }
    let result = match geometry_test_vector(level, sampling, start, v, false) {
        TestOutcome::Success(r) => r,
        TestOutcome::HitNothing => return (SampleOutcome::NoHit, out),
        _ => return (SampleOutcome::HitButFailure, out),
    };
    out.point = result.point;
    out.test = Some(result);
    let (Some(loaded), Some(bs)) = (level.bsps.iter().find(|b| b.index == result.bsp), sampling.bsp(result.bsp)) else {
        return (SampleOutcome::HitButFailure, out);
    };
    let Some(lightmap) = loaded.lightmap.as_ref().filter(|_| has_valid_lightmap_geometry(loaded)) else {
        out.light = Sh9Light { contrast: 10.0, ..default_sky_lightprobe(sampling) };
        out.normal = [0.0, 0.0, 1.0];
        out.diffuse = [1.0; 3];
        return (SampleOutcome::NoLightmapForBsp, out);
    };
    out.light = Sh9Light::default();
    let array_index = match (result.instance, result.cluster) {
        (None, None) => {
            out.light = Sh9Light::default_sample();
            return (SampleOutcome::NoClusterOrInstance, out);
        }
        (None, Some(c)) => {
            out.normal = result.surface_normal;
            lightmap.clusters.get(c as usize).map_or(-1, |r| r.lightprobe_texture_array_index)
        }
        (Some(i), _) => {
            if let Some(info) = loaded.structure.instances.get(i as usize) {
                out.normal = transform_normal(&info.transform, result.surface_normal);
            }
            lightmap.instances.get(i as usize).map_or(-1, |r| r.lightprobe_texture_array_index)
        }
    };
    if diffuse {
        out.diffuse = sample_diffuse_textures(bs, &sampling.textures, result.material, result.surface_uv);
    }
    if light_probe {
        if let Some((intensity, terms)) = result.per_vertex {
            let mut sh = Sh9Rgb::default();
            for c in 0..3 {
                sh.0[c][..4].copy_from_slice(&terms[c]);
            }
            let (dominant_direction, contrast) = reconstruct_quadratic_lightprobe_from_linear_and_intensity(&mut sh, intensity);
            out.light = Sh9Light { sh, dominant_direction, dominant_intensity: intensity, contrast };
        } else if result.has_per_pixel {
            // A texel that can't be read leaves the terms zero, as the
            // engine's cleared sample does.
            out.light = sample_lightprobe_textures(bs, lightmap, array_index, result.lightmap_uv).unwrap_or_default();
        } else if let Some(sh) = result.single_probe {
            out.light = Sh9Light::from_sh(sh);
        } else {
            // "Geometry sampler: sampled from something with no lighting data?"
            for c in 0..3 {
                out.light.sh.0[c][0] = 1.0;
            }
        }
        if out.diffuse.iter().any(|&d| d > 0.0) {
            // The bounce: irradiance along the surface normal (in the
            // instance's space for an instance, as Ares reads it), times the
            // albedo × 1.5, as a directional light from −normal.
            let n = result.surface_normal;
            let e = [0, 1, 2].map(|c| ravi_order_3(n, &out.light.sh.0[c]).max(0.0));
            let bounce = sh_eval_directional_light([-n[0], -n[1], -n[2]], [0, 1, 2].map(|c| BOUNCE_LIGHT_SCALE * out.diffuse[c] * e[c]));
            for c in 0..3 {
                for t in 0..9 {
                    out.light.sh.0[c][t] += bounce.0[c][t];
                }
            }
        }
    }
    (SampleOutcome::Success, out)
}

/// The air probes the level's lightmaps hold: every active BSP's `Lbsp`
/// airprobes (MCC reads them per `Lbsp`, 2-h3 §2.1; ODST takes every BSP's
/// in the zone set, 2-odst §3.1).
pub fn level_airprobes(level: &Level) -> impl Iterator<Item = &AirProbe> {
    level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter())
}

/// The six nearest air probes within 60 wu whose `manual bsp flags` meet the
/// zone set's BSPs, weighted `1 / max(d, 0.01)³` (`sample_air_probes`, Ares
/// `:1312`, G `0x18022B8D4` ✓); contrast 10.
pub fn sample_air_probes(level: &Level, zone_set_bsps: BspMask, point: RealPoint3d) -> Option<Sh9Light> {
    level.scenario.lightmap.as_ref()?;
    let mut near: Vec<(f32, Sh9Light)> = Vec::with_capacity(6);
    let farthest = |near: &[(f32, Sh9Light)]| near.iter().enumerate().max_by(|x, y| x.1.0.total_cmp(&y.1.0)).map(|(i, _)| i);
    for a in level_airprobes(level) {
        if u32::from(a.manual_bsp_flags as u16) & zone_set_bsps.0 == 0 {
            continue;
        }
        let Some(probe) = a.probe.as_ref().and_then(Sh9Light::from_stored_probe) else { continue };
        let d = a.position.distance_to(point);
        if d >= 60.0 {
            continue;
        }
        if near.len() < 6 {
            near.push((d, probe));
        } else if let Some(f) = farthest(&near)
            && d < near[f].0
        {
            near[f] = (d, probe);
        }
    }
    if near.is_empty() {
        return None;
    }
    let weights: Vec<f32> = near.iter().map(|(d, _)| 1.0 / d.max(0.01).powi(3)).collect();
    let total: f32 = weights.iter().sum();
    let mut out = Sh9Light { contrast: 10.0, ..Sh9Light::default() };
    for ((_, probe), w) in near.iter().zip(&weights) {
        let w = w / total;
        for k in 0..3 {
            out.dominant_direction[k] += w * probe.dominant_direction[k];
            out.dominant_intensity[k] += w * probe.dominant_intensity[k];
            for t in 0..9 {
                out.sh.0[k][t] += w * probe.sh.0[k][t];
            }
        }
    }
    out.dominant_direction = normalize3(out.dominant_direction);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `eldo_instance_triangle` on a two-triangle floor quad and a wall: a
    /// point just above the floor takes the floor triangle under it (the
    /// third edge test is `(n × (p2 − p1))·(q − p1)`, halo3.dll
    /// `0x180229C30`; with the factors swapped it rejects that triangle, the
    /// control), and nothing is found above a face whose normals are under
    /// 0.7 in z or farther than 0.1 from it.
    #[test]
    fn the_eldo_search_takes_the_upward_triangle_under_the_point() {
        let vertex = |x: f32, y: f32, z: f32, nz: f32| blam_tags::render_model::RenderVertex {
            position: RealPoint3d { x, y, z },
            normal: RealVector3d { i: (1.0 - nz * nz).sqrt(), j: 0.0, k: nz },
            ..Default::default()
        };
        let mesh = blam_tags::render_model::RenderMesh {
            vertices: vec![
                vertex(0.0, 0.0, 0.0, 1.0),
                vertex(1.0, 0.0, 0.0, 1.0),
                vertex(0.0, 1.0, 0.0, 1.0),
                vertex(1.0, 1.0, 0.0, 1.0),
                vertex(0.0, 0.0, 1.0, 0.0),
                vertex(0.0, 1.0, 1.0, 0.0),
            ],
            // The floor's two triangles, then a wall standing on x = 0.
            indices: vec![0, 1, 2, 2, 1, 3, 0, 2, 4, 4, 2, 5],
            parts: vec![blam_tags::render_model::RenderMeshPart {
                material_index: 0,
                index_start: 0,
                index_count: 12,
                part_type: blam_tags::render_model::GeometryPartType::OpaqueShadowCasting,
                sort_position: None,
                flags: Default::default(),
            }],
            ..Default::default()
        };
        let mesh = LevelMesh { mesh, ..Default::default() };
        assert_eq!(eldo_instance_triangle(&mesh, [0.25, 0.25, 0.005]), Some(2), "the first floor triangle");
        assert_eq!(eldo_instance_triangle(&mesh, [0.75, 0.75, 0.005]), Some(5), "the second floor triangle");
        assert_eq!(eldo_instance_triangle(&mesh, [0.75, 0.75, 0.2]), None, "farther than 0.1 from the floor");
        assert_eq!(eldo_instance_triangle(&mesh, [0.005, 0.5, 0.5]), None, "the wall's normals are not upward");
        // Control: the third edge test with its factors swapped rejects the
        // second floor triangle's interior.
        let p = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let q = [0.75, 0.75, 0.005];
        assert!(eldo_plane_distance_inside(q, p).is_some());
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let n = cross3(sub(p[1], p[0]), sub(p[2], p[0]));
        let swapped = cross3(sub(p[2], p[1]), n);
        let d = sub(q, p[1]);
        assert!(swapped[0] * d[0] + swapped[1] * d[1] + swapped[2] * d[2] < 0.0, "control: the swapped test rejects it");
    }

    /// Reach's mapping dword (`triangle << 12 | section`, X `0x82FF3F20`):
    /// triangle 70000 (past 16 bits) of section 3, and a section of 0xFFF
    /// as none. The control: the dword read as Halo 3's two shorts gives a
    /// different triangle and section.
    #[test]
    fn reach_surface_mappings_unpack_the_dword() {
        let dword = (70_000u32 << 12) | 3;
        assert_eq!(unpack_surface_triangle_mapping(dword), (70_000, 3));
        assert_eq!(unpack_surface_triangle_mapping(5 << 12 | 0xFFF), (5, 0xFFFF));
        let as_shorts = ((dword & 0xFFFF) as u16, (dword >> 16) as u16);
        assert_ne!((u32::from(as_shorts.0), as_shorts.1), unpack_surface_triangle_mapping(dword));
    }

    #[test]
    fn a_directional_light_reads_back_its_direction_and_colour() {
        let d = normalize3([0.3, -0.5, 0.8]);
        let sh = sh_eval_directional_light(d, [2.0, 1.0, 0.5]);
        let (dir, intensity, contrast) = calculate_dominant_light_from_lightprobe(&sh);
        for k in 0..3 {
            assert!((dir[k] - d[k]).abs() < 1e-4, "{dir:?} {d:?}");
        }
        // A pure directional light is all dominant light: full contrast.
        assert!((contrast - 10.0).abs() < 1e-3, "{contrast}");
        assert!((intensity[0] / intensity[1] - 2.0).abs() < 1e-3);
        // The disagreeing case: the opposite light is found opposite.
        let back = find_dominant_light_direction(&sh_eval_directional_light([-d[0], -d[1], -d[2]], [1.0; 3]));
        assert!(dot3(back, d) < -0.99);
    }

    #[test]
    fn irradiance_faces_the_light() {
        let sh = sh_eval_directional_light([0.0, 0.0, 1.0], [1.0; 3]);
        let up = ravi_order_3([0.0, 0.0, 1.0], &sh.0[0]);
        let down = ravi_order_3([0.0, 0.0, -1.0], &sh.0[0]);
        assert!(up > 0.5 && down.abs() < up * 0.1, "{up} {down}");
    }

    #[test]
    fn the_quadratic_rebuild_keeps_the_linear_terms() {
        let mut sh = Sh9Rgb::default();
        for c in 0..3 {
            sh.0[c][0] = 1.0;
            sh.0[c][2] = 0.5; // light from above
        }
        let before = sh;
        let (dir, contrast) = reconstruct_quadratic_lightprobe_from_linear_and_intensity(&mut sh, [1.0; 3]);
        assert!((dir[2] - 1.0).abs() < 1e-5);
        for c in 0..3 {
            assert_eq!(sh.0[c][..4], before.0[c][..4]);
            assert!((sh.0[c][6] - sh_eval_direction(dir)[6]).abs() < 1e-6);
        }
        assert!((0.0..=10.0).contains(&contrast));
    }

    #[test]
    fn the_point_in_triangle_weights_are_barycentric() {
        let (p0, p1, p2) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let (e, s, t) = point_in_triangle3d([0.25, 0.5, 0.0], p0, p1, p2);
        assert!(e > -1e-4);
        assert!((s - 0.25).abs() < 1e-6 && (t - 0.5).abs() < 1e-6);
        assert!((shade(0.0, 4.0, 8.0, s, t) - 5.0).abs() < 1e-6);
        // Outside: a negative error.
        let (e, _, _) = point_in_triangle3d([1.0, 1.0, 0.0], p0, p1, p2);
        assert!(e < -1e-4);
    }

    #[test]
    fn a_luvw_pair_decodes_as_the_hlsl_does() {
        // 0.75 + 0.75 − 0.5 = 1 → (1·2 − 1)·L = L.
        assert_eq!(decode_bpp16_luvw([0.75, 0.75, 0.75, 1.0], [0.75, 0.75, 0.75, 1.0], 3.0), [3.0, 3.0, 3.0]);
        // A pair summing to one is zero; the alphas scale L.
        let z = decode_bpp16_luvw([0.25, 0.5, 0.0, 0.5], [0.75, 0.5, 1.0, 0.5], 2.0);
        assert!(z.iter().all(|v| v.abs() < 1e-6), "{z:?}");
        let half = decode_bpp16_luvw([0.75, 0.75, 0.75, 0.5], [0.75, 0.75, 0.75, 1.0], 2.0);
        assert_eq!(half, [1.0, 1.0, 1.0]);
        // The disagreeing case: one layer alone (no pair) is not the decode.
        assert_ne!(decode_bpp16_luvw([0.75, 0.75, 0.75, 1.0], [0.0, 0.0, 0.0, 1.0], 3.0), [3.0, 3.0, 3.0]);
    }

    /// A BC5 block: red endpoints `r`, green `g`, every red index `ri` and
    /// green index `gi` 0 but texel 0's (3 bits each, texel 0 at bit 0).
    fn bc5_block(r: [u8; 2], ri0: u8, g: [u8; 2], gi0: u8) -> Vec<u8> {
        let mut b = vec![0u8; 16];
        b[0] = r[0];
        b[1] = r[1];
        b[2] = ri0 & 7;
        b[8] = g[0];
        b[9] = g[1];
        b[10] = gi0 & 7;
        b
    }

    #[test]
    fn dxn_reads_signed_as_bc5_snorm() {
        // Endpoints 0xC0 (−64) and 0x40 (+64), every texel at endpoint 0.
        let t = StoredTexels::from_raw(BitmapFormat::Dxn, 4, 4, 1, bc5_block([0xC0, 0], 0, [0x40, 0], 0)).unwrap();
        let s = t.texel_signed(0, 1, 1).unwrap();
        assert!((s[0] + 64.0 / 127.0).abs() < 1e-6, "{s:?}");
        assert!((s[1] - 64.0 / 127.0).abs() < 1e-6, "{s:?}");
        // The control: the unsigned read remapped puts 0xC0 above zero.
        let u = t.texel(0, 1, 1).unwrap();
        assert!(u[0] * 2.0 - 1.0 > 0.4, "{u:?}");
        // −128 clamps to −1 (D3D SNORM).
        let t = StoredTexels::from_raw(BitmapFormat::Dxn, 4, 4, 1, bc5_block([0x80, 0], 0, [0x7F, 0], 0)).unwrap();
        let s = t.texel_signed(0, 0, 0).unwrap();
        assert_eq!((s[0], s[1]), (-1.0, 1.0));
    }

    #[test]
    fn dxn_interpolates_in_signed_space() {
        // Endpoints +127 and −127: signed, r0 > r1 picks the eight-value
        // ramp and index 2 is (6·127 − 127)/7 ≈ +0.71. Unsigned (127 < 129)
        // picks the six-value ramp and index 2 is ≈ 127.4/255, which the
        // remap turns to ≈ 0: a remap after the unsigned decode is wrong.
        let t = StoredTexels::from_raw(BitmapFormat::Dxn, 4, 4, 1, bc5_block([0x7F, 0x81], 2, [0x7F, 0x81], 1)).unwrap();
        let s = t.texel_signed(0, 0, 0).unwrap();
        assert!((s[0] - 635.0 / 7.0 / 127.0).abs() < 0.01, "{s:?}");
        assert!((s[1] + 1.0).abs() < 1e-6, "{s:?}");
        let remapped = t.texel(0, 0, 0).unwrap()[0] * 2.0 - 1.0;
        assert!(remapped.abs() < 0.05, "{remapped}");
        // Texel 1 is at endpoint 0 in both reads.
        assert!((t.texel_signed(0, 1, 0).unwrap()[0] - 1.0).abs() < 1e-6);
        // `texel_at_signed` points at the same texels.
        assert_eq!(t.texel_at_signed(0, [0.1, 0.1], false), t.texel_signed(0, 0, 0));
        assert_eq!(t.texel_at_signed(0, [0.3, 0.1], false), t.texel_signed(0, 1, 0));
    }

    #[test]
    fn unsigned_formats_read_signed_as_two_v_minus_one() {
        let t = StoredTexels::from_raw(BitmapFormat::A8r8g8b8, 1, 1, 1, vec![0, 255, 0, 255]).unwrap();
        let (u, s) = (t.texel(0, 0, 0).unwrap(), t.texel_signed(0, 0, 0).unwrap());
        for (s, u) in s.iter().zip(u) {
            assert!((s - (u * 2.0 - 1.0)).abs() < 1e-6);
        }
        assert!(s[0] < -0.99 && s[1] > 0.99, "{s:?}");
    }
}
