//! The CPU lightmap sampler (Ares `geometry/geometry_sampling.cpp`, MCC
//! `halo3.dll` `c_geometry_sampler`), and what the samplers of all games
//! share.
//!
//! A ray onto the level's structure finds a collision surface. The structure's
//! [`SurfaceTriangles`](crate::structures::structures::SurfaceTriangles) names
//! that surface's drawn triangles; the one holding the hit
//! ([`render_triangle_at`]) gives the lightmap UV, and one lightmap texel (no
//! filtering) decodes into four SH terms and a dominant light, rebuilt into
//! nine. A bounce lobe from the hit material's albedo is added. Objects light
//! from it (2-h3 §2.2) and so does the tools' decorator bake (§5.3).
//!
//! Every rule cites the function it ports: Ares and G (`halo3.dll`)
//! addresses from 2-h3 §2.1–2.3.
//!
//! # What is not modeled
//!
//! - The samplers get the level's hit only: rays that meet a scenery, machine
//!   or giant (`_collision_test_objects_*`, Ares `:466`) are the object
//!   lighting's.
//! - Instances flagged `render only` are left out of the level's collision,
//!   where the sampler's flags include render-only BSPs.
//! - Albedo textures are sampled without their texture transforms
//!   `[inferred]`.

// SH terms are indexed by channel and term, as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::bitmap::decode_block_rgba8;
use blam_tags::bitmap::level::decode_level;
use blam_tags::bitmap::{BitmapCurve, BitmapFormat, BitmapHeader, P8Palette, PixelEncoding, StoredLevel};
use blam_tags::game::GameId;
use blam_tags::math::color_math::rgb_luminance_halo3;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::math::real_math::{cross, dot, minus, unit_or_unchanged};
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};
use blam_tags::render_geometry::{GeometryPiece, RenderMeshView, VertexRange};
use blam_tags::render_model::RenderMeshPart;
use blam_tags::{Reads, TagBytes, TagKey, TagSkim, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_definitions::{GeometrySource, LevelGeometry, MeshOwner};
use crate::geometry::geometry_sampling_halo4::closest_render_triangle;
use crate::geometry::lightprobe_definitions::{HalfSh9Probe, Sh9Rgb, StoredProbe};
use crate::objects::object_definitions::object_struct;
use crate::physics::bsp2d::{project_point, projection_axis, projection_sign};
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::physics::collision_instanced_geometry::to_local;
use crate::physics::collisions::{BspCollision, LevelHit};
use crate::render_methods::render_method_forms::{BitmapUse, FinishedRenderMethod, MethodPlace};
use crate::render_methods::render_method_types::Gen3Value;
use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_lightmap::{AirProbe, LightmapBsp, LightmapKind, LightmapRecordKind, PerVertexBlock, PerVertexEncoding};
use crate::scenario::scenario_lightmap_reach::ReachBspLightingCache;
use crate::scenario::scenario_zone_state::{BspLightingInfo, Level};
use crate::structures::structures::{LightmappingPolicy, StructureBspModel};
use crate::tag_files::runtime_tag::{BuildContext, Keep, RuntimeTag, layer};
use crate::tag_files::{TagAddress, TagLoadError, Tags};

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
            StoredProbe::Reach(_) | StoredProbe::Halo4(_) => None,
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
        rgb_luminance_halo3([self.sh.0[0][0], self.sh.0[1][0], self.sh.0[2][0]])
    }
}

// ---------------------------------------------------------------- SH math

/// The order-3 basis at a direction (`sh_eval_direction`, Ares
/// `math/spherical_harmonics.cpp:22`; halo3.dll `sub_18026A5B0`, which works
/// the factors out with `sqrtf` at run time, in this order: ida_q_halo3_odst.md).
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
        5f32.sqrt() * (z * z * 3.0 - 1.0) * t2 / 4.0,
        -t13 * (x * z) / 2.0,
        15f32.sqrt() * (x * x - y * y) * t2 / 4.0,
    ]
}

/// Irradiance along a normal from nine terms (`ravi_order_3`, Ares
/// `math/spherical_harmonics.cpp:859`), as halo3.dll `0x18026AD1C` computes
/// it: its constants (0.282095 rounded, 0x3EA6C6C5, 0x3DA17B0B) and its
/// grouping of the linear term, `z·c2 − (y·c1 + x·c3)` (ida_q_halo3_odst.md).
pub fn ravi_order_3(n: [f32; 3], c: &[f32; 9]) -> f32 {
    let (x, y, z) = (n[0], n[1], n[2]);
    let quadratic = ((y * x) * c[4] - (z * y) * c[5]) - (z * x) * c[7];
    let linear = (z * c[2]) - ((y * c[1]) + (x * c[3]));
    ((quadratic * 0.273_136_9 + (linear * 0.325_735_24 + c[0] * 0.282_095)) + ((((z * 3.0) * z) - 1.0) * c[6]) * 0.078_847_97)
        + (((x * x) - (y * y)) * c[8]) * 0.136_568_46
}

/// A directional light of color `rgb` from `d` as nine terms a channel:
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
    unit_or_unchanged([-l(3), -l(1), l(2)])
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

/// One level of an image, every layer, kept as stored (compressed), with a
/// texel fetch that decodes only the block it needs: a level's lightmaps and
/// albedo maps stay at their file size.
#[derive(Debug, Clone)]
pub struct StoredTexels {
    pub format: BitmapFormat,
    pub width: u32,
    pub height: u32,
    /// Layers of an array, slices of a volume, else 1.
    pub layers: u32,
    level: Arc<StoredTexelLevel>,
}

#[derive(Debug)]
struct StoredTexelLevel {
    format: BitmapFormat,
    size: [u32; 3],
    /// The level of each layer, one after another.
    bytes: TagBytes,
    layer_bytes: usize,
    palette: P8Palette,
}

impl RuntimeTag for StoredTexelLevel {
    /// Resolved image index and exact mip of the whole image.
    type Params = (u32, u32);
    const LAYER: u8 = layer::CHAIN;
    const KEEP: Keep = Keep::WhileHeld;

    fn build(cx: &BuildContext<'_>, &(image, mip): &Self::Params) -> Result<Self, TagLoadError> {
        let header = cx.runtime::<BitmapHeader>(cx.key(), &())?;
        let levels = header.levels(image);
        let level = levels.get(mip as usize).ok_or(TagLoadError::NoReference)?;
        Self::read(cx, cx.key(), level)
    }

    fn heap_bytes(&self) -> usize {
        self.bytes.len()
    }
}

impl StoredTexels {
    /// The largest level of image `number` of a bitmap, a number past the last
    /// image being the game's rule. What cannot be read is noted.
    pub fn load<'a>(tags: &Tags, bitmap: impl Into<TagAddress<'a>>, number: u32) -> Option<StoredTexels> {
        let bitmap = tags.noted(tags.key(bitmap))?;
        let header = tags.noted(tags.runtime::<BitmapHeader>(&bitmap, &()))?;
        let (image, _) = header.image(number, tags.rules().bitmaps.past_end)?;
        Self::load_mip(tags, &bitmap, image, 0)
    }

    /// One exact mip of a resolved image, including every layer.
    pub(crate) fn load_mip(tags: &Tags, bitmap: &TagKey, image: u32, mip: u32) -> Option<Self> {
        let level = tags.noted(tags.runtime::<StoredTexelLevel>(bitmap, &(image, mip)))?;
        Some(Self::from_level(level))
    }

    /// A caller-selected span, which can be only the first face, layer or slice.
    pub(crate) fn load_level(tags: &Tags, bitmap: &TagKey, level: &StoredLevel) -> Option<StoredTexels> {
        tags.noted(StoredTexelLevel::read(tags, bitmap, level)).map(|level| Self::from_level(Arc::new(level)))
    }

    fn from_level(level: Arc<StoredTexelLevel>) -> Self {
        let [width, height, layers] = level.size;
        Self { format: level.format, width, height, layers, level }
    }
}

impl StoredTexelLevel {
    fn read(tags: &Tags, bitmap: &TagKey, level: &StoredLevel) -> Result<Self, TagLoadError> {
        let bytes = tags.read_data(&level.at)?;
        Self::of_level(level, bytes).map_err(|why| TagLoadError::NotUsable { file: format!("{}.bitmap", bitmap.name), why: why.into() })
    }

    fn of_level(level: &StoredLevel, bytes: TagBytes) -> Result<Self, String> {
        const TOO_SHORT: &str = "a level has fewer bytes than its size asks for";
        let (width, height, palette) = (level.width, level.height, level.palette);
        let layers = level.layers.max(1).saturating_mul(level.depth.max(1));
        let (format, bytes) = match &level.encoding {
            PixelEncoding::Plain => {
                let one = level.format.level_bytes(width, height) as usize;
                (level.format, side_by_side(bytes, one, layers as usize).ok_or(TOO_SHORT)?)
            }
            PixelEncoding::Tiled(tiling) => {
                (level.format, TagBytes::of(tiling.linear_level(&bytes, level.level).map_err(|error| error.to_string())?))
            }
            // The first has no block a reader knows, the second is made again
            // from the artist's picture: either is kept decoded.
            PixelEncoding::BigEndian(_) | PixelEncoding::Plate { .. } => {
                let mut texels = decode_level(level, &bytes).map_err(|error| error.to_string())?.rgba;
                texels.as_chunks_mut::<4>().0.iter_mut().for_each(|[red, _, blue, _]| std::mem::swap(red, blue));
                (BitmapFormat::A8r8g8b8, TagBytes::of(texels))
            }
        };
        Self::of_bytes(format, [width, height, layers], bytes, palette).ok_or_else(|| TOO_SHORT.to_owned())
    }

    /// `None`: a format without blocks to read, or too few bytes.
    fn of_bytes(format: BitmapFormat, size: [u32; 3], bytes: TagBytes, palette: P8Palette) -> Option<Self> {
        format.block_dims_and_size()?;
        let [width, height, layers] = size;
        let layer_bytes = format.level_bytes(width, height) as usize;
        (bytes.len() >= layer_bytes.checked_mul(layers as usize)?).then_some(Self { format, size, bytes, layer_bytes, palette })
    }
}

impl StoredTexels {
    /// Texel `(x, y)` of `layer`, RGBA in `[0, 1]`.
    pub fn texel(&self, layer: u32, x: u32, y: u32) -> Option<[f32; 4]> {
        Some(self.texel_rgba8(layer, x, y, self.format)?.map(|v| f32::from(v) / 255.0))
    }

    /// [`Self::texel`] with a `r5g6b5` word's channels divided by their own
    /// largest value, 31, 63 and 31, as the Halo 4 family's CPU sampler does
    /// (Halo 2 Anniversary Sapien `0x14053C210`, its case at `0x14053C415`;
    /// Halo 4 Sapien `0x14053DC70`, `0x14053DE75`). [`Self::texel`] widens the
    /// word to bytes first, which is a different number for most words.
    pub fn texel_unorm565(&self, layer: u32, x: u32, y: u32) -> Option<[f32; 4]> {
        if self.format != BitmapFormat::R5g6b5 {
            return self.texel(layer, x, y);
        }
        if layer >= self.layers || x >= self.width || y >= self.height {
            return None;
        }
        let at = layer as usize * self.level.layer_bytes + (y as usize * self.width as usize + x as usize) * size_of::<u16>();
        let word = u16::from_le_bytes(*self.level.bytes.get(at..)?.first_chunk()?);
        Some([f32::from(word >> 11) / 31.0, f32::from((word >> 5) & 63) / 63.0, f32::from(word & 31) / 31.0, 1.0])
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
        let start = layer as usize * self.level.layer_bytes + block * bb as usize;
        let raw = self.level.bytes.get(start..start + bb as usize)?;
        // A probe can make thousands of these single-texel queries. One
        // decoded block fits on the stack, including both BC5 variants.
        let mut rgba = [0; 64];
        decode_block_rgba8(format, raw, self.level.palette, &mut rgba).ok()?;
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
        StoredTexelLevel::of_bytes(format, [width, height, layers], TagBytes::of(bytes), P8Palette::Halo2)
            .map(|level| Self::from_level(Arc::new(level)))
    }

    /// The one texel under `uv` (point sampling: the texel whose square holds
    /// it). `wrap` repeats the image, else coordinates clamp to its edge
    /// `[inferred: G 0x180246C70 not read]`.
    pub fn texel_at(&self, layer: u32, uv: [f32; 2], wrap: bool) -> Option<[f32; 4]> {
        let (x, y) = self.texel_coordinates(uv, wrap)?;
        self.texel(layer, x, y)
    }
}

/// The `layers` layers of one level without what an array with mips keeps
/// between them: there each layer's whole chain stands together, so the layers
/// of a level start equally far apart, the last ending where `bytes` end.
fn side_by_side(bytes: TagBytes, layer_bytes: usize, layers: usize) -> Option<TagBytes> {
    let apart = bytes.len().checked_sub(layer_bytes)?.checked_div(layers.checked_sub(1)?).unwrap_or(layer_bytes);
    if apart == layer_bytes {
        return Some(bytes.detached());
    }
    if apart < layer_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(layer_bytes * layers);
    for layer in 0..layers {
        out.extend_from_slice(bytes.get(layer * apart..layer * apart + layer_bytes)?);
    }
    Some(TagBytes::of(out))
}

// ---------------------------------------------------------------- a loaded BSP

/// Everything a game's samplers hold of a loaded BSP. All `Arc`s of the
/// level, made once and kept by the object lighting.
#[derive(Clone)]
pub struct SampledBsp {
    pub index: BspIndex,
    pub structure: Arc<StructureBspModel>,
    pub geometry: LevelGeometry,
    pub lightmap: Option<Arc<LightmapBsp>>,
    /// The level's scenario: its skies, and what its flags say of the rays.
    pub(crate) scenario: Arc<ScenarioModel>,
    /// Its collision in the level, with the shapes of merged prefabs.
    pub(crate) collision: Option<Arc<BspCollision>>,
    pub(crate) lighting_info: BspLightingInfo,
    pub(crate) reach_lighting: Option<Arc<ReachBspLightingCache>>,
}

impl std::fmt::Debug for SampledBsp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampledBsp").field("index", &self.index).finish_non_exhaustive()
    }
}

/// The level's loaded BSPs, for the `*_sampling_load` of its game.
pub fn sampled_bsps(level: &Level) -> Vec<SampledBsp> {
    level
        .bsps
        .iter()
        .map(|bsp| SampledBsp {
            index: bsp.index,
            structure: Arc::clone(&bsp.structure),
            geometry: bsp.geometry.clone(),
            lightmap: bsp.lightmap.clone(),
            scenario: Arc::clone(&level.scenario),
            collision: level.collision.bsp(bsp.index).cloned(),
            lighting_info: bsp.lighting_info.clone(),
            reach_lighting: bsp.reach_lighting.clone(),
        })
        .collect()
}

impl SampledBsp {
    /// Mesh `mesh` for reading; a level's is one piece.
    pub(crate) fn mesh(&self, mesh: u16) -> Option<RenderMeshView<'_>> {
        self.geometry.mesh(usize::from(mesh))?.pieces.first().map(GeometryPiece::view)
    }

    /// The cluster that draws `mesh`.
    fn cluster_of(&self, mesh: u16) -> Option<u16> {
        match self.geometry.owners.get(usize::from(mesh))? {
            MeshOwner::Cluster(cluster) => Some(*cluster).filter(|&cluster| usize::from(cluster) < self.structure.clusters.len()),
            MeshOwner::InstanceDefinition(_) => None,
        }
    }

    /// The lightmap coordinates an instance has for itself, two reals a
    /// vertex. `None`: it has none.
    pub(crate) fn instance_texcoords<'a>(&self, lightmap: &'a LightmapBsp, instance: usize) -> Option<&'a VertexRange> {
        let stream = match SampleRules::of(self.structure.game).texcoords {
            InstanceTexcoords::ByBlock => usize::from(self.structure.instances.get(instance)?.lightmap_texcoord_block?),
            InstanceTexcoords::ByInstance => instance,
            InstanceTexcoords::None => return None,
        };
        lightmap.per_instance_uvs.get(stream).filter(|texcoords| !texcoords.is_empty())
    }

    /// Halo 3's `use eldo-like objects lighting sampling`; ODST's is not read.
    fn eldo_like(&self) -> bool {
        self.structure.game == GameId::Halo3 && self.scenario.settings.flags.eldo_like_object_lighting
    }
}

// ---------------------------------------------------------------- a hit's triangle

/// Where the games part between a collision hit and the light there. What a
/// lightmap texel or a vertex holds, and what lights a BSP without a lightmap,
/// is in each game's own file: there also stands that Halo 3 and ODST blend a
/// triangle's three vertices, and that Reach (0x1405287A0), Halo 4
/// (0x140595900) and Halo 2 Anniversary (0x1405938B0) take the nearest alone.
#[derive(Clone, Copy, Debug)]
struct SampleRules {
    material: MaterialRule,
    texcoords: InstanceTexcoords,
}

/// `find_render_method_index_from_collision`: which part gives a surface its
/// material when its triangles lie in several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaterialRule {
    /// The first triangle that lies in a part.
    FirstTriangle,
    /// The same, passing over parts without a material.
    MaterialInTriangleOrder,
    /// The first part with a material that holds any of the triangles.
    MaterialInPartOrder,
}

/// Which of [`LightmapBsp::per_instance_uvs`] an instance has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InstanceTexcoords {
    /// Its `lightmap texcoord block index` names it.
    ByBlock,
    /// They are counted as the instances are.
    ByInstance,
    None,
}

impl SampleRules {
    const fn of(game: GameId) -> Self {
        let (material, texcoords) = match game {
            // Their collision surfaces name no drawn triangles: a ray of
            // theirs finds its triangle through the leaf it ends in.
            GameId::HaloCe | GameId::Halo2 => (MaterialRule::FirstTriangle, InstanceTexcoords::None),
            // H3 0x1404640A0.
            GameId::Halo3 | GameId::Halo3Odst => (MaterialRule::MaterialInTriangleOrder, InstanceTexcoords::ByBlock),
            // Reach 0x1405275D0.
            GameId::HaloReach | GameId::CampaignEvolved => (MaterialRule::FirstTriangle, InstanceTexcoords::ByInstance),
            // H4 0x140597140.
            GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => (MaterialRule::MaterialInPartOrder, InstanceTexcoords::ByInstance),
        };
        Self { material, texcoords }
    }
}

/// What a light ray meets on the level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderTriangleHit {
    pub bsp: BspIndex,
    /// Its number in the BSP's [`LevelGeometry`].
    pub mesh: u16,
    pub instance: Option<u32>,
    /// Its number in the mesh.
    pub triangle: u32,
    /// Of the triangle's three vertices.
    pub weights: [f32; 3],
    /// The part that draws the triangle, by its place in the mesh's piece.
    pub part: Option<u16>,
    /// The surface's structure material ([`render_method_of`]), which is not
    /// always this part's.
    pub material: Option<u16>,
    /// In the world.
    pub point: [f32; 3],
    /// The vertices' normals blended, as they come out: not of unit length,
    /// and in the instance's own space on an instance. The game's bounce light
    /// reads them so (Ares `geometry_sampling.cpp:1076`).
    pub normal: [f32; 3],
}

/// Which triangle of a collision surface a point is on, by the game's rule.
/// `None` for Halo CE and Halo 2, whose surfaces name no triangles
/// ([`crate::geometry::geometry_sampling_halo1::structure_test_vector`],
/// [`crate::geometry::geometry_sampling_halo2::find_render_triangle`]).
pub fn render_triangle_at(bsps: &[SampledBsp], hit: &LevelHit) -> Option<RenderTriangleHit> {
    let bsp = bsps.iter().find(|bsp| bsp.index == hit.bsp)?;
    sampled_triangle(bsp, hit, bsp.eldo_like()).map(|found| found.hit)
}

/// The part whose material a surface has. `triangles`: the surface's list, in
/// its order.
///
/// Halo 3, ODST and Reach (H3 0x1404640A0, Reach 0x1405275D0): the first
/// **triangle** that lies in a part gives it; in Halo 3 and ODST a part with
/// material -1 does not end the search. Halo 4 and Halo 2 Anniversary (H4
/// 0x140597140): the first **part**, in mesh order, that holds any of them and
/// has a material.
pub fn render_method_of(game: GameId, parts: &[RenderMeshPart], triangles: impl Iterator<Item = u32> + Clone) -> Option<u16> {
    part_material(SampleRules::of(game).material, parts, triangles).flatten()
}

/// [`render_method_of`]; `Some(None)` where a part without a material ended the
/// search.
fn part_material(rule: MaterialRule, parts: &[RenderMeshPart], mut triangles: impl Iterator<Item = u32> + Clone) -> Option<Option<u16>> {
    let material = |part: &RenderMeshPart| Some(part.material_index).filter(|&material| material != u16::MAX);
    match rule {
        MaterialRule::FirstTriangle => triangles.find_map(|triangle| parts.iter().find(|part| holds(part, triangle)).map(material)),
        MaterialRule::MaterialInTriangleOrder => {
            triangles.find_map(|triangle| parts.iter().filter(|part| holds(part, triangle)).find_map(material)).map(Some)
        }
        MaterialRule::MaterialInPartOrder => {
            parts.iter().filter(|part| triangles.clone().any(|triangle| holds(part, triangle))).find_map(material).map(Some)
        }
    }
}

/// Whether `part` draws triangle `triangle` of its mesh.
fn holds(part: &RenderMeshPart, triangle: u32) -> bool {
    let index = triangle.checked_mul(3).and_then(|index| index.checked_sub(part.index_start));
    index.is_some_and(|into| into < part.index_count)
}

/// A [`RenderTriangleHit`] with what a sampler reads there.
#[derive(Clone, Copy)]
pub(crate) struct SampledTriangle<'a> {
    pub(crate) hit: RenderTriangleHit,
    /// The cluster that draws it; `None` on an instance.
    pub(crate) cluster: Option<u16>,
    pub(crate) view: RenderMeshView<'a>,
    /// The triangle's vertices.
    pub(crate) vertices: [u32; 3],
    /// How far inside the triangle the point is: about zero or above when it
    /// lies in it.
    pub(crate) margin: f32,
}

impl<'a> SampledTriangle<'a> {
    /// A value of the three vertices at the point.
    pub(crate) fn blend<const N: usize>(&self, value: impl Fn(u32) -> [f32; N]) -> [f32; N] {
        blend_corners(self.vertices.map(value), self.hit.weights)
    }

    pub(crate) fn texcoord(&self) -> [f32; 2] {
        self.blend(|vertex| self.view.texcoord(vertex))
    }

    /// The lightmap coordinates at the point: `own` where an instance has them
    /// for itself, else the mesh's.
    pub(crate) fn lightmap_texcoord(&self, own: Option<&VertexRange>) -> Option<[f32; 2]> {
        let Some(own) = own else { return Some(self.blend(|vertex| self.view.lightmap_texcoord(vertex))) };
        let [a, b, c] = self.vertices.map(|vertex| texcoord_at(own, vertex));
        Some(blend_corners([a?, b?, c?], self.hit.weights))
    }

    /// The part that draws the triangle.
    pub(crate) fn part(&self) -> Option<&'a RenderMeshPart> {
        self.view.piece.parts.get(usize::from(self.hit.part?))
    }
}

fn blend_corners<const N: usize>([a, b, c]: [[f32; N]; 3], [_, s, t]: [f32; 3]) -> [f32; N] {
    std::array::from_fn(|k| shade(a[k], b[k], c[k], s, t))
}

/// Entry `vertex` of a stream of two reals a vertex.
fn texcoord_at(texcoords: &VertexRange, vertex: u32) -> Option<[f32; 2]> {
    let start = (vertex as usize).checked_mul(8)?;
    match texcoords.bytes().get(start..start.checked_add(8)?)?.as_chunks::<4>().0 {
        [u, v] => Some([f32::from_le_bytes(*u), f32::from_le_bytes(*v)]),
        _ => None,
    }
}

/// A triangle of a surface's list with the point in it.
#[derive(Clone, Copy)]
struct Picked {
    mesh: u16,
    triangle: u32,
    margin: f32,
    /// The weights of the second and the third vertex.
    s: f32,
    t: f32,
}

/// The drawn triangle under a collision hit, on the structure or an instance.
/// `eldo`: an instance's is searched in its mesh
/// ([`LevelSampling::eldo_instance_triangles`]).
pub(crate) fn sampled_triangle<'a>(bsp: &'a SampledBsp, hit: &LevelHit, eldo: bool) -> Option<SampledTriangle<'a>> {
    let structure = &*bsp.structure;
    let surface = hit.surface as usize;
    let (picked, material) = match hit.instance {
        Some(instance) => {
            let placed = structure.instances.get(usize::from(instance))?;
            let definition = structure.definitions.get(usize::from(placed.definition?))?;
            let mesh = definition.mesh?;
            let view = bsp.mesh(mesh)?;
            let (point, _) = to_local(&placed.transform, hit.point.to_array(), [0.0; 3]);
            let point = point.to_array();
            match &hit.havok {
                // A Havok hit names its triangles itself.
                Some(havok) => {
                    let triangles = bsp.collision.as_ref().map_or(&[][..], |collision| collision.instances.havok.render_triangles(havok));
                    let (triangle, s, t) = closest_render_triangle(view, triangles, point)?;
                    let material = render_method_of(structure.game, &view.piece.parts, triangles.iter().map(|&triangle| u32::from(triangle)));
                    (Picked { mesh, triangle, margin: 0.0, s, t }, material)
                }
                None if eldo => {
                    let (triangle, margin, s, t) = eldo_instance_triangle(view, point)?;
                    (Picked { mesh, triangle, margin, s, t }, None)
                }
                None => {
                    let listed = definition.surfaces.of(surface);
                    (best_triangle(bsp, listed, point)?, surface_material(bsp, listed))
                }
            }
        }
        None => {
            let listed = structure.surfaces.of(surface);
            (best_triangle(bsp, listed, hit.point.to_array())?, surface_material(bsp, listed))
        }
    };
    let Picked { mesh, triangle, margin, s, t } = picked;
    let view = bsp.mesh(mesh)?;
    let vertices = vertices_of(view, triangle)?;
    let weights = [(1.0 - s) - t, s, t];
    let hit = RenderTriangleHit {
        bsp: hit.bsp,
        mesh,
        instance: hit.instance.map(u32::from),
        triangle,
        weights,
        part: view.part_of(triangle),
        material,
        point: hit.point.to_array(),
        normal: blend_corners(vertices.map(|vertex| view.normal(vertex)), weights),
    };
    let cluster = if hit.instance.is_none() { bsp.cluster_of(mesh) } else { None };
    Some(SampledTriangle { hit, cluster, view, vertices, margin })
}

/// The vertices of a triangle the mesh has.
pub(crate) fn vertices_of(view: RenderMeshView<'_>, triangle: u32) -> Option<[u32; 3]> {
    if triangle >= view.triangle_count() {
        return None;
    }
    let vertices = view.triangle(triangle);
    vertices.iter().all(|&vertex| vertex < view.vertex_count()).then_some(vertices)
}

/// The best triangle of a surface's list for `point` in the mesh's space: the
/// first whose margin is above −1e-4, else the one with the largest (Ares
/// `:223–258`, Reach 0x1405278F0).
fn best_triangle(bsp: &SampledBsp, listed: &[(u16, u32)], point: [f32; 3]) -> Option<Picked> {
    let mut best: Option<Picked> = None;
    for &(mesh, triangle) in listed {
        let Some(view) = bsp.mesh(mesh) else { continue };
        let Some(vertices) = vertices_of(view, triangle) else { continue };
        let [p0, p1, p2] = vertices.map(|vertex| view.position(vertex));
        let (margin, s, t) = point_in_triangle3d(point, p0, p1, p2);
        if best.is_none_or(|best| margin > best.margin) {
            best = Some(Picked { mesh, triangle, margin, s, t });
            if margin > -0.0001 {
                break;
            }
        }
    }
    best
}

/// [`render_method_of`] a list that can go through several clusters' meshes.
fn surface_material(bsp: &SampledBsp, listed: &[(u16, u32)]) -> Option<u16> {
    let rule = SampleRules::of(bsp.structure.game).material;
    let runs = listed.chunk_by(|(mesh, _), (next, _)| mesh == next);
    let mut materials = runs.filter_map(|run| {
        let (mesh, _) = run.first()?;
        part_material(rule, &bsp.mesh(*mesh)?.piece.parts, run.iter().map(|&(_, triangle)| triangle))
    });
    materials.next().flatten()
}

// ---------------------------------------------------------------- per-BSP data

/// The first `N` integers that `R` wants, of every row of the block at `path`;
/// −1 where a row has none.
pub(crate) fn int_rows<R: Reads, const N: usize>(s: &TagStruct<'_>, path: &str) -> Vec<[i64; N]> {
    let Some(block) = s.field_path(path).and_then(|field| field.as_block()).filter(|block| !block.is_empty()) else { return Vec::new() };
    let plan = block.plan::<R>();
    let columns: [_; N] = std::array::from_fn(|field| block.column(&plan, field));
    let read = |row: usize, field: usize| match &columns[field] {
        Some(column) => column.int(row),
        None => {
            let value = block.element(row).and_then(|row| row.planned(&plan, field)?.value()?.int_any());
            value.map_or(-1, |value| value as i64)
        }
    };
    (0..block.len()).map(|row| std::array::from_fn(|field| read(row, field))).collect()
}

/// A structure `collision materials` element.
#[derive(Debug, Clone, Default)]
pub struct CollisionMaterialInfo {
    pub render_method: Option<TagReference>,
    pub runtime_global_material: i16,
    pub seam_mapping: Option<u16>,
    /// `flags`' `is seam`: Reach onward.
    pub is_seam: bool,
}

/// What the sampler reads of a material's albedo (`sample_diffuse_textures`,
/// Ares `:2114`): a terrain's blend map and up to four base maps, or one base
/// map and its albedo color. Indices are into [`LevelSampling::textures`].
#[derive(Debug, Clone)]
pub enum MaterialAlbedo {
    Single { base: Option<DiffuseMap>, color: [f32; 3] },
    Blend { blend: DiffuseMap, bases: [Option<DiffuseMap>; 4] },
}

/// A surface may tile the same bitmap differently in each material slot.
#[derive(Debug, Clone, Copy)]
pub struct DiffuseMap {
    pub texture: usize,
    pub transform: [f32; 4],
    pub curve: BitmapCurve,
}

impl DiffuseMap {
    fn sample(self, textures: &[StoredTexels], [u, v]: [f32; 2]) -> Option<[f32; 4]> {
        let [sx, sy, x, y] = self.transform;
        let mut sample = textures.get(self.texture)?.texel_at(0, [u * sx + x, v * sy + y], true)?;
        // Reach Sapien bitmap_2d_get_real_pixel (0x1404D1F00) leaves the
        // fourth blend weight alone. Its sRGB case is a plain power of 2.2.
        for c in &mut sample[..3] {
            *c = match self.curve {
                BitmapCurve::Srgb => c.powf(2.2),
                curve => super::material_albedo_halo4::apply_curve(curve, *c),
            };
        }
        Some(sample)
    }
}

/// A sky's lighting: its render model's `default lightprobe` and its last
/// `sky lights` element (`lights_sky_lighing_at_point_new` Ares
/// `objects/object_lights.cpp:688`; `get_sun_constants_from_sky` Ares
/// `sky_atm/atmosphere.cpp:353`).
#[derive(Debug, Clone, Default)]
pub struct SkyLighting {
    pub probe: Option<Sh9Rgb>,
    /// Direction and color (`intensity × solid angle × 0.2`; the
    /// `g_render_light_intensity` factor taken as 1 `[inferred]`).
    pub sun: Option<([f32; 3], [f32; 3])>,
}

impl SkyLighting {
    /// The sun, default white and straight down (`get_sun_constants_from_sky`).
    pub fn sun_or_default(&self) -> ([f32; 3], [f32; 3]) {
        self.sun.unwrap_or(([0.0, 0.0, -1.0], [1.0; 3]))
    }
}

/// One loaded BSP with the pixels its samples read.
#[derive(Debug, Clone)]
pub struct BspSampling {
    pub level: SampledBsp,
    pub lightprobe: Option<StoredTexels>,
    pub intensity: Option<StoredTexels>,
    /// Per structure material.
    pub albedo: Vec<Option<MaterialAlbedo>>,
}

/// What Halo 3's and ODST's samplers hold, and the surfaces' albedo Reach's
/// reads.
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
    /// instance hit takes its triangle from a search of the instance mesh,
    /// not from the definition's surface to triangle mapping (which such
    /// levels' instance definitions leave empty), and no render method
    /// (`geometry_test_collision_result` halo3.dll `0x180228CD0`, the branch
    /// at `0x18022910B`; `find_render_method_index_from_collision`
    /// `0x1802286C0` returns NONE for an instance under the flag).
    pub eldo_instance_triangles: bool,
}

impl LevelSampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&BspSampling> {
        self.bsps.iter().find(|bsp| bsp.level.index == index)
    }
}

/// The render model a sky's scenery shows, without its geometry.
pub(crate) fn sky_render_model(tags: &Tags, sky: &TagReference) -> Option<TagSkim> {
    let scenery = tags.noted(tags.tag(sky))?;
    let model = tags.noted(tags.tag(object_struct(scenery.root(), 0)?.reference("model")?))?;
    tags.noted(tags.skim(model.root().reference("render model")?))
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
fn sky_lighting(tags: &Tags, sky: Option<&TagReference>) -> SkyLighting {
    let Some(model) = sky.and_then(|sky| sky_render_model(tags, sky)) else { return SkyLighting::default() };
    let root = model.root();
    let sun = root.elements("sky lights").last().map(|light| {
        let direction = light.read_vec3("direction").to_array();
        let scale = light.read_real("solid angle").unwrap_or(0.0) * 0.2;
        (direction, light.read_vec3("intensity").to_array().map(|channel| channel * scale))
    });
    SkyLighting { probe: render_model_default_lightprobe(&root), sun }
}

/// Everything the sampler reads beyond the forms it is given: per BSP the two
/// lightmap bitmaps and the materials' albedo, per scenario sky its probe and
/// sun.
pub fn level_sampling_load(bsps: Vec<SampledBsp>, tags: &Tags) -> LevelSampling {
    let Some(first) = bsps.first() else { return LevelSampling::default() };
    let scenario = Arc::clone(&first.scenario);
    let eldo = first.eldo_like();
    let mut maps = DiffuseMaps { tags, textures: Vec::new(), places: HashMap::new() };
    let bsps = bsps
        .into_iter()
        .map(|level| {
            let (mut lightprobe, mut intensity) = (None, None);
            if let Some(LightmapKind::Halo3Sh { lightprobe: probes, intensity: dominant, .. }) = level.lightmap.as_deref().map(|lightmap| &lightmap.kind) {
                lightprobe = StoredTexels::load(tags, probes, 0);
                intensity = StoredTexels::load(tags, dominant, 0);
            }
            let albedo = if surfaces_have_diffuse_maps(level.structure.game)
                && (level.structure.game != GameId::HaloReach || level.lightmap.is_some())
            {
                maps.for_bsp(&level)
            } else {
                Vec::new()
            };
            BspSampling { level, lightprobe, intensity, albedo }
        })
        .collect();
    let skies = if skies_have_probes(scenario.game) {
        scenario.skies.iter().map(|sky| sky_lighting(tags, sky.sky.as_ref())).collect()
    } else {
        Vec::new()
    };
    LevelSampling {
        bsps,
        skies,
        textures: maps.textures,
        render_only_bsps: scenario.game == GameId::Halo3 && !eldo,
        eldo_instance_triangles: eldo,
    }
}

/// Whether a sky's light is a probe of nine terms ([`SkyLighting`]). Reach's is
/// a dual vMF, which its own sampler holds, and Halo 4 asks no sky.
const fn skies_have_probes(game: GameId) -> bool {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => true,
        GameId::HaloCe
        | GameId::Halo2
        | GameId::HaloReach
        | GameId::CampaignEvolved
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::Halo5
        | GameId::HaloCeSpeartest => false,
    }
}

/// Whether `sample_diffuse_textures` reads a material's own maps by name. Halo
/// 4 and Halo 2 Anniversary layer them by the material's properties
/// ([`crate::geometry::material_albedo_halo4`]); the older two have a map of
/// their shaders.
const fn surfaces_have_diffuse_maps(game: GameId) -> bool {
    match game {
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved => true,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    }
}

/// The albedo maps of a level's materials, each loaded once.
struct DiffuseMaps<'a> {
    tags: &'a Tags,
    textures: Vec<StoredTexels>,
    /// A blend mask and a base can use different mips of the same image.
    places: HashMap<(TagKey, u32, u32), Option<(usize, BitmapCurve)>>,
}

impl DiffuseMaps<'_> {
    /// A sampled material comes from a drawn part. Unreferenced palette
    /// entries cannot return a color, so leave their slots empty.
    fn for_bsp(&mut self, bsp: &SampledBsp) -> Vec<Option<MaterialAlbedo>> {
        let meshes = std::iter::once(&bsp.geometry.drawn).chain(&bsp.geometry.prefabs).flat_map(|geometry| geometry.meshes.iter());
        let parts = meshes.filter_map(|mesh| mesh.pieces.first()).flat_map(|piece| piece.parts.iter());
        let mut used = vec![false; bsp.structure.materials.len()];
        for part in parts.filter(|part| part.index_count != 0) {
            if let Some(used) = used.get_mut(usize::from(part.material_index)) {
                *used = true;
            }
        }
        bsp.structure
            .materials
            .iter()
            .zip(used)
            .map(|(material, used)| if used && !self.tags.is_cancelled() { self.albedo(material) } else { None })
            .collect()
    }

    /// The map a material binds as `name`.
    fn bound(&mut self, material: &FinishedRenderMethod, name: &str) -> Option<DiffuseMap> {
        let parameter = material.parameter(name)?;
        let bound = parameter.bitmap.as_ref()?;
        let BitmapUse::Tag(bitmap) = &bound.bitmap else { return None };
        let (tags, textures) = (self.tags, &mut self.textures);
        // Reach Sapien 0x14052BB60 asks for mip 3 only on the blend map.
        // 0x140B277C0 applies the slot's scale and translation before wrapping.
        let reach = tags.game() == Some(GameId::HaloReach);
        let mip = if reach && name == "blend_map" { 3 } else { 0 };
        let (texture, curve) = (*self.places.entry((bitmap.clone(), bound.image, mip)).or_insert_with(|| {
            if !reach {
                textures.push(StoredTexels::load(tags, bitmap, bound.image)?);
                return Some((textures.len() - 1, BitmapCurve::Linear));
            }
            let header = tags.noted(tags.runtime::<BitmapHeader>(bitmap, &()))?;
            let (image, _) = header.image(bound.image, tags.rules().bitmaps.past_end)?;
            let level = header.first_part_of_level(image, mip)?;
            textures.push(StoredTexels::load_level(tags, bitmap, &level)?);
            Some((textures.len() - 1, level.curve))
        }))?;
        let transform = match &parameter.value {
            Gen3Value::Floats(row) if reach => *row,
            _ => [1.0, 1.0, 0.0, 0.0],
        };
        Some(DiffuseMap { texture, transform, curve })
    }

    /// A material's albedo inputs: `blend_map` with `base_map_m_0..3`
    /// (terrain), else `base_map` and `albedo_color` (what the postprocess's
    /// `_query_blend_map`, `_query_albedo_base_map_0..3` and
    /// `_query_albedo_color` name `[inferred: by parameter name]`).
    fn albedo(&mut self, material: &TagReference) -> Option<MaterialAlbedo> {
        let material = self.tags.noted(self.tags.runtime::<FinishedRenderMethod>(material, &MethodPlace::Tag))?;
        if let Some(blend) = self.bound(&material, "blend_map") {
            let bases = ["base_map_m_0", "base_map_m_1", "base_map_m_2", "base_map_m_3"].map(|name| self.bound(&material, name));
            return Some(MaterialAlbedo::Blend { blend, bases });
        }
        let base = self.bound(&material, "base_map");
        let color = match material.parameter("albedo_color").map(|parameter| (&parameter.value, parameter.animations.is_empty())) {
            Some((Gen3Value::Floats([red, green, blue, _]), true)) => [*red, *green, *blue],
            _ => [1.0; 3],
        };
        Some(MaterialAlbedo::Single { base, color })
    }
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
    /// The structure material of the hit surface (`m_render_method_index`).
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
    const EPS: f32 = 0.0001;
    let v3 = minus(point, p0);
    let e0 = minus(p1, p0);
    let e1 = minus(p2, p0);
    let n = cross(e0, e1);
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

/// One per-vertex probe: dominant intensity, then the red, the green and the
/// blue channel's four terms.
fn per_vertex_probe(block: &PerVertexBlock, vertex: u32) -> Option<[f32; 15]> {
    if block.encoding != PerVertexEncoding::Halo3Halves {
        return None;
    }
    Some(block.words::<15>(vertex as usize)?.map(half_to_f32))
}

/// The three vertices' probes blended (`geometry_test_triangle`, Ares
/// `:1030`, G `0x18048D290`).
fn per_vertex_light(block: &PerVertexBlock, found: &SampledTriangle<'_>) -> Option<([f32; 3], [[f32; 4]; 3])> {
    let [a, b, c] = found.vertices.map(|vertex| per_vertex_probe(block, vertex));
    let blended = blend_corners([a?, b?, c?], found.hit.weights);
    let terms = std::array::from_fn(|channel| std::array::from_fn(|term| blended[3 + channel * 4 + term]));
    Some(([blended[0], blended[1], blended[2]], terms))
}

/// The instance triangle `geometry_test_collision_result` takes under `use
/// eldo-like objects lighting sampling` (halo3.dll `0x18022910B`): every
/// triangle of every part of the instance mesh, in order, is tested by
/// `0x18022A198` against `point` (the hit in the mesh's space); the last
/// one that passes is kept, and the search stops at one whose plane lies
/// under 0.001 from the point. Returns the triangle's number and its place
/// under the point as [`point_in_triangle3d`] gives it.
fn eldo_instance_triangle(view: RenderMeshView<'_>, point: [f32; 3]) -> Option<(u32, f32, f32, f32)> {
    let mut found = None;
    let triangles = view.piece.parts.iter().flat_map(|part| (part.index_start..part.index_start.saturating_add(part.index_count)).step_by(3));
    for triangle in triangles.map(|index| index / 3) {
        let Some(vertices) = vertices_of(view, triangle) else { continue };
        let corners = vertices.map(|vertex| view.position(vertex));
        let Some((distance, place)) = eldo_triangle_under(point, corners, || vertices.map(|vertex| view.normal(vertex)[2])) else { continue };
        found = Some((triangle, place.0, place.1, place.2));
        if distance < 0.001 {
            break;
        }
    }
    found
}

/// `0x18022A198`: whether `point` lies on an upward triangle. It must lie
/// within the triangle's box grown by 0.1 on each axis (`0x180228C64`), the
/// three vertex normals must have z ≥ 0.7 (`0.7 > z` rejects), the point must
/// lie within 0.1 of the plane and inside the three edges (`0x180229C30`), and
/// its weights must not both be zero (`0x180229F50`). Returns the distance from
/// the plane and [`point_in_triangle3d`]'s answer.
fn eldo_triangle_under(point: [f32; 3], corners: [[f32; 3]; 3], up: impl FnOnce() -> [f32; 3]) -> Option<(f32, (f32, f32, f32))> {
    let in_box = (0..3).all(|axis| {
        let [a, b, c] = corners.map(|corner| corner[axis]);
        point[axis] >= a.min(b).min(c) - 0.1 && point[axis] <= a.max(b).max(c) + 0.1
    });
    if !in_box || up().iter().any(|&z| z < 0.7) {
        return None;
    }
    let distance = eldo_plane_distance_inside(point, corners)?;
    let [p0, p1, p2] = corners;
    let place = point_in_triangle3d(point, p0, p1, p2);
    (place.1 != 0.0 || place.2 != 0.0).then_some((distance, place))
}

/// `0x180229C30`: the point's distance from the triangle's plane (unit
/// normal `n = (p1 − p0) × (p2 − p0)`) when it is within 0.1 and the point
/// passes the three edge tests as written there, `(n × (p1 − p0))·(q − p0)`,
/// `((p2 − p0) × n)·(q − p0)` and `(n × (p2 − p1))·(q − p1)` all ≥ 0; else
/// `None`.
fn eldo_plane_distance_inside(q: [f32; 3], p: [[f32; 3]; 3]) -> Option<f32> {
    let (e1, e2, e3) = (minus(p[1], p[0]), minus(p[2], p[0]), minus(p[2], p[1]));
    let n = cross(e1, e2);
    let length = dot(n, n).sqrt();
    let n = if length > 0.0 { n.map(|c| c / length) } else { n };
    let distance = dot(n, minus(q, p[0])).abs();
    let inside = dot(cross(n, e1), minus(q, p[0])) >= 0.0 && dot(cross(e2, n), minus(q, p[0])) >= 0.0 && dot(cross(n, e3), minus(q, p[1])) >= 0.0;
    (distance <= 0.1 && inside).then_some(distance)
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
fn has_valid_lightmap_geometry(bsp: &SampledBsp) -> bool {
    bsp.lightmap.is_some() && bsp.geometry.source != GeometrySource::Structure
}

/// The structure flags `geometry_test_vector` tests with: front faces,
/// `invisible` surfaces skipped, and the render-only BSPs under the scenario's
/// `use eldo-like objects lighting sampling` (halo3.dll `0x1802289E4`).
pub fn geometry_test_flags(sampling: &LevelSampling) -> CollisionTestFlags {
    let render_only = if sampling.render_only_bsps { CollisionTestFlags::RENDER_ONLY_BSPS } else { 0 };
    CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE | render_only)
}

/// `geometry_test_vector` (Ares `:466`, G `0x18048C300`): structure and
/// instances, front faces, invisible surfaces ignored; the hit's triangle and
/// its samples. `ignore_lightmap_samples` takes the triangle without the
/// lightmap data.
pub fn geometry_test_vector(level: &Level, sampling: &LevelSampling, start: RealPoint3d, v: RealVector3d, ignore_lightmap_samples: bool) -> TestOutcome {
    let Some(hit) = level.collision.test_vector(level.active, start, v, geometry_test_flags(sampling)) else { return TestOutcome::HitNothing };
    match geometry_test_collision_result(sampling, &hit, ignore_lightmap_samples) {
        Some(result) => TestOutcome::Success(result),
        None if hit.instance.is_some() => TestOutcome::HitInstanceButFailed(hit),
        None => TestOutcome::HitBspButFailed(hit),
    }
}

/// `geometry_test_collision_result` (Ares `:559`, `0x18048C620`): the hit's
/// triangle, its lightmap and surface coordinates, and its per-vertex or
/// single probe.
fn geometry_test_collision_result(sampling: &LevelSampling, hit: &LevelHit, ignore_lightmap_samples: bool) -> Option<GeometryTestResult> {
    let bsp = &sampling.bsp(hit.bsp)?.level;
    let lightmap = if ignore_lightmap_samples { None } else { Some(bsp.lightmap.as_deref()?) };
    let found = sampled_triangle(bsp, hit, sampling.eldo_instance_triangles)?;
    let mut result = GeometryTestResult {
        bsp: hit.bsp,
        instance: hit.instance,
        cluster: found.cluster,
        surface: hit.surface,
        point: hit.point,
        material: found.hit.material,
        surface_uv: found.texcoord(),
        surface_normal: found.hit.normal,
        epsilon: found.margin,
        ..GeometryTestResult::default()
    };
    match (hit.instance, lightmap) {
        (Some(instance), Some(lightmap)) => {
            let instance = usize::from(instance);
            if !instance_has_lighting_samples(lightmap, instance) {
                return None;
            }
            let record = lightmap.instances.get(instance)?;
            match bsp.structure.instances.get(instance)?.lightmapping_policy {
                LightmappingPolicy::PerPixelSeparate | LightmappingPolicy::PerPixelShared => {
                    let own = bsp.instance_texcoords(lightmap, instance)?;
                    result.has_per_pixel = true;
                    result.lightmap_uv = found.lightmap_texcoord(Some(own)).unwrap_or_default();
                }
                LightmappingPolicy::PerVertex => {
                    let block = lightmap.per_vertex.get(usize::from(record.pervertex_block?))?;
                    result.per_vertex = per_vertex_light(block, &found);
                }
                LightmappingPolicy::SingleProbe => {
                    result.single_probe = Some(*lightmap.probes.get(usize::from(record.probe_block?))?);
                }
                LightmappingPolicy::PerPixel
                | LightmappingPolicy::Exclude
                | LightmappingPolicy::PerPixelAo
                | LightmappingPolicy::PerVertexAo
                | LightmappingPolicy::Other => return None,
            }
        }
        (Some(_), None) => {}
        (None, lightmap) => {
            // The cluster mesh's lightmap UV stream is in the lightmap's copy
            // of the geometry.
            result.has_per_pixel = bsp.geometry.source == GeometrySource::LightmapCopy;
            if result.has_per_pixel {
                result.lightmap_uv = found.lightmap_texcoord(None).unwrap_or_default();
            }
            // MCC's per-vertex cluster state (1-h3 §2.1): the cluster's
            // per-vertex block instead of the texels.
            result.per_vertex = lightmap.zip(found.cluster).and_then(|(lightmap, cluster)| {
                let record = lightmap.clusters.get(usize::from(cluster)).filter(|record| record.kind == LightmapRecordKind::PerVertex)?;
                per_vertex_light(lightmap.per_vertex.get(usize::from(record.pervertex_block?))?, &found)
            });
        }
    }
    Some(result)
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
/// base map × albedo color; zero without a material.
pub fn sample_diffuse_textures(bs: &BspSampling, textures: &[StoredTexels], material: Option<u16>, uv: [f32; 2]) -> [f32; 3] {
    let Some(albedo) = material.and_then(|m| bs.albedo.get(m as usize)).and_then(Option::as_ref) else { return [0.0; 3] };
    let fetch = |map: Option<DiffuseMap>| map?.sample(textures, uv);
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
    if level.scenario.settings.lightmap.is_none() {
        return (SampleOutcome::NoLightmaps, out);
    }
    let result = match geometry_test_vector(level, sampling, start, v, false) {
        TestOutcome::Success(r) => r,
        TestOutcome::HitNothing => return (SampleOutcome::NoHit, out),
        _ => return (SampleOutcome::HitButFailure, out),
    };
    out.point = result.point;
    out.test = Some(result);
    let Some(bs) = sampling.bsp(result.bsp) else { return (SampleOutcome::HitButFailure, out) };
    let Some(lightmap) = bs.level.lightmap.as_deref().filter(|_| has_valid_lightmap_geometry(&bs.level)) else {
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
            if let Some(info) = bs.level.structure.instances.get(i as usize) {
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
    level.scenario.settings.lightmap.as_ref()?;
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
    out.dominant_direction = unit_or_unchanged(out.dominant_direction);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::{OpenTag, OpenTags, TagFieldData, TagFile, TagVersion};

    fn signed_mipped_array(pixels: Vec<u8>) -> TagFile {
        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo3_mcc/bitmap.json")).unwrap();
        {
            let mut root = tag.root_mut();
            root.field_mut("processed pixel data").unwrap().set(TagFieldData::Data(pixels)).unwrap();
            let mut field = root.field_mut("bitmaps").unwrap();
            let mut images = field.as_block_mut().unwrap();
            let i = images.add_element();
            let mut image = images.element_mut(i).unwrap();
            for (name, value) in [
                ("type", TagFieldData::ShortEnum { value: 3, name: None }), // array
                ("format", TagFieldData::ShortEnum { value: 22, name: None }), // v8u8
                ("width", TagFieldData::ShortInteger(2)),
                ("height", TagFieldData::ShortInteger(1)),
                ("depth", TagFieldData::CharInteger(2)),
                ("mipmap count", TagFieldData::CharInteger(1)),
            ] {
                image.field_mut(name).unwrap().set(value).unwrap();
            }
        }
        tag
    }

    #[test]
    fn cpu_texels_share_a_resolved_mip_while_held() {
        // Two 2×1 layers, each followed by its own 1×1 mip.
        let pixels = vec![129, 0, 129, 0, 0, 127, 127, 0, 127, 0, 0, 129];
        let name = (b"bitm", "sample");
        let kit = crate::tag_files::test_kits::documents(GameId::Halo3, vec![(name.0, name.1, signed_mipped_array(pixels))]);
        let first = kit.tags_with_load_stats();
        let key = first.key(name).unwrap();
        let top = StoredTexels::load(&first, &key, 0).unwrap();
        assert_eq!(first.load_stats().unwrap().payload_requests, 1);

        let second = kit.tags_with_load_stats();
        let alias = StoredTexels::load(&second, &key, u32::MAX).unwrap(); // PastEnd::Last
        assert!(Arc::ptr_eq(&top.level, &alias.level));
        assert_eq!(second.load_stats().unwrap().payload_requests, 0);
        assert!(second.finish().get(&key).is_some());
        assert_eq!((top.format, top.width, top.height, top.layers), (BitmapFormat::V8u8, 2, 1, 2));
        assert_eq!(&top.texel_signed(0, 0, 0).unwrap()[..2], &[-1.0, 0.0]);
        assert_eq!(&alias.texel_signed(1, 0, 0).unwrap()[..2], &[1.0, 0.0]);

        let mip = StoredTexels::load_mip(&first, &key, 0, 1).unwrap();
        assert!(!Arc::ptr_eq(&top.level, &mip.level));
        assert_eq!((mip.width, mip.height, mip.layers), (1, 1, 2));
        assert_eq!(&mip.texel_signed(0, 0, 0).unwrap()[..2], &[0.0, 1.0]);
        assert_eq!(&mip.texel_signed(1, 0, 0).unwrap()[..2], &[0.0, -1.0]);
        let header = first.runtime::<BitmapHeader>(&key, &()).unwrap();
        let first_layer = header.first_part_of_level(0, 1).unwrap();
        let part = StoredTexels::load_level(&first, &key, &first_layer).unwrap();
        assert_eq!(part.layers, 1);
        assert_eq!(part.texel_signed(0, 0, 0), mip.texel_signed(0, 0, 0));
        assert_eq!(part.texel_signed(1, 0, 0), None);

        let held = Arc::downgrade(&top.level);
        drop((top, alias));
        assert!(held.upgrade().is_none());
        let again = kit.tags_with_load_stats();
        assert!(StoredTexels::load(&again, &key, 0).is_some());
        assert_eq!(again.load_stats().unwrap().payload_requests, 1);
    }

    #[test]
    fn cpu_texels_rebuild_for_document_revisions_and_reject_truncation() {
        let open = OpenTags::default();
        let kit = crate::tag_files::test_kits::documents_in(GameId::Halo3, &open);
        let key = kit.tags().key((b"bitm", "edited")).unwrap();
        let replace = |revision, bytes| {
            let version = TagVersion::Document { id: 1, revision };
            let tag = Arc::new(signed_mipped_array(bytes));
            open.set(key.clone(), OpenTag { version, tag });
        };

        replace(0, vec![129; 12]);
        let before = StoredTexels::load(&kit.tags(), &key, 0).unwrap();
        replace(1, vec![127; 11]);
        assert!(StoredTexels::load(&kit.tags(), &key, 0).is_none());
        replace(2, vec![127; 12]);
        let tags = kit.tags();
        let after = StoredTexels::load(&tags, &key, 0).unwrap();
        assert!(!Arc::ptr_eq(&before.level, &after.level));
        assert_eq!(&before.texel_signed(0, 0, 0).unwrap()[..2], &[-1.0, -1.0]);
        assert_eq!(&after.texel_signed(0, 0, 0).unwrap()[..2], &[1.0, 1.0]);
        assert!(tags.finish().get(&key).is_some_and(|version| matches!(version, TagVersion::Document { revision: 2, .. })));

        let cancelled = kit.tags_with_load_stats();
        cancelled.view().cancel();
        assert!(StoredTexels::load(&cancelled, &key, 0).is_none());
        assert_eq!(cancelled.load_stats().unwrap().payload_requests, 0);
    }

    #[test]
    fn reach_ground_tint_uses_each_slots_transform_and_keeps_blend_alpha_linear() {
        let textures = [StoredTexels::from_raw(BitmapFormat::A8r8g8b8, 2, 1, 1, vec![0, 0, 0, 255, 64, 128, 192, 32]).unwrap()];
        let base = DiffuseMap { texture: 0, transform: [1.0, 1.0, 0.0, 0.0], curve: BitmapCurve::Linear };
        let mask = DiffuseMap { transform: [2.0, 1.0, -0.5, 0.0], curve: BitmapCurve::Srgb, ..base };
        let uv = [0.125, 0.0];
        assert_eq!(base.sample(&textures, uv), Some([0.0, 0.0, 0.0, 1.0]));
        let [r, g, b, a] = mask.sample(&textures, uv).unwrap();
        assert_eq!([r, g, b], [192.0_f32, 128.0, 64.0].map(|c| (c / 255.0).powf(2.2)));
        assert_eq!(a, 32.0 / 255.0);
    }

    #[test]
    fn reach_kiva_samples_a_coarser_mask_than_the_tiled_grass() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let terrain = (b"rmtr", r"levels\solo\m10\shaders\m10_040_ground_a");
        let method = tags.runtime::<FinishedRenderMethod>(terrain, &MethodPlace::Tag).unwrap();
        let mut maps = DiffuseMaps { tags: &tags, textures: Vec::new(), places: HashMap::new() };
        for (name, scale, mip) in [("blend_map", 1.0, 3), ("base_map_m_1", 90.0, 0)] {
            let map = maps.bound(&method, name).unwrap();
            assert_eq!(map.transform, [scale, scale, 0.0, 0.0]);
            let binding = method.parameter(name).unwrap().bitmap.as_ref().unwrap();
            let BitmapUse::Tag(bitmap) = &binding.bitmap else { panic!("expected a terrain bitmap") };
            let header = tags.runtime::<BitmapHeader>(bitmap, &()).unwrap();
            let level = header.first_part_of_level(binding.image, mip).unwrap();
            let loaded = &maps.textures[map.texture];
            assert_eq!((loaded.width, loaded.height, map.curve), (level.width, level.height, level.curve));
        }
    }

    /// Which triangles the eldo search passes, on a two-triangle floor and a
    /// wall standing on x = 0: the floor triangle under a point just above it
    /// (the third edge test is `(n × (p2 − p1))·(q − p1)`, halo3.dll
    /// `0x180229C30`; with the factors swapped it rejects that triangle, the
    /// control), none farther than 0.1 from it, and no face whose normals are
    /// under 0.7 in z.
    #[test]
    fn the_eldo_search_takes_the_upward_triangle_under_the_point() {
        let first = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let second = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        let wall = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let passes = |point: [f32; 3], corners: [[f32; 3]; 3], up: f32| eldo_triangle_under(point, corners, || [up; 3]).is_some();
        assert!(passes([0.25, 0.25, 0.005], first, 1.0) && !passes([0.25, 0.25, 0.005], second, 1.0));
        assert!(passes([0.75, 0.75, 0.005], second, 1.0) && !passes([0.75, 0.75, 0.005], first, 1.0));
        assert!(!passes([0.75, 0.75, 0.2], second, 1.0), "farther than 0.1 from the floor");
        assert!(!passes([0.005, 0.5, 0.25], wall, 0.0), "the wall's normals are not upward");
        assert!(passes([0.005, 0.5, 0.25], wall, 0.7), "control: only its normals reject the wall");

        let point = [0.75, 0.75, 0.005];
        let normal = cross(minus(second[1], second[0]), minus(second[2], second[0]));
        let swapped = cross(minus(second[2], second[1]), normal);
        assert!(dot(swapped, minus(point, second[1])) < 0.0, "control: the swapped test rejects it");
    }

    /// Triangle 5 is listed first and lies in the second part, triangle 0 in
    /// the first: Halo 3 and Reach go by the list, Halo 4 by the parts. Where
    /// the first triangle's part has no material, Reach stops there and Halo 3
    /// goes on.
    #[test]
    fn the_games_pick_a_surface_material_in_their_own_order() {
        let part = |material_index: u16, first: u32, count: u32| RenderMeshPart {
            material_index,
            index_start: 3 * first,
            index_count: 3 * count,
            part_type: blam_tags::render_model::GeometryPartType::OpaqueShadowCasting,
            sort_position: None,
            flags: Default::default(),
        };
        let parts = [part(7, 0, 4), part(9, 4, 4), part(u16::MAX, 8, 1)];
        let material = |game: GameId, triangles: &[u32]| render_method_of(game, &parts, triangles.iter().copied());
        assert_eq!(material(GameId::Halo3, &[5, 0]), Some(9));
        assert_eq!(material(GameId::HaloReach, &[5, 0]), Some(9));
        assert_eq!(material(GameId::Halo4, &[5, 0]), Some(7));

        assert_eq!(material(GameId::Halo3Odst, &[8, 5]), Some(9));
        assert_eq!(material(GameId::HaloReach, &[8, 5]), None);
        assert_eq!(material(GameId::Halo2Amp, &[8, 5]), Some(9));
        assert_eq!(material(GameId::Halo4, &[8]), None);
    }

    /// The layers of a level lie apart by the rest of a layer's mips.
    #[test]
    fn the_layers_of_an_array_with_mips_are_put_together() {
        // Two layers of a 2×1 level, each with a 1×1 level after it.
        let stored: Vec<u8> = [[1u8; 8], [2; 8]].concat();
        let mut with_mips = stored.clone();
        with_mips.splice(8..8, [9; 4]);
        for bytes in [stored.clone(), with_mips] {
            assert_eq!(side_by_side(TagBytes::of(bytes), 8, 2).as_deref(), Some(&stored[..]));
        }
        assert!(side_by_side(TagBytes::of(vec![0; 15]), 8, 2).is_none());
    }

    #[test]
    fn a_directional_light_reads_back_its_direction_and_color() {
        let d = unit_or_unchanged([0.3, -0.5, 0.8]);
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
        assert!(dot(back, d) < -0.99);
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
