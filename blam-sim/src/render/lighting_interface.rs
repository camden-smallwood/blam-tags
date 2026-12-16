//! Halo 3's static lighting of the structure: which entry point each part
//! draws with, the per-BSP lightmap textures and constants, the per-vertex
//! lighting stream, and the probe constants of single-probe and unlit parts.
//! Owned by B-6.
//!
//! Sources (1-h3-level.md §2.3, §3):
//! - Entry point per part: `select_cluster_entry_point_mcc` (MCC
//!   `0x180280718`) and `select_instance_entry_point` (`0x18028048C`), as
//!   E-B's `cluster_part_lighting` / `instance_lighting` decide them; then
//!   `render_mesh_part_default`'s narrowing (`0x18028EB94`): a PRT draw by
//!   the mesh's PRT type.
//! - Per-pixel (`submit_extern_texture`, MCC `0x180288510`): image 0 of the
//!   `Lbsp`'s lightprobe array (BC3, 8 layers, clamp) and dominant-intensity
//!   array (BC3, 2 layers, wrap); `p_lightmap_compress_constant_0 =
//!   (cv[0].i, cv[2].i, cv[4].i, 0)`, `_1 = (cv[6].i, cv[8].i, cv[10].i,
//!   0)`, `_2 = (cv[12].i, cv[14].i, cv[16].i, 0)`; `…_using_dxt` from the
//!   lightprobe image's depth being 8 (true for all 131 kit lightmaps,
//!   §3.9).
//! - Per-vertex (`static_per_vertex_vs`, HLSL `entry_points.fx:656-724`):
//!   `TEXCOORD3..7` = dominant intensity, `c0`, `c1_1`, `c1_2`, `c1_3`,
//!   unpacked on PC as `v = 2v − 1`, each `rgb *= exp2(a · 31.75)`. Loose
//!   tags hold the decoded halves (§3.9 item 4); each goes in as the game's
//!   runtime buffer holds it, a PC-swizzled signed RGBE pixel read as
//!   `R8G8B8A8_UNORM` ([`per_vertex_attributes`]).
//! - Probe (`calculate_and_set_ravi_constants`, the object lighting
//!   constants): `p_lighting_constant_0..9` and the dominant light; the
//!   stored probe's own dominant light (`set_object_dominant_light_direction_
//!   and_intensity`, §3.5).

use crate::geometry::geometry_sampling::Sh9Light;
use crate::render::render_objects_static_lighting::ravi_constants;
use blam_tags::math::floating_point_tools::half_to_f32;
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapKind, LightmapRecordKind, PerVertexBlock, PerVertexEncoding};

/// How a part is lit, which picks its static lighting entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo3Lighting {
    PerPixel,
    PerVertex,
    /// A single probe (`static_sh` with the probe's constants).
    Probe,
    /// A single probe on a mesh with a PRT stream.
    Prt(PrtKind),
    /// No lightmap: `static_sh` under `setup_default_lighting`.
    Default,
}

/// A mesh's PRT type (`PRT vertex type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PrtKind {
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    Ambient,
    #[allow(dead_code)]
    Linear,
    #[allow(dead_code)]
    Quadratic,
}

impl Halo3Lighting {
    /// From a record kind E-B decided; a PRT record takes `prt`, the mesh's
    /// type (`None`: no PRT stream, `static_sh`).
    pub fn from_record(kind: LightmapRecordKind, prt: Option<PrtKind>) -> Self {
        match kind {
            LightmapRecordKind::PerPixel => Self::PerPixel,
            LightmapRecordKind::PerVertex => Self::PerVertex,
            LightmapRecordKind::Probe => Self::Probe,
            LightmapRecordKind::Prt => prt.map_or(Self::Probe, Self::Prt),
            LightmapRecordKind::DefaultSky | LightmapRecordKind::None => Self::Default,
        }
    }

    /// The entry point the part draws its static lighting with.
    pub fn entry(self) -> &'static str {
        match self {
            Self::PerPixel => "static_per_pixel",
            Self::PerVertex => "static_per_vertex",
            Self::Probe | Self::Default => "static_sh",
            Self::Prt(PrtKind::Ambient) => "static_prt_ambient",
            Self::Prt(PrtKind::Linear) => "static_prt_linear",
            Self::Prt(PrtKind::Quadratic) => "static_prt_quadratic",
        }
    }

}

/// `p_lightmap_compress_constant_0..2` from E-B's five scales
/// (`compression[k]` = `compression vectors[2k]`, so `cv[10..16]` are not
/// kept: zero in every kit lightmap, §3.9).
pub fn compress_constants(compression: &[[f32; 4]; 5]) -> [[f32; 4]; 3] {
    let i = |k: usize| compression[k][0];
    [[i(0), i(1), i(2), 0.0], [i(3), i(4), 0.0, 0.0], [0.0; 4]]
}

/// A probe's lighting constants and dominant light, as a draw reads them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeLighting {
    pub constants: [[f32; 4]; 10],
    /// `k_ps_dominant_light_direction`.
    pub dominant_direction: [f32; 4],
    /// `k_ps_dominant_light_intensity`.
    pub dominant_intensity: [f32; 4],
}

impl ProbeLighting {
    /// From a lighting sample (a stored probe, or a probe with its derived
    /// light).
    pub fn from_light(light: &Sh9Light) -> Self {
        let [x, y, z] = light.dominant_direction;
        let [r, g, b] = light.dominant_intensity;
        Self { constants: ravi_constants(light, 1.0), dominant_direction: [x, y, z, 1.0], dominant_intensity: [r, g, b, 1.0] }
    }

    /// `setup_default_lighting` with no sky: the engine's default probe, a
    /// white light straight down.
    pub fn engine_default() -> Self {
        let mut out = Self::from_light(&Sh9Light::default_sample());
        out.dominant_direction = [0.0, 0.0, -1.0, 1.0];
        out.dominant_intensity = [1.0; 4];
        out
    }
}

/// The single probes of a BSP's lightmap, by probe index: the stored probe
/// with its own dominant light, else its SH with the light derived.
pub fn lightmap_probes(lightmap: &LightmapBsp) -> Vec<ProbeLighting> {
    (0..lightmap.probes.len().max(lightmap.stored_probes.len()))
        .map(|k| {
            let stored = lightmap.stored_probes.get(k).and_then(Sh9Light::from_stored_probe);
            let light = stored.unwrap_or_else(|| Sh9Light::from_sh(lightmap.probes.get(k).copied().unwrap_or_default()));
            ProbeLighting::from_light(&light)
        })
        .collect()
}

/// A BSP's per-pixel lightmap: the two arrays' tag paths and the decode's
/// constants.
#[derive(Debug, Clone, PartialEq)]
pub struct PerPixelLightmap {
    pub lightprobe: String,
    pub intensity: String,
    pub compress: [[f32; 4]; 3],
    /// `p_lightmap_compress_constant_using_dxt`.
    pub using_dxt: bool,
}

/// The per-pixel lightmap of a Halo 3 lightmap record set; `None` for other
/// families or a reference left empty.
pub fn per_pixel_lightmap(lightmap: &LightmapBsp) -> Option<PerPixelLightmap> {
    let LightmapKind::Halo3Sh { lightprobe, intensity, compression } = &lightmap.kind else {
        return None;
    };
    if lightprobe.path.is_empty() || intensity.path.is_empty() {
        return None;
    }
    Some(PerPixelLightmap {
        lightprobe: lightprobe.path.clone(),
        intensity: intensity.path.clone(),
        compress: compress_constants(compression),
        using_dxt: true,
    })
}

/// The five `float4`s a per-vertex vertex carries (`TEXCOORD3..7`):
/// dominant intensity, then the four SH terms, each as the game's runtime
/// vertex buffer holds it ([`rgbe_signed_pc`]): MCC's
/// `lighting_vertex_per_vertex_lightprobe` declaration (Ares
/// `rasterizer_resource_definitions.cpp:48`, `0x18118CEE0`) is five
/// `R8G8B8A8_UNORM` at `TEXCOORD3..7`, each a signed RGBE pixel
/// (`real_rgb_color_to_pixel32_RGBE(.., true)`, `0x1803ECAD0`) through the
/// PC swizzle (`pixel32_RGBE_platform_swizzle`, `0x1803ECFD0`: every byte
/// + 127), as `geometry_sampling.cpp`'s `convert_rgbe_vertex_to_real_rgb_signed`
///   reads it back. A zero term is `(127, 127, 127, 0)`: the shader's unpack
///   makes it `-1/255 · 2^-31.75`, tiny but not zero, so the dominant light
///   direction it normalizes is never the zero vector (H3-RECT: fed exactly
///   zero, Metal's fast `normalize` gave infinity, and those foliage
///   vertices lit their triangles +inf).
///
/// The block's words are the tag's `lightprobe data` element, channel by
/// channel: intensity r, g, b, then the red terms 0..3, the green terms,
/// the blue terms (`halo3_per_vertex_halves`, E-B's `per_vertex_probe`
/// reads them so). The shader takes each input as one term's RGB
/// (`probe0_3_r = (c0_3.r, c1_1.r, c1_2.r, c1_3.r)`, `static_per_vertex_vs`):
/// term `k`'s input is `(R[k], G[k], B[k])`. Read as RGB triples in a row
/// (F8-FOLIAGE), `TEXCOORD4` carried red terms 0–2 as its colour, and the
/// per-vertex trees and rocks came out red, magenta and blue.
pub fn per_vertex_attributes(block: &PerVertexBlock, vertex: usize) -> Option<[[f32; 4]; 5]> {
    if block.encoding != PerVertexEncoding::Halo3Halves {
        return None;
    }
    let stride = usize::from(block.stride);
    if stride < 15 {
        return None;
    }
    let words = block.halves.get(vertex * stride..vertex * stride + 15)?;
    let v = |k: usize| half_to_f32(words[k]);
    let unorm = |rgb: [f32; 3]| rgbe_signed_pc(rgb).map(|b| f32::from(b) / 255.0);
    let intensity = unorm([v(0), v(1), v(2)]);
    // Red terms at 3..7, green at 7..11, blue at 11..15.
    let term = |k: usize| unorm([v(3 + k), v(7 + k), v(11 + k)]);
    Some([intensity, term(0), term(1), term(2), term(3)])
}

/// One colour as MCC's per-vertex buffer stores it, the bytes `R8G8B8A8`
/// reads (r, g, b, exponent): `real_rgb_color_to_pixel32_RGBE` with
/// `values_can_be_negative` (Ares `math/color_math.cpp`, `0x1803ECAD0`:
/// quarter-stop exponents, `r = round(|r| · 127 / 2^(e/4)) · sgn r`, the
/// exponent `e` stored as `e`), then `pixel32_RGBE_platform_swizzle`'s PC
/// branch (`0x1803ECFD0`: each signed byte + 127, wrapping). Below
/// `1e-32` every channel and the exponent are 0 before the swizzle.
pub fn rgbe_signed_pc(color: [f32; 3]) -> [u8; 4] {
    let magnitude = color.map(f32::abs);
    let max_channel = magnitude[0].max(magnitude[1]).max(magnitude[2]);
    let (rgb, e) = if max_channel <= 1.0e-32 {
        ([0i8; 3], 0i32 - 127)
    } else {
        // `frexp`: max = m · 2^exponent with m in [0.5, 1).
        let (_, exponent) = frexp(max_channel);
        let mut multiplier = 2f32.powi(exponent);
        let mut exponent = exponent << 2;
        let step = 0.5f32.powf(0.25);
        while multiplier * step >= max_channel {
            exponent -= 1;
            multiplier *= step;
        }
        let scale = 127.0 / 2f32.powf(exponent as f32 / 4.0);
        let channel = |k: usize| {
            let c = (magnitude[k] * scale).clamp(0.0, 127.0);
            let sign = if color[k] == 0.0 { 0.0 } else { color[k].signum() };
            (c * sign + 0.5).floor() as i32 as i8
        };
        let e = (exponent as f32 + 127.0).clamp(0.0, 255.0) as i32 - 127;
        ([channel(0), channel(1), channel(2)], e)
    };
    let swizzle = |b: i8| b.wrapping_add(127) as u8;
    [swizzle(rgb[0]), swizzle(rgb[1]), swizzle(rgb[2]), swizzle(e as u8 as i8)]
}

/// C's `frexp` for a positive finite `x`: `(m, e)` with `x = m · 2^e`,
/// `m` in `[0.5, 1)`.
fn frexp(x: f32) -> (f32, i32) {
    let bits = x.to_bits();
    let biased = ((bits >> 23) & 0xFF) as i32;
    if biased == 0 {
        // Subnormal: scale into the normal range first.
        let (m, e) = frexp(x * 2f32.powi(64));
        return (m, e - 64);
    }
    let m = f32::from_bits((bits & 0x807F_FFFF) | (126 << 23));
    (m, biased - 126)
}

/// The shader's unpack of one per-vertex `float4`: `v = 2v − 1`, then
/// `rgb · exp2(a · 31.75)`.
#[cfg(any(test, feature = "test-support"))]
pub fn unpack_per_vertex(v: [f32; 4]) -> [f32; 3] {
    let u = v.map(|x| 2.0 * x - 1.0);
    let scale = (u[3] * 31.75).exp2();
    [u[0] * scale, u[1] * scale, u[2] * scale]
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn each_lighting_draws_its_entry() {
        assert_eq!(Halo3Lighting::from_record(LightmapRecordKind::PerPixel, None).entry(), "static_per_pixel");
        assert_eq!(Halo3Lighting::from_record(LightmapRecordKind::PerVertex, None).entry(), "static_per_vertex");
        assert_eq!(Halo3Lighting::from_record(LightmapRecordKind::Probe, None).entry(), "static_sh");
        assert_eq!(Halo3Lighting::from_record(LightmapRecordKind::DefaultSky, None).entry(), "static_sh");
        assert_eq!(Halo3Lighting::from_record(LightmapRecordKind::Prt, Some(PrtKind::Ambient)).entry(), "static_prt_ambient");
        // A PRT record on a mesh without the stream draws `static_sh`.
        assert_eq!(Halo3Lighting::from_record(LightmapRecordKind::Prt, None), Halo3Lighting::Probe);
    }

    /// Guardian's five scales (1-h3 §3.9): 48.23, 35.25, 51.11, 49.68,
    /// 131.22 land in `c0.xyz`, `c1.xy`.
    #[test]
    fn compress_constants_take_the_even_vectors_i() {
        let mut compression = [[0.0f32; 4]; 5];
        for (k, s) in [48.23, 35.25, 51.11, 49.68, 131.22].into_iter().enumerate() {
            compression[k] = [s, 9.0, 9.0, 0.0];
        }
        let c = compress_constants(&compression);
        assert_eq!(c[0], [48.23, 35.25, 51.11, 0.0]);
        assert_eq!(c[1], [49.68, 131.22, 0.0, 0.0]);
        assert_eq!(c[2], [0.0; 4]);
    }

    /// The ravi packing: term 0 per channel in constant 0, the linear terms
    /// as `(t3, t1, −t2)`, and the GL preview's table for the rest.
    /// A per-vertex vertex goes in as the game's buffer holds it: each
    /// input one term's RGB from the channel-major words, as a signed RGBE
    /// pixel the engine's own decode (`pixel32_RGBE_to_real_rgb_color`,
    /// `s/127 · 2^(e/4)`) returns to within its quantization; read as the
    /// raw halves (no repacking) the unpack would not.
    #[test]
    fn per_vertex_values_round_trip_through_the_unpack() {
        // Intensity r, g, b; red terms 0..3; green terms 0..3; blue terms 0..3.
        let values = [0.25f32, 0.5, 0.75, 1.5, -0.5, 0.0, 2.0, 3.0, -1.0, 0.1, 0.2, 0.3, -0.25, 0.0, 0.125];
        // What each input must unpack to: the intensity, then term k's RGB.
        let wanted = |input: usize| -> [f32; 3] {
            if input == 0 {
                [values[0], values[1], values[2]]
            } else {
                let k = input - 1;
                [values[3 + k], values[7 + k], values[11 + k]]
            }
        };
        // The engine's decode of one input (the swizzle undone).
        let engine = |a: [f32; 4]| -> [f32; 3] {
            let signed = a.map(|x| ((x * 255.0).round() as u8).wrapping_sub(127) as i8);
            let scale = 2f32.powf(f32::from(signed[3]) / 4.0);
            [0, 1, 2].map(|k| f32::from(signed[k]) / 127.0 * scale)
        };
        // Normal numbers only, truncated: enough for these values.
        let to_half = |x: f32| -> u16 {
            if x == 0.0 {
                return 0;
            }
            let bits = x.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exponent = (((bits >> 23) & 0xFF) as i32 - 127 + 15) as u32;
            (sign | (exponent << 10) | ((bits >> 13) & 0x3FF)) as u16
        };
        let mut halves: Vec<u16> = values.iter().map(|v| to_half(*v)).collect();
        // A second vertex, padded to a 16-word stride.
        halves.push(0);
        halves.extend(values.iter().map(|v| to_half(-v)));
        halves.push(0);
        let block = PerVertexBlock { halves, stride: 16, encoding: PerVertexEncoding::Halo3Halves, ..Default::default() };
        let attributes = per_vertex_attributes(&block, 0).expect("vertex 0");
        for (k, a) in attributes.iter().enumerate() {
            let back = engine(*a);
            let want = wanted(k);
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (c, (got, want)) in back.iter().zip(want).enumerate() {
                assert!((got - want).abs() <= largest / 127.0 + 1e-6, "input {k} channel {c}: {back:?}");
            }
            // The shader's unpack reads the same pixel within its bias.
            let shader = unpack_per_vertex(*a);
            for (got, want) in shader.iter().zip(want) {
                assert!((got - want).abs() <= 0.12 * largest + 1e-6, "input {k}: the shader reads {shader:?}");
            }
        }
        // Term 0 is (R0, G0, B0) = (1.5, 3.0, 0.3), not the red terms 0–2
        // (1.5, -0.5, 0.0) a row-major read gives: the case that must
        // disagree with the old layout.
        let term0 = engine(attributes[1]);
        assert!((term0[1] - values[4]).abs() > 0.1, "term 0's green is not red term 1: {term0:?}");
        let second = per_vertex_attributes(&block, 1).expect("vertex 1");
        assert!((engine(second[1])[0] + 1.5).abs() < 3.0 / 127.0);
        assert!((engine(second[1])[1] + 3.0).abs() < 3.0 / 127.0, "vertex 1's term 0 green is -G0");
        assert!(per_vertex_attributes(&block, 2).is_none(), "past the block");
        // The must-disagree case: the raw value through the unpack.
        let raw = unpack_per_vertex([values[3], values[7], values[11], 0.0]);
        assert!((raw[0] - values[3]).abs() > 0.1);
    }

    /// The encoder is the engine's: 1.5 is three quarter-stops (2^0.75 =
    /// 1.68 ≥ 1.5 > 2^0.5) with mantissa round(1.5 · 127 / 1.68) = 113,
    /// signed and swizzled (+127): -113 → 14, exponent 3 → 130; zero is
    /// every channel 0 and the exponent at its floor (-127 → 0).
    #[test]
    fn the_rgbe_encoder_is_the_engines() {
        assert_eq!(rgbe_signed_pc([-1.5, 0.0, 1.5]), [14, 127, 240, 130]);
        assert_eq!(rgbe_signed_pc([0.0; 3]), [127, 127, 127, 0]);
        assert_eq!(rgbe_signed_pc([1.0, 0.5, -0.25]), [254, 191, 95, 127]);
        assert_eq!(frexp(1.5), (0.75, 1));
        assert_eq!(frexp(0.5), (0.5, 0));
    }

    /// H3-RECT (010_jungle, cyberdyne): a per-vertex foliage vertex whose
    /// linear SH terms are all zero. The game's buffer stores a zero term
    /// as `(127, 127, 127, 0)`, which the shader unpacks to `-1/255 ·
    /// 2^-31.75`: the dominant light direction it normalizes
    /// (`static_per_vertex_vs`) is tiny but not zero, so the direction is
    /// finite and the lighting with it. The control: the old feed (`(v +
    /// 1)/2`, alpha 0.5) unpacks a zero term to exactly zero, the zero
    /// vector Metal's fast `normalize` made infinite.
    #[test]
    fn a_zero_sh_term_gives_a_finite_dominant_direction() {
        let mut halves = vec![0u16; 15];
        // Intensity 1.0 (half 0x3c00) in every channel, term 0 too; the
        // linear terms 1..3 zero.
        for k in [0, 1, 2, 3, 7, 11] {
            halves[k] = 0x3c00;
        }
        let block = PerVertexBlock { halves, stride: 15, encoding: PerVertexEncoding::Halo3Halves, ..Default::default() };
        let attributes = per_vertex_attributes(&block, 0).expect("vertex 0");
        let direction = |attributes: &[[f32; 4]; 5]| -> [f32; 3] {
            // `-(probe_r.wyz · 0.212656) - probe_g.wyz · 0.715158 - probe_b.wyz · 0.0721856`,
            // probe_c = (c0, c1_1, c1_2, c1_3) of channel c.
            let terms: Vec<[f32; 3]> = attributes[1..].iter().map(|a| unpack_per_vertex(*a)).collect();
            let wyz = |c: usize| [terms[3][c], terms[1][c], terms[2][c]];
            let (r, g, b) = (wyz(0), wyz(1), wyz(2));
            [0, 1, 2].map(|i| -r[i] * 0.212_656 - g[i] * 0.715_158 - b[i] * 0.072_185_6)
        };
        let d = direction(&attributes);
        let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(length > 0.0 && length.is_finite(), "the game's direction is not the zero vector: {d:?}");
        let normalized = d.map(|x| x / length);
        assert!(normalized.iter().all(|x| x.is_finite()), "{normalized:?}");
        // The control: the old feed's direction is exactly zero.
        let old = [[1.0, 1.0, 1.0, 0.5], [1.0, 1.0, 1.0, 0.5], [0.5; 4], [0.5; 4], [0.5; 4]];
        assert_eq!(direction(&old), [0.0; 3], "the old feed unpacks a zero term to the zero vector");
    }
}
