//! Halo 4's geometry sampler (Ares `geometry/geometry_sampling.cpp` names;
//! the Halo 4 rules from the MCC `halo4_tag_test.exe` (M) and the Xbox 360
//! `midnight_tag_debug` (X) builds). Package H4-A; 2-h4 §2.3–2.5.
//!
//! - [`halo4_sample`]: `c_geometry_sampler::sample` (X `0x8338D1C0`, M
//!   `0x1404F4660`; the MCC body does not decompile, its call sequence matches
//!   the 360's): a ray into the level, then by the hit surface's lightmap
//!   record the per-pixel texel (`sample_lightprobe_textures` X `0x8338E410`
//!   → `scenario_lightmap_point_sample` X `0x82AFB328`, read), the
//!   interpolated per-vertex probes, or the instance's probe; then
//!   `s_geometry_sample::SetSampleFromVMF` (X `0x829B2818`, read): each lobe
//!   rebalanced against the surface normal and their peak energies summed.
//! - [`halo4_sample_air_probes`]: `c_geometry_sampler::sample_air_probes` (M
//!   `0x1404F5820`, decompiled this round): the closest probe's name and
//!   BSP, up to six of that set within the radius, `1/max(0.01, d)³`, the SH
//!   blended and the two vMF lobes derived from it (M `0x140416BB0`,
//!   `0x140416E20`, `0x140416600`).
//! - [`remove_hemisphere_from_sh`]: `RemoveHemisphereFromSHTerms` (M
//!   `0x140417150`, read in disassembly with M `0x140418860`, `0x1401EB330`).

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::f32::consts::PI;

use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_definitions::LevelMesh;
use crate::geometry::geometry_sampling::{LevelSampling, StoredTexels, normalize3, point_in_triangle3d, read_tag, shade};
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::physics::collision_instanced_geometry::to_local;
use crate::physics::havok_environment_halo4::LAYER_DECAL;
use crate::geometry::material_albedo_halo4::Halo4AlbedoSet;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::{LightmapKind, LightmapRecordKind};
use crate::scenario::scenario_lightmap_halo4::{
    CLEARED_VMF, DEFAULT_LIGHTING, Halo4BspEntryLighting, Halo4BspLighting, Halo4Entry, Halo4LightmapTexels, Halo4Vmf, Sh27, halo4_bsp_lighting, halo4_per_pixel_sample,
    halo4_per_vertex_sample, halo4_probe, uvs_of,
};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_lighting_info_halo4::{Halo4AnalyticLight, Halo4LightingInfo, analytic_light_info, halo4_lighting_info_load};
use crate::tag_files::TagProvider;

/// `linear_color_luminance` / the weights of M `0x140416BB0`.
pub const LUMINANCE: [f32; 3] = [0.212671, 0.71516, 0.072169];

/// The SH evaluation constants (`sh.fxh`; M `0x140416600` computes them as
/// `√3/(3√π)`, `√15/(8√π)`, `√5/(16√π)` and `1/(2√π)`).
pub fn fc0() -> f32 {
    0.5 / PI.sqrt()
}
pub fn fc1() -> f32 {
    3f32.sqrt() / (3.0 * PI.sqrt())
}
pub fn fc2() -> f32 {
    15f32.sqrt() / (8.0 * PI.sqrt())
}
pub fn fc3() -> f32 {
    5f32.sqrt() / (16.0 * PI.sqrt())
}

pub fn luminance(c: [f32; 3]) -> f32 {
    c[0] * LUMINANCE[0] + c[1] * LUMINANCE[1] + c[2] * LUMINANCE[2]
}

/// M `0x140416600`: each channel's SH evaluated along `n` (the irradiance
/// form of `sh.fxh`: linear `−fC1·c3·x − fC1·c1·y + fC1·c2·z + fC0·c0 −
/// fC3·c6`, quadratic `fC2·c4·xy − fC2·c5·yz + 3fC3·c6·z² − fC2·c7·xz +
/// fC2/2·c8·(x² − y²)`).
pub fn sh_evaluate(sh: &Sh27, n: [f32; 3]) -> [f32; 3] {
    let (x, y, z) = (n[0], n[1], n[2]);
    let (c0, c1, c2, c3) = (fc0(), fc1(), fc2(), fc3());
    std::array::from_fn(|k| {
        let s = &sh[k];
        let linear = -c1 * s[3] * x - c1 * s[1] * y + c1 * s[2] * z + (c0 * s[0] - c3 * s[6]);
        let quadratic = c2 * s[4] * (y * x) - c2 * s[5] * (z * y) + 3.0 * c3 * s[6] * (z * z) - c2 * s[7] * (z * x);
        linear + quadratic + s[8] * (c2 * 0.5) * (x * x - y * y)
    })
}

/// M `0x140416E20`: the three channels' linear directions `(−c3, −c1, c2)`,
/// each normalised when its length is at least 1e-4.
pub fn sh_lobe_directions(sh: &Sh27) -> [[f32; 3]; 3] {
    std::array::from_fn(|k| {
        let d = [-sh[k][3], -sh[k][1], sh[k][2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l >= 0.0001 { [d[0] / l, d[1] / l, d[2] / l] } else { d }
    })
}

/// A vMF lobe derived from SH: direction, colour.
pub type Lobe = ([f32; 3], [f32; 3]);

/// M `0x140416BB0`: the SH evaluated along the three candidate directions,
/// ranked by luminance; the brightest is lobe 0, the next lobe 1 (ties keep
/// the earlier). Returns `((direction, colour), (direction, colour))`.
pub fn sh_to_lobes(sh: &Sh27) -> (Lobe, Lobe) {
    let dirs = sh_lobe_directions(sh);
    let colours: [[f32; 3]; 3] = std::array::from_fn(|k| sh_evaluate(sh, dirs[k]));
    let lum: [f32; 3] = std::array::from_fn(|k| luminance(colours[k]));
    let (mut best, mut second) = (0usize, 1usize);
    if lum[1] > lum[0] {
        second = 0;
        best = 1;
    }
    if lum[2] > lum[best] {
        second = best;
        best = 2;
    } else if lum[2] > lum[second] {
        second = 2;
    }
    ((dirs[best], colours[best]), (dirs[second], colours[second]))
}

/// M `0x140417060`: the largest luminance of the three candidate lobes (the
/// sample's +260).
pub fn sh_peak_luminance(sh: &Sh27) -> f32 {
    sh_lobe_directions(sh).iter().map(|d| luminance(sh_evaluate(sh, *d))).fold(0.0, f32::max)
}

/// The real SH basis the engine's coefficients use (Condon–Shortley phase:
/// the signs of [`sh_evaluate`]).
fn sh_basis(d: [f64; 3]) -> [f64; 9] {
    let (x, y, z) = (d[0], d[1], d[2]);
    [
        0.282_094_791_773_878_1,
        -0.488_602_511_902_919_9 * y,
        0.488_602_511_902_919_9 * z,
        -0.488_602_511_902_919_9 * x,
        1.092_548_430_592_079 * x * y,
        -1.092_548_430_592_079 * y * z,
        0.315_391_565_252_520 * (3.0 * z * z - 1.0),
        -1.092_548_430_592_079 * x * z,
        0.546_274_215_296_039_5 * (x * x - y * y),
    ]
}

/// Nine directions on which the order-3 basis is invertible.
const SAMPLE_DIRECTIONS: [[f64; 3]; 9] = [
    [1.0, 0.2, 0.3],
    [-0.4, 1.0, 0.1],
    [0.3, -0.5, 1.0],
    [-1.0, -0.3, 0.6],
    [0.7, 0.7, -0.2],
    [-0.2, 0.6, -1.0],
    [0.5, -1.0, -0.4],
    [-0.6, -0.8, -0.3],
    [0.1, 0.3, 0.9],
];

fn normalize64(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

/// The inverse of a 9×9 matrix (Gauss–Jordan, partial pivoting).
fn invert9(m: [[f64; 9]; 9]) -> Option<[[f64; 9]; 9]> {
    let mut a = m;
    let mut inv = [[0.0; 9]; 9];
    for i in 0..9 {
        inv[i][i] = 1.0;
    }
    for c in 0..9 {
        let p = (c..9).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for j in 0..9 {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in 0..9 {
            if r != c {
                let f = a[r][c];
                if f != 0.0 {
                    for j in 0..9 {
                        a[r][j] -= f * a[c][j];
                        inv[r][j] -= f * inv[c][j];
                    }
                }
            }
        }
    }
    Some(inv)
}

/// The engine's hemisphere operator in the frame whose +z is the normal (M
/// `0x140418860`'s constant tail: m = 0 terms coupled, the ±1 pairs, the ±2
/// terms scaled).
fn hemisphere_matrix() -> [[f64; 9]; 9] {
    let a = 0.5 / 3f64.sqrt();
    let b = 5f64.sqrt() / 16.0;
    let c = 5f64.sqrt() / 10.0;
    let d = (1.0f64 / 15.0).sqrt();
    let mut h = [[0.0; 9]; 9];
    h[0][0] = 0.25;
    h[0][2] = a;
    h[0][6] = b;
    h[1][1] = 0.1875;
    h[1][5] = c;
    h[2][0] = a;
    h[2][2] = 0.375;
    h[2][6] = d;
    h[3][3] = 0.1875;
    h[3][7] = c;
    h[4][4] = 0.156_25;
    h[5][1] = c;
    h[5][5] = 0.3125;
    h[6][0] = b;
    h[6][2] = d;
    h[6][6] = 0.3125;
    h[7][3] = c;
    h[7][7] = 0.3125;
    h[8][8] = 0.156_25;
    h
}

/// `RemoveHemisphereFromSHTerms(sh, normal)` (M `0x140417150`): each channel
/// rotated so `normal` is +z (`sub_1401EB330` builds the rotation from the
/// normal to (0, 0, 1)), the hemisphere operator applied, rotated back, and
/// the result subtracted from the input. The rotation is evaluated through
/// the basis at nine directions rather than by the engine's closed form
/// (exact for an order-3 function; the operator commutes with rotation about
/// z, so the frame's spin does not matter). A zero normal returns `sh`.
pub fn remove_hemisphere_from_sh(sh: &Sh27, normal: [f32; 3]) -> Sh27 {
    let n = [f64::from(normal[0]), f64::from(normal[1]), f64::from(normal[2])];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len < 1e-6 {
        return *sh;
    }
    let n = [n[0] / len, n[1] / len, n[2] / len];
    // R d = (t1·d, t2·d, n·d).
    let helper = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let t1 = normalize64(cross(helper, n));
    let t2 = cross(n, t1);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let to_frame = |d: [f64; 3]| [dot(t1, d), dot(t2, d), dot(n, d)];
    let from_frame = |e: [f64; 3]| std::array::from_fn::<f64, 3, _>(|k| e[0] * t1[k] + e[1] * t2[k] + e[2] * n[k]);
    let dirs: [[f64; 3]; 9] = SAMPLE_DIRECTIONS.map(normalize64);
    let b: [[f64; 9]; 9] = dirs.map(sh_basis);
    let Some(b_inv) = invert9(b) else { return *sh };
    let h = hemisphere_matrix();
    let solve = |values: [f64; 9]| -> [f64; 9] { std::array::from_fn(|i| (0..9).map(|k| b_inv[i][k] * values[k]).sum()) };
    std::array::from_fn(|ch| {
        let c: [f64; 9] = sh[ch].map(f64::from);
        // The function in the normal's frame: g(d) = f(Rᵀ d).
        let v: [f64; 9] = std::array::from_fn(|k| {
            let y = sh_basis(from_frame(dirs[k]));
            (0..9).map(|i| c[i] * y[i]).sum()
        });
        let framed = solve(v);
        let hh: [f64; 9] = std::array::from_fn(|i| (0..9).map(|j| h[i][j] * framed[j]).sum());
        // Back to the world: w(d) = h(R d).
        let u: [f64; 9] = std::array::from_fn(|k| {
            let y = sh_basis(to_frame(dirs[k]));
            (0..9).map(|i| hh[i] * y[i]).sum()
        });
        let removed = solve(u);
        std::array::from_fn(|i| (c[i] - removed[i]) as f32)
    })
}

/// `s_vmf_light::EvaluateSH` (X): `colour · (fC1·d·n + fC0·w)`.
fn lobe_evaluate(dir: [f32; 4], colour: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let k = fc1() * (dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2]) + fc0() * dir[3];
    colour.map(|c| c * k)
}

/// `s_vmf_light::GetMaxEnergySH` (X): the luminance along the lobe's own
/// direction.
pub fn lobe_max_energy(dir: [f32; 4], colour: [f32; 3]) -> f32 {
    luminance(lobe_evaluate(dir, colour, normalize3([dir[0], dir[1], dir[2]])))
}

/// `s_vmf_light::RebalanceSH(normal, t)` (X, read; `t` = 0.2 from
/// `SetSampleFromVMF`): when the DC share `DC/Max` lies in `(t, 1)`, `w`
/// drops to `w·Max·t/DC` and the direction grows by `1 + fC0·(w − w')/(fC1·d·n)`
/// (when that dot exceeds 1e-4), keeping the value along the normal.
pub fn rebalance_lobe(dir: [f32; 4], colour: [f32; 3], normal: [f32; 3], t: f32) -> [f32; 4] {
    let t = t.clamp(0.0, 1.0);
    let max = lobe_max_energy(dir, colour);
    let dc = luminance(lobe_evaluate(dir, colour, [0.0; 3]));
    let ratio = dc / max;
    if !(ratio > t && ratio < 1.0) {
        return dir;
    }
    let w = dir[3];
    let w2 = w * max * t / dc;
    let s = fc1() * (dir[0] * normal[0] + dir[1] * normal[1] + dir[2] * normal[2]);
    if s > 0.0001 {
        let k = 1.0 + fc0() * (w - w2) / s;
        return [dir[0] * k, dir[1] * k, dir[2] * k, w2];
    }
    dir
}

/// The sample (`s_geometry_sample`, 268 bytes in MCC; 2-h4 §2.5).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4Sample {
    pub position: RealPoint3d,
    pub lightmap_uv: [f32; 2],
    /// +20: the dual vMF; `[1].w` the analytic (sun) visibility.
    pub vmf: Halo4Vmf,
    /// +84…+112: the analytic light, when one is set.
    pub analytic: Option<Halo4AnalyticLight>,
    /// +116: the sun visibility at the object; `None` = −1, "ask the
    /// sun-occlusion query" (not run in a still view).
    pub sun_visibility: Option<f32>,
    /// +118.
    pub bsp: Option<BspIndex>,
    /// +120: the SH (air probes only; a surface hit carries none).
    pub sh: Sh27,
    /// +240: the surface normal (up when none).
    pub normal: [f32; 3],
    /// +252.
    pub valid: bool,
    /// +256: the surface lobes' summed peak energy.
    pub surface_energy: f32,
    /// +260: the air probes' peak luminance.
    pub probe_peak: f32,
    /// +267.
    pub pure_air_probe: bool,
    /// The hit's render triangle (its last index in its mesh), its
    /// texture coordinate there, and its part's material
    /// (`find_render_method_index_from_collision`): what the albedo sample
    /// reads.
    pub render_triangle: Option<u32>,
    pub texcoord: [f32; 2],
    pub material: Option<u16>,
    /// +228: the surface albedo (`sample_diffuse_textures`), black until
    /// sampled.
    pub albedo: [f32; 3],
}

impl Halo4Sample {
    /// `s_geometry_sample::Clear` with the position set.
    pub fn cleared(position: RealPoint3d) -> Self {
        Halo4Sample {
            position,
            lightmap_uv: [0.0; 2],
            vmf: CLEARED_VMF,
            analytic: None,
            sun_visibility: None,
            bsp: None,
            sh: [[0.0; 9]; 3],
            normal: [0.0, 0.0, 1.0],
            valid: false,
            surface_energy: 0.0,
            probe_peak: 0.0,
            pure_air_probe: false,
            render_triangle: None,
            texcoord: [0.0; 2],
            material: None,
            albedo: [0.0; 3],
        }
    }

    /// `s_geometry_sample::CalculateConfidence` (X, M `0x1404EFA40`): 1 for
    /// a pure air-probe sample; else `+256 / +260` when `+260 > 0` and at
    /// least `+256`, else 1; at most 0.99.
    pub fn confidence(&self) -> f32 {
        if self.pure_air_probe {
            return 1.0;
        }
        let c = if self.probe_peak > 0.0 && self.probe_peak >= self.surface_energy { self.surface_energy / self.probe_peak } else { 1.0 };
        c.min(0.99)
    }

    /// The analytical light index (+112): −1 none, 0xFFFF the sun.
    pub fn analytical_light_index(&self) -> i32 {
        self.analytic.map_or(-1, |a| a.index)
    }

    /// `SetSampleFromVMF` (X `0x829B2818`): both lobes rebalanced against
    /// the normal at 0.2, `+256` = their peak energies.
    pub fn set_from_vmf(&mut self, vmf: Halo4Vmf) {
        let mut v = vmf;
        let c0 = [v[1][0], v[1][1], v[1][2]];
        let c1 = [v[3][0], v[3][1], v[3][2]];
        v[0] = rebalance_lobe(v[0], c0, self.normal, 0.2);
        v[2] = rebalance_lobe(v[2], c1, self.normal, 0.2);
        self.surface_energy = lobe_max_energy(v[0], c0) + lobe_max_energy(v[2], c1);
        self.vmf = v;
    }
}

/// One active BSP's lightmap as the sampler reads it.
#[derive(Debug, Clone, Default)]
pub struct Halo4BspSampling {
    pub bsp: BspIndex,
    pub lighting: Halo4BspLighting,
    pub texels: Halo4LightmapTexels,
}

/// Everything the Halo 4 sampler reads beyond the level and the surface
/// mappings.
#[derive(Debug, Clone, Default)]
pub struct Halo4Sampling {
    pub bsps: Vec<Halo4BspSampling>,
    /// Per active BSP with a `structure lighting_info`.
    pub lighting_info: Vec<(BspIndex, Halo4LightingInfo)>,
    /// The materials' albedo inputs, when loaded
    /// ([`crate::geometry::material_albedo_halo4::halo4_albedo_load`]): a
    /// hit's [`Halo4Sample::albedo`] is sampled through them.
    pub albedo: Option<Halo4AlbedoSet>,
    pub warnings: Vec<String>,
}

impl Halo4Sampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo4BspSampling> {
        self.bsps.iter().find(|b| b.bsp == index)
    }

    pub fn info(&self, index: BspIndex) -> Option<&Halo4LightingInfo> {
        self.lighting_info.iter().find(|(b, _)| *b == index).map(|(_, i)| i)
    }

    /// `c_structure_renderer::lightmaps_available_on_any_active_bsp` (M
    /// `0x14088C220`).
    pub fn any_lightmap(&self) -> bool {
        self.bsps.iter().any(|b| b.lighting.valid)
    }

    /// `SetAnalyticLightInfo` (M `0x1404F1B40`) for `index` on `bsp`.
    pub fn analytic_light(&self, index: i32, bsp: BspIndex) -> Option<Halo4AnalyticLight> {
        let b = self.bsp(bsp)?;
        analytic_light_info(index, self.info(bsp), b.lighting.sun)
    }
}

/// Read every active BSP's lightmap textures and `stli`, each once.
/// `entries` is indexed by scenario BSP.
pub fn halo4_sampling_load(p: &mut dyn TagProvider, level: &Level, entries: &[Halo4BspEntryLighting]) -> Halo4Sampling {
    let mut out = Halo4Sampling::default();
    let mut warnings = Vec::new();
    out.lighting_info = halo4_lighting_info_load(p, level, &mut warnings);
    for b in &level.bsps {
        let entry = entries.get(usize::from(b.index)).copied().unwrap_or_default();
        let lighting = halo4_bsp_lighting(b.index, &b.structure, b.lightmap.as_ref(), &entry);
        let mut texels = Halo4LightmapTexels::default();
        if let Some(lm) = &b.lightmap {
            let scalar = |k: usize| lm.compression_scalars.get(k).copied().unwrap_or(0.0);
            texels.per_pixel_scalars = [scalar(0), scalar(1)];
            texels.per_vertex_scalars = [scalar(2), scalar(3)];
            if let LightmapKind::Halo4Vmf { textures } = &lm.kind {
                let mut load = |slot: usize| -> Option<StoredTexels> {
                    let r = textures.get(slot).filter(|r| !r.path.is_empty())?;
                    let t = read_tag(p, r, &mut warnings)?;
                    let s = StoredTexels::from_tag(&t, 0);
                    if s.is_none() {
                        warnings.push(format!("BSP {}: lightmap bitmap {} would not decode", b.index, r.path));
                    }
                    s
                };
                texels.color = load(0);
                texels.direction = load(1);
                texels.analytic = load(2);
                texels.per_vertex = load(6);
                texels.per_vertex_ao = load(7);
            }
        }
        out.bsps.push(Halo4BspSampling { bsp: b.index, lighting, texels });
    }
    out.warnings = warnings;
    out
}

/// How a sample ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo4SampleOutcome {
    Success,
    NoHit,
    HitButFailure,
    /// `scenario.new lightmaps` unset.
    NoLightmaps,
    /// The hit BSP has no valid lightmap: the default lobes, up normal.
    NoLightmapForBsp,
}

impl Halo4SampleOutcome {
    /// The engine's codes 1 and 2 (no hit, failure) that send the caller on
    /// to air probes.
    pub fn failed(self) -> bool {
        matches!(self, Halo4SampleOutcome::NoHit | Halo4SampleOutcome::HitButFailure | Halo4SampleOutcome::NoLightmaps)
    }
}

fn triangle(mesh: &LevelMesh, last: u32) -> Option<[usize; 3]> {
    let l = last as usize;
    let i = mesh.indices.get(l.checked_sub(2)?..=l)?;
    let tri = [i[0] as usize, i[1] as usize, i[2] as usize];
    tri.iter().all(|&v| v < mesh.vertices.len()).then_some(tri)
}

/// As Reach's sampler: the first triangle of the surface's run holding the
/// point (error above −1e-4), else the best.
fn best_triangle<'m>(runs: &[(u32, u16)], mesh_of: &dyn Fn(u16) -> Option<&'m LevelMesh>, point: [f32; 3]) -> Option<(u16, [usize; 3], f32, f32)> {
    let mut best: Option<(f32, u16, [usize; 3], f32, f32)> = None;
    for &(last, section) in runs {
        let Some(mesh) = mesh_of(section) else { continue };
        let Some(tri) = triangle(mesh, last) else { continue };
        let p = tri.map(|i| {
            let v = mesh.vertices[i].position;
            [v.x, v.y, v.z]
        });
        let (epsilon, s, t) = point_in_triangle3d(point, p[0], p[1], p[2]);
        if best.as_ref().is_none_or(|b| epsilon > b.0) {
            best = Some((epsilon, section, tri, s, t));
            if epsilon > -0.0001 {
                break;
            }
        }
    }
    best.map(|(_, section, tri, s, t)| (section, tri, s, t))
}

/// `PointDistanceFromLine` (X `0x83390F48`; inlined in M `0x1405942B0`):
/// the closest point of the segment `origin + dir·[0, 1]` to `p`.
fn point_distance_from_line(p: [f32; 3], origin: [f32; 3], dir: [f32; 3]) -> (f32, [f32; 3]) {
    let v = sub3(p, origin);
    let t = (dot3(dir, v) / dot3(dir, dir)).clamp(0.0, 1.0);
    let q = [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t];
    (dot3(sub3(q, p), sub3(q, p)).sqrt(), q)
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `PointDistanceFromTriangle` (M `0x1405942B0`, which does not decompile:
/// its prologue, normalise call, plane-distance early out against `max`
/// and inlined line distances match X `0x83390FE8`, read): the distance
/// from `p` to triangle `a, b, c` and the closest point, or `f32::MAX` when
/// the plane is farther than `max`. `n = normalise((b − a) × (c − b))`; the
/// point projected on the plane is inside when on the inner side of all
/// three edges (`((b − a) × (q − a))·n ≥ 0`, …); else the nearer of the
/// edges the tests name (ties to the second).
pub fn point_distance_from_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3], max: f32) -> (f32, [f32; 3]) {
    let (ab, bc, ca) = (sub3(b, a), sub3(c, b), sub3(a, c));
    let n = cross3(ab, bc);
    let l = dot3(n, n).sqrt();
    let n = if l > 0.0 { n.map(|x| x / l) } else { n };
    let d = dot3(a, n) - dot3(p, n);
    if d.abs() > max {
        return (f32::MAX, p);
    }
    let q = [p[0] + n[0] * d, p[1] + n[1] * d, p[2] + n[2] * d];
    let in0 = dot3(cross3(ab, sub3(q, a)), n) >= 0.0;
    let in1 = dot3(cross3(bc, sub3(q, b)), n) >= 0.0;
    let in2 = dot3(cross3(ca, sub3(q, c)), n) >= 0.0;
    let line_a = || point_distance_from_line(p, a, ab);
    let line_b = || point_distance_from_line(p, b, bc);
    let line_c = || point_distance_from_line(p, c, ca);
    let nearer = |x: (f32, [f32; 3]), y: (f32, [f32; 3])| if x.0 >= y.0 { y } else { x };
    match (in0, in1, in2) {
        (true, true, true) => (d.abs(), q),
        (true, true, false) => line_c(),
        (true, false, true) => line_b(),
        (true, false, false) => nearer(line_b(), line_c()),
        (false, true, true) => line_a(),
        (false, true, false) => nearer(line_a(), line_c()),
        (false, false, _) => nearer(line_a(), line_b()),
    }
}

/// `CalculateBarycentricCoordinates` (M `0x140593C80`, read): the weights
/// of `b` and `c` at `p`, as unsigned area ratios `|(p − a) × (c − a)| /
/// |n|` and `|(p − a) × (b − a)| / |n|`; 0.5 and 0.5 for a degenerate
/// triangle.
pub fn calculate_barycentric(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, f32) {
    let (d, e1, e2) = (sub3(p, a), sub3(b, a), sub3(c, a));
    let n = cross3(e2, e1);
    let area = dot3(n, n).sqrt();
    if area == 0.0 {
        return (0.5, 0.5);
    }
    let len = |v: [f32; 3]| dot3(v, v).sqrt();
    (len(cross3(d, e2)) / area, len(cross3(d, e1)) / area)
}

/// The instance branch of `geometry_test_collision_result` (M
/// `0x140597140`, read) for a Havok hit: over the hit's render triangles
/// (last index `3i + 2`), the one whose closest point to the hit is nearest
/// (strictly nearer replaces), then the closest point's barycentrics.
/// Returns `(vertices, s, t, last index)`.
fn closest_render_triangle(mesh: &LevelMesh, tris: &[u16], local: [f32; 3]) -> Option<([usize; 3], f32, f32, u32)> {
    let mut best: Option<(f32, [usize; 3], [f32; 3], u32)> = None;
    let mut best_d = f32::MAX;
    for &i in tris {
        let last = 3 * u32::from(i) + 2;
        let Some(tri) = triangle(mesh, last) else { continue };
        let p = tri.map(|k| {
            let v = mesh.vertices[k].position;
            [v.x, v.y, v.z]
        });
        let (d, q) = point_distance_from_triangle(local, p[0], p[1], p[2], best_d);
        if d < best_d {
            best_d = d;
            best = Some((d, tri, q, last));
        }
    }
    let (_, tri, q, last) = best?;
    let p = tri.map(|k| {
        let v = mesh.vertices[k].position;
        [v.x, v.y, v.z]
    });
    let (s, t) = calculate_barycentric(q, p[0], p[1], p[2]);
    Some((tri, s, t, last))
}

/// The hit's render triangles' last indices: all of a Havok hit's, else
/// the one picked.
fn tris_or_last(hit: &crate::physics::collisions::LevelHit, level: &Level, last: u32) -> Vec<u32> {
    match hit.havok {
        Some(h) => level.collision.bsp(hit.bsp).map_or(vec![last], |c| c.instances.havok.render_triangles(&h).iter().map(|&i| 3 * u32::from(i) + 2).collect()),
        None => vec![last],
    }
}

/// `find_render_method_index_from_collision` (inlined in M `0x140597140`):
/// the first part (in part order) holding any of the triangles whose
/// render method is not NONE.
fn render_method_of(mesh: &LevelMesh, lasts: &[u32]) -> Option<u16> {
    mesh.parts
        .iter()
        .filter(|p| lasts.iter().any(|&l| l >= p.index_start && l < p.index_start + p.index_count))
        .map(|p| p.material)
        .find(|&m| m != u16::MAX)
}

fn lerp_vmf(a: &Halo4Vmf, b: &Halo4Vmf, c: &Halo4Vmf, s: f32, t: f32) -> Halo4Vmf {
    std::array::from_fn(|k| std::array::from_fn(|j| shade(a[k][j], b[k][j], c[k][j], s, t)))
}

/// `c_geometry_sampler::sample` for Halo 4 (2-h4 §2.5): the first
/// front-facing structure or instance surface along `v` from `start`.
///
/// - instance: by its lightmap binding, per-pixel entries the texel at the
///   interpolated lightmap UV, per-vertex the three vertices' probes
///   (texel `vertex + offset`) interpolated `[inferred: decoded terms are
///   interpolated]`, probe and AO entries the instance's probe; the analytic
///   light from the record (`SetAnalyticLightInfo`);
/// - cluster part: per-vertex when flagged `per vertex lightmap part`
///   (offset = the `Lbsp.clusters` record's), else the texel at the
///   vertex lightmap UV; no analytic light `[inferred]`;
/// - a BSP without a valid lightmap: the default lobes with an up normal.
///
/// Then `SetSampleFromVMF`. Rays meet only the level: prefab instances'
/// collision is not in the level's collision (H4-E note 5) and other
/// objects are not modelled.
pub fn halo4_sample(level: &Level, mappings: &LevelSampling, sampling: &Halo4Sampling, start: RealPoint3d, v: RealVector3d) -> (Halo4SampleOutcome, Option<Halo4Sample>) {
    if level.scenario.lightmap.is_none() {
        return (Halo4SampleOutcome::NoLightmaps, None);
    }
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    // `PhysicsRayCastInput(.., 16)`: a decal-layer ray into the Havok
    // environment (the structure BSP's collision only without one).
    let Some(hit) = level.collision.test_vector_layer(level.active, start, v, flags, Some(LAYER_DECAL)) else { return (Halo4SampleOutcome::NoHit, None) };
    let Some(loaded) = level.bsps.iter().find(|b| b.index == hit.bsp) else { return (Halo4SampleOutcome::HitButFailure, None) };
    let mut out = Halo4Sample::cleared(hit.point);
    out.bsp = Some(hit.bsp);
    out.normal = [hit.normal.i, hit.normal.j, hit.normal.k];
    let (Some(bs), Some(maps)) = (sampling.bsp(hit.bsp), mappings.bsp(hit.bsp)) else { return (Halo4SampleOutcome::HitButFailure, None) };
    let Some(lm) = loaded.lightmap.as_ref() else {
        out.normal = [0.0, 0.0, 1.0];
        out.valid = true;
        out.set_from_vmf(DEFAULT_LIGHTING);
        return (Halo4SampleOutcome::NoLightmapForBsp, Some(out));
    };
    let sbsp = &loaded.structure;
    let meshes = &loaded.geometry.meshes;
    let pt = [hit.point.x, hit.point.y, hit.point.z];
    let vmf = match hit.instance {
        Some(ii) => {
            let i = usize::from(ii);
            let Some(info) = sbsp.instances.get(i) else { return (Halo4SampleOutcome::HitButFailure, None) };
            let Some(def) = info.definition else { return (Halo4SampleOutcome::HitButFailure, None) };
            let Some(mesh) = sbsp.definitions.get(usize::from(def)).and_then(|d| d.mesh).and_then(|m| meshes.get(usize::from(m))) else {
                return (Halo4SampleOutcome::HitButFailure, None);
            };
            let Some(d) = maps.definitions.get(usize::from(def)) else { return (Halo4SampleOutcome::HitButFailure, None) };
            let (local, _) = to_local(&info.transform, pt, [0.0; 3]);
            let local = [local.x, local.y, local.z];
            let picked = match hit.havok {
                // A Havok hit names its render triangles: the closest to the
                // hit point, at the closest point's barycentrics.
                Some(h) => {
                    let tris = level.collision.bsp(hit.bsp).map_or(&[][..], |c| c.instances.havok.render_triangles(&h));
                    closest_render_triangle(mesh, tris, local)
                }
                None => best_triangle(d.mapping.triangles(hit.surface), &|_| Some(mesh), local).map(|(_, tri, s, t)| (tri, s, t, tri[2] as u32)),
            };
            let Some((tri, s, t, last)) = picked else {
                return (Halo4SampleOutcome::HitButFailure, None);
            };
            out.render_triangle = Some(last);
            out.material = render_method_of(mesh, &tris_or_last(&hit, level, last));
            out.texcoord = [
                shade(mesh.vertices[tri[0]].texcoord.x, mesh.vertices[tri[1]].texcoord.x, mesh.vertices[tri[2]].texcoord.x, s, t),
                shade(mesh.vertices[tri[0]].texcoord.y, mesh.vertices[tri[1]].texcoord.y, mesh.vertices[tri[2]].texcoord.y, s, t),
            ];
            if let Some(a) = &sampling.albedo {
                out.albedo = a.albedo(hit.bsp, out.material, out.texcoord);
            }
            let vx = tri.map(|k| mesh.vertices[k]);
            let n = [
                shade(vx[0].normal.i, vx[1].normal.i, vx[2].normal.i, s, t),
                shade(vx[0].normal.j, vx[1].normal.j, vx[2].normal.j, s, t),
                shade(vx[0].normal.k, vx[1].normal.k, vx[2].normal.k, s, t),
            ];
            let m = &info.transform;
            out.normal = normalize3([0, 1, 2].map(|k| {
                let (f, l, u) = ([m.forward.i, m.forward.j, m.forward.k], [m.left.i, m.left.j, m.left.k], [m.up.i, m.up.j, m.up.k]);
                n[0] * f[k] + n[1] * l[k] + n[2] * u[k]
            }));
            let Some(binding) = bs.lighting.instances.get(i) else { return (Halo4SampleOutcome::HitButFailure, None) };
            out.analytic = sampling.analytic_light(binding.analytical_light_index, hit.bsp);
            match binding.entry {
                Halo4Entry::StaticPerVertex => {
                    let off = i64::from(binding.pervertex_offset);
                    let [a, b, c] = tri.map(|k| halo4_per_vertex_sample(&bs.texels, k as i64 + off));
                    a.zip(b).zip(c).map(|((a, b), c)| lerp_vmf(&a, &b, &c, s, t))
                }
                Halo4Entry::StaticProbe | Halo4Entry::StaticPerPixelAo | Halo4Entry::StaticPerVertexAo => binding.probe.map(|(v, _)| v),
                Halo4Entry::VertexColorLighting => Some(DEFAULT_LIGHTING),
                _ => uvs_of(lm, i).and_then(|u| {
                    let [a, b, c] = tri.map(|k| u.get(k).copied());
                    let (a, b, c) = (a?, b?, c?);
                    let uv = [shade(a.x, b.x, c.x, s, t), shade(a.y, b.y, c.y, s, t)];
                    out.lightmap_uv = uv;
                    Some(halo4_per_pixel_sample(&bs.texels, uv))
                }),
            }
        }
        None => {
            let mesh_of = |section: u16| sbsp.clusters.get(usize::from(section)).and_then(|c| c.mesh).and_then(|m| meshes.get(usize::from(m)));
            let Some((section, tri, s, t)) = best_triangle(maps.structure.triangles(hit.surface), &mesh_of, pt) else {
                return (Halo4SampleOutcome::HitButFailure, None);
            };
            let Some(mesh) = mesh_of(section) else { return (Halo4SampleOutcome::HitButFailure, None) };
            let vx = tri.map(|k| mesh.vertices[k]);
            out.normal = normalize3([
                shade(vx[0].normal.i, vx[1].normal.i, vx[2].normal.i, s, t),
                shade(vx[0].normal.j, vx[1].normal.j, vx[2].normal.j, s, t),
                shade(vx[0].normal.k, vx[1].normal.k, vx[2].normal.k, s, t),
            ]);
            let last = tri[2] as u32;
            let per_vertex_part = mesh
                .parts
                .iter()
                .find(|p| (p.index_start..p.index_start + p.index_count).contains(&last))
                .is_some_and(|p| p.part_flags.per_vertex_lightmap_part);
            if per_vertex_part {
                let off = lm.clusters.get(usize::from(section)).map_or(0, |c| i64::from(c.pervertex_offset));
                let [a, b, c] = tri.map(|k| halo4_per_vertex_sample(&bs.texels, k as i64 + off));
                a.zip(b).zip(c).map(|((a, b), c)| lerp_vmf(&a, &b, &c, s, t))
            } else {
                let uv = [
                    shade(vx[0].lightmap_texcoord.x, vx[1].lightmap_texcoord.x, vx[2].lightmap_texcoord.x, s, t),
                    shade(vx[0].lightmap_texcoord.y, vx[1].lightmap_texcoord.y, vx[2].lightmap_texcoord.y, s, t),
                ];
                out.lightmap_uv = uv;
                Some(halo4_per_pixel_sample(&bs.texels, uv))
            }
        }
    };
    match vmf {
        Some(vmf) => {
            out.valid = true;
            out.set_from_vmf(vmf);
            (Halo4SampleOutcome::Success, Some(out))
        }
        None => (Halo4SampleOutcome::HitButFailure, None),
    }
}

/// An air probe as the blend reads it: position, name, BSP, analytical
/// light index, SH and analytic visibility.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4AirProbe {
    pub position: RealPoint3d,
    pub name: String,
    pub bsp: BspIndex,
    pub analytical_light_index: i32,
    pub sh: Sh27,
    pub visibility: f32,
}

/// The active BSPs' `Lbsp.airprobes`, in BSP then element order.
pub fn halo4_air_probes(level: &Level) -> Vec<Halo4AirProbe> {
    let mut out = Vec::new();
    for b in &level.bsps {
        let Some(lm) = &b.lightmap else { continue };
        for a in &lm.airprobes {
            let Some(crate::geometry::lightprobe_definitions::StoredProbe::Halo4(p)) = &a.probe else { continue };
            let Some((_, sh)) = a.probe.as_ref().and_then(halo4_probe) else { continue };
            out.push(Halo4AirProbe {
                position: a.position,
                name: a.name.clone(),
                bsp: b.index,
                analytical_light_index: p.analytical_light_index,
                sh,
                visibility: crate::geometry::lightprobe_definitions::half_to_f32(p.analytical_visibility),
            });
        }
    }
    out
}

/// The blend of `sample_air_probes` over `probes` (M `0x1404F5820`, the
/// plain variant; the visibility-tested one serves Forge-atlas models only):
///
/// 1. the closest probe over every BSP (squared distance, first minimum);
/// 2. up to six probes of its BSP with its name strictly within
///    `max_radius`, the six nearest kept;
/// 3. weights `1/max(0.01, d)³`, normalised (all on the first when their
///    sum is ≤ 1e-15);
/// 4. SH = Σ w·SH, visibility = Σ w·clamp01(v), BSP = the heaviest's, +260
///    the SH's peak luminance, the lobes from the SH with `[1].w` the
///    visibility, the analytic light from the closest probe, flagged pure.
///
/// Returns the sample (none without a probe in range) and the distance to
/// the closest probe (`f32::MAX` with none).
pub fn halo4_blend_air_probes(probes: &[Halo4AirProbe], point: RealPoint3d, max_radius: f32, sampling: &Halo4Sampling) -> (Option<Halo4Sample>, f32) {
    let d2 = |a: &Halo4AirProbe| {
        let (x, y, z) = (point.x - a.position.x, point.y - a.position.y, point.z - a.position.z);
        y * y + x * x + z * z
    };
    let mut closest: Option<(f32, usize)> = None;
    for (i, a) in probes.iter().enumerate() {
        let d = d2(a);
        if closest.is_none_or(|(c, _)| c > d) {
            closest = Some((d, i));
        }
    }
    let Some((closest_d2, ci)) = closest else { return (None, f32::MAX) };
    let anchor = &probes[ci];
    let mut kept: Vec<(f32, usize)> = Vec::with_capacity(6);
    for (i, a) in probes.iter().enumerate() {
        if a.bsp != anchor.bsp || a.name != anchor.name {
            continue;
        }
        let d = d2(a);
        if max_radius * max_radius <= d {
            continue;
        }
        if kept.len() < 6 {
            kept.push((d, i));
        } else if let Some((f, _)) = kept.iter().enumerate().max_by(|x, y| x.1.0.total_cmp(&y.1.0))
            && kept[f].0 > d
        {
            kept[f] = (d, i);
        }
    }
    let closest_distance = closest_d2.sqrt();
    if kept.is_empty() {
        return (None, closest_distance);
    }
    let mut weights: Vec<f32> = kept.iter().map(|(d, _)| 1.0 / d.sqrt().max(0.01).powi(3)).collect();
    let total: f32 = weights.iter().sum();
    if total <= 1.0e-15 {
        weights.iter_mut().for_each(|w| *w = 0.0);
        weights[0] = 1.0;
    } else {
        weights.iter_mut().for_each(|w| *w /= total);
    }
    let mut s = Halo4Sample::cleared(point);
    let mut visibility = 0.0;
    let mut heaviest = 0.0;
    for ((_, i), w) in kept.iter().zip(&weights) {
        let a = &probes[*i];
        for c in 0..3 {
            for k in 0..9 {
                s.sh[c][k] += w * a.sh[c][k];
            }
        }
        visibility += a.visibility.clamp(0.0, 1.0) * w;
        if *w > heaviest {
            heaviest = *w;
            s.bsp = Some(a.bsp);
        }
    }
    s.pure_air_probe = true;
    s.valid = true;
    s.probe_peak = sh_peak_luminance(&s.sh);
    let ((d0, c0), (d1, c1)) = sh_to_lobes(&s.sh);
    s.vmf = [[d0[0], d0[1], d0[2], 0.0], [c0[0], c0[1], c0[2], visibility], [d1[0], d1[1], d1[2], 0.0], [c1[0], c1[1], c1[2], 1.0]];
    s.analytic = sampling.analytic_light(anchor.analytical_light_index, anchor.bsp);
    (Some(s), closest_distance)
}

/// [`halo4_blend_air_probes`] over the level's probes.
pub fn halo4_sample_air_probes(level: &Level, sampling: &Halo4Sampling, point: RealPoint3d, max_radius: f32) -> (Option<Halo4Sample>, f32) {
    halo4_blend_air_probes(&halo4_air_probes(level), point, max_radius, sampling)
}

/// The sample of one named probe (`sample_one_air_probe`, M `0x1404F69F0`;
/// body not read: taken as the blend of that one probe `[inferred]`).
pub fn halo4_sample_one_air_probe(probe: &Halo4AirProbe, point: RealPoint3d, sampling: &Halo4Sampling) -> Option<Halo4Sample> {
    halo4_blend_air_probes(std::slice::from_ref(probe), probe.position, f32::MAX, sampling).0.map(|mut s| {
        s.position = point;
        s
    })
}

/// Whether a record kind is one the sampler reads texels for (unused kinds
/// are the default lobes).
pub fn samples_texels(kind: LightmapRecordKind) -> bool {
    matches!(kind, LightmapRecordKind::PerPixel | LightmapRecordKind::PerVertex)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh_of_direction(d: [f32; 3], rgb: [f32; 3]) -> Sh27 {
        let y = sh_basis([f64::from(d[0]), f64::from(d[1]), f64::from(d[2])]);
        rgb.map(|c| std::array::from_fn(|i| c * y[i] as f32))
    }

    #[test]
    fn the_lobes_point_at_the_light_and_rank_by_luminance() {
        // A light from +z in green, a dimmer one from +x in red.
        let mut sh = sh_of_direction([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let red = sh_of_direction([1.0, 0.0, 0.0], [0.5, 0.0, 0.0]);
        for c in 0..3 {
            for k in 0..9 {
                sh[c][k] += red[c][k];
            }
        }
        let ((d0, c0), (d1, _)) = sh_to_lobes(&sh);
        assert!(d0[2] > 0.99, "lobe 0 is green's +z: {d0:?}");
        assert!(d1[0] > 0.99, "lobe 1 is red's +x: {d1:?}");
        assert!(c0[1] > 0.0);
        // The evaluation peaks toward the light, not away from it.
        assert!(sh_evaluate(&sh, [0.0, 0.0, 1.0])[1] > sh_evaluate(&sh, [0.0, 0.0, -1.0])[1]);
        assert!(sh_peak_luminance(&sh) > 0.0);
    }

    #[test]
    fn hemisphere_removal_is_rotation_consistent() {
        // Removing about +z from a z-aligned function equals the operator
        // applied directly; about another normal the result differs.
        let sh = sh_of_direction([0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);
        let about_z = remove_hemisphere_from_sh(&sh, [0.0, 0.0, 1.0]);
        let h = hemisphere_matrix();
        for i in 0..9 {
            let direct: f64 = (0..9).map(|j| h[i][j] * f64::from(sh[0][j])).sum();
            assert!((f64::from(about_z[0][i]) - (f64::from(sh[0][i]) - direct)).abs() < 1e-4, "term {i}");
        }
        let about_x = remove_hemisphere_from_sh(&sh, [1.0, 0.0, 0.0]);
        assert!((0..9).any(|i| (about_x[0][i] - about_z[0][i]).abs() > 1e-3));
        // Rotating the function and the normal together commutes.
        let sx = sh_of_direction([1.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let rx = remove_hemisphere_from_sh(&sx, [1.0, 0.0, 0.0]);
        let e = |s: &Sh27, d: [f32; 3]| sh_evaluate(s, d)[0];
        assert!((e(&rx, [1.0, 0.0, 0.0]) - e(&about_z, [0.0, 0.0, 1.0])).abs() < 1e-4);
        // A zero normal leaves the terms alone.
        assert_eq!(remove_hemisphere_from_sh(&sh, [0.0; 3]), sh);
    }

    #[test]
    fn rebalance_keeps_the_value_along_the_normal() {
        let dir = [0.0, 0.0, 0.5, 0.8];
        let colour = [1.0, 1.0, 1.0];
        let n = [0.0, 0.0, 1.0];
        let r = rebalance_lobe(dir, colour, n, 0.2);
        assert_ne!(r, dir, "a DC-heavy lobe is rebalanced");
        let before = lobe_evaluate(dir, colour, n)[0];
        let after = lobe_evaluate(r, colour, n)[0];
        assert!((before - after).abs() < 1e-5);
        assert!(r[3] < dir[3]);
    }

    #[test]
    fn the_blend_keeps_the_closest_probes_set() {
        let probe = |x: f32, name: &str, c: f32| Halo4AirProbe {
            position: RealPoint3d { x, y: 0.0, z: 0.0 },
            name: name.into(),
            bsp: 0,
            analytical_light_index: -1,
            sh: [[c, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3],
            visibility: 1.0,
        };
        // The closest is `a` at 1; `b` at 1.5 is another set and is left out.
        let probes = vec![probe(1.0, "a", 1.0), probe(1.5, "b", 100.0), probe(2.0, "a", 9.0)];
        let sampling = Halo4Sampling::default();
        let (s, closest) = halo4_blend_air_probes(&probes, RealPoint3d::default(), f32::MAX, &sampling);
        let s = s.unwrap();
        assert!((closest - 1.0).abs() < 1e-6);
        let expect = (1.0 + 9.0 / 8.0) / (1.0 + 1.0 / 8.0);
        assert!((s.sh[0][0] - expect).abs() < 1e-4, "{}", s.sh[0][0]);
        // Taking every probe (the nearest-six rule without the name) would
        // pull the 100 in.
        assert!(s.sh[0][0] < 10.0);
        assert!(s.pure_air_probe && (s.confidence() - 1.0).abs() < 1e-6);
        // A radius that holds none gives no sample but still the distance.
        let (none, d) = halo4_blend_air_probes(&probes, RealPoint3d::default(), 0.5, &sampling);
        assert!(none.is_none() && (d - 1.0).abs() < 1e-6);
    }
}
