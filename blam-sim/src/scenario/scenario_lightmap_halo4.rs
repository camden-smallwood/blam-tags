//! Halo 4's vMF lightmap as a draw binds it and as the CPU reads it: per BSP
//! the constants `SetLightmapCompressionConstants` (X `0x83B02BD0`, M
//! `0x1408C3710`) and `SetPerBspLightmapConstants` (X `0x83AB7268`, M
//! `0x14088B120`) set, the baked sun (`Lbsp +36 / +48`, flag 0x200), the
//! entry each instance draws with
//! (`update_cluster_instance_stream_and_determine_lighting_attributes`, X
//! `0x83ABA930`, M `0x14088ECB0`; `select_mesh_entry_point_for_pass`, M
//! `0x1408CE100`), and the texel decodes the geometry sampler reads
//! (`scenario_lightmap_point_sample`, X `0x82AFB328`; the per-vertex decode
//! of `include\lighting\vmf.fxh`). Sources: 1-h4 §2.4, §3.

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::render_geometry::VertexRange;
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_sampling::{StoredTexels, shade};
use crate::geometry::lightprobe_definitions::StoredProbe;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::{HALO4_TEXTURES, LightmapBsp, LightmapKind};
use crate::structures::structures::{MeshInfo, StructureBspModel};

/// A dual vMF basis as `ps_model_vmf_lighting` holds it (`s_dual_vmf_basis`,
/// 16 floats): lobe-0 direction and `w`, lobe-0 color and the analytic
/// (sun) scalar, lobe-1 direction and `w`, lobe-1 color and AO.
pub type Halo4Vmf = [[f32; 4]; 4];

/// Order-3 SH, red, green, blue × 9 (the sample's +120 / +156 / +192).
pub type Sh27 = [[f32; 9]; 3];

/// `s_dual_vmf_basis::SetDefaultLighting` (M `0x1408E6B70`; 1-h4 §3.4): what
/// a BSP without a lightmap, and every object when no active BSP has one,
/// draws with.
pub const DEFAULT_LIGHTING: Halo4Vmf = [[0.0, 0.0, 1.0, 0.1], [3.0, 3.0, 3.0, 0.0], [0.0, 0.0, -0.8, 0.2], [1.0, 0.9, 0.9, 1.0]];

/// `s_lightmap_sample::clear` (M `0x1408E6FE0`) / `sub_1408E6F70`: the lobes
/// of a sample nothing has filled (an object never sampled draws black).
pub const CLEARED_VMF: Halo4Vmf = [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// `ps_debug_ambient_intensity` when a BSP has no lightmap
/// (`setup_default_lighting`, M `0x1408C3E60`).
pub const DEBUG_AMBIENT_WITHOUT_LIGHTMAP: [f32; 3] = [0.2, 0.2, 0.3];

/// The `analytical light index` value that names the baked sun.
pub const SUN_ANALYTICAL_LIGHT: i32 = 0xFFFF;

/// `ps_bsp_lightmap_scale_constants.y` without an authored light probe, and
/// always for objects (2-h4 §2.6).
pub const MINIMUM_DIRECT_UNDER_SHADOW: f32 = 0.3;

/// The entry points of `entry_point_enum` a lit pass can select (1-h4 §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo4Entry {
    /// 17: no kit material compiles it; the part keeps the clear color.
    VertexColorLighting,
    StaticPerPixel,
    StaticPerPixelHybridRefinement,
    StaticPerPixelAnalytic,
    StaticPerPixelAnalyticHybridRefinement,
    StaticPerPixelFloatingShadow,
    StaticPerVertex,
    StaticProbe,
    StaticPerPixelFloatingShadowSimple,
    StaticPerPixelSimple,
    StaticPerPixelAo,
    StaticPerVertexAo,
}

impl Halo4Entry {
    /// The `entry_point_enum` number.
    pub fn number(self) -> u8 {
        match self {
            Halo4Entry::VertexColorLighting => 17,
            Halo4Entry::StaticPerPixel => 2,
            Halo4Entry::StaticPerPixelHybridRefinement => 3,
            Halo4Entry::StaticPerPixelAnalytic => 4,
            Halo4Entry::StaticPerPixelAnalyticHybridRefinement => 5,
            Halo4Entry::StaticPerPixelFloatingShadow => 6,
            Halo4Entry::StaticPerVertex => 7,
            Halo4Entry::StaticProbe => 8,
            Halo4Entry::StaticPerPixelFloatingShadowSimple => 34,
            Halo4Entry::StaticPerPixelSimple => 35,
            Halo4Entry::StaticPerPixelAo => 36,
            Halo4Entry::StaticPerVertexAo => 37,
        }
    }
}

/// `Lbsp.flags` bits the draw path reads, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4LightmapFlags {
    /// 0x200 `Floating shadows enabled`: the sun is `Lbsp +36 / +48`.
    pub floating_shadows: bool,
    /// 0x1000 `Using simplified irradiance lighting`.
    pub simplified_irradiance: bool,
    /// 0x4000 `Disable Hybrid Refinement`.
    pub disable_hybrid_refinement: bool,
}

impl Halo4LightmapFlags {
    pub fn from_names(names: &[String]) -> Self {
        let has = |n: &str| names.iter().any(|f| f.to_ascii_lowercase().starts_with(n));
        Halo4LightmapFlags {
            floating_shadows: has("floating shadows enabled"),
            simplified_irradiance: has("using simplified irradiance lighting"),
            disable_hybrid_refinement: has("disable hybrid refinement"),
        }
    }
}

/// An instance's lightmap binding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4InstanceLighting {
    pub entry: Halo4Entry,
    /// `Lbsp.instances[i].analytical light index`: −1 none, 0xFFFF the sun,
    /// else an `stli` generic light instance.
    pub analytical_light_index: i32,
    /// `vs_mesh_lightmap_compress_constant.z`: the per-vertex texel offset.
    pub pervertex_offset: i32,
    /// `Lbsp.instances[i].pervertex block index` (0 the 5-slice bitmap, 1 the
    /// AO bitmap), when set.
    pub pervertex_block: Option<u16>,
    /// The single probe's vMF and SH, set as constants for probe and AO
    /// instances.
    pub probe: Option<(Halo4Vmf, Sh27)>,
    /// Lightmap UVs exist for this instance (per-pixel entries need them).
    pub has_uvs: bool,
}

/// One BSP's lightmap bindings (the `EngineBSPPS` / `EngineBSPVS` constants
/// and textures).
#[derive(Debug, Clone, Default)]
pub struct Halo4BspLighting {
    pub bsp: BspIndex,
    /// The `Lbsp` passed the seven validity tests (the level loader keeps it
    /// only then).
    pub valid: bool,
    pub flags: Halo4LightmapFlags,
    /// In [`HALO4_TEXTURES`] order; an empty path for NONE.
    pub textures: Vec<TagReference>,
    /// `ps_bsp_lightmap_compress_constant_1`: `(D·512/511, I·512/511, −D/511,
    /// −I/511)`, the global and per-BSP scales at their default 1.
    pub compress_1: [f32; 4],
    /// `ps_bsp_lightmap_compress_constant_2`: `(sharpening factor (global,
    /// 0.65), 1, width, 0.5/width)`.
    pub compress_2: [f32; 4],
    /// `vs_bsp_lightmap_compress_constant`: `(per-vertex direct, indirect,
    /// 1, 1)`.
    pub vs_compress: [f32; 4],
    /// `ps_bsp_lightmap_scale_constants`: `(analytic scale 1, aulp +132 or
    /// 0.3, 0, 0)`.
    pub scale_constants: [f32; 4],
    /// The baked sun: direction (as stored, the light travels along it) and
    /// intensity, when the floating-shadows flag is set.
    pub sun: Option<([f32; 3], [f32; 3])>,
    /// `ps_static_floating_shadow_sharpening`: `(s+1, (s+1)/2 − 0.5, 0, 0)`,
    /// `s` = the BSP entry's `static shadow sharpening` (global 0).
    pub floating_shadow_sharpening: [f32; 4],
    /// Per sbsp instance.
    pub instances: Vec<Halo4InstanceLighting>,
    /// `ps_debug_ambient_intensity`: (0.2, 0.2, 0.3) without a lightmap, else
    /// 0. (Cluster parts choose by their `per vertex lightmap part` flag:
    /// entry 7, else 2.)
    pub debug_ambient: [f32; 3],
}

/// Per-BSP values the scenario's `structure bsps[i]` entry holds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4BspEntryLighting {
    /// `aulp +132` of `authored light probe`, when set.
    pub authored_minimum_direct: Option<f32>,
    /// `static shadow sharpening` (+184).
    pub static_shadow_sharpening: f32,
}

fn vec3(v: blam_tags::math::RealVector3d) -> [f32; 3] {
    [v.i, v.j, v.k]
}

/// The probe of a Halo 4 probe record as floats: 16 vMF halves
/// (`CreateFromHalfLightprobe`, X `0x83AE5378`) and 27 SH halves.
pub fn halo4_probe(p: &StoredProbe) -> Option<(Halo4Vmf, Sh27)> {
    let StoredProbe::Halo4(p) = p else { return None };
    let mut vmf = [[0.0; 4]; 4];
    for (k, h) in p.vmf.iter().enumerate() {
        vmf[k / 4][k % 4] = half_to_f32(*h);
    }
    let sh = p.sh.map(|c| c.map(half_to_f32));
    Some((vmf, sh))
}

/// The instance rule of M `0x14088ECB0` (1-h4 §2.4): per-vertex block 0 →
/// `static_per_vertex`; a probe → AO forms or `static_probe`; else per pixel
/// by the analytical light index and the `Lbsp` flags; a per-pixel instance
/// without lightmap UVs, and every instance of a BSP without a valid
/// lightmap, falls to the mesh's lighting policy (vertex color → 17, else 8),
/// which the games work out from the mesh when they load it (H4 `0x1409685E0`,
/// H2A `0x140966D90`): the stored field is never read.
pub fn halo4_instance_lighting(sbsp: &StructureBspModel, lightmap: Option<&LightmapBsp>, instance: usize) -> Halo4InstanceLighting {
    let mesh = instance_mesh(sbsp, instance);
    let mesh_policy = || match mesh {
        Some(mesh) if !mesh.has_vertex_color => Halo4Entry::StaticProbe,
        Some(_) | None => Halo4Entry::VertexColorLighting,
    };
    let none = |entry| Halo4InstanceLighting { entry, analytical_light_index: -1, pervertex_offset: 0, pervertex_block: None, probe: None, has_uvs: false };
    let Some(lm) = lightmap else { return none(mesh_policy()) };
    let Some(r) = lm.instances.get(instance) else { return none(mesh_policy()) };
    let flags = Halo4LightmapFlags::from_names(&lm.flags);
    let has_uvs = uvs_of(lm, instance).is_some_and(|uvs| !uvs.is_empty());
    let mut out = Halo4InstanceLighting {
        entry: Halo4Entry::StaticPerPixel,
        analytical_light_index: r.analytical_light_index,
        pervertex_offset: r.pervertex_offset,
        pervertex_block: r.pervertex_block,
        probe: None,
        has_uvs,
    };
    if mesh.is_some_and(|m| m.has_no_lightmap) {
        out.entry = mesh_policy();
        return out;
    }
    if r.pervertex_block == Some(0) {
        out.entry = Halo4Entry::StaticPerVertex;
        return out;
    }
    if let Some(p) = r.probe_block.and_then(|p| lm.stored_probes.get(usize::from(p))) {
        out.probe = halo4_probe(p);
        out.entry = if r.pervertex_block == Some(1) {
            Halo4Entry::StaticPerVertexAo
        } else if r.lightprobe_texture_array_index == 1 {
            Halo4Entry::StaticPerPixelAo
        } else {
            Halo4Entry::StaticProbe
        };
        return out;
    }
    if !has_uvs {
        out.entry = mesh_policy();
        return out;
    }
    let refinement = !(flags.floating_shadows || flags.disable_hybrid_refinement);
    out.entry = match r.analytical_light_index {
        -1 if flags.simplified_irradiance => Halo4Entry::StaticPerPixelSimple,
        -1 if refinement => Halo4Entry::StaticPerPixelHybridRefinement,
        -1 => Halo4Entry::StaticPerPixel,
        SUN_ANALYTICAL_LIGHT if flags.simplified_irradiance => Halo4Entry::StaticPerPixelFloatingShadowSimple,
        SUN_ANALYTICAL_LIGHT => Halo4Entry::StaticPerPixelFloatingShadow,
        _ if refinement => Halo4Entry::StaticPerPixelAnalyticHybridRefinement,
        _ => Halo4Entry::StaticPerPixelAnalytic,
    };
    out
}

/// The mesh an instance draws: its own, else its definition's.
fn instance_mesh(sbsp: &StructureBspModel, instance: usize) -> Option<&MeshInfo> {
    let instance = sbsp.instances.get(instance)?;
    let mesh = instance.mesh.or_else(|| sbsp.definitions.get(usize::from(instance.definition?))?.mesh)?;
    sbsp.meshes.get(usize::from(mesh))
}

/// The lightmap UVs of instance `i` (`per_instance_lightmap_texcoords[i]`),
/// two reals a vertex.
pub fn uvs_of(lm: &LightmapBsp, i: usize) -> Option<&VertexRange> {
    lm.per_instance_uvs.get(i)
}

/// One BSP's bindings (1-h4 §3.3–3.4). `lightmap` is the loader's (valid
/// only); `entry` the scenario BSP entry's values.
pub fn halo4_bsp_lighting(bsp: BspIndex, sbsp: &StructureBspModel, lightmap: Option<&LightmapBsp>, entry: &Halo4BspEntryLighting) -> Halo4BspLighting {
    let instances = (0..sbsp.instances.len()).map(|i| halo4_instance_lighting(sbsp, lightmap, i)).collect();
    let s = entry.static_shadow_sharpening + 1.0;
    let mut out = Halo4BspLighting {
        bsp,
        valid: lightmap.is_some(),
        instances,
        scale_constants: [1.0, entry.authored_minimum_direct.unwrap_or(MINIMUM_DIRECT_UNDER_SHADOW), 0.0, 0.0],
        floating_shadow_sharpening: [s, s / 2.0 - 0.5, 0.0, 0.0],
        debug_ambient: DEBUG_AMBIENT_WITHOUT_LIGHTMAP,
        ..Halo4BspLighting::default()
    };
    let Some(lm) = lightmap else { return out };
    out.debug_ambient = [0.0; 3];
    out.flags = Halo4LightmapFlags::from_names(&lm.flags);
    if let LightmapKind::Halo4Vmf { textures } = &lm.kind {
        out.textures.clone_from(textures);
    }
    let scalar = |k: usize| lm.compression_scalars.get(k).copied().unwrap_or(0.0);
    let (d, i) = (scalar(0), scalar(1));
    out.compress_1 = [d * 512.0 / 511.0, i * 512.0 / 511.0, -d / 511.0, -i / 511.0];
    let width = f32::from(lm.halo4_counts.map_or(0, |c| c.width));
    // lightmapSharpeningFactor (H4 X360 0x86E4E6A0; MCC 0x1424A14D8;
    // H2AMP Sapien 0x140C4ECCE reads 0x1427822E4).
    out.compress_2 = [0.65, 1.0, width, if width > 0.0 { 0.5 / width } else { 0.0 }];
    out.vs_compress = [scalar(2), scalar(3), 1.0, 1.0];
    if out.flags.floating_shadows {
        out.sun = lm.floating_shadow.map(|(dir, intensity)| (vec3(dir), vec3(intensity)));
    }
    out
}

/// A BSP's lightmap textures as the CPU reads them: image 0 of the color
/// (2 layers), direction (3 layers), analytic and per-vertex bitmaps.
#[derive(Debug, Clone, Default)]
pub struct Halo4LightmapTexels {
    pub color: Option<StoredTexels>,
    pub direction: Option<StoredTexels>,
    pub analytic: Option<StoredTexels>,
    pub per_vertex: Option<StoredTexels>,
    pub per_vertex_ao: Option<StoredTexels>,
    /// `perpixel compression scalar direct`, `indirect new`.
    pub per_pixel_scalars: [f32; 2],
    /// `pervertex compression scalar direct`, `indirect`.
    pub per_vertex_scalars: [f32; 2],
}

/// The slot of a [`HALO4_TEXTURES`] name.
pub fn halo4_texture_slot(name: &str) -> Option<usize> {
    HALO4_TEXTURES.iter().position(|n| *n == name)
}

/// `exp(log(1/512) · a)`: the stored alpha's HDR scale before the
/// compression scalar.
pub fn hdr_exponent(a: f32) -> f32 {
    ((1.0f32 / 512.0).ln() * a).exp()
}

fn direction_w(d: [f32; 3]) -> f32 {
    (1.0 - (d[0] * d[0] + d[1] * d[1] + d[2] * d[2])).max(0.0).sqrt()
}

/// `scenario_lightmap_point_sample` (X `0x82AFB328`, the CPU decode the
/// sampler and decorators read; read in the 360 build): the texel under
/// `uv` of each layer, point sampled.
///
/// - With direction (3 layers), color (2) and analytic (1): lobe-0
///   direction `(dir2.r, dir0.r, dir0.g)`, lobe-1 `(dir2.g, dir1.r,
///   dir1.g)`, each `w = √max(0, 1 − |d|²)`. The direction array is `dxn`,
///   read signed as the GPU reads it (BC5_SNORM, [`StoredTexels::texel_signed`]);
///   the 360 build's `·2 − 1` belongs to its unsigned upload, and on PC data
///   a remap after an unsigned decode is wrong where the block interpolates
///   across zero; colors `color[k].rgb ·
///   S_k · exp(log(1/512)·color[k].a)` (no `512/511` remap on the CPU);
///   `[1].w` = analytic `.r`, `[3].w` = 1.
/// - Simplified irradiance (color and analytic of one layer): lobe 0 =
///   `(0, 0.1, 0)`, `w = √0.99`, color from layer 0; lobe 1 zero.
/// - Otherwise the default lighting.
///
/// The global and per-BSP direct / indirect / analytic scales are at their
/// default 1.
pub fn halo4_per_pixel_sample(t: &Halo4LightmapTexels, uv: [f32; 2]) -> Halo4Vmf {
    let get = |s: &Option<StoredTexels>, layer: u32| s.as_ref().and_then(|s| s.texel_at(layer, uv, false));
    let get_signed = |s: &Option<StoredTexels>, layer: u32| s.as_ref().and_then(|s| s.texel_at_signed(layer, uv, false));
    let [sd, si] = t.per_pixel_scalars;
    let layers = |s: &Option<StoredTexels>| s.as_ref().map_or(0, |s| s.layers);
    if layers(&t.direction) == 3 && layers(&t.color) == 2 && layers(&t.analytic) == 1 {
        let (Some(d0), Some(d1), Some(d2), Some(c0), Some(c1), Some(a)) = (
            get_signed(&t.direction, 0),
            get_signed(&t.direction, 1),
            get_signed(&t.direction, 2),
            get(&t.color, 0),
            get(&t.color, 1),
            get(&t.analytic, 0),
        ) else {
            return DEFAULT_LIGHTING;
        };
        let dir0 = [d2[0], d0[0], d0[1]];
        let dir1 = [d2[1], d1[0], d1[1]];
        let k0 = sd * hdr_exponent(c0[3]);
        let k1 = si * hdr_exponent(c1[3]);
        return [
            [dir0[0], dir0[1], dir0[2], direction_w(dir0)],
            [c0[0] * k0, c0[1] * k0, c0[2] * k0, a[0]],
            [dir1[0], dir1[1], dir1[2], direction_w(dir1)],
            [c1[0] * k1, c1[1] * k1, c1[2] * k1, 1.0],
        ];
    }
    if layers(&t.color) == 1 && layers(&t.analytic) == 1 {
        let (Some(c), Some(a)) = (get(&t.color, 0), get(&t.analytic, 0)) else { return DEFAULT_LIGHTING };
        let k = sd * hdr_exponent(c[3]);
        let d = [0.0, 0.1, 0.0];
        return [[d[0], d[1], d[2], direction_w(d)], [c[0] * k, c[1] * k, c[2] * k, a[0]], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];
    }
    DEFAULT_LIGHTING
}

/// The three channels of texel `index` of `layer`, counted along the rows.
fn vertex_texel(map: &StoredTexels, layer: u32, index: i64) -> Option<[f32; 4]> {
    let index = u32::try_from(index).ok()?;
    map.texel_unorm565(layer, index.checked_rem(map.width)?, index.checked_div(map.width)?)
}

/// The per-vertex probe of texel `index` as the CPU sampler decodes it (Halo
/// 2 Anniversary Sapien `0x1405938B0`, Halo 4 Sapien `0x140595900`; the
/// shader's `sample_lightprobe_texture_565_vs` in `vmf.fxh` has the same
/// layout): texel `(index % width, index / width)`; layers 0 / 1 the direct /
/// indirect color, 2–4 `sh1..3`; directions `(sh1.r, sh2.r, sh3.r)·2 − 1` and
/// `(sh1.b, sh2.b, sh3.b)·2 − 1`; intensity `exp(log(1/512)·sh3.g)` × the
/// per-vertex scalar; sun `sh2.g`, AO `sh1.g`.
///
/// Without the bitmap, or with one of another depth than 5 or 6, the default
/// lighting. `None`: the bitmap has no such texel.
pub fn halo4_per_vertex_sample(t: &Halo4LightmapTexels, index: i64) -> Option<Halo4Vmf> {
    let Some(pv) = t.per_vertex.as_ref().filter(|map| matches!(map.layers, 5 | 6)) else { return Some(DEFAULT_LIGHTING) };
    let l = |k: u32| vertex_texel(pv, k, index);
    let (c0, c1, s1, s2, s3) = (l(0)?, l(1)?, l(2)?, l(3)?, l(4)?);
    let s = |v: f32| v * 2.0 - 1.0;
    let dd = [s(s1[0]), s(s2[0]), s(s3[0])];
    let di = [s(s1[2]), s(s2[2]), s(s3[2])];
    let e = hdr_exponent(s3[1]);
    let (kd, ki) = (e * t.per_vertex_scalars[0], e * t.per_vertex_scalars[1]);
    Some([
        [dd[0], dd[1], dd[2], direction_w(dd)],
        [c0[0] * kd, c0[1] * kd, c0[2] * kd, s2[1]],
        [di[0], di[1], di[2], direction_w(di)],
        [c1[0] * ki, c1[1] * ki, c1[2] * ki, s1[1]],
    ])
}

/// The corner of a triangle whose per-vertex probe lights a point with these
/// weights: the heaviest alone, nothing is blended (Halo 2 Anniversary Sapien
/// `0x140593978`–`0x1405939B5`, Halo 4 Sapien `0x1405959C8`).
pub fn halo4_nearest_corner([a, b, c]: [f32; 3]) -> usize {
    if b >= c {
        usize::from(b >= a)
    } else if c >= a {
        2
    } else {
        0
    }
}

/// An instance's probe under the occlusion painted on its vertices (Halo 2
/// Anniversary Sapien `0x140593DC9`): the texels of the three corners blended
/// by the point's weights, both lobes' colors × twice the green
/// (`0x140593F5B`), the red the analytic light and the blue the AO. Here the
/// three corners are blended, unlike the per-vertex probes.
///
/// Without the bitmap, or with one of several layers, the default lighting.
/// `None`: the bitmap has no such texel.
pub fn halo4_per_vertex_ao_sample(t: &Halo4LightmapTexels, probe: &Halo4Vmf, corners: [i64; 3], [_, s, u]: [f32; 3]) -> Option<Halo4Vmf> {
    let Some(map) = t.per_vertex_ao.as_ref().filter(|map| map.layers == 1) else { return Some(DEFAULT_LIGHTING) };
    let [a, b, c] = corners.map(|index| vertex_texel(map, 0, index));
    let (a, b, c) = (a?, b?, c?);
    let [analytic, light, occlusion] = std::array::from_fn(|k| shade(a[k], b[k], c[k], s, u));
    let color = |lobe: [f32; 4], w: f32| [lobe[0] * 2.0 * light, lobe[1] * 2.0 * light, lobe[2] * 2.0 * light, w];
    Some([probe[0], color(probe[1], analytic), probe[2], color(probe[3], occlusion)])
}

/// Whether `game` is one this module reads.
pub fn is_halo4(game: GameId) -> bool {
    // Halo 2 Anniversary multiplayer's lightmap validity and constants are
    // Halo 4's (`SetLightmapCompressionConstants` A 0x1408C2F30).
    matches!(game, GameId::Halo4 | GameId::Halo2Amp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hdr_exponent_spans_one_to_one_over_512() {
        assert!((hdr_exponent(0.0) - 1.0).abs() < 1e-6);
        assert!((hdr_exponent(1.0) - 1.0 / 512.0).abs() < 1e-7);
        // The shader's remap (512/511·v − 1/511) reaches 0 at a = 1; the CPU
        // decode does not: the two must disagree there.
        let shader = hdr_exponent(1.0) * 512.0 / 511.0 - 1.0 / 511.0;
        assert!(shader.abs() < 1e-6);
        assert!((hdr_exponent(1.0) - shader).abs() > 1e-3);
    }

    #[test]
    fn the_default_lighting_is_the_engine_constant() {
        assert_eq!(DEFAULT_LIGHTING[1], [3.0, 3.0, 3.0, 0.0]);
        assert_eq!(CLEARED_VMF[3], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(Halo4Entry::StaticPerPixelFloatingShadow.number(), 6);
        assert_eq!(Halo4Entry::VertexColorLighting.number(), 17);
    }

    fn words(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn word(r: u16, g: u16, b: u16) -> u16 {
        (r << 11) | (g << 5) | b
    }

    /// Two texels a row, two rows: texel 3 is `(1, 1)` of every layer.
    #[test]
    fn a_vertex_probe_divides_each_channel_by_its_own_largest_value() {
        use blam_tags::bitmap::BitmapFormat;
        let stored = [word(3, 5, 7), word(9, 11, 13), word(20, 33, 6), word(4, 17, 25), word(12, 10, 19)];
        let bytes: Vec<u16> = stored.iter().flat_map(|word| [0, 0, 0, *word]).collect();
        let t = Halo4LightmapTexels {
            per_vertex: StoredTexels::from_raw(BitmapFormat::R5g6b5, 2, 2, 5, words(&bytes)),
            per_vertex_scalars: [2.0, 3.0],
            ..Default::default()
        };
        let got = halo4_per_vertex_sample(&t, 3).unwrap();
        let e = hdr_exponent(10.0 / 63.0);
        let signed = |v: f32| v / 31.0 * 2.0 - 1.0;
        let (dd, di) = ([signed(20.0), signed(4.0), signed(12.0)], [signed(6.0), signed(25.0), signed(19.0)]);
        let want = [
            [dd[0], dd[1], dd[2], direction_w(dd)],
            [3.0 / 31.0 * 2.0 * e, 5.0 / 63.0 * 2.0 * e, 7.0 / 31.0 * 2.0 * e, 17.0 / 63.0],
            [di[0], di[1], di[2], direction_w(di)],
            [9.0 / 31.0 * 3.0 * e, 11.0 / 63.0 * 3.0 * e, 13.0 / 31.0 * 3.0 * e, 33.0 / 63.0],
        ];
        for (got, want) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
        // The control: widened to bytes first, the same word is another number.
        let widened = t.per_vertex.as_ref().unwrap().texel(0, 1, 1).unwrap();
        assert!((widened[0] - 3.0 / 31.0).abs() > 1e-4, "{widened:?}");
        assert_eq!(halo4_per_vertex_sample(&t, 4), None, "past the last texel");
        assert_eq!(halo4_per_vertex_sample(&Halo4LightmapTexels::default(), 3), Some(DEFAULT_LIGHTING));
    }

    #[test]
    fn the_heaviest_corner_lights_a_point_alone() {
        assert_eq!(halo4_nearest_corner([0.5, 0.3, 0.2]), 0);
        assert_eq!(halo4_nearest_corner([0.3, 0.5, 0.2]), 1);
        assert_eq!(halo4_nearest_corner([0.2, 0.3, 0.5]), 2);
        // Of equals the game takes the second corner before the first, and
        // the third only where it is heavier than the second.
        assert_eq!(halo4_nearest_corner([0.4, 0.4, 0.2]), 1);
        assert_eq!(halo4_nearest_corner([0.4, 0.2, 0.4]), 2);
        assert_eq!(halo4_nearest_corner([0.2, 0.4, 0.4]), 1);
    }

    #[test]
    fn painted_occlusion_scales_the_instances_probe() {
        use blam_tags::bitmap::BitmapFormat;
        let texels = [word(0, 0, 0), word(31, 63, 0), word(0, 63, 31)];
        let t = Halo4LightmapTexels { per_vertex_ao: StoredTexels::from_raw(BitmapFormat::R5g6b5, 3, 1, 1, words(&texels)), ..Default::default() };
        let probe = [[0.0, 0.0, 1.0, 0.1], [1.0, 2.0, 3.0, 0.9], [0.0, 1.0, 0.0, 0.2], [4.0, 5.0, 6.0, 0.9]];
        let got = halo4_per_vertex_ao_sample(&t, &probe, [0, 1, 2], [0.25, 0.5, 0.25]).unwrap();
        // Green 0.75 of its largest: the colors by 1.5.
        let want = [probe[0], [1.5, 3.0, 4.5, 0.5], probe[2], [6.0, 7.5, 9.0, 0.25]];
        for (got, want) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!((got - want).abs() < 1e-5, "{got} against {want}");
        }
        assert_eq!(halo4_per_vertex_ao_sample(&Halo4LightmapTexels::default(), &probe, [0, 1, 2], [1.0, 0.0, 0.0]), Some(DEFAULT_LIGHTING));
    }

    #[test]
    fn lightmap_flags_read_by_name() {
        let f = Halo4LightmapFlags::from_names(&["Floating shadows enabled".into(), "Disable Hybrid Refinement".into()]);
        assert!(f.floating_shadows && f.disable_hybrid_refinement && !f.simplified_irradiance);
    }

    #[test]
    fn the_per_pixel_direction_reads_dxn_signed() {
        use blam_tags::bitmap::BitmapFormat;
        // One 4×4 BC5 block per layer, every texel at endpoint 0.
        let block = |r: u8, g: u8| {
            let mut b = vec![0u8; 16];
            b[0] = r;
            b[8] = g;
            b
        };
        let direction = [block(0xC0, 0x40), block(0x20, 0xE0), block(0x10, 0xF0)].concat();
        let rgba = |n: usize| vec![0x40u8; 64 * n];
        let t = Halo4LightmapTexels {
            direction: StoredTexels::from_raw(BitmapFormat::Dxn, 4, 4, 3, direction),
            color: StoredTexels::from_raw(BitmapFormat::A8r8g8b8, 4, 4, 2, rgba(2)),
            analytic: StoredTexels::from_raw(BitmapFormat::A8r8g8b8, 4, 4, 1, rgba(1)),
            per_pixel_scalars: [1.0, 1.0],
            ..Default::default()
        };
        let v = halo4_per_pixel_sample(&t, [0.1, 0.1]);
        let k = 1.0 / 127.0;
        let want0 = [16.0 * k, -64.0 * k, 64.0 * k];
        let want1 = [-16.0 * k, 32.0 * k, -32.0 * k];
        for (got, want) in [(v[0], want0), (v[2], want1)] {
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-6, "{got:?} against {want:?}");
            }
            assert!((got[3] - direction_w(want)).abs() < 1e-6);
        }
        // The control: the 360 build's 2·unorm − 1 reads 0xC0 as +0.5, the
        // opposite sign of the signed read.
        let unsigned = t.direction.as_ref().unwrap().texel(0, 0, 0).unwrap()[0] * 2.0 - 1.0;
        assert!(unsigned > 0.4 && v[0][1] < -0.4, "{unsigned} {}", v[0][1]);
        assert_ne!(v, DEFAULT_LIGHTING);
    }
}
