//! Reach's geometry sampler: a ray into the level and the dual-vMF light at
//! what it hits (`c_geometry_sampler::sample`, X `0x82F49A08`; 2-reach §2.4),
//! the nearest-airprobe blend (`c_geometry_sampler::sample_air_probes`, X
//! `0x82F48480`, M located at `0x1406BAEA0`; 2-reach §2.3 row 7) and the sky's
//! light (`lights_sky_lighting_at_point_new`, X `0x82BD23D8`). Package R-E.
//!
//! Halo 3's sampler ([`crate::geometry::geometry_sampling`], Ares
//! `geometry/geometry_sampling.cpp`) gives the shape: the collision hit, the
//! surface's run in the `surface to triangle mapping`, the best triangle and
//! its weights. Reach differs in what a hit yields: dual-vMF terms, not SH
//! (1-reach §3.3–3.5), and an analytical light index. The mappings and the
//! collision come from E-G's [`LevelSampling`] (its Halo 3 bitmaps and skies
//! are not used here); the Reach bitmaps, the direction LUT and the skies'
//! dual vMF are read by [`reach_sampling_load`].

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_definitions::LevelMesh;
use crate::geometry::geometry_sampling::{LevelSampling, StoredTexels, part_material, point_in_triangle3d, read_tag, render_model_of, sample_diffuse_textures, shade};
use blam_tags::math::real_math::unit_or_unchanged;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::physics::collision_instanced_geometry::to_local;
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_lightmap::LightmapRecord;
use crate::scenario::scenario_lightmap_reach::{DIFFUSE_TABLE, DIRECTION_LUT, ReachBspLighting, ReachSkyLighting, SKY_ANALYTICAL_LIGHT, VmfTerms, decode_dual_vmf_texel, direction_lut_read, fetch_per_vertex_bytes, reach_bsp_lighting, reach_probe, reach_sky_lighting};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::LightmappingPolicy;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// One active BSP's Reach lightmap textures and draw bindings.
#[derive(Debug, Clone, Default)]
pub struct ReachBspSampling {
    pub bsp: BspIndex,
    /// The direction (DXN: exponent, sun visibility) and intensity (three
    /// layers) bitmaps' image 0.
    pub direction: Option<StoredTexels>,
    pub intensity: Option<StoredTexels>,
    pub scale: f32,
    pub lighting: ReachBspLighting,
}

/// What the Reach sampler reads beyond the [`Level`] and E-G's
/// [`LevelSampling`].
#[derive(Debug, Clone, Default)]
pub struct ReachSampling {
    pub bsps: Vec<ReachBspSampling>,
    /// Per scenario sky.
    pub skies: Vec<ReachSkyLighting>,
    /// `rasterizer\direction_lut_1002`.
    pub lut: Vec<[f32; 3]>,
    /// `rasterizer\diffusetable` (`g_sample_vmf_diffuse`).
    pub diffuse_table: Option<StoredTexels>,
    pub warnings: Vec<String>,
}

impl ReachSampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&ReachBspSampling> {
        self.bsps.iter().find(|b| b.bsp == index)
    }

    /// Sky `k`'s light, sky 0's when `k` has none.
    pub fn sky(&self, k: usize) -> ReachSkyLighting {
        self.skies.get(k).copied().filter(|s| s.dual_vmf.is_some()).or_else(|| self.skies.first().copied()).unwrap_or_default()
    }
}

/// Read the Reach lightmap textures of every active BSP, the direction LUT,
/// the diffuse table and each sky's render model, each tag once.
pub fn reach_sampling_load(p: &BackendTags, level: &Level) -> ReachSampling {
    let mut out = ReachSampling::default();
    let mut warnings = Vec::new();
    for b in &level.bsps {
        let lighting = reach_bsp_lighting(b.index, b.lightmap.as_ref(), b.structure.instances.len());
        let (direction, intensity, scale) = match &lighting.per_pixel {
            Some((a, i, s)) => {
                let d = read_tag(p, a, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
                let n = read_tag(p, i, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
                if d.is_none() || n.is_none() {
                    warnings.push(format!("BSP {}: a per-pixel lightmap bitmap would not decode", b.index));
                }
                (d, n, *s)
            }
            None => (None, None, 0.0),
        };
        out.bsps.push(ReachBspSampling { bsp: b.index, direction, intensity, scale, lighting });
    }
    out.lut = read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: DIRECTION_LUT.into() }, &mut warnings).and_then(|t| direction_lut_read(&t)).unwrap_or_default();
    out.diffuse_table = read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: DIFFUSE_TABLE.into() }, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
    for sky in &level.scenario.skies {
        let light = sky.sky.as_ref().and_then(|s| render_model_of(p, s, &mut warnings)).map(|rm| reach_sky_lighting(&rm.root())).unwrap_or_default();
        out.skies.push(light);
    }
    out.warnings = warnings;
    out
}

/// What a sample hit and the light there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachSample {
    pub terms: VmfTerms,
    /// 0 none; `0xFFBEEF00 | sky`; else an `stli` light's unique id.
    pub analytical_light_index: i32,
    pub point: RealPoint3d,
    /// The interpolated surface normal, in world space.
    pub normal: [f32; 3],
    /// The geometry test's surface normal: the hit triangle's vertex
    /// normals interpolated, not normalised, in the instance's own space for
    /// an instance hit (Ares `geometry_sampling.cpp:1076`, the `m_surface_normal`
    /// the bounce reads; Reach MCC haloreach.dll `0x18020C3B8` reads it from
    /// the test result at +0x28 and transforms only the copy it writes out).
    pub surface_normal: [f32; 3],
    pub bsp: BspIndex,
    pub cluster: Option<u16>,
    pub instance: Option<u16>,
    /// The hit material's albedo at the hit's UV (`sample_diffuse_textures`,
    /// [`crate::geometry::geometry_sampling::sample_diffuse_textures`]): zero
    /// when the sampling was loaded without albedo or the part names no
    /// material.
    pub albedo: [f32; 3],
    /// The sample's sun mask as the game's sample buffer holds it at +0x38
    /// (the lighting block's +0x2C, read by the decorator light, Reach Sapien
    /// `0x140B1A8C0`): a per-pixel texel and a per-vertex probe write the
    /// direction texel's mask there as well as at `terms[0][3]` (Sapien
    /// `0x14052C610`, `0x140526BA0`); a probe instance copies its sixteen
    /// halves, so it is `terms[2][3]` (`0x1405287A0`); the sky stand-in
    /// copies the sky's default dual vMF, `terms[2][3]` too.
    pub sun: f32,
}

/// How a sample ended (`e_geometry_sampler_outcome`, 2-reach §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachSampleOutcome {
    Success,
    NoHit,
    /// A surface was hit but its triangle or lightmap data could not be read.
    HitButFailure,
    /// The scenario names no `new lightmaps`: the built-in default sample.
    NoLightmaps,
    /// The hit BSP has no valid lightmap: the sky's default probe and sun.
    NoLightmapForBsp,
}

/// The vertex indices of the triangle whose last index is `last`
/// (Ares `geometry_sampling.cpp:223`: the mapping's first field is the
/// triangle's last index).
fn triangle(mesh: &LevelMesh, last: u32) -> Option<[usize; 3]> {
    let l = last as usize;
    let i = mesh.indices.get(l.checked_sub(2)?..=l)?;
    let tri = [i[0] as usize, i[1] as usize, i[2] as usize];
    tri.iter().all(|&v| v < mesh.vertices.len()).then_some(tri)
}

/// The first triangle of a run holding `point` (error above −1e-4), else
/// the best (Ares `:223–258`): `(mesh section, triangle, s, t, last index)`.
fn best_triangle<'m>(runs: &[(u32, u16)], mesh_of: &dyn Fn(u16) -> Option<&'m LevelMesh>, point: [f32; 3]) -> Option<(u16, [usize; 3], f32, f32, u32)> {
    let mut best: Option<(f32, u16, [usize; 3], f32, f32, u32)> = None;
    for &(last, section) in runs {
        let Some(mesh) = mesh_of(section) else { continue };
        let Some(tri) = triangle(mesh, last) else { continue };
        let p = tri.map(|i| {
            let v = mesh.vertices[i].position;
            [v.x, v.y, v.z]
        });
        let (epsilon, s, t) = point_in_triangle3d(point, p[0], p[1], p[2]);
        if best.as_ref().is_none_or(|b| epsilon > b.0) {
            best = Some((epsilon, section, tri, s, t, last));
            if epsilon > -0.0001 {
                break;
            }
        }
    }
    best.map(|(_, section, tri, s, t, last)| (section, tri, s, t, last))
}

/// The hit's albedo (module doc): the material of the part holding index
/// `last`, sampled at the triangle's interpolated texture coordinate.
fn hit_albedo(mappings: &LevelSampling, maps: &crate::geometry::geometry_sampling::BspSampling, mesh: &LevelMesh, last: u32, vx: &[blam_tags::render_model::RenderVertex; 3], s: f32, t: f32) -> [f32; 3] {
    let uv = [shade(vx[0].texcoord.x, vx[1].texcoord.x, vx[2].texcoord.x, s, t), shade(vx[0].texcoord.y, vx[1].texcoord.y, vx[2].texcoord.y, s, t)];
    sample_diffuse_textures(maps, &mappings.textures, part_material(mesh, last), uv)
}

/// A per-pixel texel's terms at `uv` (point sampled, clamped; MCC binds the
/// pair with clamp addressing, 1-reach §3.2), as the CPU sampler's block
/// holds them ([`texel_sample_terms`]).
fn texel_terms(bs: &ReachBspSampling, uv: [f32; 2]) -> Option<VmfTerms> {
    let (d, n) = (bs.direction.as_ref()?, bs.intensity.as_ref()?);
    let mask = d.texel_at(0, uv, false)?;
    let tex = [n.texel_at(0, uv, false)?, n.texel_at(1, uv, false)?, n.texel_at(2, uv, false)?];
    Some(texel_sample_terms(decode_dual_vmf_texel(mask, tex, bs.scale)))
}

/// The CPU sampler's block for a lightmap texel (Reach Sapien
/// `0x14052C610`) from the shader-side decode: the bandwidth is the
/// direction's length clamped to `[0, 1]` and the direction is divided by
/// that clamped value (so a length above 1 stays above 1); `[2]` is `(0, 0,
/// 0, mask)` (the mask is written at +12 and +44). A zero length, where the
/// game divides by zero, keeps the decode's up direction.
pub fn texel_sample_terms(mut t: VmfTerms) -> VmfTerms {
    let len = t[1][3];
    let clamped = if len.max(0.0) >= 1.0 { 1.0 } else { len.max(0.0) };
    if clamped > 0.0 {
        let k = len / clamped;
        for c in 0..3 {
            t[0][c] *= k;
        }
    }
    t[1][3] = clamped;
    t[2] = [0.0, 0.0, 0.0, t[0][3]];
    t
}

/// The CPU sampler's direction table (Reach Sapien `0x1423C6D70`, 92
/// entries, read by `0x140526BA0`).
pub const SAMPLER_DIRECTION_LUT: [[f32; 3]; 92] = [
    [0.0, 0.0, 1.0],
    [0.3607, 0.0, 0.9327],
    [0.1115, 0.3431, 0.9327],
    [0.6729, 0.0, 0.7397],
    [0.4795, 0.3484, 0.8054],
    [0.2079, 0.6399, 0.7397],
    [0.8944, 0.0, 0.4472],
    [0.7844, 0.3431, 0.5168],
    [0.5687, 0.6399, 0.5168],
    [0.2764, 0.8507, 0.4472],
    [-0.2918, 0.212, 0.9327],
    [-0.1832, 0.5637, 0.8054],
    [-0.5444, 0.3955, 0.7397],
    [-0.0839, 0.852, 0.5168],
    [-0.4329, 0.7386, 0.5168],
    [-0.7236, 0.5257, 0.4472],
    [-0.2918, -0.212, 0.9327],
    [-0.5927, -0.0, 0.8054],
    [-0.5444, -0.3955, 0.7397],
    [-0.8362, 0.1835, 0.5168],
    [-0.8362, -0.1835, 0.5168],
    [-0.7236, -0.5257, 0.4472],
    [0.1115, -0.3431, 0.9327],
    [-0.1832, -0.5637, 0.8054],
    [0.2079, -0.6399, 0.7397],
    [-0.4329, -0.7386, 0.5168],
    [-0.0839, -0.852, 0.5168],
    [0.2764, -0.8507, 0.4472],
    [0.4795, -0.3484, 0.8054],
    [0.5687, -0.6399, 0.5168],
    [0.7844, -0.3431, 0.5168],
    [0.9647, -0.212, 0.1561],
    [0.9647, 0.212, 0.1561],
    [0.9051, -0.3955, -0.1561],
    [0.9855, 0.0, -0.1699],
    [0.9051, 0.3955, -0.1561],
    [0.7236, -0.5257, -0.4472],
    [0.8362, -0.1835, -0.5168],
    [0.8362, 0.1835, -0.5168],
    [0.7236, 0.5257, -0.4472],
    [0.4998, 0.852, 0.1561],
    [0.0965, 0.983, 0.1561],
    [0.6558, 0.7386, -0.1561],
    [0.3045, 0.9372, -0.1699],
    [-0.0965, 0.983, -0.1561],
    [0.4329, 0.7386, -0.5168],
    [0.0839, 0.852, -0.5168],
    [-0.2764, 0.8507, -0.4472],
    [-0.6558, 0.7386, 0.1561],
    [-0.9051, 0.3955, 0.1561],
    [-0.4998, 0.852, -0.1561],
    [-0.7973, 0.5792, -0.1699],
    [-0.9647, 0.212, -0.1561],
    [-0.5687, 0.6399, -0.5168],
    [-0.7844, 0.3431, -0.5168],
    [-0.8944, -0.0, -0.4472],
    [-0.9051, -0.3955, 0.1561],
    [-0.6558, -0.7386, 0.1561],
    [-0.9647, -0.212, -0.1561],
    [-0.7973, -0.5792, -0.1699],
    [-0.4998, -0.852, -0.1561],
    [-0.7844, -0.3431, -0.5168],
    [-0.5687, -0.6399, -0.5168],
    [-0.2764, -0.8507, -0.4472],
    [0.0965, -0.983, 0.1561],
    [0.4998, -0.852, 0.1561],
    [-0.0965, -0.983, -0.1561],
    [0.3045, -0.9372, -0.1699],
    [0.6558, -0.7386, -0.1561],
    [0.0839, -0.852, -0.5168],
    [0.4329, -0.7386, -0.5168],
    [0.7973, 0.5792, 0.1699],
    [-0.3045, 0.9372, 0.1699],
    [-0.9855, -0.0, 0.1699],
    [-0.3045, -0.9372, 0.1699],
    [0.7973, -0.5792, 0.1699],
    [0.0, 0.0, -1.0],
    [-0.1115, 0.3431, -0.9327],
    [0.2918, 0.212, -0.9327],
    [-0.2079, 0.6399, -0.7397],
    [0.1832, 0.5637, -0.8054],
    [0.5444, 0.3955, -0.7397],
    [-0.3607, -0.0, -0.9327],
    [-0.6729, -0.0, -0.7397],
    [-0.4795, 0.3484, -0.8054],
    [-0.1115, -0.3431, -0.9327],
    [-0.2079, -0.6399, -0.7397],
    [-0.4795, -0.3484, -0.8054],
    [0.2918, -0.212, -0.9327],
    [0.5444, -0.3955, -0.7397],
    [0.1832, -0.5637, -0.8054],
    [0.5927, 0.0, -0.8054],
];

/// A per-vertex probe's six bytes as the CPU sampler decodes them (Reach
/// Sapien `0x140526BA0`; not the shader's `decompress_per_vertex`): each
/// value goes through a 16-bit unorm (`trunc(x·65535)/65535`); the mask is
/// `m/3`, not squared; the colours `(c/255)²·hdr` and the ambient
/// `(c/31)²·hdr`; the direction from [`SAMPLER_DIRECTION_LUT`] (up when the
/// index is 92 or more, the block's initial value, `0x140B79550`); lobe-0
/// bandwidth 1; `[2]` is `(0, 0, 1, m)`.
pub fn per_vertex_sample_terms(b: [u8; 6], hdr_scale: f32) -> VmfTerms {
    let dword = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let word = u16::from_le_bytes([b[4], b[5]]);
    let unorm = |x: f32| f32::from((x * 65535.0) as i32 as u16) / 65535.0;
    let m = unorm(((dword >> 7) & 3) as f32 / 3.0);
    let amb = |shift: u32| {
        let c = ((dword >> shift) & 0x1F) as f32 / 31.0;
        unorm(c * c) * hdr_scale
    };
    let col = |byte: u32| {
        let c = (byte & 0xFF) as f32 / 255.0;
        unorm(c * c) * hdr_scale
    };
    let dir = SAMPLER_DIRECTION_LUT.get((dword & 0x7F) as usize).copied().unwrap_or([0.0, 0.0, 1.0]);
    [
        [dir[0], dir[1], dir[2], m],
        [col(dword >> 24), col(u32::from(word)), col(u32::from(word >> 8)), 1.0],
        [0.0, 0.0, 1.0, m],
        [amb(9), amb(14), amb(19), 0.0],
    ]
}

/// The triangle corner a per-vertex sample reads (Reach Sapien
/// `0x1405287A0`): the vertex with the largest barycentric weight, `w0 = 1
/// − s − t`, `w1 = s`, `w2 = t`: when `s < t`, corner 2 if `t ≥ w0` else 0;
/// otherwise corner 1 if `s ≥ w0` else 0. The game reads that one vertex's
/// probe; it does not interpolate.
pub fn per_vertex_corner(s: f32, t: f32) -> usize {
    let w0 = (1.0 - s) - t;
    if s < t {
        if t >= w0 { 2 } else { 0 }
    } else if s >= w0 {
        1
    } else {
        0
    }
}

/// A cluster vertex's probe in its per-vertex block: the vertex index less
/// the cluster's `pervertex block offset` (MCC `reach_tag_test`
/// `0x1406B8540` = Sapien `0x1405287A0`: `vertex − clusters[k]+4`, asserting
/// "offsetted_index>=0"; the draw, `render_cluster_mesh_part`
/// `0x14080ABF0`, sets `per_vertex_lighting_offset.x` to the same offset for
/// the shader's `SV_VertexID − x`). `None` below 0.
pub fn cluster_probe_index(vertex: usize, offset: i32) -> Option<usize> {
    usize::try_from(vertex as i64 - i64::from(offset)).ok()
}

/// Probe `i` of a per-vertex block, as the CPU sampler decodes it.
fn per_vertex_terms(bs: &ReachBspSampling, block: u16, probe: usize) -> Option<VmfTerms> {
    let buffer = bs.lighting.per_vertex.get(usize::from(block))?.as_ref()?;
    if probe >= buffer.probes {
        return None;
    }
    Some(per_vertex_sample_terms(fetch_per_vertex_bytes(&buffer.bytes, probe)?, buffer.hdr_scale))
}

/// Sapien `0x1405278F0` chooses the sample by the placement's lightmapping
/// policy. For a single probe, `0x1405287A0` expands all sixteen stored
/// halves and `c_geometry_sampler::sample` (`0x14052A320`) gets the light
/// from the instance record at +8. The draw's modified mask and light ID
/// are for the shader alone.
fn instance_sample(
    policy: LightmappingPolicy,
    record: &LightmapRecord,
    probes: &[crate::geometry::lightprobe_definitions::StoredProbe],
    vertex: impl FnOnce(u16) -> Option<VmfTerms>,
    pixel: impl FnOnce() -> Option<VmfTerms>,
) -> Option<(VmfTerms, i32)> {
    let terms = match policy {
        LightmappingPolicy::SingleProbe => reach_probe(probes.get(usize::from(record.probe_block?))?)?.0,
        LightmappingPolicy::PerVertex => vertex(record.pervertex_block?)?,
        LightmappingPolicy::PerPixelShared if record.lightprobe_texture_array_index != -1 => pixel()?,
        _ => return None,
    };
    Some((terms, record.analytical_light_index))
}

/// An instance hit with no lighting data (no per-vertex probe, no probe, no
/// lightmap UVs): the game logs "sampled from something with no lighting
/// data?" and returns a success lit by the sky object (Reach Sapien
/// `0x14052A320`: the block from `0x140B7C060`, sky 0's render model),
/// normal up, albedo 1, analytical light 0 (no sun). `None` without sky 0's
/// dual vMF.
pub fn no_lighting_data_sample(sampling: &ReachSampling) -> Option<VmfTerms> {
    sampling.skies.first()?.dual_vmf
}

/// The sky's sample for a BSP with no lightmap: `default dual vmf` and sky
/// `k`'s sun (`0xFFBEEF00 | k`).
pub fn reach_sky_sample(sampling: &ReachSampling, sky: usize) -> Option<(VmfTerms, i32)> {
    let s = sampling.sky(sky);
    Some((s.dual_vmf?, SKY_ANALYTICAL_LIGHT | (sky as i32 & 0xFF)))
}

/// `c_geometry_sampler::sample` for Reach (X `0x82F49A08`; 2-reach §2.4): the
/// first front-facing structure or instance surface along `v` from `start`
/// and its light:
///
/// The ray's flags are `c_geometry_sampler::geometry_test_vector`'s (X
/// `0x82F43E00`): `collision_test_flags_build(0x4811, 0)` with bit 3 (the
/// sampler passes 0 for its "skip" argument). `build_bsp_flags_from_collision_flags`
/// (X `0x82F84380`) maps bits 11 and 14 to the walk's front faces and
/// ignore-invisible; bit 4 is the render-only BSPs
/// (`instanced_geometry_test_vector_internal` X `0x82F83C18` takes an
/// instance definition's `render bsp` when it has one), so an instance is
/// met on its render surfaces, not its simplified `collision info` shell;
/// and `instanced_geometry_test_vector` (X `0x82F84058`) culls an instance
/// whose `collision info` holds no surface
/// ([`CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION`]). On the shell
/// m10's sunk cliff rock (`tree_m10_cliffs` placement 4829) met
/// `m10_000` instance 351 from behind, below the cliff, and came out dark.
///
/// - cluster parts and per-pixel instances: the per-pixel texel at the hit's
///   lightmap UV as the CPU block holds it ([`texel_sample_terms`]); the
///   analytical light is the BSP's default sky's (`0xFFBEEF00 | default
///   sky`) for a cluster, the record's for an instance;
/// - per-vertex clusters (a part flagged `per vertex lightmap part`) and
///   instances: the probe of the triangle's nearest corner
///   ([`per_vertex_corner`]), decoded by [`per_vertex_sample_terms`] (MCC
///   Sapien `0x1405287A0`, `0x140526BA0`: one vertex, not an
///   interpolation); a cluster's probe of vertex `j` is `j − pervertex block
///   offset` ([`cluster_probe_index`]);
/// - probe instances: the probe;
/// - an instance with none of these (or whose data would not read): a
///   success lit by the sky ([`no_lighting_data_sample`]);
/// - a BSP with no valid lightmap: the sky (outcome `NoLightmapForBsp`).
///
/// Another object's cached light (the game's object hits) is not modelled:
/// rays meet only the level.
pub fn reach_sample(level: &Level, mappings: &LevelSampling, sampling: &ReachSampling, start: RealPoint3d, v: RealVector3d) -> (ReachSampleOutcome, Option<ReachSample>) {
    if level.scenario.lightmap.is_none() {
        return (ReachSampleOutcome::NoLightmaps, None);
    }
    let flags = CollisionTestFlags::new(
        CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE | CollisionTestFlags::RENDER_ONLY_BSPS | CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION,
    );
    let Some(hit) = level.collision.test_vector(level.active, start, v, flags) else { return (ReachSampleOutcome::NoHit, None) };
    let Some(loaded) = level.bsps.iter().find(|b| b.index == hit.bsp) else { return (ReachSampleOutcome::HitButFailure, None) };
    let default_sky = level.scenario.bsps.get(usize::from(hit.bsp)).and_then(|b| b.default_sky).map_or(0, usize::from);
    let mut out = ReachSample {
        terms: [[0.0; 4]; 4],
        analytical_light_index: 0,
        point: hit.point,
        normal: [hit.normal.i, hit.normal.j, hit.normal.k],
        surface_normal: [hit.normal.i, hit.normal.j, hit.normal.k],
        bsp: hit.bsp,
        cluster: None,
        instance: hit.instance,
        albedo: [0.0; 3],
        sun: 0.0,
    };
    let (Some(bs), Some(maps)) = (sampling.bsp(hit.bsp), mappings.bsp(hit.bsp)) else { return (ReachSampleOutcome::HitButFailure, None) };
    let Some(lm) = loaded.lightmap.as_ref() else {
        return match reach_sky_sample(sampling, default_sky) {
            Some((terms, light)) => {
                out.terms = terms;
                out.sun = terms[2][3];
                out.analytical_light_index = light;
                (ReachSampleOutcome::NoLightmapForBsp, Some(out))
            }
            None => (ReachSampleOutcome::HitButFailure, None),
        };
    };
    let sbsp = &loaded.structure;
    let meshes = &loaded.geometry.meshes;
    let pt = [hit.point.x, hit.point.y, hit.point.z];
    match hit.instance {
        Some(ii) => {
            let i = usize::from(ii);
            let Some(info) = sbsp.instances.get(i) else { return (ReachSampleOutcome::HitButFailure, None) };
            let Some(def) = info.definition else { return (ReachSampleOutcome::HitButFailure, None) };
            let Some(mesh) = sbsp.definitions.get(usize::from(def)).and_then(|d| d.mesh).and_then(|m| meshes.get(usize::from(m))) else {
                return (ReachSampleOutcome::HitButFailure, None);
            };
            let Some(d) = maps.definitions.get(usize::from(def)) else { return (ReachSampleOutcome::HitButFailure, None) };
            let (local, _) = to_local(&info.transform, pt, [0.0; 3]);
            let Some((_, tri, s, t, last)) = best_triangle(d.mapping.triangles(hit.surface), &|_| Some(mesh), [local.x, local.y, local.z]) else {
                return (ReachSampleOutcome::HitButFailure, None);
            };
            let vx = tri.map(|k| mesh.vertices[k]);
            out.albedo = hit_albedo(mappings, maps, mesh, last, &vx, s, t);
            let n = [
                shade(vx[0].normal.i, vx[1].normal.i, vx[2].normal.i, s, t),
                shade(vx[0].normal.j, vx[1].normal.j, vx[2].normal.j, s, t),
                shade(vx[0].normal.k, vx[1].normal.k, vx[2].normal.k, s, t),
            ];
            out.surface_normal = n;
            let m = &info.transform;
            out.normal = unit_or_unchanged([0, 1, 2].map(|k| {
                let (f, l, u) = ([m.forward.i, m.forward.j, m.forward.k], [m.left.i, m.left.j, m.left.k], [m.up.i, m.up.j, m.up.k]);
                n[0] * f[k] + n[1] * l[k] + n[2] * u[k]
            }));
            let Some(record) = lm.instances.get(i) else { return (ReachSampleOutcome::HitButFailure, None) };
            let sample = instance_sample(
                info.lightmapping_policy, record, &lm.stored_probes,
                |block| per_vertex_terms(bs, block, tri[per_vertex_corner(s, t)]),
                || {
                    let u = lm.per_instance_uvs.get(i)?;
                    let [a, b, c] = tri.map(|k| u.uvs.get(k).copied());
                    let (a, b, c) = (a?, b?, c?);
                    texel_terms(bs, [shade(a.x, b.x, c.x, s, t), shade(a.y, b.y, c.y, s, t)])
                },
            );
            match sample {
                Some((terms, analytical)) => {
                    out.analytical_light_index = analytical;
                    out.terms = terms;
                    out.sun = terms[2][3];
                    (ReachSampleOutcome::Success, Some(out))
                }
                None => match no_lighting_data_sample(sampling) {
                    Some(terms) => {
                        out.terms = terms;
                        out.sun = terms[2][3];
                        out.normal = [0.0, 0.0, 1.0];
                        out.albedo = [1.0; 3];
                        out.analytical_light_index = 0;
                        (ReachSampleOutcome::Success, Some(out))
                    }
                    None => (ReachSampleOutcome::HitButFailure, None),
                },
            }
        }
        None => {
            let mesh_of = |section: u16| sbsp.clusters.get(usize::from(section)).and_then(|c| c.mesh).and_then(|m| meshes.get(usize::from(m)));
            let Some((section, tri, s, t, last)) = best_triangle(maps.structure.triangles(hit.surface), &mesh_of, pt) else {
                return (ReachSampleOutcome::HitButFailure, None);
            };
            let Some(mesh) = mesh_of(section) else { return (ReachSampleOutcome::HitButFailure, None) };
            out.cluster = Some(section);
            let vx = tri.map(|k| mesh.vertices[k]);
            out.albedo = hit_albedo(mappings, maps, mesh, last, &vx, s, t);
            out.surface_normal = [
                shade(vx[0].normal.i, vx[1].normal.i, vx[2].normal.i, s, t),
                shade(vx[0].normal.j, vx[1].normal.j, vx[2].normal.j, s, t),
                shade(vx[0].normal.k, vx[1].normal.k, vx[2].normal.k, s, t),
            ];
            out.normal = unit_or_unchanged(out.surface_normal);
            out.analytical_light_index = SKY_ANALYTICAL_LIGHT | (default_sky as i32 & 0xFF);
            // The part holding the triangle's last index (the run's own
            // index-buffer position, as `find_render_method_index_from_collision`
            // finds the part).
            let per_vertex_part = mesh
                .parts
                .iter()
                .find(|p| (p.index_start..p.index_start + p.index_count).contains(&last))
                .is_some_and(|p| p.flags.per_vertex_lightmap_part);
            let terms = if per_vertex_part {
                bs.lighting.clusters.get(usize::from(section)).copied().flatten().and_then(|c| {
                    cluster_probe_index(tri[per_vertex_corner(s, t)], c.offset).and_then(|probe| per_vertex_terms(bs, c.block, probe))
                })
            } else {
                let uv = [
                    shade(vx[0].lightmap_texcoord.x, vx[1].lightmap_texcoord.x, vx[2].lightmap_texcoord.x, s, t),
                    shade(vx[0].lightmap_texcoord.y, vx[1].lightmap_texcoord.y, vx[2].lightmap_texcoord.y, s, t),
                ];
                texel_terms(bs, uv)
            };
            match terms {
                Some(terms) => {
                    out.terms = terms;
                    out.sun = terms[2][3];
                    (ReachSampleOutcome::Success, Some(out))
                }
                None => (ReachSampleOutcome::HitButFailure, None),
            }
        }
    }
}

/// `c_geometry_sampler::sample_air_probes` (X `0x82F48480`; 2-reach §2.3
/// row 7): over the active BSPs' Lbsp `airprobes` whose `manual bsp flags`
/// are empty or meet `bsps`, up to the six nearest, weighted `1/max(d,
/// 0.01)³` and normalised; the 16 terms blended, the two direction triples
/// renormalised; the analytical light of the heaviest probe. `None` with no
/// probe.
pub fn reach_sample_air_probes(level: &Level, bsps: BspMask, point: RealPoint3d) -> Option<(VmfTerms, i32)> {
    let mut near: Vec<(f32, VmfTerms, i32)> = Vec::with_capacity(6);
    for a in level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter()) {
        let flags = u32::from(a.manual_bsp_flags as u16);
        if flags != 0 && flags & bsps.0 == 0 {
            continue;
        }
        let Some((terms, light)) = a.probe.as_ref().and_then(reach_probe) else { continue };
        let d = a.position.distance_to(point);
        if near.len() < 6 {
            near.push((d, terms, light));
        } else if let Some((f, _)) = near.iter().enumerate().max_by(|x, y| x.1.0.total_cmp(&y.1.0))
            && d < near[f].0
        {
            near[f] = (d, terms, light);
        }
    }
    blend_air_probes(&near)
}

/// The blend of [`reach_sample_air_probes`] over `(distance, terms, light)`.
pub fn blend_air_probes(near: &[(f32, VmfTerms, i32)]) -> Option<(VmfTerms, i32)> {
    if near.is_empty() {
        return None;
    }
    let weights: Vec<f32> = near.iter().map(|(d, _, _)| 1.0 / d.max(0.01).powi(3)).collect();
    let total: f32 = weights.iter().sum();
    let mut out = [[0.0f32; 4]; 4];
    for ((_, terms, _), w) in near.iter().zip(&weights) {
        for k in 0..4 {
            for j in 0..4 {
                out[k][j] += terms[k][j] * w / total;
            }
        }
    }
    for k in [0, 2] {
        let d = unit_or_unchanged([out[k][0], out[k][1], out[k][2]]);
        out[k][..3].copy_from_slice(&d);
    }
    let heaviest = weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    Some((out, near[heaviest].2))
}

/// `lights_sky_lighting_at_point_new` (X `0x82BD23D8`; 2-reach §2.3 row 8):
/// the sky of the point's cluster (its visible sky, the BSP's default sky
/// outside every cluster), its `default dual vmf` and sun.
pub fn reach_sky_lighting_at_point(level: &Level, sampling: &ReachSampling, point: RealPoint3d) -> Option<(VmfTerms, i32)> {
    let sky = match level.collision.cluster_at(level.active, point) {
        Some(c) => level.portals.visible_sky(c).and_then(|s| usize::try_from(s).ok()),
        None => None,
    }
    .or_else(|| level.bsps.first().and_then(|b| level.scenario.bsps.get(usize::from(b.index))?.default_sky.map(usize::from)))
    .unwrap_or(0);
    reach_sky_sample(sampling, sky)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_sampling_preserves_the_baked_probe_and_the_records_analytical_light() {
        use crate::geometry::lightprobe_definitions::{DualVmfProbe, StoredProbe};
        use blam_tags::math::floating_point_tools::f32_to_half;
        let mut source = DualVmfProbe { analytical_light_index: SKY_ANALYTICAL_LIGHT, ..Default::default() };
        source.vmf[3] = f32_to_half(0.25);
        source.vmf[11] = f32_to_half(0.5);
        let record = LightmapRecord { probe_block: Some(0), analytical_light_index: 42, ..Default::default() };
        let probes = [StoredProbe::Reach(source)];
        let (terms, light) = instance_sample(LightmappingPolicy::SingleProbe, &record, &probes, |_| unreachable!(), || unreachable!()).unwrap();
        assert_eq!((terms[0][3], terms[2][3], light), (0.25, 0.5, 42));
        assert!(instance_sample(LightmappingPolicy::PerVertex, &record, &probes, |_| unreachable!(), || unreachable!()).is_none());
        let pixel = [[0.125; 4]; 4];
        assert_eq!(instance_sample(LightmappingPolicy::PerPixelShared, &record, &probes, |_| unreachable!(), || Some(pixel)), Some((pixel, 42)));
    }

    #[test]
    fn the_air_probe_blend_weights_by_inverse_cube() {
        let probe = |c: f32, dir: [f32; 3]| -> VmfTerms { [[dir[0], dir[1], dir[2], 1.0], [c, c, c, 1.0], [dir[0], dir[1], dir[2], 1.0], [c, c, c, 0.0]] };
        // One at 1 wu (colour 1), one at 2 wu (colour 9): weights 1 and 1/8.
        let (t, light) = blend_air_probes(&[(1.0, probe(1.0, [0.0, 0.0, 1.0]), 7), (2.0, probe(9.0, [1.0, 0.0, 0.0]), 9)]).unwrap();
        let expect = (1.0 * 1.0 + 9.0 / 8.0) / (1.0 + 1.0 / 8.0);
        assert!((t[1][0] - expect).abs() < 1e-5);
        // Directions renormalised; the heaviest probe's light.
        let len = (t[0][0] * t[0][0] + t[0][1] * t[0][1] + t[0][2] * t[0][2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert_eq!(light, 7);
        // The disagreeing weighting (1/d) would give another colour.
        let wrong = (1.0 + 9.0 / 2.0) / 1.5;
        assert!((t[1][0] - wrong).abs() > 0.5);
        assert!(blend_air_probes(&[]).is_none());
    }

    /// The CPU sampler's per-vertex decode (Sapien `0x140526BA0`): the mask is
    /// `m/3`, not squared, and `[2]` is `(0, 0, 1, m)`. Control: the shader's
    /// `decompress_per_vertex` gives `(m/3)²`.
    #[test]
    fn per_vertex_samples_take_the_mask_unsquared() {
        // Direction 1, mask code 2, ambient codes 31/0/15, colours 255/128/0.
        let dword: u32 = 1 | (2 << 7) | (31 << 9) | (15 << 19) | (255 << 24);
        let word: u16 = 128;
        let mut b = [0u8; 6];
        b[..4].copy_from_slice(&dword.to_le_bytes());
        b[4..].copy_from_slice(&word.to_le_bytes());
        let t = per_vertex_sample_terms(b, 2.0);
        assert!((t[0][3] - 2.0 / 3.0).abs() < 1e-4, "{:?}", t[0]);
        assert_eq!(t[2], [0.0, 0.0, 1.0, t[0][3]]);
        assert_eq!([t[0][0], t[0][1], t[0][2]], SAMPLER_DIRECTION_LUT[1]);
        assert!((t[1][0] - 2.0).abs() < 1e-3 && (t[1][1] - 2.0 * (128.0f32 / 255.0).powi(2)).abs() < 1e-3 && t[1][2] == 0.0);
        assert!((t[3][0] - 2.0).abs() < 1e-3 && t[3][1] == 0.0);
        let lut: Vec<[f32; 3]> = SAMPLER_DIRECTION_LUT.to_vec();
        let shader = crate::scenario::scenario_lightmap_reach::decompress_per_vertex(b, &lut, 2.0);
        assert!((shader[0][3] - 4.0 / 9.0).abs() < 1e-4, "the shader squares the mask");
        assert!((shader[0][3] - t[0][3]).abs() > 0.1);
        // An index past the table keeps the block's up direction.
        let mut far = b;
        far[0] = (far[0] & 0x80) | 100;
        assert_eq!(&per_vertex_sample_terms(far, 2.0)[0][..3], &[0.0, 0.0, 1.0]);
    }

    /// A per-vertex hit reads its triangle's nearest corner (Sapien
    /// `0x1405287A0`). Control: an interpolation would mix all three.
    #[test]
    fn per_vertex_samples_take_the_nearest_corner() {
        assert_eq!(per_vertex_corner(0.1, 0.1), 0);
        assert_eq!(per_vertex_corner(0.6, 0.2), 1);
        assert_eq!(per_vertex_corner(0.2, 0.6), 2);
        // Ties: s = w0 → corner 1; t = w0 with s < t → corner 2.
        assert_eq!(per_vertex_corner(0.5, 0.0), 1);
        assert_eq!(per_vertex_corner(0.0, 0.5), 2);
        // The control: at the centroid an interpolation weighs each corner a
        // third; the game takes corner 1 alone.
        assert_eq!(per_vertex_corner(1.0 / 3.0, 1.0 / 3.0), 1);
        assert_ne!(crate::geometry::geometry_sampling::shade(0.0, 1.0, 0.0, 1.0 / 3.0, 1.0 / 3.0), 1.0);
    }

    /// The CPU texel block (Sapien `0x14052C610`): the bandwidth is clamped to
    /// 1 and the direction divided by the clamped value; `[2]` is `(0, 0, 0,
    /// mask)`. Control: the shader-side decode keeps the unclamped length.
    #[test]
    fn texel_samples_clamp_the_bandwidth() {
        // Direction (1, 1, 1)·(2·0.9 − 1) = 0.8 each: length 1.386.
        let tex = [[0.5, 0.5, 0.5, 0.9], [0.5, 0.5, 0.5, 0.9], [0.2, 0.2, 0.2, 0.9]];
        let shader = decode_dual_vmf_texel([0.0, 0.0, 0.0, 0.75], tex, 2.0);
        assert!(shader[1][3] > 1.3, "the shader decode keeps the length ({})", shader[1][3]);
        let t = texel_sample_terms(shader);
        assert_eq!(t[1][3], 1.0);
        let len = (t[0][0] * t[0][0] + t[0][1] * t[0][1] + t[0][2] * t[0][2]).sqrt();
        assert!((len - shader[1][3]).abs() < 1e-4, "the direction keeps its length over a clamped bandwidth ({len})");
        assert_eq!(t[2], [0.0, 0.0, 0.0, 0.75]);
        // Under 1 nothing changes but `[2]`.
        let short = decode_dual_vmf_texel([0.0, 0.0, 0.0, 0.5], [[0.5, 0.5, 0.5, 0.6], [0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.2, 0.5]], 2.0);
        let ts = texel_sample_terms(short);
        assert_eq!((ts[0], ts[1], ts[3]), (short[0], short[1], short[3]));
    }

    /// An instance with no lighting data takes sky 0's dual vMF (the sky
    /// object's, Sapien `0x14052A320`). Control: without a sky there is
    /// nothing to take.
    #[test]
    fn no_lighting_data_takes_the_sky() {
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 1.0], [1.0, 2.0, 3.0, 0.5], [0.0, 0.0, 0.0, 0.25], [0.1, 0.1, 0.1, 0.0]];
        let with = ReachSampling { skies: vec![ReachSkyLighting { dual_vmf: Some(terms), sun: None }], ..ReachSampling::default() };
        assert_eq!(no_lighting_data_sample(&with), Some(terms));
        assert_eq!(no_lighting_data_sample(&ReachSampling::default()), None);
    }

    /// A cluster vertex's probe is the vertex less the cluster's offset
    /// (MCC `0x1406B8540`): m35_070's cluster 0 (offset 4462) reads probe 38
    /// for vertex 4500 and nothing below its offset; an offset-0 cluster
    /// reads its vertex. Control: adding the offset (the old reading) names
    /// probe 8962.
    #[test]
    fn cluster_probes_subtract_the_offset() {
        assert_eq!(cluster_probe_index(4500, 4462), Some(38));
        assert_eq!(cluster_probe_index(4461, 4462), None);
        assert_eq!(cluster_probe_index(7, 0), Some(7));
        assert_ne!(cluster_probe_index(4500, 4462), Some(4500 + 4462));
    }
}
