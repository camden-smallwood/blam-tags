//! Reach's geometry sampler: a ray into the level and the dual-vMF light at
//! what it hits (`c_geometry_sampler::sample`, X `0x82F49A08`; 2-reach §2.4),
//! the nearest-airprobe blend (`c_geometry_sampler::sample_air_probes`, X
//! `0x82F48480`, M located at `0x1406BAEA0`; 2-reach §2.3 row 7) and the sky's
//! light (`lights_sky_lighting_at_point_new`, X `0x82BD23D8`). Package R-E.
//!
//! Halo 3's sampler ([`crate::geometry::geometry_sampling`], Ares
//! `geometry/geometry_sampling.cpp`) gives the shape: the collision hit, the
//! surface's drawn triangles, the best of them and its weights. Reach differs
//! in what a hit yields: dual-vMF terms, not SH (1-reach §3.3–3.5), and an
//! analytical light index. The surfaces' albedo comes from [`LevelSampling`]
//! (its Halo 3 bitmaps and skies are not used here); the Reach bitmaps and the
//! skies' dual vMF are read by [`reach_sampling_load`].

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::render_geometry::GeometryPiece;
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_sampling::{LevelSampling, SampledBsp, StoredTexels, sample_diffuse_textures, sampled_triangle, sky_render_model, transform_normal};
use crate::geometry::lightprobe_definitions::StoredProbe;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapRecord};
use crate::scenario::scenario_lightmap_reach::{ReachBspLighting, ReachSkyLighting, SKY_ANALYTICAL_LIGHT, VmfTerms, decode_dual_vmf_texel, reach_bsp_lighting, reach_probe, reach_sky_lighting};
use crate::scenario::scenario_sky::{DefaultSkyRule, default_light_sky, structure_sky_index};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_lighting_info_reach::AnalyticalLightIndex;
use crate::structures::structures::LightmappingPolicy;
use crate::tag_files::Tags;

/// One active BSP's Reach lightmap textures and draw bindings.
#[derive(Debug, Clone, Default)]
pub struct ReachBspSampling {
    pub bsp: BspIndex,
    /// The direction (DXN: exponent, sun visibility) and intensity (three
    /// layers) bitmaps' image 0.
    pub direction: Option<StoredTexels>,
    pub intensity: Option<StoredTexels>,
    pub scale: f32,
    pub lighting: Arc<ReachBspLighting>,
    /// Holds the air probes.
    lightmap: Option<Arc<LightmapBsp>>,
}

/// What the Reach sampler reads beyond the [`Level`] and the surfaces' albedo
/// in [`LevelSampling`].
#[derive(Debug, Clone, Default)]
pub struct ReachSampling {
    pub bsps: Vec<ReachBspSampling>,
    /// Per scenario sky.
    pub skies: Vec<ReachSkyLighting>,
}

impl ReachSampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&ReachBspSampling> {
        self.bsps.iter().find(|b| b.bsp == index)
    }

    /// Sky `k`'s light, `k` taken modulo the skies there are (Sapien
    /// `0x140B7BD50`); sky 0's when that one has none.
    pub fn sky(&self, k: usize) -> ReachSkyLighting {
        let sky = k.checked_rem(self.skies.len()).and_then(|k| self.skies.get(k)).filter(|sky| sky.dual_vmf.is_some());
        sky.or(self.skies.first()).copied().unwrap_or_default()
    }

    /// An analytical light id with a sky's number modulo the skies there are
    /// (Sapien `0x140B7BD50`): one that names none, 255, is a sky too.
    fn light_id(&self, id: i32) -> i32 {
        match AnalyticalLightIndex::from_raw(id) {
            AnalyticalLightIndex::Sky(sky) => sky_light_id(usize::from(sky).checked_rem(self.skies.len()).unwrap_or(usize::from(sky))),
            AnalyticalLightIndex::None | AnalyticalLightIndex::Uber { .. } => id,
        }
    }
}

/// The analytical light id of a sky's sun.
fn sky_light_id(sky: usize) -> i32 {
    SKY_ANALYTICAL_LIGHT | (sky as i32 & 0xFF)
}

/// Read the Reach lightmap textures of every active BSP and each sky's light.
pub fn reach_sampling_load(bsps: Vec<SampledBsp>, tags: &Tags) -> ReachSampling {
    let skies = bsps.first().map(|bsp| Arc::clone(&bsp.scenario.skies)).unwrap_or_default();
    let light = |sky: &TagReference| Some(reach_sky_lighting(&sky_render_model(tags, sky)?.root()));
    ReachSampling {
        bsps: bsps.into_iter().map(|bsp| bsp_sampling(bsp, tags)).collect(),
        skies: skies.iter().map(|sky| sky.sky.as_ref().and_then(light).unwrap_or_default()).collect(),
    }
}

fn bsp_sampling(bsp: SampledBsp, tags: &Tags) -> ReachBspSampling {
    let (index, lightmap, instances) = (bsp.index, bsp.lightmap.as_deref(), bsp.structure.instances.len());
    let lighting = match &bsp.reach_lighting {
        Some(shared) => shared.get(index, lightmap, instances, tags),
        None => Arc::new(reach_bsp_lighting(index, lightmap, instances)),
    };
    let (direction, intensity, scale) = match &lighting.per_pixel {
        Some((direction, intensity, scale)) => (StoredTexels::load(tags, direction, 0), StoredTexels::load(tags, intensity, 0), *scale),
        None => (None, None, 0.0),
    };
    ReachBspSampling { bsp: bsp.index, direction, intensity, scale, lighting, lightmap: bsp.lightmap }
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
    /// normals interpolated, not normalized, in the instance's own space for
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
/// `m/3`, not squared; the colors `(c/255)²·hdr` and the ambient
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
    let (light, block) = (bs.lighting.per_vertex.as_ref()?, usize::from(block));
    Some(per_vertex_sample_terms(light.probe(block, probe)?, *light.hdr_scales.get(block)?))
}

/// Sapien `0x1405278F0` chooses the sample by the placement's lightmapping
/// policy. For a single probe, `0x1405287A0` expands all sixteen stored
/// halves and `c_geometry_sampler::sample` (`0x14052A320`) gets the light
/// from the instance record at +8. The draw's modified mask and light ID
/// are for the shader alone.
fn instance_sample(
    policy: LightmappingPolicy,
    record: &LightmapRecord,
    probes: &[StoredProbe],
    vertex: impl FnOnce(u16) -> Option<VmfTerms>,
    pixel: impl FnOnce() -> Option<VmfTerms>,
) -> Option<(VmfTerms, i32)> {
    let terms = match policy {
        LightmappingPolicy::SingleProbe => reach_probe(probes.get(usize::from(record.probe_block?))?)?.0,
        LightmappingPolicy::PerVertex => vertex(record.pervertex_block?)?,
        LightmappingPolicy::PerPixelShared if record.lightprobe_texture_array_index != -1 => pixel()?,
        LightmappingPolicy::PerPixelShared
        | LightmappingPolicy::PerPixelSeparate
        | LightmappingPolicy::PerPixel
        | LightmappingPolicy::Exclude
        | LightmappingPolicy::PerPixelAo
        | LightmappingPolicy::PerVertexAo
        | LightmappingPolicy::Other => return None,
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
    Some((sampling.sky(sky).dual_vmf?, sampling.light_id(sky_light_id(sky))))
}

/// The analytical light of a cluster surface (Sapien `0x14052A320`): that of
/// the **subpart** with the surface's first triangle that lies in a part
/// (`0x1405275D0`), which need not be the triangle the point is on.
/// `default_sky`, the BSP's, only where no subpart holds it. A stored 0 is sky 0
/// (`0x140809E10`).
fn cluster_analytical_light(bsp: &SampledBsp, surface: usize, default_sky: usize) -> i32 {
    let stored = bsp.structure.surfaces.of(surface).iter().find_map(|&(mesh, triangle)| {
        let view = bsp.mesh(mesh)?;
        view.part_of(triangle)?;
        Some(subpart_light(view.piece, triangle))
    });
    match stored.flatten() {
        None => sky_light_id(default_sky),
        Some(0) => sky_light_id(0),
        Some(light) => light,
    }
}

/// The `analytical light index` of the subpart that draws a triangle.
fn subpart_light(piece: &GeometryPiece, triangle: u32) -> Option<i32> {
    let last = triangle.checked_mul(3)? + 2;
    let subpart = piece.subparts.iter().position(|subpart| last.checked_sub(subpart.index_start).is_some_and(|into| into < subpart.index_count))?;
    piece.subpart_lights.get(subpart).copied()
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
///   analytical light is the drawn subpart's for a cluster, asked for only
///   when the texel or probe has a sun part above 0, and the record's for an
///   instance;
/// - per-vertex clusters (a part flagged `per vertex lightmap part`) and
///   instances: the probe of the triangle's nearest corner
///   ([`per_vertex_corner`]), decoded by [`per_vertex_sample_terms`] (MCC
///   Sapien `0x1405287A0`, `0x140526BA0`: one vertex, not an
///   interpolation); a cluster's probe of vertex `j` is `j − pervertex block
///   offset` ([`cluster_probe_index`]);
/// - probe instances: the probe;
/// - an instance with none of these (or whose data would not read): a
///   success lit by the sky ([`no_lighting_data_sample`]);
/// - a BSP with no valid lightmap: a sky (outcome `NoLightmapForBsp`), the one
///   seen from the hit's cluster, else the BSP's.
///
/// `mappings`: the level's, for the albedo. Rays meet the level alone; objects
/// are the caller's.
pub fn reach_sample(level: &Level, mappings: &LevelSampling, sampling: &ReachSampling, start: RealPoint3d, v: RealVector3d) -> (ReachSampleOutcome, Option<ReachSample>) {
    if level.scenario.settings.lightmap.is_none() {
        return (ReachSampleOutcome::NoLightmaps, None);
    }
    let flags = CollisionTestFlags::new(
        CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE | CollisionTestFlags::RENDER_ONLY_BSPS | CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION,
    );
    let Some(hit) = level.collision.test_vector(level.active, start, v, flags) else { return (ReachSampleOutcome::NoHit, None) };
    let failed = (ReachSampleOutcome::HitButFailure, None);
    let (Some(bs), Some(maps)) = (sampling.bsp(hit.bsp), mappings.bsp(hit.bsp)) else { return failed };
    let bsp = &maps.level;
    let mut out = ReachSample {
        terms: [[0.0; 4]; 4],
        analytical_light_index: 0,
        point: hit.point,
        normal: hit.normal.to_array(),
        surface_normal: hit.normal.to_array(),
        bsp: hit.bsp,
        cluster: None,
        instance: hit.instance,
        albedo: [0.0; 3],
        sun: 0.0,
    };
    let lit = |mut out: ReachSample, terms: VmfTerms, light: i32| {
        (out.terms, out.sun, out.analytical_light_index) = (terms, terms[2][3], sampling.light_id(light));
        out
    };
    let Some(lm) = bsp.lightmap.as_deref() else {
        let sky = sky_without_lightmap(level, hit.bsp, level.cluster_at(hit.point.to_array()));
        return match reach_sky_sample(sampling, sky) {
            Some((terms, light)) => (ReachSampleOutcome::NoLightmapForBsp, Some(lit(out, terms, light))),
            None => failed,
        };
    };
    let Some(found) = sampled_triangle(bsp, &hit, false) else { return failed };
    let [_, s, t] = found.hit.weights;
    let nearest = found.vertices[per_vertex_corner(s, t)] as usize;
    out.albedo = sample_diffuse_textures(maps, &mappings.textures, found.hit.material, found.texcoord());
    out.surface_normal = found.hit.normal;
    if let Some(instance) = hit.instance {
        let instance = usize::from(instance);
        let (Some(info), Some(record)) = (bsp.structure.instances.get(instance), lm.instances.get(instance)) else { return failed };
        out.normal = unit_or_unchanged(transform_normal(&info.transform, found.hit.normal));
        let sample = instance_sample(
            info.lightmapping_policy,
            record,
            &lm.stored_probes,
            |block| per_vertex_terms(bs, block, nearest),
            || texel_terms(bs, found.lightmap_texcoord(Some(bsp.instance_texcoords(lm, instance)?))?),
        );
        if let Some((terms, light)) = sample {
            return (ReachSampleOutcome::Success, Some(lit(out, terms, light)));
        }
        let Some(terms) = no_lighting_data_sample(sampling) else { return failed };
        (out.normal, out.albedo) = ([0.0, 0.0, 1.0], [1.0; 3]);
        return (ReachSampleOutcome::Success, Some(lit(out, terms, 0)));
    }
    let Some(cluster) = found.cluster else { return failed };
    out.cluster = Some(cluster);
    out.normal = unit_or_unchanged(out.surface_normal);
    let terms = if found.part().is_some_and(|part| part.flags.per_vertex_lightmap_part) {
        let block = bs.lighting.clusters.get(usize::from(cluster)).copied().flatten();
        block.and_then(|block| per_vertex_terms(bs, block.block, cluster_probe_index(nearest, block.offset)?))
    } else {
        found.lightmap_texcoord(None).and_then(|uv| texel_terms(bs, uv))
    };
    let Some(terms) = terms else { return failed };
    let light = if terms[2][3] > 0.0 {
        cluster_analytical_light(bsp, hit.surface as usize, structure_sky_index(level, hit.bsp).unwrap_or(0))
    } else {
        0
    };
    (ReachSampleOutcome::Success, Some(lit(out, terms, light)))
}

/// The sky that lights a place of `bsp` with no lightmap data
/// ([`DefaultSkyRule::ClusterThenBsp`]); 0 in a level without skies.
fn sky_without_lightmap(level: &Level, bsp: BspIndex, cluster: Option<ClusterReference>) -> usize {
    default_light_sky(level, DefaultSkyRule::ClusterThenBsp, bsp, cluster, None).map_or(0, usize::from)
}

/// `c_geometry_sampler::sample_air_probes` (X `0x82F48480`; 2-reach §2.3
/// row 7): over the BSPs' Lbsp `airprobes` whose `manual bsp flags` are empty
/// or name one of them, up to the six nearest, weighted `1/max(d, 0.01)³` and
/// normalized; the 16 terms blended, the two direction triples renormalized;
/// the analytical light of the heaviest probe. `None` with no probe.
///
/// Only probes nearer than `nearer_than` take part: after a ray's hit the game
/// asks again with the hit's distance, and a probe that lies nearer than the
/// lightmap point lights the object instead (Sapien `0x14119AAE0` at
/// `0x14119B3AB`). Without a hit: infinity.
pub fn reach_sample_air_probes(level: &ReachSampling, point: [f32; 3], nearer_than: f32) -> Option<(VmfTerms, i32)> {
    let bsps = level.bsps.iter().fold(BspMask::EMPTY, |bsps, bsp| bsps.with(bsp.bsp));
    let point = RealPoint3d { x: point[0], y: point[1], z: point[2] };
    let mut near: Vec<(f32, VmfTerms, i32)> = Vec::with_capacity(6);
    for a in level.bsps.iter().filter_map(|bsp| bsp.lightmap.as_deref()).flat_map(|lightmap| &lightmap.airprobes) {
        let flags = u32::from(a.manual_bsp_flags as u16);
        if flags != 0 && flags & bsps.0 == 0 {
            continue;
        }
        let Some((terms, light)) = a.probe.as_ref().and_then(reach_probe) else { continue };
        let d = a.position.distance_to(point);
        if d >= nearer_than {
            continue;
        }
        if near.len() < 6 {
            near.push((d, terms, light));
        } else if let Some((f, _)) = near.iter().enumerate().max_by(|x, y| x.1.0.total_cmp(&y.1.0))
            && d < near[f].0
        {
            near[f] = (d, terms, light);
        }
    }
    let (terms, light) = blend_air_probes(&near)?;
    Some((terms, level.light_id(light)))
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
/// the sky of the point's cluster (its visible sky, else its BSP's default
/// sky; outside every cluster the first BSP's), its `default dual vmf` and sun.
pub fn reach_sky_lighting_at_point(level: &Level, sampling: &ReachSampling, point: RealPoint3d) -> Option<(VmfTerms, i32)> {
    let cluster = level.cluster_at(point.to_array());
    let bsp = cluster.map(|cluster| cluster.bsp).or_else(|| level.bsps.first().map(|bsp| bsp.index))?;
    reach_sky_sample(sampling, sky_without_lightmap(level, bsp, cluster))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_sampling_preserves_the_baked_probe_and_the_records_analytical_light() {
        use crate::geometry::lightprobe_definitions::DualVmfProbe;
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
        // One at 1 wu (color 1), one at 2 wu (color 9): weights 1 and 1/8.
        let (t, light) = blend_air_probes(&[(1.0, probe(1.0, [0.0, 0.0, 1.0]), 7), (2.0, probe(9.0, [1.0, 0.0, 0.0]), 9)]).unwrap();
        let expect = (1.0 * 1.0 + 9.0 / 8.0) / (1.0 + 1.0 / 8.0);
        assert!((t[1][0] - expect).abs() < 1e-5);
        // Directions renormalized; the heaviest probe's light.
        let len = (t[0][0] * t[0][0] + t[0][1] * t[0][1] + t[0][2] * t[0][2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert_eq!(light, 7);
        // The disagreeing weighting (1/d) would give another color.
        let wrong = (1.0 + 9.0 / 2.0) / 1.5;
        assert!((t[1][0] - wrong).abs() > 0.5);
        assert!(blend_air_probes(&[]).is_none());
    }

    /// The CPU sampler's per-vertex decode (Sapien `0x140526BA0`): the mask is
    /// `m/3`, not squared, and `[2]` is `(0, 0, 1, m)`. Control: the shader's
    /// `decompress_per_vertex` gives `(m/3)²`.
    #[test]
    fn per_vertex_samples_take_the_mask_unsquared() {
        // Direction 1, mask code 2, ambient codes 31/0/15, colors 255/128/0.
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

    /// A sky's number is taken modulo the skies there are, so "none" (255) is
    /// one of them too; a lamp's id stays.
    #[test]
    fn a_sky_number_goes_round() {
        let sampling = ReachSampling { skies: vec![ReachSkyLighting::default(); 4], ..ReachSampling::default() };
        assert_eq!(sampling.light_id(SKY_ANALYTICAL_LIGHT | 255), SKY_ANALYTICAL_LIGHT | 3);
        assert_eq!(sampling.light_id(SKY_ANALYTICAL_LIGHT | 2), SKY_ANALYTICAL_LIGHT | 2);
        for stays in [0, 7] {
            assert_eq!(sampling.light_id(stays), stays);
        }
    }

    /// Only probes nearer than the lightmap point that a ray met take part.
    #[test]
    fn air_probes_beyond_the_hit_are_left_out() {
        use crate::geometry::lightprobe_definitions::DualVmfProbe;
        use crate::scenario::scenario_lightmap::{AirProbe, LightmapKind};
        let probe = |x: f32, analytical_light_index: i32| AirProbe {
            position: RealPoint3d { x, y: 0.0, z: 0.0 },
            probe: Some(StoredProbe::Reach(DualVmfProbe { analytical_light_index, ..Default::default() })),
            ..Default::default()
        };
        let kind = LightmapKind::ReachDualVmf { a: TagReference::default(), b: TagReference::default(), scale: 1.0 };
        let lightmap = LightmapBsp { airprobes: vec![probe(2.0, 7), probe(5.0, 9)], ..LightmapBsp::empty(kind) };
        let sampling = ReachSampling { bsps: vec![ReachBspSampling { lightmap: Some(Arc::new(lightmap)), ..Default::default() }], ..Default::default() };
        let light = |nearer_than: f32| reach_sample_air_probes(&sampling, [4.0, 0.0, 0.0], nearer_than).map(|(_, light)| light);
        assert_eq!(light(f32::INFINITY), Some(9));
        assert_eq!(light(1.5), Some(9));
        assert_eq!(light(1.0), None);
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
