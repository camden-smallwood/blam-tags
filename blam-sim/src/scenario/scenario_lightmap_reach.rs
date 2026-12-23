//! Reach's dual-vMF lightmap as the renderer reads it: the per-pixel pair,
//! the per-vertex probe buffers tool packs at cache build, each cluster's and
//! instance's lighting attributes, the probes' four lighting vectors, and the
//! analytical light a record names (1-reach §2.5, §3.2–3.7; 3-reach §4.4,
//! §6).
//!
//! The records themselves are [`LightmapBsp`]'s; this file turns them into
//! what a draw binds:
//!
//! - per BSP: the direction (DXN) and intensity (3-layer DXT5) bitmaps and
//!   `perpixel compression scalar` (`render_method_submit_set_bsp`, X
//!   `0x826daa68`, M `0x140818970`);
//! - per `bsp per-vertex data` block: the 6-byte-a-probe light tool packs
//!   (`postprocess_per_vertex_lightmap_data`, T `0x140B1CF80`, faux
//!   `scenario/scenario_lightmap_definitions.cpp:81-138`) with its half
//!   `hdr scale`; loose tags hold only the unpacked `converted lightprobe`
//!   (1-reach §3.8);
//! - per cluster: `per_vertex_lighting_offset` (X `0x826ee3c0`, M inlined in
//!   `0x14080ABF0`);
//! - per instance: per vertex, single probe, per pixel or none, in the order
//!   `update_cluster_instance_stream_and_determine_lighting_attributes` tests
//!   them (X `0x826f0d78`, M `0x14080CF80`, Sapien `0x140B67CA0`).
//!
//! Ares (`render/render_structure.cpp`, `render/lighting_interface.cpp`)
//! gives the Halo 3 shape of these functions; Reach's own bodies (the reports'
//! X / M reads) are what is ported.

use std::mem::size_of_val;
use std::sync::{Arc, OnceLock};

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::floating_point_tools::{f32_to_half, half_to_f32};
use blam_tags::math::real_math::unit_unless_under_1e_4;
use blam_tags::render_geometry::{GeometryBuffer, RenderGeometry};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_sampling::StoredTexels;
use crate::geometry::lightprobe_definitions::{DualVmfProbe, StoredProbe};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapKind, LightmapRecord, PerVertexBlock, PerVertexEncoding};
use crate::structures::structure_lighting_info_reach::{AnalyticalLightIndex, build_max_light_unique_id};
use crate::tag_files::Tags;

/// The four lighting vectors a dual-vMF sample is (`vmf terms[16]`, the
/// constants `sample_lightprobe_texture` fills, 1-reach §3.3, §3.5):
/// `[0]` lobe-0 direction and analytical (sun) mask, `[1]` lobe-0 color and
/// bandwidth, `[2]` `(0, 0, 0, 1)` for structure (the per-vertex vertex
/// shader puts the normal there), `[3]` lobe-1 (ambient) color and 0.
pub type VmfTerms = [[f32; 4]; 4];

/// The analytical light index that names sky 0's sun (1-reach §3.6).
pub const SKY_ANALYTICAL_LIGHT: i32 = 0xFFBE_EF00_u32 as i32;

/// A stored Reach probe's 16 halves as the four vectors.
pub fn vmf_terms_from_halves(h: &[u16; 16]) -> VmfTerms {
    let mut out = [[0.0f32; 4]; 4];
    for (k, v) in h.iter().enumerate() {
        out[k / 4][k % 4] = half_to_f32(*v);
    }
    out
}

/// A stored probe's terms and analytical light index, for a Reach probe.
pub fn reach_probe(p: &StoredProbe) -> Option<(VmfTerms, i32)> {
    match p {
        StoredProbe::Reach(DualVmfProbe { vmf, analytical_light_index }) => Some((vmf_terms_from_halves(vmf), *analytical_light_index)),
        StoredProbe::Halo3(_) | StoredProbe::Halo4(_) => None,
    }
}

/// One per-pixel texel's terms (`sample_lightprobe_texture` →
/// `normalvmfTextureFetch` + `DecompressVMF`, kit HLSL
/// `templated/lightmap_sampling`; 1-reach §3.3): `mask` is the direction
/// bitmap's texel (`r` = intensity exponent, `a` = sun visibility), `tex`
/// the intensity array's three layers, `scale` the `perpixel compression
/// scalar`. All in `[0, 1]` as decoded, no sRGB.
pub fn decode_dual_vmf_texel(mask: [f32; 4], tex: [[f32; 4]; 3], scale: f32) -> VmfTerms {
    let dir = [tex[0][3] * 2.0 - 1.0, tex[1][3] * 2.0 - 1.0, tex[2][3] * 2.0 - 1.0];
    let bandwidth = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let unit = if bandwidth > 0.0 { dir.map(|c| c / bandwidth) } else { [0.0, 0.0, 1.0] };
    let intensity = (-6.238_325 * mask[0]).exp();
    let k = scale * intensity;
    let lobe0 = [0, 1, 2].map(|c| (tex[0][c] + tex[1][c] * 2.0 - 1.0) * k);
    let lobe1 = [0, 1, 2].map(|c| tex[2][c] * k);
    [
        [unit[0], unit[1], unit[2], mask[3]],
        [lobe0[0], lobe0[1], lobe0[2], bandwidth],
        [0.0, 0.0, 0.0, 1.0],
        [lobe1[0], lobe1[1], lobe1[2], 0.0],
    ]
}

/// `dual_vmf_diffuse` (kit HLSL `shared/spherical_harmonics`; 1-reach
/// §3.3): `(table(dot(dir0, n)·0.5 + 0.5, bandwidth).a · color0 + 0.25 ·
/// color1) / π`. `table` is `rasterizer\diffusetable`; without it the
/// clamped cosine stands in for the table's lobe `[inferred]`.
pub fn dual_vmf_diffuse(t: &VmfTerms, n: [f32; 3], table: Option<&StoredTexels>) -> [f32; 3] {
    let d = t[0][0] * n[0] + t[0][1] * n[1] + t[0][2] * n[2];
    let lobe = match table.and_then(|tab| tab.texel_at(0, [d * 0.5 + 0.5, t[1][3]], false)) {
        Some(texel) => texel[3],
        None => d.max(0.0),
    };
    [0, 1, 2].map(|c| (lobe * t[1][c] + 0.25 * t[3][c]) / std::f32::consts::PI)
}

/// `construct_analytical_light_from_dualvmf` (X `0x827402C8`; MCC
/// haloreach.dll `sub_18027F8B8`, its one caller `sub_180291FF8`;
/// `ida_q_reach.md` §1; 2-reach §2.6): the key light an object draws with,
/// the analytical light blended toward the vMF lobes' weighted mean. The
/// lobe sums `s0`, `s1` and `s = max(1e-5, s0 + s1)`; the weights divided
/// once (`s0/s`, `s1/s`), then the lobes times them; the carried light `a =
/// (c0 + c1 + c2) · m`; the share `k = m`, or `a / (s + a)` when `s + a >
/// 1e-4` and that is not above `m`; the lobes' direction and the blended
/// direction each through the game's normalizer
/// ([`unit_unless_under_1e_4`]); the color `lobes · (1 − k) + k · c`.
/// Returns `(k, direction, color)`; `k` is written into `terms[11]`.
pub fn construct_analytical_light_from_dualvmf(t: &VmfTerms, light_direction: [f32; 3], light_color: [f32; 3]) -> (f32, [f32; 3], [f32; 3]) {
    let mask = t[0][3];
    let [first, second] = [t[1], t[3]].map(|lobe| lobe[0] + lobe[1] + lobe[2]);
    let total = (first + second).max(0.00001);
    let (first, second) = (first / total, second / total);
    let carried = (light_color[0] + light_color[1] + light_color[2]) * mask;
    let mut share = mask;
    if total + carried > 0.0001 && carried / (total + carried) <= mask {
        share = carried / (total + carried);
    }
    let lobes = unit_unless_under_1e_4(std::array::from_fn(|axis| t[0][axis] * first + t[2][axis] * second));
    let direction = unit_unless_under_1e_4(std::array::from_fn(|axis| light_direction[axis] * share + lobes[axis] * (1.0 - share)));
    let color = std::array::from_fn(|channel| (t[1][channel] * first + t[3][channel] * second) * (1.0 - share) + light_color[channel] * share);
    (share, direction, color)
}

// ---------------------------------------------------------------- per vertex

/// One `converted lightprobe` (9 shorts) packed as tool packs it (faux
/// `scenario_lightmap_definitions.cpp:110-121`): the dword
/// `(p0 & 0x7F) | c7 << 7 | c4 << 9 | c5 << 14 | c6 << 19 | c1 << 24` and the
/// word `c2 | c3 << 8`, `c1..3 = trunc(√(p/65535)·255)`, `c4..6 = …·31 & 31`,
/// `c7 = …·3 & 3`; p8 is not packed.
pub fn pack_converted_lightprobe(p: &[u16; 9]) -> (u32, u16) {
    let q = |v: u16, k: f32| ((f32::from(v) / 65535.0).sqrt() * k) as i32 as u32;
    let c1 = q(p[1], 255.0);
    let c4 = q(p[4], 31.0) & 0x1F;
    let c5 = q(p[5], 31.0) & 0x1F;
    let c6 = q(p[6], 31.0) & 0x1F;
    let c7 = q(p[7], 3.0) & 3;
    let packed = (u32::from(p[0]) & 0x7F) | ((c7 | (4 * (c4 | (32 * (c5 | (32 * ((32 * c1) | c6))))))) << 7);
    let c2 = q(p[2], 255.0) & 0xFF;
    let c3 = (q(p[3], 255.0) & 0xFF) << 8;
    (packed, (c2 | c3) as u16)
}

/// The light of a BSP's vertices as one `lightmap_per_vertex_lightprobe`
/// buffer: 6 bytes a probe, probe `i` of the buffer at byte `6 * i`. Each
/// block starts at an even probe, so its bytes start on a whole word.
///
/// The shader finds a probe at `int(i * 1.5)` with `i` a float: exact below
/// 2^24 probes.
#[derive(Clone, Debug)]
pub struct ReachVertexLight {
    pub data: GeometryBuffer,
    /// The first probe of each block, then the end of the last one. A block
    /// that has no light of its own is empty.
    pub starts: Box<[u32]>,
    /// By block: the half that the run-time record holds, read back.
    pub hdr_scales: Box<[f32]>,
}

impl ReachVertexLight {
    /// The six bytes of a block's probe. `None` past the block.
    pub fn probe(&self, block: usize, probe: usize) -> Option<[u8; 6]> {
        let (start, end) = (*self.starts.get(block)? as usize, *self.starts.get(block + 1)? as usize);
        let at = 6 * start.checked_add(probe).filter(|at| *at < end)?;
        self.data.bytes().get(at..at + 6)?.try_into().ok()
    }
}

/// The hdr scale of a block that tool packs for the vertices. `None` for one
/// with no `converted lightprobe`: a per-pixel cluster's block holds only
/// `full lightprobe data`; tool gives it buffer NONE and the draw binds
/// nothing (3-reach §4.4).
fn packed_block_scale(block: &PerVertexBlock) -> Option<f32> {
    let packed = block.encoding == PerVertexEncoding::ReachConverted && block.stride >= 9 && block.vertex_count() > 0;
    packed.then(|| half_to_f32(f32_to_half(block.hdr_scale)))
}

/// Every block's probes as tool packs them
/// (`postprocess_per_vertex_lightmap_data`), one block behind the other.
/// `None`: no vertex of the BSP has light of its own.
pub fn reach_vertex_light(lightmap: &LightmapBsp) -> Option<ReachVertexLight> {
    let blocks = &lightmap.per_vertex;
    let mut data = Vec::new();
    let mut starts = vec![0];
    let mut hdr_scales = Vec::with_capacity(blocks.len());
    for block in blocks {
        let scale = packed_block_scale(block);
        if scale.is_some() {
            data.reserve(6 * block.vertex_count().next_multiple_of(2));
            for probe in (0..block.vertex_count()).filter_map(|vertex| block.words(vertex)) {
                let (dword, word) = pack_converted_lightprobe(&probe);
                data.extend_from_slice(&dword.to_le_bytes());
                data.extend_from_slice(&word.to_le_bytes());
            }
            data.resize(data.len().next_multiple_of(12), 0);
        }
        starts.push((data.len() / 6) as u32);
        hdr_scales.push(scale.unwrap_or(0.0));
    }
    (!data.is_empty()).then(|| ReachVertexLight { data: data.into(), starts: starts.into(), hdr_scales: hdr_scales.into() })
}

/// `decompress_per_vertex_lighting_data` (kit HLSL; 1-reach §3.4) for six
/// probe bytes: direction from `g_direction_lut[B0 & 0x7F]`, mask
/// `(m/3)²`, ambient `(c/31)²·hdr`, lobe-0 color `(c/255)²·hdr`,
/// bandwidth 1. `[2]` is left `(0, 0, 0, 1)` (the vertex shader writes the
/// normal there). The light samples of objects decode the same bytes by
/// another rule: `per_vertex_sample_terms` in `geometry_sampling_reach`.
#[cfg(test)]
pub(crate) fn decompress_per_vertex(b: [u8; 6], lut: &[[f32; 3]], hdr_scale: f32) -> VmfTerms {
    let dword = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let word = u16::from_le_bytes([b[4], b[5]]);
    let dir = lut.get((dword & 0x7F) as usize).copied().unwrap_or([0.0, 0.0, 1.0]);
    let m = ((dword >> 7) & 3) as f32 / 3.0;
    let amb = |shift: u32| {
        let c = ((dword >> shift) & 0x1F) as f32 / 31.0;
        c * c * hdr_scale
    };
    let col = |c: u32| {
        let c = c as f32 / 255.0;
        c * c * hdr_scale
    };
    [
        [dir[0], dir[1], dir[2], m * m],
        [col(dword >> 24), col(u32::from(word & 0xFF)), col(u32::from(word >> 8)), 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [amb(9), amb(14), amb(19), 0.0],
    ]
}

/// `rasterizer\direction_lut_1002` (92 × 1 `signedr16g16b16a16`,
/// little-endian): direction = stored words (3, 2, 1) / 32767 (the shader's
/// `.wzyx`; 3-reach §6.3).
pub fn direction_lut_from_bytes(bytes: &[u8]) -> Vec<[f32; 3]> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| {
            let w = |k: usize| f32::from(i16::from_le_bytes([e[2 * k], e[2 * k + 1]])) / 32767.0;
            [w(3), w(2), w(1)]
        })
        .collect()
}

/// The direction LUT from its bitmap (image 0, level 0).
pub fn direction_lut_read(tags: &Tags, header: &BitmapHeader) -> Option<Vec<[f32; 3]>> {
    let level = header.levels(0).into_iter().next()?;
    let pixels = tags.noted(tags.read_data(&level.at))?;
    let n = level.width as usize * level.height as usize;
    let lut = direction_lut_from_bytes(pixels.get(..n * 8)?);
    (!lut.is_empty()).then_some(lut)
}

/// The LUT's tag path.
pub const DIRECTION_LUT: &str = "rasterizer\\direction_lut_1002";
/// `g_sample_vmf_diffuse`'s tag path.
pub const DIFFUSE_TABLE: &str = "rasterizer\\diffusetable";

// ---------------------------------------------------------------- light ids

/// A scenario lightmap's `uber light bsp index remapping`: a level that uses
/// another level's lightmap with fewer BSPs (`ff10_prototype` that of m10)
/// has the lamps the lightmap names under other BSP numbers.
///
/// Sapien renumbers the light ids of every `Lbsp` when it loads the scenario
/// lightmap (`0x140647E50`, `0x140649F20`): instances, probes, air, scenery
/// and machine probes, and the subparts of the drawn meshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UberLightBsps([BspIndex; 16]);

impl UberLightBsps {
    /// `None`: the lightmap was made for its level, as nearly all are.
    pub fn read(sldt: &TagStruct<'_>) -> Option<Self> {
        let mapping = sldt.field_path("uber light bsp index remapping[0]/bsp mapping")?.as_array()?;
        let mut bsps = std::array::from_fn(|bsp| bsp as BspIndex);
        for (bsp, entry) in bsps.iter_mut().zip(mapping.iter()) {
            *bsp = entry.int("new index") as BspIndex;
        }
        Some(Self(bsps))
    }

    /// A light id under this level's BSP numbers. No light, a sky's sun and a
    /// BSP past the table stay as they are.
    pub fn light(&self, id: i32) -> i32 {
        match AnalyticalLightIndex::from_raw(id) {
            AnalyticalLightIndex::None | AnalyticalLightIndex::Sky(_) => id,
            AnalyticalLightIndex::Uber { bsp, instance } => match self.0.get(usize::from(bsp)) {
                Some(&bsp) => build_max_light_unique_id(bsp, instance),
                None => id,
            },
        }
    }

    pub fn lightmap(&self, lightmap: &LightmapBsp) -> LightmapBsp {
        let mut lightmap = lightmap.clone();
        for record in lightmap.clusters.iter_mut().chain(&mut lightmap.instances) {
            record.analytical_light_index = self.light(record.analytical_light_index);
        }
        let objects = lightmap.scenery_probes.iter_mut().chain(&mut lightmap.machine_probes);
        let of_objects = objects.flat_map(|object| object.probe.iter_mut().chain(object.positioned.iter_mut().map(|(_, probe)| probe)));
        let of_air = lightmap.airprobes.iter_mut().filter_map(|air| air.probe.as_mut());
        for probe in lightmap.stored_probes.iter_mut().chain(of_air).chain(of_objects) {
            match probe {
                StoredProbe::Reach(probe) => probe.analytical_light_index = self.light(probe.analytical_light_index),
                StoredProbe::Halo3(_) | StoredProbe::Halo4(_) => {}
            }
        }
        lightmap
    }

    /// The `Lbsp`'s drawn meshes. The vertices stay shared.
    pub fn geometry(&self, drawn: &RenderGeometry) -> RenderGeometry {
        let mut drawn = drawn.clone();
        for piece in drawn.meshes.iter_mut().flat_map(|mesh| mesh.pieces.iter_mut()) {
            for light in piece.subpart_lights.iter_mut() {
                *light = self.light(*light);
            }
        }
        drawn
    }
}

// ---------------------------------------------------------------- records

/// How an instance draws (`update_cluster_instance_stream_and_determine_lighting_attributes`,
/// X `0x826f0d78`, M `0x14080CF80`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReachInstanceLighting {
    /// `pervertex block index` valid and its buffer built: bind block
    /// `block` at slot 17, `per_vertex_lighting_offset = (0, hdr_scale)`.
    PerVertex { block: u16, hdr_scale: f32 },
    /// `probe block index` valid: the probe's terms as the four constants,
    /// with the structure path's analytical-light mask and enable.
    Probe { probe: u16, terms: VmfTerms },
    /// The lightmap geometry's per-instance UV set for this instance is the
    /// lightmap-UV stream.
    PerPixel,
    /// No Lbsp, or none of the above: default structure lighting
    /// (`setup_structure_lighting_for_pass` with the BSP's default sky).
    Default,
}

/// A cluster's per-vertex binding: block, `pervertex block offset`, hdr
/// scale (X `0x826edd20`, M `0x14080ABF0`). Only parts flagged `per vertex
/// lightmap part` read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterPerVertex {
    pub block: u16,
    pub offset: i32,
    pub hdr_scale: f32,
}

/// One BSP's lightmap as draws bind it.
#[derive(Debug, Clone, Default)]
pub struct ReachBspLighting {
    pub bsp: BspIndex,
    /// `light direction texture reference`, `light intensity texture
    /// reference`, `perpixel compression scalar`; `None` for a per-vertex
    /// only lightmap (m10_000) or no lightmap.
    pub per_pixel: Option<(TagReference, TagReference, f32)>,
    /// Every `bsp per-vertex data` block; `None` when none has light for its
    /// vertices.
    pub per_vertex: Option<ReachVertexLight>,
    /// Per cluster.
    pub clusters: Vec<Option<ClusterPerVertex>>,
    /// Per instance and the analytical light for that path (0 = none).
    /// A single probe names its own light; the lightmap streams use the
    /// instance record's light.
    pub instances: Vec<(ReachInstanceLighting, i32)>,
}

impl ReachBspLighting {
    /// How many instances take each path: per vertex, probe, per pixel,
    /// default.
    pub fn instance_counts(&self) -> [usize; 4] {
        let mut n = [0; 4];
        for (l, _) in &self.instances {
            n[match l {
                ReachInstanceLighting::PerVertex { .. } => 0,
                ReachInstanceLighting::Probe { .. } => 1,
                ReachInstanceLighting::PerPixel => 2,
                ReachInstanceLighting::Default => 3,
            }] += 1;
        }
        n
    }

    /// Logical table and packed probe bytes, excluding spare capacity.
    fn payload_bytes(&self) -> usize {
        size_of_val(self.clusters.as_slice())
            + size_of_val(self.instances.as_slice())
            + self.per_vertex.as_ref().map_or(0, |light| {
                light.data.bytes().len() + size_of_val(&*light.starts) + size_of_val(&*light.hdr_scales)
            })
    }
}

/// The draw bindings and CPU sampler use the same immutable tables and packed
/// probes. This slot belongs to the version-checked BSP, not to the tag alone:
/// the scenario can remap its light IDs and the structure supplies its count.
#[derive(Default)]
pub(crate) struct ReachBspLightingCache(OnceLock<Arc<ReachBspLighting>>);

impl ReachBspLightingCache {
    pub(crate) fn get(
        &self, bsp: BspIndex, lightmap: Option<&LightmapBsp>, instance_count: usize, tags: &Tags,
    ) -> Arc<ReachBspLighting> {
        let mut built = false;
        let lighting = self.0.get_or_init(|| {
            built = true;
            Arc::new(reach_bsp_lighting(bsp, lightmap, instance_count))
        });
        tags.note_reach_bsp_lighting(built, || lighting.payload_bytes());
        Arc::clone(lighting)
    }
}

/// The draw bindings of a BSP whose structure has `instance_count`
/// instances, from its valid `Lbsp` (`None`: every instance default).
pub fn reach_bsp_lighting(bsp: BspIndex, lightmap: Option<&LightmapBsp>, instance_count: usize) -> ReachBspLighting {
    let Some(lm) = lightmap else {
        return ReachBspLighting { bsp, instances: vec![(ReachInstanceLighting::Default, 0); instance_count], ..ReachBspLighting::default() };
    };
    let per_pixel = match &lm.kind {
        LightmapKind::ReachDualVmf { a, b, scale } => {
            (!a.path.is_empty() && !b.path.is_empty()).then(|| (a.clone(), b.clone(), *scale))
        }
        LightmapKind::Halo1Pages { .. } | LightmapKind::Halo2 { .. } | LightmapKind::Halo3Sh { .. } | LightmapKind::Halo4Vmf { .. } => None,
    };
    let scales: Vec<Option<f32>> = lm.per_vertex.iter().map(packed_block_scale).collect();
    let buffer = |b: Option<u16>| b.and_then(|b| Some((b, (*scales.get(usize::from(b))?)?)));
    let clusters = lm
        .clusters
        .iter()
        .map(|r| buffer(r.pervertex_block).map(|(block, hdr_scale)| ClusterPerVertex { block, offset: r.pervertex_offset, hdr_scale }))
        .collect();
    let instances = (0..instance_count)
        .map(|i| {
            let Some(r) = lm.instances.get(i) else { return (ReachInstanceLighting::Default, 0) };
            let has_uvs = lm.per_instance_uvs.get(i).is_some_and(|uvs| !uvs.is_empty());
            instance_path(r, &scales, &lm.stored_probes, has_uvs)
        })
        .collect();
    ReachBspLighting { bsp, per_pixel, per_vertex: reach_vertex_light(lm), clusters, instances }
}

/// Sapien `0x140B67CA0`: after a valid per-vertex index, an absent or
/// invalid buffer goes straight to the default sky. Only the branch with
/// no in-range index considers a probe and then the instance's UV stream.
/// `per_vertex`: the hdr scale of each block that has a buffer.
fn instance_path(
    record: &LightmapRecord,
    per_vertex: &[Option<f32>],
    probes: &[StoredProbe],
    has_uvs: bool,
) -> (ReachInstanceLighting, i32) {
    if let Some((block, scale)) = record.pervertex_block.and_then(|block| Some((block, *per_vertex.get(usize::from(block))?))) {
        return match scale {
            Some(hdr_scale) => (ReachInstanceLighting::PerVertex { block, hdr_scale }, record.analytical_light_index),
            None => (ReachInstanceLighting::Default, 0),
        };
    }
    if let Some((probe, (mut terms, analytical))) = record.probe_block.and_then(|probe| Some((probe, reach_probe(probes.get(usize::from(probe))?)?))) {
        // The structure path does not blend the analytical light into the
        // lobes as objects do. It keeps the baked mask for an analytical
        // light, or zeros it when no light is named.
        terms[2][3] = if analytical != 0 { 1.0 } else { 0.0 };
        if analytical == 0 {
            terms[0][3] = 0.0;
        }
        return (ReachInstanceLighting::Probe { probe, terms }, analytical);
    }
    if has_uvs { (ReachInstanceLighting::PerPixel, record.analytical_light_index) } else { (ReachInstanceLighting::Default, 0) }
}

// ---------------------------------------------------------------- sky

/// A sky's light for Reach: its render model's `default dual vmf` (16 reals,
/// the four vectors) and `sun` (direction xyz, intensity rgb) (1-reach
/// §3.6–3.7, `get_0th_scenario_sky_light` X `0x826df4f8`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReachSkyLighting {
    pub dual_vmf: Option<VmfTerms>,
    pub sun: Option<([f32; 3], [f32; 3])>,
}

/// [`ReachSkyLighting`] from a sky's render model root.
pub fn reach_sky_lighting(render_model: &TagStruct<'_>) -> ReachSkyLighting {
    let reals = |name: &str, member: &str| -> Vec<f32> {
        render_model.field(name).and_then(|f| f.as_array()).map(|a| a.iter().map(|e| e.read_real(member).unwrap_or(0.0)).collect()).unwrap_or_default()
    };
    let v = reals("default dual vmf", "dual vmf");
    let dual_vmf = (v.len() >= 16).then(|| std::array::from_fn(|k| std::array::from_fn(|j| v[k * 4 + j])));
    let s = reals("sun", "sun dir or intensity");
    let sun = (s.len() >= 6).then(|| ([s[0], s[1], s[2]], [s[3], s[4], s[5]]));
    ReachSkyLighting { dual_vmf, sun }
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;
    use blam_tags::render_geometry::{
        GeometryMeshFlags, GeometryParams, LevelVertexLayout, MeshFault, MeshLighting, MeshPlan, MeshReader, MeshWriter, TexcoordRounding, VertexIn,
        build_render_geometry,
    };
    use blam_tags::render_model::{MeshVertexType, RenderMeshSubpart};

    use super::*;
    use crate::scenario::scenario_lightmap::{AirProbe, ObjectProbe};
    use crate::tag_files::test_kits::documents;

    #[test]
    fn a_structure_probe_uses_its_own_analytical_light_and_baked_mask() {
        let mut source = DualVmfProbe { analytical_light_index: SKY_ANALYTICAL_LIGHT, ..DualVmfProbe::default() };
        source.vmf[3] = f32_to_half(0.25);
        source.vmf[4] = f32_to_half(0.75);
        source.vmf[11] = f32_to_half(0.5);
        let record = LightmapRecord { probe_block: Some(0), analytical_light_index: 0x10001, ..LightmapRecord::default() };
        let (with_light, light) = instance_path(&record, &[], &[StoredProbe::Reach(source)], true);
        let ReachInstanceLighting::Probe { probe, terms } = with_light else { panic!("the probe wins over the UV stream") };
        assert_eq!(probe, 0);
        assert_eq!(light, SKY_ANALYTICAL_LIGHT);
        assert_eq!((terms[0][3], terms[1][0], terms[2][3]), (0.25, 0.75, 1.0));

        // The instance still names a light; only the probe's zero matters.
        source.analytical_light_index = 0;
        let (without_light, light) = instance_path(&record, &[], &[StoredProbe::Reach(source)], true);
        let ReachInstanceLighting::Probe { terms, .. } = without_light else { panic!("an unlit probe still supplies its lobes") };
        assert_eq!(light, 0);
        assert_eq!((terms[0][3], terms[1][0], terms[2][3]), (0.0, 0.75, 0.0));
    }

    #[test]
    fn a_missing_buffer_for_an_in_range_pervertex_block_uses_the_default_sky() {
        let mut record = LightmapRecord { pervertex_block: Some(0), probe_block: Some(0), analytical_light_index: 42, ..LightmapRecord::default() };
        let probe = StoredProbe::Reach(DualVmfProbe::default());
        assert_eq!(instance_path(&record, &[Some(2.0)], &[probe], true), (ReachInstanceLighting::PerVertex { block: 0, hdr_scale: 2.0 }, 42));
        assert_eq!(instance_path(&record, &[None], &[probe], true), (ReachInstanceLighting::Default, 0));
        record.pervertex_block = Some(1);
        assert!(matches!(instance_path(&record, &[None], &[probe], true), (ReachInstanceLighting::Probe { probe: 0, .. }, 0)));
        assert_eq!(instance_path(&record, &[None], &[], true), (ReachInstanceLighting::PerPixel, 42));
    }

    #[test]
    fn halves_round_trip_through_real_to_half() {
        for v in [0.0f32, 1.0, -2.0, 2.6, 3.999, 5.529_691, 65504.0, 6.1e-5] {
            let back = half_to_f32(f32_to_half(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
        }
        assert_eq!(f32_to_half(1.0), 0x3C00);
        // Round to nearest even: 1 + 2^-11 is halfway, stays 1.0.
        assert_eq!(f32_to_half(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_half(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
    }

    #[test]
    fn a_packed_probe_unpacks_to_its_terms() {
        // Full-scale components land on the top codes; zero on zero.
        let lut: Vec<[f32; 3]> = (0..92).map(|i| [i as f32, 0.0, 1.0]).collect();
        let p = [37u16, 65535, 0, 65535, 65535, 0, 65535, 65535, 1234];
        let (dword, word) = pack_converted_lightprobe(&p);
        let mut b = [0u8; 6];
        b[..4].copy_from_slice(&dword.to_le_bytes());
        b[4..].copy_from_slice(&word.to_le_bytes());
        let t = decompress_per_vertex(b, &lut, 2.0);
        assert_eq!(t[0], [37.0, 0.0, 1.0, 1.0]);
        assert_eq!(t[1], [2.0, 0.0, 2.0, 1.0]);
        assert_eq!(t[3], [2.0, 0.0, 2.0, 0.0]);
        // c = √(p/65535)·255 truncated, decoded (c/255)²: p = 65535/4 → c =
        // 127 → (127/255)².
        let (dword, _) = pack_converted_lightprobe(&[0, 16384, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(dword >> 24, 127);
    }

    /// A per-vertex block of `probes`, each with other values.
    fn converted_block(probes: u16, hdr_scale: f32) -> PerVertexBlock {
        let words = (0..probes).flat_map(|i| [i, 1000 * i, 2000 * i, 3000 * i, 4000 * i, 5000 * i, 6000 * i, 7000 * i, 0]);
        PerVertexBlock {
            halves: words.flat_map(u16::to_le_bytes).collect::<Vec<u8>>().into(),
            stride: 9,
            encoding: PerVertexEncoding::ReachConverted,
            hdr_scale,
            ..PerVertexBlock::default()
        }
    }

    fn lightmap(per_vertex: Vec<PerVertexBlock>) -> LightmapBsp {
        let kind = LightmapKind::ReachDualVmf { a: TagReference::default(), b: TagReference::default(), scale: 1.0 };
        LightmapBsp { per_vertex, ..LightmapBsp::empty(kind) }
    }

    #[test]
    fn concurrent_consumers_share_exact_reach_lighting() {
        let tags = documents(GameId::HaloReach, Vec::new()).tags_with_load_stats();
        let record = LightmapRecord {
            pervertex_block: Some(0),
            analytical_light_index: build_max_light_unique_id(1, 1),
            ..LightmapRecord::default()
        };
        let source = LightmapBsp {
            clusters: vec![record.clone()],
            instances: vec![record],
            ..lightmap(vec![converted_block(3, 0.5)])
        };
        let mut remap = std::array::from_fn(|index| index as BspIndex);
        remap[1] = 2;
        let remapped = UberLightBsps(remap).lightmap(&source);
        let cache = ReachBspLightingCache::default();
        let get = || cache.get(2, Some(&remapped), 2, &tags);
        let (assembly, sampling) = std::thread::scope(|scope| {
            let assembly = scope.spawn(get);
            let sampling = get();
            (assembly.join().unwrap(), sampling)
        });
        assert!(Arc::ptr_eq(&assembly, &sampling));

        let original = reach_bsp_lighting(2, Some(&remapped), 2);
        assert_eq!(sampling.clusters, original.clusters);
        assert_eq!(sampling.instances, original.instances);
        assert_eq!(sampling.instances[0].1, build_max_light_unique_id(2, 1));
        let packed = sampling.per_vertex.as_ref().unwrap();
        let expected = original.per_vertex.as_ref().unwrap();
        assert_eq!(packed.data.bytes(), expected.data.bytes());
        assert_eq!(packed.starts, expected.starts);
        assert_eq!(packed.hdr_scales, expected.hdr_scales);
        let stats = tags.load_stats().unwrap();
        assert_eq!(stats.reach_bsp_lighting_builds, 1);
        assert_eq!(stats.reach_bsp_lighting_reuses, 1);
        // Three probes plus padding, two starts and one scale.
        let expected_bytes = 24 + 12 + size_of_val(sampling.clusters.as_slice()) + size_of_val(sampling.instances.as_slice());
        assert_eq!(stats.reach_bsp_lighting_bytes_avoided, expected_bytes as u64);

        let lifetime = packed.data.lifetime();
        drop(cache);
        drop(assembly);
        assert!(!lifetime.expired());
        drop(sampling);
        assert!(lifetime.expired());
    }

    /// `fetch_stream` (kit HLSL `templated/lightmap_sampling`; 3-reach §4.4)
    /// finds probe `i` of the whole buffer: `p = int(i * 1.5)`, `Load2(p *
    /// 4)`; an even `i` takes bytes 0 to 5 of the eight, an odd one 2 to 7.
    #[test]
    fn the_shader_fetch_reads_the_six_bytes_tool_wrote() {
        // An odd count, a block that has no buffer, and one behind both.
        let full = PerVertexBlock { encoding: PerVertexEncoding::ReachFull, ..converted_block(4, 1.0) };
        let light = reach_vertex_light(&lightmap(vec![converted_block(5, 3.0), full.clone(), converted_block(2, 0.5)])).unwrap();
        assert_eq!((&*light.starts, &*light.hdr_scales), (&[0, 6, 6, 8][..], &[3.0, 0.0, 0.5][..]));
        let load = |i: usize, odd_from: usize| {
            let at = (i as f32 * 1.5) as usize * 4 + if i.is_multiple_of(2) { 0 } else { odd_from };
            light.data.bytes()[at..at + 6].to_vec()
        };
        for (block, start, count) in [(0, 0, 5), (2, 6, 2)] {
            for probe in 0..count {
                assert_eq!(load(start + probe, 2), light.probe(block, probe).unwrap());
            }
        }
        // An odd probe read from byte 0 of its load is another one.
        assert_ne!(load(1, 0), light.probe(0, 1).unwrap());
        assert_eq!((light.probe(1, 0), light.probe(2, 2)), (None, None));
        // Blocks of full probes only build no buffer.
        assert!(reach_vertex_light(&lightmap(vec![full])).is_none());
    }

    /// The BSP part alone changes; no light, a sky's sun and a BSP past the
    /// table stay (`0x140649F20`).
    #[test]
    fn a_borrowed_lightmap_names_its_lamps_by_the_levels_bsps() {
        let mut bsps = std::array::from_fn(|bsp| bsp as BspIndex);
        bsps[2] = 1;
        let map = UberLightBsps(bsps);
        let lamp = build_max_light_unique_id(2, 7);
        assert_eq!(map.light(lamp), build_max_light_unique_id(1, 7));
        for stays in [0, -1, SKY_ANALYTICAL_LIGHT | 3, build_max_light_unique_id(0, 7), build_max_light_unique_id(20, 7)] {
            assert_eq!(map.light(stays), stays);
        }
        let probe = StoredProbe::Reach(DualVmfProbe { analytical_light_index: lamp, ..DualVmfProbe::default() });
        let record = LightmapRecord { analytical_light_index: lamp, ..LightmapRecord::default() };
        let source = LightmapBsp {
            clusters: vec![record.clone()],
            instances: vec![record],
            stored_probes: vec![probe],
            airprobes: vec![AirProbe { probe: Some(probe), ..AirProbe::default() }],
            scenery_probes: vec![ObjectProbe { probe: Some(probe), ..ObjectProbe::default() }],
            machine_probes: vec![ObjectProbe { positioned: vec![(Default::default(), probe)], ..ObjectProbe::default() }],
            ..lightmap(Vec::new())
        };
        let lightmap = map.lightmap(&source);
        let mapped = build_max_light_unique_id(1, 7);
        let probe = StoredProbe::Reach(DualVmfProbe { analytical_light_index: mapped, ..DualVmfProbe::default() });
        assert_eq!(source.clusters[0].analytical_light_index, lamp);
        assert_eq!(lightmap.clusters[0].analytical_light_index, mapped);
        assert_eq!(lightmap.instances[0].analytical_light_index, mapped);
        assert_eq!(lightmap.stored_probes.as_slice(), std::slice::from_ref(&probe));
        assert_eq!(lightmap.airprobes[0].probe.as_ref(), Some(&probe));
        assert_eq!(lightmap.scenery_probes[0].probe.as_ref(), Some(&probe));
        assert_eq!(lightmap.machine_probes[0].positioned[0].1, probe);

        struct Mesh([i32; 3]);
        impl MeshReader for Mesh {
            fn mesh_count(&self) -> usize {
                1
            }

            fn plan(&self, _: usize) -> Option<MeshPlan> {
                Some(MeshPlan {
                    vertex_type: MeshVertexType::default(),
                    layout: LevelVertexLayout::ReachWorld,
                    texcoord: TexcoordRounding::Half,
                    lighting: MeshLighting::Probe,
                    flags: GeometryMeshFlags::default(),
                    rigid_node: None,
                    vertices: 3,
                    streams: Vec::new(),
                    parts: Vec::new(),
                    subparts: (0..3)
                        .map(|triangle| RenderMeshSubpart { index_start: triangle * 3, index_count: 3, part_index: 0 })
                        .collect(),
                    subpart_lights: self.0.to_vec(),
                    node_maps: Vec::new(),
                })
            }

            fn write(&self, _: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
                for index in 0..3 {
                    out.vertex(index, &VertexIn::default());
                }
                out.indices(vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
                Ok(())
            }
        }
        let original = [lamp, 0, SKY_ANALYTICAL_LIGHT | 3];
        let drawn = build_render_geometry(&Mesh(original), &GeometryParams::level(), 1, &|note| panic!("{note}")).unwrap();
        let remapped = map.geometry(&drawn);
        let source = &drawn.meshes[0].pieces[0];
        let piece = &remapped.meshes[0].pieces[0];
        assert_eq!(&*source.subpart_lights, &original);
        assert_eq!(&*piece.subpart_lights, &[mapped, 0, SKY_ANALYTICAL_LIGHT | 3]);
        assert_eq!(source.vertices.buffer.id(), piece.vertices.buffer.id());
        assert_eq!(source.indices.buffer.id(), piece.indices.buffer.id());
    }

    #[test]
    fn a_texel_decodes_to_unit_lobe_and_bandwidth() {
        // Direction alphas (1, 0.5, 0.5) → (1, 0, 0), bandwidth 1; exponent
        // 0 → intensity 1; lobe-0 = (c0 + 2c1 − 1)·scale.
        let t = decode_dual_vmf_texel([0.0, 0.0, 0.0, 0.75], [[0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.2, 0.5]], 2.0);
        assert_eq!(t[0], [1.0, 0.0, 0.0, 0.75]);
        assert!((t[1][0] - 1.0).abs() < 1e-6 && (t[1][3] - 1.0).abs() < 1e-6);
        assert!((t[3][0] - 0.4).abs() < 1e-6);
        // Exponent 1 dims by e^-6.238.
        let dim = decode_dual_vmf_texel([1.0, 0.0, 0.0, 0.75], [[0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.2, 0.5]], 2.0);
        assert!(dim[1][0] < 0.002);
    }

    /// The game's normalizer (`sub_18001FCFC`, `ida_q_reach.md` §1): a
    /// direction shorter than 1e-4 is kept as it is, where the old public
    /// copy divided anything above 0; a longer one is multiplied by the
    /// reciprocal of its length.
    #[test]
    fn the_key_lights_direction_keeps_a_short_vector() {
        let short = [0.0, 0.0, 0.00005];
        assert_eq!(unit_unless_under_1e_4(short), short);
        let long = [3.0, 0.0, 4.0];
        assert_eq!(unit_unless_under_1e_4(long), [3.0 * (1.0 / 5.0f32), 0.0, 4.0 * (1.0 / 5.0f32)]);
        // A dark vMF and no light: both directions stay as they sum, tiny.
        let faint: VmfTerms = [[0.0, 0.0, 0.00005, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0; 4], [0.0; 4]];
        let (_, dir, _) = construct_analytical_light_from_dualvmf(&faint, [1.0, 0.0, 0.0], [0.0; 3]);
        assert_eq!(dir, [0.0, 0.0, 0.00005]);
    }

    #[test]
    fn the_key_light_leans_to_the_sun_by_its_share() {
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0; 4]];
        // Sun as bright as the lobes: t = 3/(3+3) = 0.5.
        let (t, dir, _) = construct_analytical_light_from_dualvmf(&terms, [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        assert!((t - 0.5).abs() < 1e-6);
        assert!((dir[0] - dir[2]).abs() < 1e-5);
        // A mask of 0 (in shadow) keeps the lobes' direction.
        let shade = [[0.0, 0.0, 1.0, 0.0], terms[1], terms[2], terms[3]];
        let (t, dir, _) = construct_analytical_light_from_dualvmf(&shade, [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        assert_eq!(t, 0.0);
        assert_eq!(dir, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_lut_takes_words_three_two_one() {
        let mut e = Vec::new();
        for w in [32767i16, 0, 0, 32767] {
            e.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(direction_lut_from_bytes(&e), vec![[1.0, 0.0, 0.0]]);
    }
}
