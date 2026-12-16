//! The lightmap: `sLdT` and `Lbsp` records, and the choice of a valid copy
//! (Ares `scenario/scenario_lightmap_definitions.cpp`). Halo 3, ODST, Reach
//! and Halo 4; Halo CE and Halo 2 are read with their structure. Owned by
//! package E-B.
//!
//! Records, probes and references decode through the generated types one
//! block at a time. The per-vertex lighting blocks are bulk (one element a
//! vertex, hundreds of thousands a BSP) and are copied from the tag's element
//! bytes as stored.
//!
//! Which copy of the geometry a BSP draws, and how each part is lit, follow
//! the MCC builds:
//! - Halo 3 / ODST: `scenario_structure_bsp_get_render_geometry` MCC
//!   `0x18024E880`, validity `0x18024E94C`, set selection `0x18024E80C`;
//!   cluster entry point `select_cluster_entry_point_mcc` `0x180280718`;
//!   instance `select_instance_entry_point` `0x18028048C` (1-h3 §2.1, §2.3).
//! - Reach: `scenario_structure_bsp_get_render_geometry` M `0x14016D710`
//!   (X `0x82f5ea00` for validity); `determine_cluster_lighting_attributes`
//!   X `0x826ee3c0`; `update_cluster_instance_stream_and_determine_lighting_attributes`
//!   X `0x826f0d78` / M `0x14080CF80` (1-reach §2.1, §2.5).
//! - Halo 4: `GetIsLightmapBspDataTagValid` M `0x140177F40`,
//!   `GetAreLightmapBitmapsPresent` M `0x140177F20`; cluster parts
//!   `render_cluster_mesh_part` M `0x14088C6F0`; instances
//!   `update_cluster_instance_stream_and_determine_lighting_attributes` M
//!   `0x14088ECB0` (1-h4 §2.4, §3.2).

use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::render_model::{PerInstanceLightmapUvs, extract_per_instance_lightmap_uvs};
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::scenario::scenario_lightmap_definitions::{
    InstanceWetnessInfo as SceneryProbeRecord, ScenarioAirprobeInfo, ScenarioLightmapClusterData as ProbeRecord,
    ScenarioLightmapDeviceMachineProbeDataValue as MachineProbeRecord, ScenarioLightmapEntityData as ClusterRecord,
    ScenarioLightmapInstanceData as InstanceRecord,
};

use blam_tags::render_model::RenderMeshPart;
use crate::geometry::lightprobe_definitions::{DualVmfProbe, HalfSh9Probe, Halo4Probe, Sh9Rgb, StoredProbe};
use crate::structures::structures::{LightmappingPolicy, StructureBspModel, StructureError, index16, is_gen3, tag_ref_field};
use crate::tag_files::decode_block;
use blam_tags_definitions::runtime::TagReference;

/// How a BSP is lit, by family.
#[derive(Debug, Clone)]
pub enum LightmapKind {
    Halo1Pages { bitmap: TagReference },
    Halo2 { bitmaps: TagReference, truecolor: Option<TagReference> },
    /// `compression[k]` = `compression vectors[2k]` (with a zero `w`), for k
    /// in 0..5: the five scales the decode uses, in the order of the
    /// `p_lightmap_compress_constant_0.xyz, _1.xy` it reads them from (1-h3
    /// §3.2).
    Halo3Sh { lightprobe: TagReference, intensity: TagReference, compression: [[f32; 4]; 5] },
    /// `a` = `light direction texture reference`, `b` = `light intensity
    /// texture reference`, `scale` = `perpixel compression scalar` (1-reach
    /// §3.2).
    ReachDualVmf { a: TagReference, b: TagReference, scale: f32 },
    /// In [`HALO4_TEXTURES`] order, a NONE reference left empty so each slot
    /// keeps its place.
    Halo4Vmf { textures: Vec<TagReference> },
}

/// The slots of [`LightmapKind::Halo4Vmf`]'s textures (1-h4 §3.1 +60…+172).
pub const HALO4_TEXTURES: [&str; 8] = [
    "hybrid probe data per-pixel color",
    "hybrid probe data per-pixel direction",
    "hybrid probe data per-pixel analytic",
    "hybrid probe data per-pixel overlay micro",
    "hybrid probe data per-pixel overlay macro",
    "hybrid probe data per-pixel refinement dxt3a",
    "hybrid vMF probe data per-vertex 565",
    "hybrid vMF probe data per-vertex lite 565",
];

/// One BSP's lightmap.
#[derive(Debug, Clone)]
pub struct LightmapBsp {
    pub kind: LightmapKind,
    pub clusters: Vec<LightmapRecord>,
    pub instances: Vec<LightmapRecord>,
    pub per_vertex: Vec<PerVertexBlock>,
    /// The single probes' SH terms, by probe index; zero for a Reach probe,
    /// which stores dual vMF only ([`Self::stored_probes`]).
    pub probes: Vec<Sh9Rgb>,
    pub airprobes: Vec<AirProbe>,
    pub scenery_probes: Vec<ObjectProbe>,
    pub machine_probes: Vec<ObjectProbe>,
    pub per_instance_uvs: Vec<PerInstanceLightmapUvs>,
    /// `bsp reference index`: the scenario BSP this lightmap is for.
    pub bsp_reference_index: i16,
    /// `structure BSP import checksum` (Halo 4 `Checksum from Structure BSP`).
    pub import_checksum: u32,
    /// The lightmap geometry's mesh count (`imported geometry/meshes`).
    pub mesh_count: u32,
    /// The single probes as stored.
    pub stored_probes: Vec<StoredProbe>,
    /// `flags` by option name.
    pub flags: Vec<String>,
    /// Reach: `[perpixel compression scalar]`. Halo 4: per-pixel direct,
    /// indirect; per-vertex direct, indirect.
    pub compression_scalars: Vec<f32>,
    /// Halo 4 `floating shadow light direction`, `intensity` (the sun).
    pub floating_shadow: Option<(RealVector3d, RealVector3d)>,
    /// Halo 4's fields that its definitions name out of order (1-h4 §3.1):
    /// the long at +296 the engine compares with the structure's material
    /// count, the long at +300 it adds to the structure's mesh count, and the
    /// two shorts at +304 that are the lightmap's width and height.
    pub halo4_counts: Option<Halo4LightmapCounts>,
    /// Halo 4 lightmap geometry `compression info` count (check 5).
    pub compression_info_count: u32,
    /// Halo CE: the lightmap bitmap index of each flattened material (the
    /// material's `lightmaps[i].bitmap`, −1 for none). Empty elsewhere.
    pub material_bitmaps: Vec<i16>,
    /// Reach, Halo 4, H2AMP: `per mesh triangle mapping`, per mesh the imported geometry's
    /// triangle of each structure triangle (by mesh index, then structure
    /// triangle). Empty when the tag has none, elsewhere, or when the flags'
    /// bit 6 (the game's "already remapped" mark) is set:
    /// [`crate::geometry::geometry_sampling::remap_surface_triangles`].
    pub triangle_mapping: Vec<Vec<u32>>,
}

/// Halo 4 counts read at the offsets the engine reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4LightmapCounts {
    pub material_count: i32,
    pub extra_mesh_count: i32,
    pub width: i16,
    pub height: i16,
}

/// How a part or instance is lit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightmapRecordKind {
    #[default]
    None,
    PerPixel,
    PerVertex,
    Probe,
    Prt,
    DefaultSky,
}

/// A cluster's or instance's lightmap record. Fields beyond these: E-B.
#[derive(Debug, Clone, Default)]
pub struct LightmapRecord {
    /// The kind the record alone decides. For a Halo 3 / ODST instance the
    /// structure's instance decides the rest (texcoord block, single-probe
    /// PRT): [`instance_lighting`] gives the final kind. A cluster's parts
    /// can still differ (foliage, Reach / Halo 4 per-vertex part flags):
    /// [`cluster_part_lighting`].
    pub kind: LightmapRecordKind,
    pub lightprobe_texture_array_index: i16,
    /// `pervertex block index`: an index into [`LightmapBsp::per_vertex`]
    /// (Halo 4: a mode, 0 per vertex, 1 per vertex AO).
    pub pervertex_block: Option<u16>,
    /// Reach cluster `pervertex block offset`; Halo 4 instance `per-vertex
    /// lightprobe texture offset`.
    pub pervertex_offset: i32,
    pub probe_block: Option<u16>,
    /// Reach / Halo 4 `analytical light index`; 0 or −1 for none.
    pub analytical_light_index: i32,
    /// Halo 2 `cluster/instance render info[i].bitmap index`; Halo CE the
    /// lightmap's `bitmap`.
    pub bitmap_index: Option<i16>,
    /// Halo 2 `instance bucket refs[i]`: bucket and first section offset.
    pub bucket: Option<(u16, u16)>,
}

/// How a [`PerVertexBlock`]'s words are laid out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PerVertexEncoding {
    /// Halo 3 / ODST `lightprobe data`: 15 halves a vertex, dominant
    /// intensity RGB then 4 SH terms × RGB (1-h3 §3.4).
    #[default]
    Halo3Halves,
    /// Reach `converted lightprobe`: 9 shorts a vertex, packed by the tool
    /// into 6 bytes at cache build (1-reach §3.4).
    ReachConverted,
    /// Reach `full lightprobe data`: the element as stored (27 SH halves, the
    /// analytical visibility, the analytical light index).
    ReachFull,
    /// Halo 2 bucket raw vertices: colour RGB, incident direction xyz, six
    /// floats a vertex as their `f32` bits split low word first.
    Halo2Bucket,
}

/// A per-vertex lighting block: 15 halves a vertex, raw. Fields beyond
/// these: E-B.
#[derive(Debug, Clone, Default)]
pub struct PerVertexBlock {
    pub halves: Vec<u16>,
    /// Words a vertex.
    pub stride: u16,
    pub encoding: PerVertexEncoding,
    /// `light probe vertex buffer index` (Halo 3) or the run-time record's;
    /// placeholders in loose tags.
    pub vertex_buffer_index: i32,
    /// Reach `vertex buffer hdr scale`.
    pub hdr_scale: f32,
    /// Halo 2 bucket flags: incident direction, colour.
    pub has_incident_direction: bool,
    pub has_color: bool,
}

impl PerVertexBlock {
    pub fn vertex_count(&self) -> usize {
        if self.stride == 0 { 0 } else { self.halves.len() / self.stride as usize }
    }
}

/// One air probe.
#[derive(Debug, Clone, Default)]
pub struct AirProbe {
    pub position: RealPoint3d,
    pub name: String,
    pub manual_bsp_flags: i16,
    pub probe: Option<StoredProbe>,
}

/// A probe stored for one placed object.
#[derive(Debug, Clone, Default)]
pub struct ObjectProbe {
    pub unique_id: i32,
    pub origin_bsp: Option<u16>,
    /// The object type's option name (`scenery`, `machine`).
    pub object_type: Option<String>,
    pub probe: Option<StoredProbe>,
    /// Device machines: the bounds the probes cover and each probe's
    /// position.
    pub bounds: Option<[f32; 6]>,
    pub positioned: Vec<(RealPoint3d, StoredProbe)>,
    /// Halo 2 scenery: its `scenery object bucket refs` entry (parallel to
    /// `scenery object info`): the per-vertex bucket (a `per_vertex` index)
    /// and, per render-model section, the first vertex of that section in
    /// the bucket (`section offsets`). What a per-vertex object draws with
    /// (`rasterizer_visible_section_render` M 0x949950 →
    /// `lightmap_group_get_color_vertex_buffer` /
    /// `_incident_direction_vertex_buffer` at the section).
    pub bucket: Option<(u16, Vec<u16>)>,
}

/// A scenario's lightmap (`sLdT`): its `Lbsp` references and level-wide
/// probes.
#[derive(Debug, Clone, Default)]
pub struct ScenarioLightmapInfo {
    /// Halo 3 / ODST `per-pxiel lightmap BSPs` (set 0); Reach and Halo 4
    /// `lightmap BSP references`, one per scenario BSP in order.
    pub per_pixel: Vec<Option<TagReference>>,
    /// Halo 3 / ODST `per-vertex lightmap BSPs` (set 1).
    pub per_vertex: Vec<Option<TagReference>>,
    pub airprobes: Vec<AirProbe>,
    pub scenery_probes: Vec<ObjectProbe>,
    pub machine_probes: Vec<ObjectProbe>,
    /// The obsolete inline `lightmap BSP's` block's count (MCC reads the
    /// reference blocks; 1-h3 §3.1).
    pub inline_lightmap_count: usize,
}

/// Each check of whether an `Lbsp` may stand in for its structure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LightmapValidity {
    pub checksum: bool,
    pub mesh_count: bool,
    /// Both per-pixel bitmaps set (Halo 3 / ODST / Reach), or the Halo 4
    /// per-pixel colour or per-vertex bitmap.
    pub bitmaps: bool,
    /// Halo 3 / ODST set 1: every cluster with parts has a per-vertex block.
    /// Reach: the per-vertex alternative to the bitmaps.
    pub per_vertex: bool,
    /// Reach: passed through the loose-tag stand-in for `bsp per-vertex
    /// run-time data` (non-empty `bsp per-vertex data`), which the tool builds
    /// at cache build and no loose tag holds (1-reach §3.8) `[inferred]`.
    pub per_vertex_from_source_blocks: bool,
    /// Halo 4 checks 4, 5 and 6 (instances, compression info, materials).
    pub instance_count: bool,
    pub compression_count: bool,
    pub material_count: bool,
    /// Halo 4: the structure has prefab bodies to merge first; checks 3–6 are
    /// taken after that merge (1-h4 §3.2), which is not run yet.
    pub needs_prefab_merge: bool,
}

impl LightmapValidity {
    /// Valid as the per-pixel copy (Halo 3 / ODST set 0; Reach and Halo 4 have
    /// one set).
    pub fn per_pixel_valid(&self, game: GameId) -> bool {
        match game {
            GameId::Halo3 | GameId::Halo3Odst => self.checksum && self.mesh_count && self.bitmaps,
            GameId::HaloReach => self.checksum && self.mesh_count && (self.bitmaps || self.per_vertex),
            _ => {
                !self.needs_prefab_merge
                    && self.checksum
                    && self.mesh_count
                    && self.instance_count
                    && self.compression_count
                    && self.material_count
                    && self.bitmaps
            }
        }
    }

    /// Valid as Halo 3 / ODST set 1 (the per-vertex lightmap BSPs).
    pub fn per_vertex_set_valid(&self) -> bool {
        self.checksum && self.mesh_count && self.per_vertex
    }

    /// Either set.
    pub fn any_valid(&self, game: GameId) -> bool {
        self.per_pixel_valid(game) || (matches!(game, GameId::Halo3 | GameId::Halo3Odst) && self.per_vertex_set_valid())
    }
}

fn block_len(root: &TagStruct<'_>, path: &str) -> usize {
    root.field_path(path).and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

fn ref_set(root: &TagStruct<'_>, name: &str) -> bool {
    tag_ref_field(root, name).is_some()
}

/// Each validity check of `lbsp` against `sbsp`, as the game makes them.
pub fn lightmap_bsp_validity(sbsp: &StructureBspModel, lbsp: &TagFile) -> LightmapValidity {
    let root = lbsp.root();
    let game = sbsp.game;
    let checksum = root
        .read_int_any("structure BSP import checksum")
        .or_else(|| root.read_int_any("Checksum from Structure BSP"))
        .map(|v| v as u32);
    let lbsp_meshes = block_len(&root, "imported geometry/meshes");
    let mut v = LightmapValidity { checksum: checksum == Some(sbsp.import_checksum), ..Default::default() };
    match game {
        GameId::Halo3 | GameId::Halo3Odst => {
            v.mesh_count = lbsp_meshes == sbsp.meshes.len();
            v.bitmaps = ref_set(&root, "lightprobe texture reference") && ref_set(&root, "dominant light intensity texture reference");
            // Set 1: at least one cluster whose mesh has parts, and every such
            // cluster has a per-vertex block (MCC `0x18024E94C`).
            let (records, _) = decode_block::<ClusterRecord>(root, "clusters", game);
            let mut any = false;
            let mut all = true;
            for (ci, cluster) in sbsp.clusters.iter().enumerate() {
                let has_parts = cluster.mesh.and_then(|m| sbsp.meshes.get(m as usize)).is_some_and(|m| m.part_count > 0);
                if has_parts {
                    any = true;
                    all &= records.get(ci).is_some_and(|r| r.pervertex_block_index >= 0);
                }
            }
            v.per_vertex = any && all;
        }
        GameId::HaloReach => {
            v.mesh_count = lbsp_meshes == sbsp.meshes.len();
            v.bitmaps = ref_set(&root, "light direction texture reference") && ref_set(&root, "light intensity texture reference");
            let runtime = block_len(&root, "bsp per-vertex run-time data") > 0;
            let source = block_len(&root, "bsp per-vertex data") > 0;
            v.per_vertex = runtime || source;
            v.per_vertex_from_source_blocks = !runtime && source;
        }
        _ => {
            let counts = halo4_counts(&root);
            v.needs_prefab_merge = sbsp.external_reference_count > 0;
            v.mesh_count = lbsp_meshes as i64 == i64::from(counts.extra_mesh_count) + sbsp.meshes.len() as i64;
            v.instance_count = sbsp
                .instance_geometry_tag_instance_count
                .is_some_and(|n| n as usize == block_len(&root, "instances") || (n == 0 && sbsp.instances.len() == block_len(&root, "instances")));
            v.compression_count = block_len(&root, "imported geometry/compression info") as u32 == sbsp.compression_info_count;
            v.material_count = counts.material_count as usize == sbsp.materials.len();
            v.bitmaps = ref_set(&root, HALO4_TEXTURES[0]) || ref_set(&root, HALO4_TEXTURES[6]);
        }
    }
    v
}

/// Whether `lbsp` is a valid copy for `sbsp`: checksum, mesh counts, both
/// bitmaps set. Halo 3 / ODST: the per-pixel set's rule; Reach: per-pixel
/// bitmaps or per-vertex data; Halo 4: every count after the prefab merge.
/// [`lightmap_bsp_validity`] gives each check.
pub fn lightmap_bsp_valid(sbsp: &StructureBspModel, lbsp: &TagFile) -> bool {
    lightmap_bsp_validity(sbsp, lbsp).per_pixel_valid(sbsp.game)
}

/// Halo 4's counts at +296, +300, +304, read through the names the
/// definitions put there (1-h4 §3.1: `Parameterization Method Checksum` is
/// the engine's material count, `New AO checksum` its extra mesh count, and
/// `Material Count` holds the width and height shorts).
fn halo4_counts(root: &TagStruct<'_>) -> Halo4LightmapCounts {
    let size = root.read_int_any("Material Count").unwrap_or(0) as u32;
    Halo4LightmapCounts {
        material_count: root.read_int_any("Parameterization Method Checksum").unwrap_or(0) as i32,
        extra_mesh_count: root.read_int_any("New AO checksum").unwrap_or(0) as i32,
        width: (size & 0xFFFF) as u16 as i16,
        height: (size >> 16) as u16 as i16,
    }
}

/// Up to nine `i16` coefficients as half bits.
fn halves9<T>(terms: &Option<Vec<T>>, get: impl Fn(&T) -> i16) -> [u16; 9] {
    let mut out = [0u16; 9];
    for (o, t) in out.iter_mut().zip(terms.iter().flatten()) {
        *o = get(t) as u16;
    }
    out
}

/// Nine coefficients of a block every game has.
fn halves9_all<T>(terms: &[T], get: impl Fn(&T) -> i16) -> [u16; 9] {
    let mut out = [0u16; 9];
    for (o, t) in out.iter_mut().zip(terms) {
        *o = get(t) as u16;
    }
    out
}

fn halves16<T>(terms: &Option<Vec<T>>, get: impl Fn(&T) -> i16) -> [u16; 16] {
    let mut out = [0u16; 16];
    for (o, t) in out.iter_mut().zip(terms.iter().flatten()) {
        *o = get(t) as u16;
    }
    out
}

fn bits(v: Option<i16>) -> u16 {
    v.unwrap_or(0) as u16
}

/// A probe record as its family stores it. Every probe record carries the
/// Halo 3 fields, the Reach vMF terms and the analytical index, each present
/// in the games that have it; `$sh` reads the Halo 4 SH terms where the
/// record has them.
macro_rules! stored_probe {
    ($game:expr, $r:expr, $sh:expr) => {{
        let r = $r;
        match $game {
            GameId::Halo3 | GameId::Halo3Odst => StoredProbe::Halo3(HalfSh9Probe {
                dominant_direction: [bits(r.dominant_light_direction_i), bits(r.dominant_light_direction_j), bits(r.dominant_light_direction_k)],
                dominant_intensity: [bits(r.dominant_light_intensity_r), bits(r.dominant_light_intensity_g), bits(r.dominant_light_intensity_b)],
                sh: [
                    halves9(&r.red_lightprobe_terms, |t| t.coefficient),
                    halves9(&r.green_lightprobe_terms, |t| t.coefficient),
                    halves9(&r.blue_lightprobe_terms, |t| t.coefficient),
                ],
            }),
            GameId::HaloReach => StoredProbe::Reach(DualVmfProbe {
                vmf: halves16(&r.vmf_terms, |t| t.dual_vmf_coefficient),
                analytical_light_index: r.analytical_light_index.unwrap_or(0),
            }),
            _ => {
                let (sh, visibility): ([[u16; 9]; 3], u16) = $sh(r);
                StoredProbe::Halo4(Halo4Probe {
                    vmf: halves16(&r.vmf_terms, |t| t.dual_vmf_coefficient),
                    analytical_light_index: r.analytical_light_index.unwrap_or(0),
                    sh,
                    analytical_visibility: visibility,
                })
            }
        }
    }};
}

fn no_sh<T>(_: &T) -> ([[u16; 9]; 3], u16) {
    ([[0; 9]; 3], 0)
}

fn half_rgb_sh(s: Option<&blam_tags_definitions::math::color_math::HalfRgbLightprobeStruct>) -> ([[u16; 9]; 3], u16) {
    let Some(s) = s else { return no_sh(&()) };
    (
        [halves9_all(&s.red_sh_terms, |t| t.coefficient), halves9_all(&s.green_sh_terms, |t| t.coefficient), halves9_all(&s.blue_sh_terms, |t| t.coefficient)],
        s.analytical_visibility as u16,
    )
}

fn probe_sh(r: &ProbeRecord) -> ([[u16; 9]; 3], u16) {
    half_rgb_sh(r.sh_terms.as_ref())
}

fn airprobe_sh(r: &ScenarioAirprobeInfo) -> ([[u16; 9]; 3], u16) {
    half_rgb_sh(r.sh_terms.as_ref())
}

/// The air, scenery and machine probes of an `sLdT` or `Lbsp`.
fn read_object_probes(root: TagStruct<'_>, game: GameId) -> (Vec<AirProbe>, Vec<ObjectProbe>, Vec<ObjectProbe>) {
    let (air, _) = decode_block::<ScenarioAirprobeInfo>(root, "airprobes", game);
    let airprobes = air
        .iter()
        .map(|a| AirProbe {
            position: a.position,
            name: a.name.0.clone(),
            manual_bsp_flags: a.manual_bsp_flags.unwrap_or(0),
            probe: Some(stored_probe!(game, a, airprobe_sh)),
        })
        .collect();
    let (scenery, _) = decode_block::<SceneryProbeRecord>(root, "scenery probes", game);
    let scenery_probes = scenery
        .iter()
        .map(|s| ObjectProbe {
            unique_id: s.object_id.unique_id,
            origin_bsp: s.object_id.origin_bsp_index.index.and_then(|i| u16::try_from(i).ok()),
            object_type: s.object_id.r#type.name().map(str::to_owned),
            probe: Some(stored_probe!(game, s, no_sh)),
            bounds: None,
            positioned: Vec::new(),
            bucket: None,
        })
        .collect();
    let (machines, _) = decode_block::<MachineProbeRecord>(root, "device machine probes", game);
    let machine_probes = machines
        .iter()
        .map(|m| ObjectProbe {
            unique_id: m.object_id.unique_id,
            origin_bsp: m.object_id.origin_bsp_index.index.and_then(|i| u16::try_from(i).ok()),
            object_type: m.object_id.r#type.name().map(str::to_owned),
            probe: None,
            bounds: Some([m.x0, m.x1, m.y0, m.y1, m.z0, m.z1]),
            positioned: m.probes.iter().map(|p| (p.position, stored_probe!(game, p, no_sh))).collect(),
            bucket: None,
        })
        .collect();
    (airprobes, scenery_probes, machine_probes)
}

/// A scenario lightmap tag's references and probes.
pub fn scenario_lightmap_read(sldt: &TagFile, game: GameId) -> ScenarioLightmapInfo {
    let root = sldt.root();
    let refs = |block: &str, field: &str| -> Vec<Option<TagReference>> {
        root.field_path(block)
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|e| tag_ref_field(&e, field)).collect())
            .unwrap_or_default()
    };
    let per_pixel = match game {
        GameId::Halo3 | GameId::Halo3Odst => refs("per-pxiel lightmap BSPs", "lightmap bsp data reference"),
        _ => refs("lightmap BSP references", "lightmap bsp data reference"),
    };
    let per_vertex = refs("per-vertex lightmap BSPs", "lightmap bsp data reference");
    let (airprobes, scenery_probes, machine_probes) = read_object_probes(root, game);
    ScenarioLightmapInfo {
        per_pixel,
        per_vertex,
        airprobes,
        scenery_probes,
        machine_probes,
        inline_lightmap_count: block_len(&root, "lightmap BSP's"),
    }
}

/// The first `words` little-endian `u16` words of an element's bytes (gen3
/// MCC tags are little-endian). An element can be longer than its fields:
/// Halo 3's `lightprobe data` element is 32 bytes for its 15 halves.
fn element_words(element: &TagStruct<'_>, words: usize, out: &mut Vec<u16>) {
    out.extend(element.raw().as_chunks::<2>().0.iter().take(words).map(|w| u16::from_le_bytes([w[0], w[1]])));
}

/// Every element of a block, `words` words each (every word of the element
/// when `None`); the stride is the words kept a vertex.
fn block_words(element: &TagStruct<'_>, block: &str, words: Option<usize>) -> Option<(Vec<u16>, u16)> {
    let b = element.field(block).and_then(|f| f.as_block())?;
    if b.is_empty() {
        return None;
    }
    let stride = words.unwrap_or(b.element_size() / 2).min(b.element_size() / 2);
    let mut out = Vec::with_capacity(b.len() * stride);
    for e in b.iter() {
        element_words(&e, stride, &mut out);
    }
    Some((out, stride as u16))
}

/// Halves a Halo 3 / ODST per-vertex probe: dominant intensity RGB and four
/// SH terms × RGB (1-h3 §3.4).
pub const HALO3_PER_VERTEX_HALVES: usize = 15;
/// Shorts a Reach converted per-vertex probe (1-reach §3.4).
pub const REACH_CONVERTED_SHORTS: usize = 9;

/// One Halo 3 / ODST probe's 15 halves read field by field: dominant
/// intensity r, g, b, then the red, green and blue terms, four each.
fn halo3_probe_by_fields(probe: &TagStruct<'_>, out: &mut Vec<u16>) {
    for name in ["dominant light intensity r", "dominant light intensity g", "dominant light intensity b"] {
        out.push(probe.read_int_any(name).unwrap_or(0) as i16 as u16);
    }
    for name in ["red lightprobe terms", "green lightprobe terms", "blue lightprobe terms"] {
        let terms = probe.field(name).and_then(|f| f.as_array());
        for k in 0..4 {
            let v = terms.as_ref().and_then(|a| a.element(k)).and_then(|t| t.read_int_any("coefficient")).unwrap_or(0);
            out.push(v as i16 as u16);
        }
    }
}

/// A Halo 3 / ODST per-vertex block's `lightprobe data` as 15 halves a
/// vertex. The 32-byte element is the three intensity halves, two bytes of
/// padding, then the twelve SH halves, so word 3 is skipped (a 30-byte
/// element has none). The word map is checked against element 0 read field
/// by field; if it disagrees, every element is read by its fields.
fn halo3_per_vertex_halves(block_element: &TagStruct<'_>) -> Vec<u16> {
    let Some(b) = block_element.field("lightprobe data").and_then(|f| f.as_block()) else { return Vec::new() };
    let Some(first) = b.element(0) else { return Vec::new() };
    let map: Vec<usize> = match b.element_size() {
        32 => [0, 1, 2].into_iter().chain(4..16).collect(),
        _ => (0..HALO3_PER_VERTEX_HALVES).collect(),
    };
    let word = |e: &TagStruct<'_>, i: usize| e.raw().get(2 * i..2 * i + 2).map(|w| u16::from_le_bytes([w[0], w[1]]));
    let mut expected = Vec::with_capacity(HALO3_PER_VERTEX_HALVES);
    halo3_probe_by_fields(&first, &mut expected);
    let mapped: Option<Vec<u16>> = map.iter().map(|&i| word(&first, i)).collect();
    let mut out = Vec::with_capacity(b.len() * HALO3_PER_VERTEX_HALVES);
    if mapped.as_ref() == Some(&expected) {
        for e in b.iter() {
            out.extend(map.iter().map(|&i| word(&e, i).unwrap_or(0)));
        }
    } else {
        for e in b.iter() {
            halo3_probe_by_fields(&e, &mut out);
        }
    }
    out
}

fn read_per_vertex_blocks(root: &TagStruct<'_>, game: GameId) -> Vec<PerVertexBlock> {
    let Some(block) = root.field_path("bsp per-vertex data").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|e| {
            let vertex_buffer_index = e.read_int_any("light probe vertex buffer index").unwrap_or(-1) as i32;
            let hdr_scale = e.read_real("vertex buffer hdr scale").unwrap_or(0.0);
            let (words, stride, encoding) = match game {
                GameId::Halo3 | GameId::Halo3Odst => {
                    let w = halo3_per_vertex_halves(&e);
                    (w, HALO3_PER_VERTEX_HALVES as u16, PerVertexEncoding::Halo3Halves)
                }
                _ => match block_words(&e, "converted lightprobe", Some(REACH_CONVERTED_SHORTS)) {
                    Some((w, s)) => (w, s, PerVertexEncoding::ReachConverted),
                    None => {
                        let (w, s) = block_words(&e, "full lightprobe data", None).unwrap_or_default();
                        (w, s, PerVertexEncoding::ReachFull)
                    }
                },
            };
            PerVertexBlock {
                halves: words,
                stride,
                encoding,
                vertex_buffer_index,
                hdr_scale,
                has_incident_direction: false,
                has_color: false,
            }
        })
        .collect()
}

/// A BSP's lightmap from its `Lbsp` tag.
pub fn lightmap_bsp_read(lbsp: &TagFile, game: GameId) -> Result<LightmapBsp, StructureError> {
    if !is_gen3(game) {
        return Err(StructureError::WrongGame(game));
    }
    let root = lbsp.root();
    let flag_names: Vec<String> = root.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n).collect();
    let r = |name: &str| tag_ref_field(&root, name).unwrap_or_default();
    let mut compression_scalars = Vec::new();
    let mut floating_shadow = None;
    let mut halo4 = None;
    let kind = match game {
        GameId::Halo3 | GameId::Halo3Odst => {
            let vectors: Vec<RealVector3d> = root
                .field_path("compression vectors")
                .and_then(|f| f.as_array())
                .map(|a| a.iter().map(|e| e.read_vec3("vector")).collect())
                .unwrap_or_default();
            let mut compression = [[0.0f32; 4]; 5];
            for (k, slot) in compression.iter_mut().enumerate() {
                if let Some(v) = vectors.get(2 * k) {
                    *slot = [v.i, v.j, v.k, 0.0];
                }
            }
            LightmapKind::Halo3Sh {
                lightprobe: r("lightprobe texture reference"),
                intensity: r("dominant light intensity texture reference"),
                compression,
            }
        }
        GameId::HaloReach => {
            let scale = root.read_real("perpixel compression scalar").unwrap_or(0.0);
            compression_scalars.push(scale);
            LightmapKind::ReachDualVmf { a: r("light direction texture reference"), b: r("light intensity texture reference"), scale }
        }
        _ => {
            for name in [
                "perpixel compression scalar direct",
                "perpixel compression scalar indirect new",
                "pervertex compression scalar direct",
                "pervertex compression scalar indirect",
            ] {
                compression_scalars.push(root.read_real(name).unwrap_or(0.0));
            }
            floating_shadow =
                Some((root.read_vec3("floating shadow light direction"), root.read_vec3("floating shadow light intensity")));
            halo4 = Some(halo4_counts(&root));
            LightmapKind::Halo4Vmf { textures: HALO4_TEXTURES.iter().map(|n| r(n)).collect() }
        }
    };

    let per_vertex = read_per_vertex_blocks(&root, game);
    let per_instance_uvs = extract_per_instance_lightmap_uvs(&root);

    let (cluster_records, _) = decode_block::<ClusterRecord>(root, "clusters", game);
    let clusters = cluster_records
        .iter()
        .map(|c| {
            let pervertex_block = index16(c.pervertex_block_index);
            let kind = match game {
                // MCC-only branch: a per-vertex block whose buffer exists
                // (loose tags: whose block holds data) draws static_per_vertex.
                GameId::Halo3 | GameId::Halo3Odst => match pervertex_block.and_then(|b| per_vertex.get(b as usize)) {
                    Some(block) if block.vertex_buffer_index >= 0 && block.vertex_count() > 0 => LightmapRecordKind::PerVertex,
                    _ => LightmapRecordKind::PerPixel,
                },
                // Reach / Halo 4 clusters choose per part (`per vertex
                // lightmap part`); per pixel is the default.
                _ => LightmapRecordKind::PerPixel,
            };
            LightmapRecord {
                kind,
                lightprobe_texture_array_index: c.lightprobe_texture_array_index,
                pervertex_block,
                pervertex_offset: c.pervertex_block_offset.unwrap_or(0),
                ..LightmapRecord::default()
            }
        })
        .collect();

    let (probe_records, _) = decode_block::<ProbeRecord>(root, "probes", game);
    let stored_probes: Vec<StoredProbe> = probe_records.iter().map(|p| stored_probe!(game, p, probe_sh)).collect();
    let probes = stored_probes.iter().map(|p| p.sh9().unwrap_or_default()).collect();

    let (instance_records, _) = decode_block::<InstanceRecord>(root, "instances", game);
    let instances = instance_records
        .iter()
        .enumerate()
        .map(|(ii, i)| {
            // The generated field `probe_index` binds `pervertex block index`.
            let pervertex_raw = i.probe_index;
            let pervertex_block = index16(pervertex_raw);
            let probe_block = index16(i.probe_block_index).filter(|&p| (p as usize) < stored_probes.len());
            let has_uvs = per_instance_uvs.get(ii).is_some_and(|u| !u.uvs.is_empty());
            let kind = match game {
                GameId::Halo3 | GameId::Halo3Odst => match pervertex_block.and_then(|b| per_vertex.get(b as usize)) {
                    Some(block) if block.vertex_buffer_index >= 0 && block.vertex_count() > 0 => LightmapRecordKind::PerVertex,
                    Some(block) if block.vertex_buffer_index >= 0 => LightmapRecordKind::DefaultSky,
                    Some(_) => LightmapRecordKind::PerPixel,
                    None if probe_block.is_some() => LightmapRecordKind::Probe,
                    // Provisional: the structure's texcoord block decides.
                    None => LightmapRecordKind::PerPixel,
                },
                GameId::HaloReach => {
                    if pervertex_block.and_then(|b| per_vertex.get(b as usize)).is_some_and(|b| b.vertex_count() > 0) {
                        LightmapRecordKind::PerVertex
                    } else if probe_block.is_some() {
                        LightmapRecordKind::Probe
                    } else if has_uvs {
                        LightmapRecordKind::PerPixel
                    } else {
                        LightmapRecordKind::DefaultSky
                    }
                }
                _ => {
                    if pervertex_raw == 0 {
                        LightmapRecordKind::PerVertex
                    } else if probe_block.is_some() {
                        match (pervertex_raw, i.lightprobe_texture_array_index) {
                            (1, _) => LightmapRecordKind::PerVertex,
                            (_, 1) => LightmapRecordKind::PerPixel,
                            _ => LightmapRecordKind::Probe,
                        }
                    } else if has_uvs {
                        LightmapRecordKind::PerPixel
                    } else {
                        LightmapRecordKind::DefaultSky
                    }
                }
            };
            LightmapRecord {
                kind,
                lightprobe_texture_array_index: i.lightprobe_texture_array_index,
                pervertex_block,
                pervertex_offset: i.per_vertex_lightprobe_texture_offset.unwrap_or(0),
                probe_block,
                analytical_light_index: i.analytical_light_index.unwrap_or(0),
                ..LightmapRecord::default()
            }
        })
        .collect();

    let (airprobes, scenery_probes, machine_probes) = read_object_probes(root, game);

    Ok(LightmapBsp {
        kind,
        clusters,
        instances,
        per_vertex,
        probes,
        airprobes,
        scenery_probes,
        machine_probes,
        per_instance_uvs,
        bsp_reference_index: root.read_int_any("bsp reference index").unwrap_or(-1) as i16,
        import_checksum: root
            .read_int_any("structure BSP import checksum")
            .or_else(|| root.read_int_any("Checksum from Structure BSP"))
            .unwrap_or(0) as u32,
        mesh_count: block_len(&root, "imported geometry/meshes") as u32,
        stored_probes,
        flags: flag_names,
        compression_scalars,
        floating_shadow,
        halo4_counts: halo4,
        compression_info_count: block_len(&root, "imported geometry/compression info") as u32,
        material_bitmaps: Vec::new(),
        triangle_mapping: if matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) && !root.read_flag_names("flags").unwrap_or_default().iter().any(|(bit, _)| *bit == 6) {
            read_triangle_mapping(&root)
        } else {
            Vec::new()
        },
    })
}

/// `per mesh triangle mapping[m].mesh[t]`: mesh `m`'s structure triangle
/// `t` as the imported geometry's triangle (each element one long).
fn read_triangle_mapping(root: &TagStruct<'_>) -> Vec<Vec<u32>> {
    root.field("per mesh triangle mapping")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|m| {
                    m.field("mesh")
                        .and_then(|f| f.as_block())
                        .map(|t| t.iter().map(|e| e.read_int_any("word").unwrap_or(-1) as u32).collect())
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Whether a material is a `shader_foliage` (render method group `rmfl`):
/// never lightmapped on a cluster.
fn is_foliage(material: Option<&TagReference>) -> bool {
    material.is_some_and(|m| m.group == Some(u32::from_be_bytes(*b"rmfl")))
}

/// How a cluster part is lit: Halo 3 / ODST by the cluster's record (MCC
/// `0x180280718`), Reach and Halo 4 by the part's `per vertex lightmap part`
/// flag; a foliage material or a BSP without a lightmap takes default
/// lighting. Halo CE and Halo 2 parts take their cluster record's kind.
pub fn cluster_part_lighting(
    game: GameId,
    lightmap: Option<&LightmapBsp>,
    cluster: usize,
    part: &RenderMeshPart,
    material: Option<&TagReference>,
) -> LightmapRecordKind {
    let Some(lightmap) = lightmap else { return LightmapRecordKind::DefaultSky };
    match game {
        GameId::HaloCe => lightmap
            .material_bitmaps
            .get(part.material_index as usize)
            .map_or(LightmapRecordKind::DefaultSky, |&b| if b >= 0 { LightmapRecordKind::PerPixel } else { LightmapRecordKind::DefaultSky }),
        GameId::Halo2 => lightmap.clusters.get(cluster).map_or(LightmapRecordKind::DefaultSky, |r| r.kind),
        _ if is_foliage(material) => LightmapRecordKind::DefaultSky,
        GameId::Halo3 | GameId::Halo3Odst => lightmap.clusters.get(cluster).map_or(LightmapRecordKind::PerPixel, |r| r.kind),
        _ if part.flags.per_vertex_lightmap_part => LightmapRecordKind::PerVertex,
        _ => LightmapRecordKind::PerPixel,
    }
}

/// How an instance is lit, with the structure's instance and mesh records
/// that Halo 3 / ODST's rule reads (MCC `0x18028048C`): a per-pixel instance
/// needs a `lightmap texcoord block index` with UVs, else default lighting;
/// a probed `single-probe` instance whose mesh has PRT data draws PRT.
pub fn instance_lighting(sbsp: &StructureBspModel, lightmap: Option<&LightmapBsp>, instance: usize) -> LightmapRecordKind {
    let Some(lightmap) = lightmap else { return LightmapRecordKind::DefaultSky };
    let Some(record) = lightmap.instances.get(instance) else {
        return match sbsp.game {
            GameId::Halo3 | GameId::Halo3Odst => LightmapRecordKind::DefaultSky,
            _ => LightmapRecordKind::None,
        };
    };
    match sbsp.game {
        GameId::Halo3 | GameId::Halo3Odst => {
            let info = sbsp.instances.get(instance);
            match record.kind {
                LightmapRecordKind::PerPixel if record.pervertex_block.is_none() => {
                    let has_uvs = info
                        .and_then(|i| i.lightmap_texcoord_block)
                        .and_then(|b| lightmap.per_instance_uvs.get(b as usize))
                        .is_some_and(|u| !u.uvs.is_empty());
                    if has_uvs { LightmapRecordKind::PerPixel } else { LightmapRecordKind::DefaultSky }
                }
                LightmapRecordKind::Probe => {
                    let single_probe = info.is_some_and(|i| i.lightmapping_policy == LightmappingPolicy::SingleProbe);
                    let prt = info
                        .and_then(|i| i.definition)
                        .and_then(|d| sbsp.definitions.get(d as usize))
                        .and_then(|d| d.mesh)
                        .and_then(|m| sbsp.meshes.get(m as usize))
                        .is_some_and(|m| m.prt_vertex_type.is_some() && !m.has_vertex_color);
                    if single_probe && prt { LightmapRecordKind::Prt } else { LightmapRecordKind::Probe }
                }
                other => other,
            }
        }
        _ => record.kind,
    }
}

/// The lightmap's `Lbsp` for scenario BSP `bsp` among `candidates` (each a
/// parsed `Lbsp`), as MCC finds it: the element whose `bsp reference index`
/// equals the BSP index (`0x18024EBC8`).
pub fn lightmap_bsp_for(bsp: i16, candidates: &[&TagFile]) -> Option<usize> {
    candidates.iter().position(|t| t.root().read_int_any("bsp reference index") == Some(i128::from(bsp)))
}

/// The bitmaps a lightmap draws with, in its kind's order, without empty
/// references: Halo 3 / ODST the lightprobe array (BC3, depth 8) then the
/// dominant-intensity array (depth 2); Reach the direction (DXN) then the
/// intensity array (BC3, 3 layers); Halo 4 the set [`HALO4_TEXTURES`] slots;
/// Halo 2 the page group; Halo CE the page group. Each reads as stored with
/// [`crate::bitmaps::bitmap_stored::stored_bitmap`].
pub fn lightmap_bitmap_refs(lightmap: &LightmapBsp) -> Vec<TagReference> {
    let mut out = Vec::new();
    match &lightmap.kind {
        LightmapKind::Halo1Pages { bitmap } => out.push(bitmap.clone()),
        LightmapKind::Halo2 { bitmaps, truecolor } => {
            out.push(bitmaps.clone());
            out.extend(truecolor.iter().cloned());
        }
        LightmapKind::Halo3Sh { lightprobe, intensity, .. } => out.extend([lightprobe.clone(), intensity.clone()]),
        LightmapKind::ReachDualVmf { a, b, .. } => out.extend([a.clone(), b.clone()]),
        LightmapKind::Halo4Vmf { textures } => out.extend(textures.iter().cloned()),
    }
    out.retain(|r| !r.path.is_empty());
    out
}
