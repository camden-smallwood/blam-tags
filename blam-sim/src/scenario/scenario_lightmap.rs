//! The lightmap: `sLdT` and `Lbsp` records, and whether a copy is valid
//! (Ares `scenario/scenario_lightmap_definitions.cpp`). [`LightmapBsp`] is
//! every game's: of an `Lbsp` from Halo 3 on, of Halo 2's `ltmp`, and of
//! Halo CE's structure BSP, which holds its own lightmaps.
//!
//! An `Lbsp` is skimmed: the light of the vertices, the instances' texture
//! coordinates and every other large block of plain rows are asked for one
//! block at a time and dropped again, so the tag is never in memory whole.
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

use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::{encode_rgbe_signed_pc, half_to_f32};
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::render_geometry::{
    GeometryBuffer, GeometryParams, IndexRange, VertexRange, VertexStream, build_render_geometry, gen3_mesh_reader,
};
use blam_tags::render_model::RenderMeshPart;
use blam_tags::{Column, ReadPlan, Reads, TagBlock, TagBytes, TagDataAt, TagFile, TagKey, TagLoadError, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::lightprobe_definitions::{DualVmfProbe, HalfSh9Probe, Halo4Probe, Sh9Rgb, StoredProbe};
use crate::scenario::scenario_lightmap_reach::UberLightBsps;
use crate::structures::structures::{LightmappingPolicy, StructureBspModel};
use crate::structures::structures_halo2::{H2Probes, lightmap_bsp_read_halo2};
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, Keep, RuntimeTag, layer};

/// How a BSP is lit, by family.
#[derive(Debug, Clone, PartialEq)]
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

impl LightmapKind {
    /// The bitmaps a lightmap draws with, by slot; an empty reference keeps
    /// its slot. Halo CE and Halo 2: the group of pages (then Halo 2's true
    /// color twin); Halo 3 / ODST the lightprobe array (BC3, depth 8), then
    /// the dominant intensity array (depth 2); Reach the direction (DXN),
    /// then the intensity array (BC3, 3 layers); Halo 4 [`HALO4_TEXTURES`].
    fn bitmaps(&self) -> Vec<&TagReference> {
        match self {
            Self::Halo1Pages { bitmap } => vec![bitmap],
            Self::Halo2 { bitmaps, truecolor } => std::iter::once(bitmaps).chain(truecolor).collect(),
            Self::Halo3Sh { lightprobe, intensity, .. } => vec![lightprobe, intensity],
            Self::ReachDualVmf { a, b, .. } => vec![a, b],
            Self::Halo4Vmf { textures } => textures.iter().collect(),
        }
    }

    /// Whether a page is an image of the first bitmap (Halo CE, Halo 2) and
    /// not a layer of every bitmap.
    fn pages_are_images(&self) -> bool {
        match self {
            Self::Halo1Pages { .. } | Self::Halo2 { .. } => true,
            Self::Halo3Sh { .. } | Self::ReachDualVmf { .. } | Self::Halo4Vmf { .. } => false,
        }
    }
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

/// One BSP's lightmap: a runtime form of the tag that holds it.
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
    /// Lightmap texture coordinates an instance has for itself, two reals a
    /// vertex ([`VertexStream::LightmapUv`]): by instance in Reach and Halo 4,
    /// by the structure instance's `lightmap texcoord block index` in Halo 3
    /// and ODST. An empty range where a block has none.
    pub per_instance_uvs: Vec<VertexRange>,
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
    /// [`crate::structures::structures::remap_surfaces`].
    pub triangle_mapping: Vec<Vec<u32>>,
    /// Halo 2: `lightmap groups[0]/lighting environments` after their load
    /// step. [`Self::probes`] holds the same coefficients.
    pub halo2_probes: Arc<H2Probes>,
    /// Halo 4, H2A: flag 0x200, without which no cascade is drawn over this
    /// BSP (H4 `0x140C37660`).
    pub floating_shadows_enabled: bool,
    /// Halo 4, H2A: what the cascades draw. Read only when
    /// [`Self::floating_shadows_enabled`].
    pub shadow_mesh: Option<ShadowMesh>,
    pub headers: LightmapPagesAt,
}

/// The `Lbsp`'s own shadow geometry, positions only, drawn whole into every
/// sun cascade (H4 `0x140C37D90`).
#[derive(Clone, Debug)]
pub struct ShadowMesh {
    /// Three reals a vertex.
    pub vertices: VertexRange,
    pub indices: IndexRange,
    /// `[min, max]`; min > max when there is no vertex.
    pub bounds: [[f32; 3]; 2],
    /// `shadow geometry excluded instance indices`: instances that the merged
    /// mesh leaves out, drawn from their own meshes and materials in addition
    /// so that leaves are cut out (H4 `0x140C2FC30`).
    pub excluded_instances: Arc<[u32]>,
}

/// The bitmaps of the pages, their headers read once with the lightmap.
#[derive(Clone, Debug)]
pub struct LightmapPagesAt {
    /// By slot of the lightmap's kind: one group of pages in Halo CE and
    /// Halo 2, the lightprobe and the intensity array in Halo 3, ODST and
    /// Reach, [`HALO4_TEXTURES`] in Halo 4. `None`: no reference.
    pub bitmaps: Vec<Option<TagKey>>,
    /// `[width, height, layers]`. Halo CE and Halo 2: of each page, which is
    /// an image of the one bitmap. Elsewhere: of each slot, whose layers the
    /// pages are.
    pub sizes: Vec<Option<[u32; 3]>>,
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

/// A cluster's or instance's lightmap record.
#[derive(Debug, Clone, Default, PartialEq)]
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
    /// Halo 2 bucket raw vertices: color RGB, incident direction xyz, six
    /// floats a vertex as their `f32` bits split low word first.
    Halo2Bucket,
}

/// A per-vertex lighting block, raw.
#[derive(Debug, Clone)]
pub struct PerVertexBlock {
    /// Little-endian 16-bit words, `stride` a vertex.
    pub halves: GeometryBuffer,
    /// Words a vertex.
    pub stride: u16,
    pub encoding: PerVertexEncoding,
    /// `light probe vertex buffer index` (Halo 3) or the run-time record's;
    /// placeholders in loose tags.
    pub vertex_buffer_index: i32,
    /// Reach `vertex buffer hdr scale`.
    pub hdr_scale: f32,
    /// Halo 2 bucket flags: incident direction, color.
    pub has_incident_direction: bool,
    pub has_color: bool,
}

impl Default for PerVertexBlock {
    fn default() -> Self {
        Self {
            halves: GeometryBuffer::new(Vec::new()),
            stride: 0,
            encoding: PerVertexEncoding::default(),
            vertex_buffer_index: 0,
            hdr_scale: 0.0,
            has_incident_direction: false,
            has_color: false,
        }
    }
}

impl PartialEq for PerVertexBlock {
    fn eq(&self, other: &Self) -> bool {
        let Self { halves, stride, encoding, vertex_buffer_index, hdr_scale, has_incident_direction, has_color } = self;
        halves.bytes() == other.halves.bytes()
            && *stride == other.stride
            && *encoding == other.encoding
            && *vertex_buffer_index == other.vertex_buffer_index
            && *hdr_scale == other.hdr_scale
            && *has_incident_direction == other.has_incident_direction
            && *has_color == other.has_color
    }
}

impl PerVertexBlock {
    pub fn vertex_count(&self) -> usize {
        if self.stride == 0 { 0 } else { self.halves.bytes().len() / (2 * usize::from(self.stride)) }
    }

    /// The first `N` words of a vertex. `None` past the last vertex and for a
    /// block with fewer words a vertex.
    pub fn words<const N: usize>(&self, vertex: usize) -> Option<[u16; N]> {
        let stride = usize::from(self.stride);
        if N > stride {
            return None;
        }
        let start = vertex.checked_mul(2 * stride)?;
        let bytes = self.halves.bytes().get(start..start.checked_add(2 * N)?)?;
        let mut words = [0; N];
        for (word, stored) in words.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *word = u16::from_le_bytes(*stored);
        }
        Some(words)
    }
}

/// One air probe.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AirProbe {
    pub position: RealPoint3d,
    pub name: String,
    pub manual_bsp_flags: i16,
    pub probe: Option<StoredProbe>,
}

/// A probe stored for one placed object.
#[derive(Debug, Clone, Default, PartialEq)]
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
    /// Reach `uber light bsp index remapping`: a level that uses another
    /// level's lightmap has its lamps under other BSP numbers. For
    /// [`LightmapBsp`]s and their geometry, before anybody reads a light id.
    pub uber_light_bsps: Option<UberLightBsps>,
}

/// Each check of whether an `Lbsp` may stand in for its structure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LightmapValidity {
    pub checksum: bool,
    pub mesh_count: bool,
    /// Both per-pixel bitmaps set (Halo 3 / ODST / Reach), or the Halo 4
    /// per-pixel color or per-vertex bitmap.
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
    /// Valid as the per-pixel copy (Halo 3 / ODST set 0; the others have one
    /// set). Halo CE's lightmap is part of its BSP; Halo 2 compares the
    /// checksum alone (M `0x410320`) and needs the group of pages
    /// (`render_lightmaps_available` M `0x91F550`).
    pub fn per_pixel_valid(&self, game: GameId) -> bool {
        match game {
            GameId::HaloCe => self.bitmaps,
            GameId::Halo2 => self.checksum && self.bitmaps,
            GameId::Halo3 | GameId::Halo3Odst => self.checksum && self.mesh_count && self.bitmaps,
            GameId::HaloReach => self.checksum && self.mesh_count && (self.bitmaps || self.per_vertex),
            GameId::Halo4 | GameId::Halo2Amp => {
                !self.needs_prefab_merge
                    && self.checksum
                    && self.mesh_count
                    && self.instance_count
                    && self.compression_count
                    && self.material_count
                    && self.bitmaps
            }
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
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

/// Each validity check of `lightmap` against `structure`, as the game makes
/// them. Halo 4 and H2A: the structure with its prefabs merged.
pub fn lightmap_bsp_validity(structure: &StructureBspModel, lightmap: &LightmapBsp) -> LightmapValidity {
    let set = |reference: &TagReference| !reference.path.is_empty();
    let mut v = LightmapValidity {
        checksum: lightmap.import_checksum == structure.import_checksum,
        mesh_count: lightmap.mesh_count as usize == structure.meshes.len(),
        ..LightmapValidity::default()
    };
    match &lightmap.kind {
        LightmapKind::Halo1Pages { bitmap } => {
            v.checksum = true;
            v.bitmaps = set(bitmap);
        }
        LightmapKind::Halo2 { bitmaps, .. } => {
            // Water sections, behind the clusters' and definitions', are the
            // structure's alone.
            v.mesh_count = lightmap.mesh_count as usize == structure.clusters.len() + structure.definitions.len();
            v.bitmaps = set(bitmaps);
        }
        LightmapKind::Halo3Sh { lightprobe, intensity, .. } => {
            v.bitmaps = set(lightprobe) && set(intensity);
            // Set 1: at least one cluster whose mesh has parts, and every such
            // cluster has a per-vertex block (MCC `0x18024E94C`).
            let mut any = false;
            let mut all = true;
            for (ci, cluster) in structure.clusters.iter().enumerate() {
                let has_parts = cluster.mesh.and_then(|m| structure.meshes.get(usize::from(m))).is_some_and(|m| m.part_count > 0);
                if has_parts {
                    any = true;
                    all &= lightmap.clusters.get(ci).is_some_and(|r| r.pervertex_block.is_some());
                }
            }
            v.per_vertex = any && all;
        }
        LightmapKind::ReachDualVmf { a, b, .. } => {
            v.bitmaps = set(a) && set(b);
            v.per_vertex = !lightmap.per_vertex.is_empty();
            v.per_vertex_from_source_blocks = v.per_vertex;
        }
        LightmapKind::Halo4Vmf { textures } => {
            let counts = lightmap.halo4_counts.unwrap_or_default();
            v.needs_prefab_merge = structure.external_reference_count > 0;
            v.mesh_count = i64::from(lightmap.mesh_count) == i64::from(counts.extra_mesh_count) + structure.meshes.len() as i64;
            v.instance_count = structure
                .instance_geometry_tag_instance_count
                .is_some_and(|n| n as usize == lightmap.instances.len() || (n == 0 && structure.instances.len() == lightmap.instances.len()));
            v.compression_count = lightmap.compression_info_count == structure.compression_info_count;
            v.material_count = usize::try_from(counts.material_count).is_ok_and(|n| n == structure.materials.len());
            v.bitmaps = [0, 6].into_iter().any(|slot| textures.get(slot).is_some_and(set));
        }
    }
    v
}

/// The three ways the third generation stores its lightmaps.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Halo3,
    Reach,
    Halo4,
}

impl Family {
    /// `None`: the game has no `Lbsp`.
    fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::Halo3 | GameId::Halo3Odst => Some(Self::Halo3),
            GameId::HaloReach => Some(Self::Reach),
            GameId::Halo4 | GameId::Halo2Amp => Some(Self::Halo4),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }
}

fn reference(owner: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    owner.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() })
}

fn block_len(owner: &TagStruct<'_>, path: &str) -> usize {
    owner.field_path(path).and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

// ------------------------------------------------------------- rows of blocks

/// The rows of one block, also of one that a skim passed over: those are
/// read here and dropped with this value.
struct Rows<'a> {
    block: TagBlock<'a>,
    plan: Arc<ReadPlan>,
    /// The rows, where the block came without them.
    bytes: Option<TagBytes>,
}

impl<'a> Rows<'a> {
    /// `None`: no such block. `tags` is `None` for a tag that was read whole.
    fn of<R: Reads>(owner: &TagStruct<'a>, name: &str, tags: Option<&Tags>) -> Result<Option<Self>, TagLoadError> {
        let Some(block) = owner.field(name).and_then(|f| f.as_block()) else { return Ok(None) };
        let bytes = match tags {
            Some(tags) if !block.is_read() => block.data_at().map(|at| tags.read_data(&at)).transpose()?,
            _ => None,
        };
        Ok(Some(Self { plan: block.plan::<R>(), block, bytes }))
    }

    fn len(&self) -> usize {
        self.block.len()
    }

    /// The first `N` fields of the reader. Made once a block: a column checks
    /// the block's shape.
    fn cells<const N: usize>(&self) -> [Cells<'_>; N] {
        std::array::from_fn(|field| {
            Cells(match &self.bytes {
                Some(bytes) => self.block.column_over(&self.plan, field, bytes),
                None => self.block.column(&self.plan, field),
            })
        })
    }
}

/// One field of every row. A field that the game's struct does not have reads
/// as 0, an index as none.
#[derive(Clone, Copy)]
struct Cells<'r>(Option<Column<'r>>);

impl Cells<'_> {
    fn int(self, row: usize) -> i64 {
        self.0.map_or(0, |c| c.int(row))
    }

    fn short(self, row: usize) -> i16 {
        self.int(row) as i16
    }

    fn index(self, row: usize) -> Option<u16> {
        self.0.and_then(|c| u16::try_from(c.int(row)).ok())
    }

    fn reals<const N: usize>(self, row: usize) -> [f32; N] {
        self.0.map_or([0.0; N], |c| c.reals(row))
    }

    /// An array of 16-bit terms, as the file has them.
    fn terms<const N: usize>(self, row: usize) -> [u16; N] {
        let mut out = [0; N];
        let bytes = self.0.map(|c| c.bytes(row)).unwrap_or_default();
        for (term, stored) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *term = u16::from_le_bytes(*stored);
        }
        out
    }
}

// ------------------------------------------------------------------- probes

/// The object types an object id can name, in the order of
/// [`ProbeFields`]' own numbers.
const OBJECT_TYPES: &[&str] = &[
    "biped",
    "vehicle",
    "weapon",
    "equipment",
    "arg_device",
    "terminal",
    "projectile",
    "scenery",
    "machine",
    "control",
    "sound_scenery",
    "crate",
    "creature",
    "giant",
    "effect_scenery",
];

/// What the probe structs of all games hold between them: a cluster-less
/// probe, an air probe, a probe of a placed object and one of a machine's.
struct ProbeFields;
impl Reads for ProbeFields {
    const FIELDS: &'static [Want] = &[
        Want::new("dominant light direction i"),
        Want::new("dominant light direction j"),
        Want::new("dominant light direction k"),
        Want::new("dominant light intensity r"),
        Want::new("dominant light intensity g"),
        Want::new("dominant light intensity b"),
        Want::new("red lightprobe terms"),
        Want::new("green lightprobe terms"),
        Want::new("blue lightprobe terms"),
        Want::new("vmf terms"),
        Want::new("analytical light index"),
        Want::new("sh terms/red sh terms"),
        Want::new("sh terms/green sh terms"),
        Want::new("sh terms/blue sh terms"),
        Want::new("sh terms/analytical visibility"),
        Want::new("position"),
        Want::new("object id/unique id"),
        Want::new("object id/origin bsp index"),
        Want::options("object id/type", OBJECT_TYPES),
    ];
}

/// [`ProbeFields`] of one block's rows.
struct Probes<'r> {
    family: Family,
    direction: [Cells<'r>; 3],
    intensity: [Cells<'r>; 3],
    lightprobe: [Cells<'r>; 3],
    vmf: Cells<'r>,
    analytical_light: Cells<'r>,
    sh: [Cells<'r>; 3],
    analytical_visibility: Cells<'r>,
    position: Cells<'r>,
    unique_id: Cells<'r>,
    origin_bsp: Cells<'r>,
    object_type: Cells<'r>,
}

impl<'r> Probes<'r> {
    fn of(rows: &'r Rows<'_>, family: Family) -> Self {
        let [i, j, k, r, g, b, red, green, blue, vmf, light, sh_red, sh_green, sh_blue, visibility, position, id, origin, kind] = rows.cells();
        Self {
            family,
            direction: [i, j, k],
            intensity: [r, g, b],
            lightprobe: [red, green, blue],
            vmf,
            analytical_light: light,
            sh: [sh_red, sh_green, sh_blue],
            analytical_visibility: visibility,
            position,
            unique_id: id,
            origin_bsp: origin,
            object_type: kind,
        }
    }

    /// A probe as its family stores it.
    fn probe(&self, row: usize) -> StoredProbe {
        let analytical_light_index = self.analytical_light.int(row) as i32;
        match self.family {
            Family::Halo3 => StoredProbe::Halo3(HalfSh9Probe {
                dominant_direction: self.direction.map(|c| c.short(row) as u16),
                dominant_intensity: self.intensity.map(|c| c.short(row) as u16),
                sh: self.lightprobe.map(|c| c.terms(row)),
            }),
            Family::Reach => StoredProbe::Reach(DualVmfProbe { vmf: self.vmf.terms(row), analytical_light_index }),
            Family::Halo4 => StoredProbe::Halo4(Halo4Probe {
                vmf: self.vmf.terms(row),
                analytical_light_index,
                sh: self.sh.map(|c| c.terms(row)),
                analytical_visibility: self.analytical_visibility.short(row) as u16,
            }),
        }
    }

    /// The object a probe is for, without its probes.
    fn object(&self, row: usize) -> ObjectProbe {
        ObjectProbe {
            unique_id: self.unique_id.int(row) as i32,
            origin_bsp: self.origin_bsp.index(row),
            object_type: self.object_type.index(row).and_then(|t| OBJECT_TYPES.get(usize::from(t))).map(|t| (*t).to_owned()),
            ..ObjectProbe::default()
        }
    }
}

/// The single probes of an `Lbsp`.
fn read_probes(root: &TagStruct<'_>, family: Family, tags: Option<&Tags>) -> Result<Vec<StoredProbe>, TagLoadError> {
    let Some(rows) = Rows::of::<ProbeFields>(root, "probes", tags)? else { return Ok(Vec::new()) };
    let probes = Probes::of(&rows, family);
    Ok((0..rows.len()).map(|row| probes.probe(row)).collect())
}

/// The air, scenery and machine probes of an `sLdT` or `Lbsp`.
type ObjectProbes = (Vec<AirProbe>, Vec<ObjectProbe>, Vec<ObjectProbe>);

fn read_object_probes(root: &TagStruct<'_>, family: Family, tags: Option<&Tags>) -> Result<ObjectProbes, TagLoadError> {
    let mut airprobes = Vec::new();
    if let Some(rows) = Rows::of::<ProbeFields>(root, "airprobes", tags)? {
        let probes = Probes::of(&rows, family);
        airprobes.extend(rows.block.iter().enumerate().map(|(row, probe)| AirProbe {
            position: probe.read_point3d("airprobe position"),
            name: probe.string_id("airprobe name").to_owned(),
            manual_bsp_flags: probe.int("manual bsp flags") as i16,
            probe: Some(probes.probe(row)),
        }));
    }
    let mut scenery_probes = Vec::new();
    if let Some(rows) = Rows::of::<ProbeFields>(root, "scenery probes", tags)? {
        let probes = Probes::of(&rows, family);
        scenery_probes.extend((0..rows.len()).map(|row| ObjectProbe { probe: Some(probes.probe(row)), ..probes.object(row) }));
    }
    let mut machine_probes = Vec::new();
    if let Some(rows) = Rows::of::<ProbeFields>(root, "device machine probes", tags)? {
        let objects = Probes::of(&rows, family);
        for (row, machine) in rows.block.iter().enumerate() {
            let mut positioned = Vec::new();
            if let Some(rows) = Rows::of::<ProbeFields>(&machine, "probes", tags)? {
                let probes = Probes::of(&rows, family);
                positioned.extend((0..rows.len()).map(|row| {
                    let [x, y, z] = probes.position.reals(row);
                    (RealPoint3d { x, y, z }, probes.probe(row))
                }));
            }
            machine_probes.push(ObjectProbe {
                bounds: Some(["x0", "x1", "y0", "y1", "z0", "z1"].map(|name| machine.real(name))),
                positioned,
                ..objects.object(row)
            });
        }
    }
    Ok((airprobes, scenery_probes, machine_probes))
}

/// A scenario lightmap tag's references and probes.
pub fn scenario_lightmap_read(sldt: &TagFile, game: GameId) -> ScenarioLightmapInfo {
    let root = sldt.root();
    let refs = |block: &str| -> Vec<Option<TagReference>> {
        root.elements(block).iter().map(|e| reference(e, "lightmap bsp data reference")).collect()
    };
    let family = Family::of(game);
    let per_pixel = match family {
        Some(Family::Halo3) => refs("per-pxiel lightmap BSPs"),
        Some(Family::Reach | Family::Halo4) | None => refs("lightmap BSP references"),
    };
    // A tag that is read whole has nothing left to load, so nothing can fail.
    let (airprobes, scenery_probes, machine_probes) =
        family.and_then(|family| read_object_probes(&root, family, None).ok()).unwrap_or_default();
    ScenarioLightmapInfo {
        per_pixel,
        per_vertex: refs("per-vertex lightmap BSPs"),
        airprobes,
        scenery_probes,
        machine_probes,
        inline_lightmap_count: block_len(&root, "lightmap BSP's"),
        uber_light_bsps: UberLightBsps::read(&root),
    }
}

// ------------------------------------------------------- light of the vertices

/// Halves a Halo 3 / ODST per-vertex probe: dominant intensity RGB and four
/// SH terms × RGB (1-h3 §3.4).
pub const HALO3_PER_VERTEX_HALVES: usize = 15;
/// Shorts a Reach converted per-vertex probe (1-reach §3.4).
pub const REACH_CONVERTED_SHORTS: usize = 9;
/// Words of Reach's unconverted per-vertex probe: 27 SH halves, the
/// analytical visibility, the analytical light index.
const REACH_FULL_WORDS: usize = 30;

/// Halo 3's `lightprobe data`.
struct Halo3VertexFields;
impl Reads for Halo3VertexFields {
    const FIELDS: &'static [Want] = &[
        Want::new("dominant light intensity r"),
        Want::new("dominant light intensity g"),
        Want::new("dominant light intensity b"),
        Want::new("red lightprobe terms"),
        Want::new("green lightprobe terms"),
        Want::new("blue lightprobe terms"),
    ];
}

/// Reach's `converted lightprobe`.
struct ReachVertexFields;
impl Reads for ReachVertexFields {
    const FIELDS: &'static [Want] = &[Want::new("vmf terms")];
}

/// Reach's `full lightprobe data`.
struct ReachFullVertexFields;
impl Reads for ReachFullVertexFields {
    const FIELDS: &'static [Want] = &[
        Want::new("red lightprobe terms"),
        Want::new("green lightprobe terms"),
        Want::new("blue lightprobe terms"),
        Want::new("analytical visibility data"),
        Want::new("analytical light index"),
    ];
}

/// Words written as a [`PerVertexBlock`] keeps them.
struct Words(Vec<u8>);

impl Words {
    fn push(&mut self, words: &[u16]) {
        for word in words {
            self.0.extend_from_slice(&word.to_le_bytes());
        }
    }
}

/// The vertex light of one row of `bsp per-vertex data`: its words, the words
/// a vertex and what they are.
fn read_vertex_light(row: &TagStruct<'_>, family: Family, tags: &Tags) -> Result<(Vec<u8>, usize, PerVertexEncoding), TagLoadError> {
    let mut words = Words(Vec::new());
    match family {
        Family::Halo3 => {
            if let Some(rows) = Rows::of::<Halo3VertexFields>(row, "lightprobe data", Some(tags))? {
                words.0.reserve_exact(rows.len() * HALO3_PER_VERTEX_HALVES * 2);
                let [r, g, b, terms @ ..]: [Cells<'_>; 6] = rows.cells();
                for v in 0..rows.len() {
                    words.push(&[r, g, b].map(|c| c.short(v) as u16));
                    for channel in terms {
                        words.push(&channel.terms::<4>(v));
                    }
                }
            }
            Ok((words.0, HALO3_PER_VERTEX_HALVES, PerVertexEncoding::Halo3Halves))
        }
        // Halo 4 keeps the light of its vertices in textures.
        Family::Reach | Family::Halo4 => {
            if let Some(rows) = Rows::of::<ReachVertexFields>(row, "converted lightprobe", Some(tags))?.filter(|rows| rows.len() > 0) {
                words.0.reserve_exact(rows.len() * REACH_CONVERTED_SHORTS * 2);
                let [terms] = rows.cells();
                for v in 0..rows.len() {
                    words.push(&terms.terms::<REACH_CONVERTED_SHORTS>(v));
                }
                return Ok((words.0, REACH_CONVERTED_SHORTS, PerVertexEncoding::ReachConverted));
            }
            if let Some(rows) = Rows::of::<ReachFullVertexFields>(row, "full lightprobe data", Some(tags))? {
                words.0.reserve_exact(rows.len() * REACH_FULL_WORDS * 2);
                let [red, green, blue, visibility, light] = rows.cells();
                for v in 0..rows.len() {
                    for channel in [red, green, blue] {
                        words.push(&channel.terms::<9>(v));
                    }
                    words.push(&[visibility.short(v) as u16]);
                    words.0.extend_from_slice(&(light.int(v) as i32).to_le_bytes());
                }
            }
            Ok((words.0, REACH_FULL_WORDS, PerVertexEncoding::ReachFull))
        }
    }
}

fn read_per_vertex_blocks(root: &TagStruct<'_>, family: Family, tags: &Tags) -> Result<Vec<PerVertexBlock>, TagLoadError> {
    let Some(block) = root.field("bsp per-vertex data").and_then(|f| f.as_block()) else { return Ok(Vec::new()) };
    block
        .iter()
        .map(|row| {
            let (words, stride, encoding) = read_vertex_light(&row, family, tags)?;
            Ok(PerVertexBlock {
                halves: GeometryBuffer::new(words),
                stride: stride as u16,
                encoding,
                vertex_buffer_index: row.int_or("light probe vertex buffer index", -1) as i32,
                hdr_scale: row.real("vertex buffer hdr scale"),
                has_incident_direction: false,
                has_color: false,
            })
        })
        .collect()
}

/// An instance's own lightmap coordinates, Halo 3 to Reach.
struct RawCoordinates;
impl Reads for RawCoordinates {
    const FIELDS: &'static [Want] = &[Want::new("lightmap texcoord")];
}

/// The same in Halo 4, which leaves the raw block empty.
struct ConciseCoordinates;
impl Reads for ConciseCoordinates {
    const FIELDS: &'static [Want] = &[Want::new("texcoord")];
}

/// `per_instance_lightmap_texcoords`, in pages of whole instance rows.
fn read_instance_coordinates(root: &TagStruct<'_>, tags: &Tags) -> Result<Vec<VertexRange>, TagLoadError> {
    let Some(block) = root.field_path("imported geometry/per_instance_lightmap_texcoords").and_then(|f| f.as_block()) else {
        return Ok(Vec::new());
    };
    let mut pages = InstanceUvPages { ranges: Vec::with_capacity(block.len()), ..InstanceUvPages::default() };
    for row in block.iter() {
        let mut rows = Rows::of::<RawCoordinates>(&row, "texture coordinates", Some(tags))?.filter(|rows| rows.len() > 0);
        if rows.is_none() {
            rows = Rows::of::<ConciseCoordinates>(&row, "texture coordinates (concise)", Some(tags))?;
        }
        if let Some(rows) = &rows {
            let [coordinates] = rows.cells();
            pages.push((0..rows.len()).map(|vertex| coordinates.reals::<2>(vertex)));
        } else {
            pages.push(std::iter::empty());
        }
    }
    Ok(pages.finish())
}

#[derive(Default)]
struct InstanceUvPages {
    bytes: Vec<u8>,
    ends: Vec<u32>,
    ranges: Vec<VertexRange>,
}

impl InstanceUvPages {
    const PAGE_BYTES: usize = 512 * 1024;

    fn push(&mut self, coordinates: impl ExactSizeIterator<Item = [f32; 2]>) {
        let len = coordinates.len() * size_of::<[f32; 2]>();
        // A single oversized row needs its own page. Empty rows still occupy
        // their original instance slots at the current end of the page.
        if len != 0 && !self.bytes.is_empty() && len > Self::PAGE_BYTES.saturating_sub(self.bytes.len()) {
            self.flush();
        }
        self.bytes.reserve(len);
        for coordinate in coordinates {
            for component in coordinate {
                self.bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        self.ends.push(self.bytes.len() as u32);
    }

    fn flush(&mut self) {
        self.bytes.shrink_to_fit();
        let buffer = GeometryBuffer::new(std::mem::take(&mut self.bytes));
        let mut offset = 0;
        for end in self.ends.drain(..) {
            self.ranges.push(VertexRange { buffer: buffer.clone(), offset, len: end - offset });
            offset = end;
        }
    }

    fn finish(mut self) -> Vec<VertexRange> {
        if !self.ends.is_empty() {
            self.flush();
        }
        self.ranges
    }
}

/// A block of single numbers.
struct Word;
impl Reads for Word {
    const FIELDS: &'static [Want] = &[Want::new("word")];
}

struct InstanceIndex;
impl Reads for InstanceIndex {
    const FIELDS: &'static [Want] = &[Want::new("Indices")];
}

fn read_numbers<R: Reads>(owner: &TagStruct<'_>, block: &str, tags: &Tags) -> Result<Vec<u32>, TagLoadError> {
    let Some(rows) = Rows::of::<R>(owner, block, Some(tags))? else { return Ok(Vec::new()) };
    let [numbers] = rows.cells();
    Ok((0..rows.len()).map(|row| numbers.int(row) as u32).collect())
}

/// `per mesh triangle mapping[m].mesh[t]`: mesh `m`'s structure triangle
/// `t` as the imported geometry's triangle.
fn read_triangle_mapping(root: &TagStruct<'_>, tags: &Tags) -> Result<Vec<Vec<u32>>, TagLoadError> {
    root.elements("per mesh triangle mapping").iter().map(|mesh| read_numbers::<Word>(mesh, "mesh", tags)).collect()
}

/// `shadow geometry`, its meshes one behind the other.
fn read_shadow_mesh(root: &TagStruct<'_>, game: GameId, cx: &BuildContext<'_>) -> Result<Option<ShadowMesh>, TagLoadError> {
    let tags: &Tags = cx;
    let excluded_instances: Arc<[u32]> = read_numbers::<InstanceIndex>(root, "shadow geometry excluded instance indices", tags)?.into();
    let params = GeometryParams::level();
    let payload = |at: &TagDataAt| tags.read_data(at);
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
    if let Some(reader) = gen3_mesh_reader(*root, "shadow geometry", game, &params, &payload) {
        let geometry = build_render_geometry(&*reader, &params, cx.threads(), &|note| tags.note(note))?;
        for piece in geometry.meshes.iter().flat_map(|mesh| mesh.pieces.iter()) {
            let first = (positions.len() / 12) as u32;
            let view = piece.view();
            for vertex in 0..view.vertex_count() {
                let position = view.position(vertex);
                for (axis, value) in position.into_iter().enumerate() {
                    bounds[0][axis] = bounds[0][axis].min(value);
                    bounds[1][axis] = bounds[1][axis].max(value);
                    positions.extend_from_slice(&value.to_le_bytes());
                }
            }
            indices.extend(piece.indices.iter().map(|index| first + index));
        }
    }
    if indices.is_empty() && excluded_instances.is_empty() {
        return Ok(None);
    }
    Ok(Some(ShadowMesh { vertices: positions.into(), indices: indices.into(), bounds, excluded_instances }))
}

// ------------------------------------------------------------------- the form

/// Halo 4's counts at +296, +300, +304, read through the names the
/// definitions put there (1-h4 §3.1: `Parameterization Method Checksum` is
/// the engine's material count, `New AO checksum` its extra mesh count, and
/// `Material Count` holds the width and height shorts).
fn halo4_counts(root: &TagStruct<'_>) -> Halo4LightmapCounts {
    let size = root.int("Material Count") as u32;
    Halo4LightmapCounts {
        material_count: root.int("Parameterization Method Checksum") as i32,
        extra_mesh_count: root.int("New AO checksum") as i32,
        width: (size & 0xFFFF) as u16 as i16,
        height: (size >> 16) as u16 as i16,
    }
}

struct ClusterFields;
impl Reads for ClusterFields {
    const FIELDS: &'static [Want] = &[
        Want::new("lightprobe texture array index"),
        Want::new("pervertex block index"),
        Want::new("pervertex block offset"),
    ];
}

struct InstanceFields;
impl Reads for InstanceFields {
    const FIELDS: &'static [Want] = &[
        Want::new("lightprobe texture array index"),
        Want::new("pervertex block index"),
        Want::new("probe block index"),
        Want::new("analytical light index"),
        Want::new("per-vertex lightprobe texture offset"),
    ];
}

/// `flags`: `Floating shadows enabled`.
const FLOATING_SHADOWS: i64 = 0x200;
/// `flags`: the surfaces of the structure already name the lightmap's
/// triangles.
const SURFACES_REMAPPED: i64 = 0x40;

/// A BSP's lightmap from its `Lbsp` tag.
fn read_lbsp(cx: &BuildContext<'_>, root: &TagStruct<'_>, family: Family, game: GameId) -> Result<LightmapBsp, TagLoadError> {
    let tags: &Tags = cx;
    let flags = root.int("flags");
    let r = |name: &str| reference(root, name).unwrap_or_default();
    let mut compression_scalars = Vec::new();
    let mut floating_shadow = None;
    let mut counts = None;
    let kind = match family {
        Family::Halo3 => {
            let vectors: Vec<RealVector3d> = root
                .field("compression vectors")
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
        Family::Reach => {
            let scale = root.real("perpixel compression scalar");
            compression_scalars.push(scale);
            LightmapKind::ReachDualVmf { a: r("light direction texture reference"), b: r("light intensity texture reference"), scale }
        }
        Family::Halo4 => {
            compression_scalars.extend(
                [
                    "perpixel compression scalar direct",
                    "perpixel compression scalar indirect new",
                    "pervertex compression scalar direct",
                    "pervertex compression scalar indirect",
                ]
                .map(|name| root.real(name)),
            );
            floating_shadow = Some((root.read_vec3("floating shadow light direction"), root.read_vec3("floating shadow light intensity")));
            counts = Some(halo4_counts(root));
            LightmapKind::Halo4Vmf { textures: HALO4_TEXTURES.iter().map(|n| r(n)).collect() }
        }
    };

    let per_vertex = read_per_vertex_blocks(root, family, tags)?;
    let per_instance_uvs = read_instance_coordinates(root, tags)?;
    let lit_block = |block: Option<u16>| block.and_then(|b| per_vertex.get(usize::from(b)));

    let mut clusters = Vec::new();
    if let Some(rows) = Rows::of::<ClusterFields>(root, "clusters", Some(tags))? {
        let [layer, block, offset] = rows.cells();
        clusters.extend((0..rows.len()).map(|c| {
            let pervertex_block = block.index(c);
            let kind = match family {
                // MCC-only branch: a per-vertex block whose buffer exists
                // (loose tags: whose block holds data) draws static_per_vertex.
                Family::Halo3 => match lit_block(pervertex_block) {
                    Some(block) if block.vertex_buffer_index >= 0 && block.vertex_count() > 0 => LightmapRecordKind::PerVertex,
                    _ => LightmapRecordKind::PerPixel,
                },
                // Reach / Halo 4 clusters choose per part (`per vertex
                // lightmap part`); per pixel is the default.
                Family::Reach | Family::Halo4 => LightmapRecordKind::PerPixel,
            };
            LightmapRecord {
                kind,
                lightprobe_texture_array_index: layer.short(c),
                pervertex_block,
                pervertex_offset: offset.int(c) as i32,
                ..LightmapRecord::default()
            }
        }));
    }

    let stored_probes = read_probes(root, family, Some(tags))?;
    let probes = stored_probes.iter().map(|p| p.sh9().unwrap_or_default()).collect();

    let mut instances = Vec::new();
    if let Some(rows) = Rows::of::<InstanceFields>(root, "instances", Some(tags))? {
        let [layer, block, probe, light, offset] = rows.cells();
        instances.extend((0..rows.len()).map(|i| {
            let pervertex_raw = block.short(i);
            let pervertex_block = block.index(i);
            let probe_block = probe.index(i).filter(|&p| usize::from(p) < stored_probes.len());
            let has_uvs = per_instance_uvs.get(i).is_some_and(|uvs| !uvs.is_empty());
            let kind = match family {
                Family::Halo3 => match lit_block(pervertex_block) {
                    Some(block) if block.vertex_buffer_index >= 0 && block.vertex_count() > 0 => LightmapRecordKind::PerVertex,
                    Some(block) if block.vertex_buffer_index >= 0 => LightmapRecordKind::DefaultSky,
                    Some(_) => LightmapRecordKind::PerPixel,
                    None if probe_block.is_some() => LightmapRecordKind::Probe,
                    // Provisional: the structure's texcoord block decides.
                    None => LightmapRecordKind::PerPixel,
                },
                Family::Reach => {
                    if lit_block(pervertex_block).is_some_and(|b| b.vertex_count() > 0) {
                        LightmapRecordKind::PerVertex
                    } else if probe_block.is_some() {
                        LightmapRecordKind::Probe
                    } else if has_uvs {
                        LightmapRecordKind::PerPixel
                    } else {
                        LightmapRecordKind::DefaultSky
                    }
                }
                Family::Halo4 => {
                    if pervertex_raw == 0 {
                        LightmapRecordKind::PerVertex
                    } else if probe_block.is_some() {
                        match (pervertex_raw, layer.short(i)) {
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
                lightprobe_texture_array_index: layer.short(i),
                pervertex_block,
                pervertex_offset: offset.int(i) as i32,
                probe_block,
                analytical_light_index: light.int(i) as i32,
                ..LightmapRecord::default()
            }
        }));
    }

    let (airprobes, scenery_probes, machine_probes) = read_object_probes(root, family, Some(tags))?;
    let triangle_mapping = match family {
        Family::Reach | Family::Halo4 if flags & SURFACES_REMAPPED == 0 => read_triangle_mapping(root, tags)?,
        Family::Halo3 | Family::Reach | Family::Halo4 => Vec::new(),
    };
    let floating_shadows_enabled = family == Family::Halo4 && flags & FLOATING_SHADOWS != 0;
    let shadow_mesh = if floating_shadows_enabled { read_shadow_mesh(root, game, cx)? } else { None };

    Ok(LightmapBsp {
        headers: LightmapPagesAt::read(tags, &kind),
        kind,
        clusters,
        instances,
        per_vertex,
        probes,
        airprobes,
        scenery_probes,
        machine_probes,
        per_instance_uvs,
        bsp_reference_index: root.int_or("bsp reference index", -1) as i16,
        import_checksum: root
            .read_int_any("structure BSP import checksum")
            .or_else(|| root.read_int_any("Checksum from Structure BSP"))
            .unwrap_or(0) as u32,
        mesh_count: block_len(root, "imported geometry/meshes") as u32,
        stored_probes,
        flags: root.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, name)| name).collect(),
        compression_scalars,
        floating_shadow,
        halo4_counts: counts,
        compression_info_count: block_len(root, "imported geometry/compression info") as u32,
        material_bitmaps: Vec::new(),
        triangle_mapping,
        halo2_probes: Arc::default(),
        floating_shadows_enabled,
        shadow_mesh,
    })
}

/// The lightmap in a Halo CE structure BSP: `lightmap bitmaps`, and for each
/// material of `lightmaps[i]` that entry's page.
fn read_halo1(tags: &Tags, root: &TagStruct<'_>) -> LightmapBsp {
    let bitmap = reference(root, "lightmap bitmaps");
    let lit = bitmap.is_some();
    let kind = LightmapKind::Halo1Pages { bitmap: bitmap.unwrap_or_default() };
    let cluster_count = block_len(root, "clusters");
    let material_bitmaps = root
        .elements("lightmaps")
        .iter()
        .flat_map(|lightmap| {
            let page = if lit { lightmap.int_or("bitmap", -1) as i16 } else { -1 };
            std::iter::repeat_n(page, block_len(lightmap, "materials"))
        })
        .collect();
    let record = LightmapRecord { kind: if lit { LightmapRecordKind::PerPixel } else { LightmapRecordKind::DefaultSky }, ..LightmapRecord::default() };
    LightmapBsp {
        headers: LightmapPagesAt::read(tags, &kind),
        kind,
        clusters: vec![record; cluster_count],
        instances: Vec::new(),
        per_vertex: Vec::new(),
        probes: Vec::new(),
        airprobes: Vec::new(),
        scenery_probes: Vec::new(),
        machine_probes: Vec::new(),
        per_instance_uvs: Vec::new(),
        bsp_reference_index: -1,
        import_checksum: 0,
        mesh_count: cluster_count as u32,
        stored_probes: Vec::new(),
        flags: Vec::new(),
        compression_scalars: Vec::new(),
        floating_shadow: None,
        halo4_counts: None,
        compression_info_count: 0,
        material_bitmaps,
        triangle_mapping: Vec::new(),
        halo2_probes: Arc::default(),
        floating_shadows_enabled: false,
        shadow_mesh: None,
    }
}

impl LightmapPagesAt {
    /// A bitmap that cannot be read has no sizes, and a note.
    fn read(tags: &Tags, kind: &LightmapKind) -> Self {
        let bitmaps: Vec<Option<TagKey>> = kind.bitmaps().into_iter().map(|r| tags.key(r).ok()).collect();
        let header = |key: &Option<TagKey>| key.as_ref().and_then(|key| tags.noted(tags.runtime::<BitmapHeader>(key, &())));
        let size = |header: &BitmapHeader, number: u32| {
            header.levels(number).first().map(|level| [level.width, level.height, level.layers.max(level.depth)])
        };
        let sizes = if kind.pages_are_images() {
            bitmaps
                .first()
                .and_then(header)
                .map(|header| (0..header.images.len() as u32).map(|image| size(&header, image)).collect())
                .unwrap_or_default()
        } else {
            bitmaps.iter().map(|key| header(key).and_then(|header| size(&header, 0))).collect()
        };
        Self { bitmaps, sizes }
    }
}

fn same_bytes(a: &[VertexRange], b: &[VertexRange]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.bytes() == b.bytes())
}

fn same_shadow_mesh(a: Option<&ShadowMesh>, b: Option<&ShadowMesh>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => {
            a.vertices.bytes() == b.vertices.bytes()
                && a.indices.iter().eq(b.indices.iter())
                && a.bounds == b.bounds
                && a.excluded_instances == b.excluded_instances
        }
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    }
}

impl RuntimeTag for LightmapBsp {
    type Params = ();
    const LAYER: u8 = layer::GEOMETRY;
    const KEEP: Keep = Keep::WhileHeld;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let unusable = || TagLoadError::NotUsable { file: format!("{:?}", cx.key()), why: "this game has no lightmap we read".into() };
        let game = cx.game().ok_or_else(unusable)?;
        let lightmap = match game {
            GameId::HaloCe => read_halo1(cx, &cx.own_raw()?.root()),
            GameId::Halo2 => {
                let lightmap = lightmap_bsp_read_halo2(&cx.own_raw()?.root());
                LightmapBsp { headers: LightmapPagesAt::read(cx, &lightmap.kind), ..lightmap }
            }
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => {
                let family = Family::of(game).ok_or_else(unusable)?;
                read_lbsp(cx, &cx.own_skim()?.root(), family, game)?
            }
        };
        // The sizes of the pages swallow a cancelled question.
        if cx.is_cancelled() { Err(TagLoadError::Cancelled) } else { Ok(lightmap) }
    }

    fn heap_bytes(&self) -> usize {
        let object = |p: &ObjectProbe| size_of_val(&*p.positioned) + p.bucket.as_ref().map_or(0, |(_, sections)| size_of_val(&**sections));
        size_of_val(&*self.clusters)
            + size_of_val(&*self.instances)
            + self.per_vertex.iter().map(|b| size_of_val(b) + b.halves.bytes().len()).sum::<usize>()
            + size_of_val(&*self.probes)
            + size_of_val(&*self.stored_probes)
            + size_of_val(&*self.airprobes)
            + size_of_val(&*self.scenery_probes)
            + size_of_val(&*self.machine_probes)
            + self.scenery_probes.iter().chain(&self.machine_probes).map(object).sum::<usize>()
            + self.per_instance_uvs.iter().map(|uvs| size_of_val(uvs) + uvs.len as usize).sum::<usize>()
            + size_of_val(&*self.material_bitmaps)
            + self.triangle_mapping.iter().map(|m| size_of_val(m) + size_of_val(&**m)).sum::<usize>()
            + size_of_val(&*self.halo2_probes.probes)
            + self.shadow_mesh.as_ref().map_or(0, |s| s.vertices.len as usize + s.indices.buffer.bytes().len() + size_of_val(&*s.excluded_instances))
    }

    /// By content, the bytes of the buffers too: a lightmap saved again with
    /// the same light keeps its GPU buffers.
    fn same(&self, old: &Self) -> bool {
        let Self {
            kind,
            clusters,
            instances,
            per_vertex,
            probes,
            airprobes,
            scenery_probes,
            machine_probes,
            per_instance_uvs,
            bsp_reference_index,
            import_checksum,
            mesh_count,
            stored_probes,
            flags,
            compression_scalars,
            floating_shadow,
            halo4_counts,
            compression_info_count,
            material_bitmaps,
            triangle_mapping,
            halo2_probes,
            floating_shadows_enabled,
            shadow_mesh,
            headers,
        } = self;
        *per_vertex == old.per_vertex
            && same_bytes(per_instance_uvs, &old.per_instance_uvs)
            && same_shadow_mesh(shadow_mesh.as_ref(), old.shadow_mesh.as_ref())
            && *kind == old.kind
            && *clusters == old.clusters
            && *instances == old.instances
            && *probes == old.probes
            && *airprobes == old.airprobes
            && *scenery_probes == old.scenery_probes
            && *machine_probes == old.machine_probes
            && *bsp_reference_index == old.bsp_reference_index
            && *import_checksum == old.import_checksum
            && *mesh_count == old.mesh_count
            && *stored_probes == old.stored_probes
            && *flags == old.flags
            && *compression_scalars == old.compression_scalars
            && *floating_shadow == old.floating_shadow
            && *halo4_counts == old.halo4_counts
            && *compression_info_count == old.compression_info_count
            && *material_bitmaps == old.material_bitmaps
            && *triangle_mapping == old.triangle_mapping
            && *halo2_probes == old.halo2_probes
            && *floating_shadows_enabled == old.floating_shadows_enabled
            && headers.bitmaps == old.headers.bitmaps
            && headers.sizes == old.headers.sizes
    }
}

/// Whether a material is a `shader_foliage` (render method group `rmfl`):
/// never lightmapped on a cluster.
fn is_foliage(material: Option<&TagReference>) -> bool {
    material.is_some_and(|m| m.group == Some(u32::from_be_bytes(*b"rmfl")))
}

/// How a cluster part is lit: Halo 3 / ODST by the cluster's record (MCC
/// `0x180280718`), Reach and Halo 4 by the part's `per vertex lightmap part`
/// flag; a foliage material or a BSP without a lightmap takes default
/// lighting. Halo 2 parts take their cluster record's kind, Halo CE's their
/// material's page.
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
        GameId::Halo3 | GameId::Halo3Odst => {
            if is_foliage(material) {
                LightmapRecordKind::DefaultSky
            } else {
                lightmap.clusters.get(cluster).map_or(LightmapRecordKind::PerPixel, |r| r.kind)
            }
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            if is_foliage(material) {
                LightmapRecordKind::DefaultSky
            } else if part.flags.per_vertex_lightmap_part {
                LightmapRecordKind::PerVertex
            } else {
                LightmapRecordKind::PerPixel
            }
        }
    }
}

/// The lightmap coordinates Halo 3 / ODST's structure gives an instance: its
/// `lightmap texcoord block index` picks them.
fn halo3_instance_coordinates<'a>(sbsp: &StructureBspModel, lightmap: &'a LightmapBsp, instance: usize) -> Option<&'a VertexRange> {
    let block = sbsp.instances.get(instance)?.lightmap_texcoord_block?;
    lightmap.per_instance_uvs.get(usize::from(block)).filter(|uvs| !uvs.is_empty())
}

/// How an instance is lit, with the structure's instance and mesh records
/// that Halo 3 / ODST's rule reads (MCC `0x18028048C`): a per-pixel instance
/// needs a `lightmap texcoord block index` with UVs, else default lighting;
/// a probed `single-probe` instance whose mesh has PRT data draws PRT.
pub fn instance_lighting(sbsp: &StructureBspModel, lightmap: Option<&LightmapBsp>, instance: usize) -> LightmapRecordKind {
    let Some(lightmap) = lightmap else { return LightmapRecordKind::DefaultSky };
    let halo3 = Family::of(sbsp.game) == Some(Family::Halo3);
    let Some(record) = lightmap.instances.get(instance) else {
        return if halo3 { LightmapRecordKind::DefaultSky } else { LightmapRecordKind::None };
    };
    match record.kind {
        LightmapRecordKind::PerPixel if halo3 && record.pervertex_block.is_none() => {
            match halo3_instance_coordinates(sbsp, lightmap, instance) {
                Some(_) => LightmapRecordKind::PerPixel,
                None => LightmapRecordKind::DefaultSky,
            }
        }
        LightmapRecordKind::Probe if halo3 => {
            let info = sbsp.instances.get(instance);
            let single_probe = info.is_some_and(|i| i.lightmapping_policy == LightmappingPolicy::SingleProbe);
            let prt = info
                .and_then(|i| i.definition)
                .and_then(|d| sbsp.definitions.get(usize::from(d)))
                .and_then(|d| d.mesh)
                .and_then(|m| sbsp.meshes.get(usize::from(m)))
                .is_some_and(|m| m.prt_vertex_type.is_some() && !m.has_vertex_color);
            if single_probe && prt { LightmapRecordKind::Prt } else { LightmapRecordKind::Probe }
        }
        kind => kind,
    }
}

// --------------------------------------------------------------- what is bound

/// Where the light of a cluster or an instance lies in the lightmap.
#[derive(Clone, Copy, Debug)]
pub enum BakedLight<'a> {
    /// Default lighting: the sky's, or none.
    None,
    PerPixel {
        /// An image of the group of pages in Halo CE and Halo 2, a layer of
        /// each bitmap elsewhere ([`LightmapPagesAt`]). `u16::MAX`: none, or
        /// in Halo CE, where each material of a cluster has its own, the page
        /// of [`LightmapBsp::material_bitmaps`].
        page: u16,
        /// The instance's own coordinates; `None`: the mesh's stream.
        uvs: Option<&'a VertexRange>,
    },
    /// `block` of [`LightmapBsp::per_vertex`], from vertex `offset` on. Halo 4
    /// has the light of its vertices in textures: `block` is then the mode
    /// (0 light, 1 light and occlusion) and `offset` a texel.
    PerVertex { block: u32, offset: u32 },
    /// Of [`LightmapBsp::stored_probes`].
    Probe { probe: u32 },
}

/// A cluster's light. In Reach and Halo 4 a part can still take the vertices'
/// ([`cluster_part_lighting`]), from its cluster's record.
pub fn cluster_light<'a>(lightmap: Option<&'a LightmapBsp>, cluster: u16) -> BakedLight<'a> {
    let Some(lightmap) = lightmap else { return BakedLight::None };
    match lightmap.clusters.get(usize::from(cluster)) {
        Some(record) => record_light(&lightmap.kind, record, None),
        None => BakedLight::None,
    }
}

/// An instance's light by its lightmap record alone. Halo 3 and ODST pick the
/// coordinates of a per-pixel instance in the structure:
/// [`structure_instance_light`] is the one that knows every game's rule.
pub fn instance_light<'a>(lightmap: Option<&'a LightmapBsp>, instance: u32) -> BakedLight<'a> {
    let Some(lightmap) = lightmap else { return BakedLight::None };
    let uvs = match lightmap.kind {
        LightmapKind::ReachDualVmf { .. } | LightmapKind::Halo4Vmf { .. } => {
            lightmap.per_instance_uvs.get(instance as usize).filter(|uvs| !uvs.is_empty())
        }
        LightmapKind::Halo1Pages { .. } | LightmapKind::Halo2 { .. } | LightmapKind::Halo3Sh { .. } => None,
    };
    match lightmap.instances.get(instance as usize) {
        Some(record) => record_light(&lightmap.kind, record, uvs),
        None => BakedLight::None,
    }
}

/// An instance's light as [`instance_lighting`] decides it, with the
/// coordinates Halo 3's and ODST's structure picks.
pub fn structure_instance_light<'a>(structure: &StructureBspModel, lightmap: Option<&'a LightmapBsp>, instance: u32) -> BakedLight<'a> {
    let light = instance_light(lightmap, instance);
    match (instance_lighting(structure, lightmap, instance as usize), light, lightmap) {
        (LightmapRecordKind::None | LightmapRecordKind::DefaultSky, _, _) => BakedLight::None,
        (_, BakedLight::PerPixel { page, uvs: None }, Some(lightmap)) if Family::of(structure.game) == Some(Family::Halo3) => {
            BakedLight::PerPixel { page, uvs: halo3_instance_coordinates(structure, lightmap, instance as usize) }
        }
        (_, light, _) => light,
    }
}

fn record_light<'a>(kind: &LightmapKind, record: &LightmapRecord, uvs: Option<&'a VertexRange>) -> BakedLight<'a> {
    match record.kind {
        LightmapRecordKind::None | LightmapRecordKind::DefaultSky => BakedLight::None,
        LightmapRecordKind::PerPixel => {
            let page = if kind.pages_are_images() { record.bitmap_index.unwrap_or(-1) } else { record.lightprobe_texture_array_index };
            // -1 is 65,535, as the games read it.
            BakedLight::PerPixel { page: page as u16, uvs }
        }
        LightmapRecordKind::PerVertex => match (record.bucket, record.pervertex_block) {
            (Some((bucket, offset)), _) => BakedLight::PerVertex { block: u32::from(bucket), offset: u32::from(offset) },
            (None, Some(block)) => BakedLight::PerVertex { block: u32::from(block), offset: u32::try_from(record.pervertex_offset).unwrap_or(0) },
            (None, None) => BakedLight::None,
        },
        LightmapRecordKind::Probe | LightmapRecordKind::Prt => match record.probe_block {
            Some(probe) => BakedLight::Probe { probe: u32::from(probe) },
            None => BakedLight::None,
        },
    }
}

/// The light of one Halo 3 / ODST block as the vertices' stream
/// (`TEXCOORD3..7` of `static_per_vertex_vs`): the dominant intensity, then
/// the four SH terms, term `k` as `(red[k], green[k], blue[k])`. Loose tags
/// hold decoded halves; each goes in as the game's own buffer holds it, a
/// PC-swizzled signed RGBE pixel read as `R8G8B8A8_UNORM`.
///
/// `vertices`: the mesh's vertex count. A vertex past the block's last reads
/// 0.5, the middle of the range, which eight bits do not hold: such a mesh
/// gets [`VertexStream::Halo3LightWide`].
pub fn halo3_vertex_light(block: &PerVertexBlock, vertices: u32) -> (VertexStream, VertexRange) {
    let probe = |vertex: u32| -> Option<[[u8; 4]; 5]> {
        if block.encoding != PerVertexEncoding::Halo3Halves {
            return None;
        }
        let v = block.words::<HALO3_PER_VERTEX_HALVES>(vertex as usize)?.map(half_to_f32);
        // Red terms at 3..7, green at 7..11, blue at 11..15.
        let term = |k: usize| encode_rgbe_signed_pc([v[3 + k], v[7 + k], v[11 + k]]);
        Some([encode_rgbe_signed_pc([v[0], v[1], v[2]]), term(0), term(1), term(2), term(3)])
    };
    let mut bytes = Vec::with_capacity(vertices as usize * 20);
    for vertex in 0..vertices {
        match probe(vertex) {
            Some(light) => bytes.extend_from_slice(light.as_flattened()),
            None => return (VertexStream::Halo3LightWide, halo3_wide_light(vertices, probe)),
        }
    }
    (VertexStream::Halo3Light, bytes.into())
}

fn halo3_wide_light(vertices: u32, probe: impl Fn(u32) -> Option<[[u8; 4]; 5]>) -> VertexRange {
    let mut bytes = Vec::with_capacity(vertices as usize * 80);
    for vertex in 0..vertices {
        let light = probe(vertex).map_or([[0.5; 4]; 5], |light| light.map(|term| term.map(|byte| f32::from(byte) / 255.0)));
        for component in light.as_flattened() {
            bytes.extend_from_slice(&component.to_le_bytes());
        }
    }
    bytes.into()
}

#[cfg(test)]
impl LightmapBsp {
    /// One without records, probes and streams.
    pub(crate) fn empty(kind: LightmapKind) -> Self {
        Self {
            kind,
            clusters: Vec::new(),
            instances: Vec::new(),
            per_vertex: Vec::new(),
            probes: Vec::new(),
            airprobes: Vec::new(),
            scenery_probes: Vec::new(),
            machine_probes: Vec::new(),
            per_instance_uvs: Vec::new(),
            bsp_reference_index: -1,
            import_checksum: 0,
            mesh_count: 0,
            stored_probes: Vec::new(),
            flags: Vec::new(),
            compression_scalars: Vec::new(),
            floating_shadow: None,
            halo4_counts: None,
            compression_info_count: 0,
            material_bitmaps: Vec::new(),
            triangle_mapping: Vec::new(),
            halo2_probes: Arc::default(),
            floating_shadows_enabled: false,
            shadow_mesh: None,
            headers: LightmapPagesAt { bitmaps: Vec::new(), sizes: Vec::new() },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_uv_pages_keep_rows_offsets_and_exact_bytes() {
        let mut pages = InstanceUvPages::default();
        let vertices_per_page = InstanceUvPages::PAGE_BYTES / 8;
        pages.push(std::iter::empty());
        pages.push(std::iter::repeat_n([0.5, 0.25], vertices_per_page - 1));
        pages.push(std::iter::once([-0.0, f32::from_bits(0x3f80_0001)]));
        pages.push(std::iter::empty());
        pages.push(std::iter::once([1.0, -2.0]));
        pages.push(std::iter::empty());
        let ranges = pages.finish();

        assert_eq!(ranges.len(), 6);
        assert_eq!(ranges[0].buffer.bytes().len(), InstanceUvPages::PAGE_BYTES);
        assert_eq!(ranges[4].buffer.bytes().len(), 8);
        assert_ne!(ranges[0].buffer.id(), ranges[4].buffer.id());
        assert!(ranges[..4].iter().all(|range| range.buffer.id() == ranges[0].buffer.id()));
        assert_eq!(ranges[5].buffer.id(), ranges[4].buffer.id());
        let locations: Vec<_> = ranges.iter().map(|range| (range.offset as usize, range.len as usize)).collect();
        let page = InstanceUvPages::PAGE_BYTES;
        assert_eq!(locations, [(0, 0), (0, page - 8), (page - 8, 8), (page, 0), (0, 8), (8, 0)]);
        assert_eq!(ranges[2].bytes(), &[0, 0, 0, 128, 1, 0, 128, 63]);
        assert_eq!(ranges[4].bytes(), &[0, 0, 128, 63, 0, 0, 0, 192]);
    }

    #[test]
    fn an_oversized_instance_uv_row_has_its_own_page() {
        let mut pages = InstanceUvPages::default();
        let vertices = InstanceUvPages::PAGE_BYTES / 8 + 1;
        pages.push(std::iter::once([0.0, 1.0]));
        pages.push(std::iter::repeat_n([1.0, 0.0], vertices));
        pages.push(std::iter::once([0.0, 1.0]));
        let ranges = pages.finish();

        assert_eq!(ranges.len(), 3);
        assert!(ranges.iter().all(|range| range.offset == 0 && range.bytes().len() == range.buffer.bytes().len()));
        assert_eq!(ranges[1].bytes().len(), vertices * 8);
        assert_eq!(ranges[0].bytes().len(), 8);
        assert_eq!(ranges[2].bytes().len(), 8);
        assert_ne!(ranges[0].buffer.id(), ranges[1].buffer.id());
        assert_ne!(ranges[1].buffer.id(), ranges[2].buffer.id());
    }

    #[test]
    fn empty_instance_uv_rows_keep_their_slots_without_backing_bytes() {
        let mut pages = InstanceUvPages::default();
        pages.push(std::iter::empty());
        pages.push(std::iter::empty());
        let ranges = pages.finish();

        assert_eq!(ranges.len(), 2);
        assert!(ranges.iter().all(|range| range.offset == 0 && range.is_empty() && range.buffer.bytes().is_empty()));
        assert_eq!(ranges[0].buffer.id(), ranges[1].buffer.id());
    }

    fn block(vertices: usize) -> PerVertexBlock {
        // 1.0 in every half.
        let halves = GeometryBuffer::new([0x00, 0x3C].repeat(vertices * HALO3_PER_VERTEX_HALVES));
        PerVertexBlock { halves, stride: HALO3_PER_VERTEX_HALVES as u16, ..PerVertexBlock::default() }
    }

    /// A probe for every vertex fits in 20 bytes; one vertex without makes the
    /// whole mesh wide, and that vertex reads 0.5.
    #[test]
    fn a_vertex_without_a_probe_makes_the_stream_wide() {
        let (stream, narrow) = halo3_vertex_light(&block(2), 2);
        assert_eq!((stream, narrow.bytes().len()), (VertexStream::Halo3Light, 40));

        let (stream, wide) = halo3_vertex_light(&block(2), 3);
        assert_eq!((stream, wide.bytes().len()), (VertexStream::Halo3LightWide, 240));
        let real = |at: usize| f32::from_le_bytes(wide.bytes()[4 * at..4 * at + 4].try_into().unwrap());
        assert_eq!(real(0), f32::from(narrow.bytes()[0]) / 255.0);
        assert!((40..60).all(|at| real(at) == 0.5));
    }

    /// The words of a vertex, none past the block and none from a block that
    /// has fewer a vertex.
    #[test]
    fn words_stay_inside_their_vertex() {
        let block = PerVertexBlock { halves: GeometryBuffer::new(vec![1, 0, 2, 0, 3, 0, 4, 0]), stride: 2, ..PerVertexBlock::default() };
        assert_eq!(block.vertex_count(), 2);
        assert_eq!(block.words::<2>(1), Some([3, 4]));
        assert_eq!(block.words::<2>(2), None);
        assert_eq!(block.words::<3>(0), None);
    }
}
