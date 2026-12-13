//! A BSP's meshes, keeping each one's cluster, instance and part identity
//! (Ares `geometry/geometry_definitions.cpp`). Vertices come through
//! `blam_tags::render_model`: the lightmap tag's copy where it is valid,
//! else the structure's own. Halo 3 onward. Owned by package E-B.

use blam_tags::game::GameId;
use blam_tags::geometry::{CompressionBounds, read_compression_bounds_at_path};
use blam_tags::math::{RealPoint2d, RealPoint3d, RealVector3d};
use blam_tags::render_model::{
    GeometryPartType, IndexFormatPolicy, MeshVertexType, PrtVertexType, RenderMesh, RenderMeshSubpart, SortingPosition,
    extract_render_geometry_meshes_at_with,
};
use blam_tags::typed_enums::SchemaEnum;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::geometry::geometry_definitions::Mesh as MeshRecord;

use crate::geometry::lightprobe_definitions::PrtStream;
use crate::scenario::scenario_lightmap::lightmap_bsp_validity;
use crate::structures::structures::{StructureBspModel, StructureError, flag_named, is_gen3, structure_bsp_read};
use crate::tag_files::decode_block;

/// Where a BSP's drawn geometry was read from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GeometrySource {
    /// The lightmap tag's copy.
    #[default]
    LightmapCopy,
    /// The structure's own.
    Structure,
    PerVertexSet,
}

/// A BSP's meshes.
#[derive(Debug, Clone, Default)]
pub struct LevelGeometry {
    pub source: GeometrySource,
    pub meshes: Vec<LevelMesh>,
}

/// One mesh.
#[derive(Debug, Clone, Default)]
pub struct LevelMesh {
    pub vertices: Vec<LevelVertex>,
    pub indices: Vec<u32>,
    pub parts: Vec<LevelPart>,
    pub subparts: Vec<RenderMeshSubpart>,
    pub vertex_type: MeshVertexType,
    pub prt: Option<PrtStream>,
    pub owner: MeshOwner,
    pub per_vertex_lighting_offset: Option<u32>,
}

/// Whose mesh it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshOwner {
    Cluster(u16),
    InstanceDefinition(u16),
}

impl Default for MeshOwner {
    fn default() -> Self {
        MeshOwner::Cluster(0)
    }
}

/// One vertex, decompressed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LevelVertex {
    pub position: RealPoint3d,
    pub texcoord: RealPoint2d,
    pub normal: RealVector3d,
    pub tangent: RealVector3d,
    pub binormal: RealVector3d,
    pub lightmap_texcoord: RealPoint2d,
    pub color: RealVector3d,
    /// The raw vertex's `texcoord1`, the second UV (Halo 4 and H2AMP; zero
    /// before), decompressed as `texcoord` is ([`RenderVertex::texcoord1`]).
    /// Halo 4's `s_world_vertex` and `s_rigid_vertex` carry it at
    /// `TEXCOORD5`, and materials read it as `texcoord.zw` (`uv2`).
    ///
    /// [`RenderVertex::texcoord1`]: blam_tags::render_model::RenderVertex::texcoord1
    pub texcoord1: RealPoint2d,
}

/// One draw range.
#[derive(Debug, Clone, Copy)]
pub struct LevelPart {
    pub material: u16,
    pub index_start: u32,
    pub index_count: u32,
    pub part_type: GeometryPartType,
    pub part_flags: PartFlagsByName,
    pub sort: Option<SortingPosition>,
}

/// A part's flags, read by option name. Fields beyond these: E-B.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PartFlagsByName {
    pub is_water_surface: bool,
    pub per_vertex_lightmap_part: bool,
    /// Reach / Halo 4 `transparent` (`is transparent`).
    pub transparent: bool,
    pub cannot_render_single_pass: bool,
    pub cannot_render_two_pass: bool,
    pub subparts_has_uberlights_info: bool,
    pub has_transparent_sorting_plane: bool,
    pub ignored_by_lightmapper: bool,
    /// Halo 2 `override triangle list` (every kit structure part has it,
    /// 5-h2 §C1).
    pub override_triangle_list: bool,
}

impl PartFlagsByName {
    /// A gen3 part's flags from its mesh record.
    fn of<E: blam_tags_definitions::runtime::TagOptionList, S: blam_tags_definitions::runtime::FlagStorage>(
        flags: &blam_tags_definitions::runtime::TagFlags<E, S>,
    ) -> Self {
        PartFlagsByName {
            is_water_surface: flag_named(flags, "is water surface"),
            per_vertex_lightmap_part: flag_named(flags, "per vertex lightmap part"),
            transparent: flag_named(flags, "transparent") || flag_named(flags, "is transparent"),
            cannot_render_single_pass: flag_named(flags, "cannot render single pass render") || flag_named(flags, "cannot single pass render"),
            cannot_render_two_pass: flag_named(flags, "cannot render two pass") || flag_named(flags, "cannot two pass"),
            subparts_has_uberlights_info: flag_named(flags, "subparts has uberlights info"),
            has_transparent_sorting_plane: flag_named(flags, "has transparent sorting plane"),
            ignored_by_lightmapper: flag_named(flags, "ignored by lightmapper"),
            override_triangle_list: false,
        }
    }
}

/// Mesh `mesh`'s owner: the first cluster whose `mesh index` it is, else the
/// first instance definition's; [`UNOWNED`] when neither names it.
pub fn mesh_owner(sbsp: &StructureBspModel, mesh: usize) -> MeshOwner {
    if let Some(c) = sbsp.clusters.iter().position(|c| c.mesh.map(usize::from) == Some(mesh)) {
        return MeshOwner::Cluster(c as u16);
    }
    if let Some(d) = sbsp.definitions.iter().position(|d| d.mesh.map(usize::from) == Some(mesh)) {
        return MeshOwner::InstanceDefinition(d as u16);
    }
    UNOWNED
}

/// The owner of a mesh no cluster or instance definition names.
pub const UNOWNED: MeshOwner = MeshOwner::Cluster(u16::MAX);

/// A BSP's geometry, from the lightmap tag's copy (`lbsp`) where given and
/// valid, else the structure's.
pub fn level_geometry_read(sbsp: &TagFile, lbsp: Option<&TagFile>, game: GameId) -> Result<LevelGeometry, StructureError> {
    let model = structure_bsp_read(sbsp, game)?;
    level_geometry_read_with(sbsp, &model, lbsp)
}

/// [`level_geometry_read`] for a caller that has read the structure's
/// metadata already.
///
/// The lightmap tag's `imported geometry` is drawn when the lightmap is
/// valid (`scenario_structure_bsp_get_render_geometry`, MCC `0x18024E880` /
/// Reach M `0x14016D710` / Halo 4 M `0x14018EDF0`): the same meshes, parts
/// and indices as the structure's, with vertices split along chart seams and
/// the lightmap UVs filled. Otherwise the structure's own `render geometry`.
/// Meshes stay in mesh-index order, so `cluster.mesh` and
/// `definition.mesh` index [`LevelGeometry::meshes`].
pub fn level_geometry_read_with(sbsp: &TagFile, model: &StructureBspModel, lbsp: Option<&TagFile>) -> Result<LevelGeometry, StructureError> {
    let game = model.game;
    if !is_gen3(game) {
        return Err(StructureError::WrongGame(game));
    }
    let validity = lbsp.map(|l| lightmap_bsp_validity(model, l));
    let (tag, source) = match (lbsp, validity) {
        (Some(l), Some(v)) if v.per_pixel_valid(game) => (l, GeometrySource::LightmapCopy),
        (Some(l), Some(v)) if matches!(game, GameId::Halo3 | GameId::Halo3Odst) && v.per_vertex_set_valid() => (l, GeometrySource::PerVertexSet),
        _ => (sbsp, GeometrySource::Structure),
    };
    let geometry = match source {
        GeometrySource::Structure => "render geometry",
        _ => "imported geometry",
    };
    let root = tag.root();
    // Which compression bounds decode which mesh: each instance definition
    // names its own `compression index`; cluster meshes are world vertices,
    // stored uncompressed (`CompressionBounds::for_vertex_type`).
    let mut mesh_compression = vec![None; model.meshes.len().max(block_len(&root, &format!("{geometry}/meshes")))];
    for d in &model.definitions {
        if let (Some(m), Some(c)) = (d.mesh, d.compression_index)
            && let Some(slot) = mesh_compression.get_mut(m as usize)
        {
            *slot = Some(c as usize);
        }
    }
    let meshes = extract_render_geometry_meshes_at_with(
        &root,
        geometry,
        |m| match mesh_compression.get(m).copied().flatten() {
            Some(c) => read_compression_bounds_at_path(&root, geometry, c),
            None => CompressionBounds::identity(),
        },
        IndexFormatPolicy::ForceTriangleList,
    )
    .map_err(|e| StructureError::Geometry(e.to_string()))?;
    let (records, _) = decode_block::<MeshRecord>(root, &format!("{geometry}/meshes"), game);
    let prt = read_prt_streams(&root, geometry, &records);

    // Reach clusters read their per-vertex lighting at `SV_VertexID −
    // pervertex block offset` (1-reach §3.4).
    let cluster_offsets: Vec<Option<u32>> = match (source, game) {
        (GeometrySource::Structure, _) | (_, GameId::Halo3 | GameId::Halo3Odst) => Vec::new(),
        _ => lbsp
            .map(|l| {
                l.root()
                    .field_path("clusters")
                    .and_then(|f| f.as_block())
                    .map(|b| {
                        b.iter()
                            .map(|c| {
                                (c.read_int_any("pervertex block index").unwrap_or(-1) >= 0)
                                    .then(|| c.read_int_any("pervertex block offset").unwrap_or(0) as u32)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            })
            .unwrap_or_default(),
    };

    let mut out = Vec::with_capacity(meshes.len());
    let mut prt = prt.into_iter();
    for (mi, mesh) in meshes.into_iter().enumerate() {
        let record = records.get(mi);
        let owner = mesh_owner(model, mi);
        let per_vertex_lighting_offset = match owner {
            MeshOwner::Cluster(c) => cluster_offsets.get(c as usize).copied().flatten(),
            MeshOwner::InstanceDefinition(_) => None,
        };
        out.push(level_mesh(mesh, record, prt.next().flatten(), owner, per_vertex_lighting_offset));
    }
    Ok(LevelGeometry { source, meshes: out })
}

fn block_len(root: &TagStruct<'_>, path: &str) -> usize {
    root.field_path(path).and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

/// Each mesh's PRT stream, where its `PRT vertex type` is set and
/// `per_mesh_prt_data[mesh]` holds bytes.
fn read_prt_streams(root: &TagStruct<'_>, geometry: &str, records: &[MeshRecord]) -> Vec<Option<PrtStream>> {
    let block = root.field_path(&format!("{geometry}/per_mesh_prt_data")).and_then(|f| f.as_block());
    records
        .iter()
        .enumerate()
        .map(|(mi, r)| {
            let vertex_type = r.transfer_vector_vertex_type.name().and_then(PrtVertexType::from_schema_name).unwrap_or_default();
            if !vertex_type.is_some() {
                return None;
            }
            let pca = block.as_ref()?.element(mi)?.field("mesh pca data")?.as_data()?.to_vec();
            (!pca.is_empty()).then_some(PrtStream { vertex_type, pca })
        })
        .collect()
}

/// A decoded mesh with its parts' flags attached (the derived layer drops
/// them, 01 §A2).
fn level_mesh(
    mesh: RenderMesh,
    record: Option<&MeshRecord>,
    prt: Option<PrtStream>,
    owner: MeshOwner,
    per_vertex_lighting_offset: Option<u32>,
) -> LevelMesh {
    let vertices = mesh
        .vertices
        .iter()
        .map(|v| LevelVertex {
            position: v.position,
            texcoord: v.texcoord,
            normal: v.normal,
            tangent: v.tangent,
            binormal: v.binormal,
            lightmap_texcoord: v.lightmap_texcoord,
            color: v.vert_color,
            texcoord1: v.texcoord1,
        })
        .collect();
    let parts = mesh
        .parts
        .iter()
        .enumerate()
        .map(|(pi, p)| LevelPart {
            material: p.material_index,
            index_start: p.index_start,
            index_count: p.index_count,
            part_type: p.part_type,
            part_flags: record.and_then(|r| r.parts.get(pi)).map(|r| PartFlagsByName::of(&r.flags)).unwrap_or_default(),
            sort: p.sort_position,
        })
        .collect();
    LevelMesh {
        vertices,
        indices: mesh.indices,
        parts,
        subparts: mesh.subparts,
        vertex_type: record.and_then(|r| r.vertex_type.name()).and_then(MeshVertexType::from_schema_name).unwrap_or_default(),
        prt,
        owner,
        per_vertex_lighting_offset,
    }
}
