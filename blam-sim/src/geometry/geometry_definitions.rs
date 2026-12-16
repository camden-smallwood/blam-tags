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

// Halo 3's baked occlusion: each mesh's `PRT vertex type` picks an entry point
// and `per_mesh_prt_data` holds its coefficients, a vertex at a time.
//
// Reach keeps only the ambient term. Its tool (`sub_140B14EB0`) derives each
// mesh's `lighting policy` from that type: ambient lights by
// `static_prt_ambient`, linear and quadratic are "no longer supported" and
// light by `static_sh`. The client (`sub_1404019F0`) clamps the gray to 0..1.

use crate::tag_files::tag_fields::elements;
use blam_tags::math::matrix_math::rows_product;
use blam_tags::RenderModel;

/// The most any vertex carries: quadratic's nine.
pub const COEFFICIENTS: usize = 9;

const CHANNELS: usize = 3;

/// How much of the transfer a mesh baked, as `_transfer_prt_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3PrtKind {
    None,
    Ambient,
    Linear,
    Quadratic,
}

impl Gen3PrtKind {
    /// A mesh's `PRT vertex type`, by option name; none for `No PRT`, an
    /// unnamed value or no field.
    fn from_tag(mesh: TagStruct<'_>) -> Self {
        match mesh.read_enum_option("PRT vertex type").as_deref() {
            Some("PRT Ambient") => Self::Ambient,
            Some("PRT Linear") => Self::Linear,
            Some("PRT Quadratic") => Self::Quadratic,
            _ => Self::None,
        }
    }

    fn coefficients(self) -> usize {
        match self {
            Self::None => 0,
            Self::Ambient => 1,
            Self::Linear => 4,
            Self::Quadratic => COEFFICIENTS,
        }
    }
}

/// A model's coefficients, parallel to the preview's vertices.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Gen3Prt {
    pub vertices: Vec<[f32; COEFFICIENTS]>,
    /// Where each mesh's vertices end, and what it baked.
    meshes: Vec<(u32, Gen3PrtKind)>,
}

impl Gen3Prt {
    /// Stay parallel to vertices that have none of this.
    pub fn pad(&mut self, count: usize) {
        self.vertices
            .resize(self.vertices.len() + count, [0.0; COEFFICIENTS]);
    }

    /// Take on an attached object's own, after everything so far.
    pub fn append(&mut self, other: &Gen3Prt) {
        let base = self.vertices.len() as u32;
        // What was padded on has no mesh, and must not read as `other`'s first.
        self.meshes.push((base, Gen3PrtKind::None));
        self.vertices.extend_from_slice(&other.vertices);
        self.meshes
            .extend(other.meshes.iter().map(|(end, kind)| (end + base, *kind)));
    }

    /// What the mesh holding `vertex` baked.
    pub fn kind_at(&self, vertex: u32) -> Gen3PrtKind {
        let found = self.meshes.iter().find(|(end, _)| vertex < *end);
        found.map_or(Gen3PrtKind::None, |(_, kind)| *kind)
    }
}

/// `render geometry`'s `per_mesh_prt_data`, or none if any mesh's data does not
/// hold exactly a vertex's worth for each of its vertices.
pub fn read_gen3_prt(
    tag: &TagFile,
    model: &RenderModel,
    meshes: &[RenderMesh],
) -> Option<Gen3Prt> {
    let geometry = tag.root().descend("render geometry")?;
    let tag_meshes = elements(geometry, "meshes");
    let data = elements(geometry, "per_mesh_prt_data*");
    if tag_meshes.len() != meshes.len() || data.len() != meshes.len() {
        return None;
    }
    // The tags on disk leave the policy at 0; only its field marks the rules.
    let has_policy = tag_meshes
        .first()
        .is_some_and(|mesh| mesh.field("lighting policy").is_some());
    let mut per_mesh = Vec::with_capacity(meshes.len());
    for ((mesh, tag_mesh), element) in meshes.iter().zip(&tag_meshes).zip(&data) {
        let kind = Gen3PrtKind::from_tag(*tag_mesh);
        let kind = if has_policy && kind != Gen3PrtKind::Ambient {
            Gen3PrtKind::None
        } else {
            kind
        };
        let bytes = element
            .field("mesh pca data")
            .and_then(|field| field.as_data())
            .unwrap_or(&[]);
        let mut prt = Gen3Prt::default();
        prt.pad(mesh.vertices.len());
        // Every coefficient of red, then green, then blue; the shaders read
        // one gray channel.
        let each = kind.coefficients() * CHANNELS * size_of::<f32>();
        let fits = each > 0 && bytes.len() == each * mesh.vertices.len();
        if fits {
            let count = kind.coefficients();
            for (vertex, chunk) in prt.vertices.iter_mut().zip(bytes.chunks_exact(each)) {
                let word = |at: usize| {
                    f32::from_le_bytes([chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3]])
                };
                for (coefficient, value) in vertex.iter_mut().take(count).enumerate() {
                    let sum: f32 = (0..CHANNELS)
                        .map(|channel| word((channel * count + coefficient) * 4))
                        .sum();
                    *value = sum / CHANNELS as f32;
                    if has_policy {
                        *value = value.clamp(0.0, 1.0);
                    }
                }
            }
            // The transfer lies in the same frame as the mesh's own normals,
            // rigid or skinned; the shader turns the light for any pose.
            for vertex in &mut prt.vertices {
                // `static_prt_linear_vs` unpacks its four from a byte stream.
                if kind == Gen3PrtKind::Linear {
                    vertex[..4]
                        .iter_mut()
                        .for_each(|value| *value = (*value + 1.0) * 0.5);
                }
            }
        }
        let kind = if fits { kind } else { Gen3PrtKind::None };
        per_mesh.push((prt.vertices, kind));
    }
    let order = crate::models::render_models::mesh_order(model, meshes.len());
    Some(in_preview_order(
        &per_mesh,
        order.iter().map(|(_, _, mesh)| *mesh),
    ))
}

/// Each mesh's coefficients laid out as the preview lays out its vertices.
fn in_preview_order(
    per_mesh: &[(Vec<[f32; COEFFICIENTS]>, Gen3PrtKind)],
    order: impl Iterator<Item = usize>,
) -> Gen3Prt {
    let mut prt = Gen3Prt::default();
    for (vertices, kind) in order.filter_map(|mesh| per_mesh.get(mesh)) {
        prt.vertices.extend_from_slice(vertices);
        prt.meshes.push((prt.vertices.len() as u32, *kind));
    }
    prt
}

/// The last five coefficients' functions as `n * M * n`, in the game's order
/// and signs: what `sh_inverse_rotate_45678_monochrome` turns the light by.
/// Each has a squared norm of 2.
fn second_order_basis() -> [[[f32; 3]; 3]; 5] {
    let root = 3.0_f32.sqrt().recip();
    [
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        [[root, 0.0, 0.0], [0.0, root, 0.0], [0.0, 0.0, -2.0 * root]],
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
    ]
}

/// What carries the last five coefficients through a rotation, the row and
/// column of each function being its inner product with the turned other.
pub fn second_order_rotation(
    rotation: [[f32; 3]; 3],
) -> [[f32; 5]; 5] {
    let transpose = std::array::from_fn(|row| std::array::from_fn(|column| rotation[column][row]));
    let basis = second_order_basis();
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let turned = rows_product(rows_product(rotation, basis[column]), transpose);
            let both = rows_product(basis[row], turned);
            (both[0][0] + both[1][1] + both[2][2]) / 2.0
        })
    })
}

#[cfg(test)]
mod prt_tests {
    use super::*;

    fn evaluate(coefficients: [f32; 5], n: [f32; 3]) -> f32 {
        let term = |m: &[[f32; 3]; 3]| -> f32 {
            (0..3)
                .map(|i| (0..3).map(|j| n[i] * m[i][j] * n[j]).sum::<f32>())
                .sum()
        };
        coefficients
            .iter()
            .zip(&second_order_basis())
            .map(|(c, m)| c * term(m))
            .sum()
    }

    fn turned(matrix: &[[f32; 5]; 5], coefficients: [f32; 5]) -> [f32; 5] {
        std::array::from_fn(|row| {
            matrix[row]
                .iter()
                .zip(&coefficients)
                .map(|(a, b)| a * b)
                .sum()
        })
    }

    #[test]
    fn a_quarter_turn_about_z_negates_xy_and_swaps_yz_with_xz() {
        let quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let result = turned(&second_order_rotation(quarter), [1.0, 2.0, 3.0, 4.0, 5.0]);
        for (got, want) in result.iter().zip([-1.0, 4.0, 3.0, -2.0, -5.0]) {
            assert!((got - want).abs() < 1e-5, "{result:?}");
        }
    }

    #[test]
    fn a_turned_transfer_at_a_turned_direction_keeps_its_value() {
        let (sin, cos) = 1.1_f32.sin_cos();
        let about_x = [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]];
        let about_y = [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]];
        let stored = [0.3, -0.7, 0.2, 0.9, -0.4];
        let n = [0.48, 0.6, 0.64];
        let at = |r: [[f32; 3]; 3]| -> [f32; 3] {
            std::array::from_fn(|i| (0..3).map(|j| r[i][j] * n[j]).sum())
        };
        let result = turned(&second_order_rotation(about_x), stored);
        assert!((evaluate(result, at(about_x)) - evaluate(stored, n)).abs() < 1e-5);
        assert!((evaluate(result, at(about_y)) - evaluate(stored, n)).abs() > 0.01);
        assert!((evaluate(stored, at(about_x)) - evaluate(stored, n)).abs() > 0.01);
    }

    #[test]
    fn a_vertex_finds_its_mesh_and_past_the_end_there_is_none() {
        let prt = Gen3Prt {
            vertices: Vec::new(),
            meshes: vec![(4, Gen3PrtKind::Ambient), (9, Gen3PrtKind::Quadratic)],
        };
        assert_eq!(prt.kind_at(3), Gen3PrtKind::Ambient);
        assert_eq!(prt.kind_at(4), Gen3PrtKind::Quadratic);
        assert_eq!(prt.kind_at(9), Gen3PrtKind::None);
    }

    #[test]
    fn coefficients_follow_the_previews_order_not_the_tags() {
        let vertex = |value: f32| [value; COEFFICIENTS];
        let per_mesh = [
            (vec![vertex(0.0), vertex(0.5)], Gen3PrtKind::Ambient),
            (vec![vertex(1.0)], Gen3PrtKind::Quadratic),
        ];
        let prt = in_preview_order(&per_mesh, [1, 0].into_iter());
        assert_eq!(prt.vertices[0][0], 1.0);
        assert_eq!(prt.vertices[2][0], 0.5);
        assert_eq!(prt.kind_at(0), Gen3PrtKind::Quadratic);
        assert_eq!(prt.kind_at(1), Gen3PrtKind::Ambient);
    }

    #[test]
    fn a_mesh_two_permutations_share_appears_twice() {
        let per_mesh = [(vec![[0.0; COEFFICIENTS]], Gen3PrtKind::Ambient)];
        assert_eq!(
            in_preview_order(&per_mesh, [0, 0].into_iter())
                .vertices
                .len(),
            2
        );
    }

    #[test]
    fn an_attached_object_keeps_its_transfer_and_padding_stays_empty() {
        let mut prt = in_preview_order(
            &[(vec![[0.25; COEFFICIENTS]; 2], Gen3PrtKind::Linear)],
            [0].into_iter(),
        );
        prt.pad(3);
        let other = in_preview_order(
            &[(vec![[0.5; COEFFICIENTS]; 4], Gen3PrtKind::Ambient)],
            [0].into_iter(),
        );
        prt.append(&other);
        assert_eq!(prt.vertices.len(), 9);
        assert_eq!(prt.vertices[5][0], 0.5);
        assert_eq!(prt.kind_at(1), Gen3PrtKind::Linear);
        assert_eq!(prt.kind_at(4), Gen3PrtKind::None, "padding");
        assert_eq!(prt.kind_at(5), Gen3PrtKind::Ambient);
        assert_eq!(prt.kind_at(9), Gen3PrtKind::None);
    }

    #[test]
    fn padding_keeps_parallel() {
        let mut prt = Gen3Prt::default();
        prt.pad(3);
        assert_eq!(prt.vertices.len(), 3);
    }
}
