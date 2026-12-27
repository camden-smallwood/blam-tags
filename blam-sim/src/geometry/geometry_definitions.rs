//! A BSP's drawn meshes (Ares `geometry/geometry_definitions.cpp`): of the
//! lightmap tag where that is valid, else the structure's own, and whose each
//! mesh is. And what turns light for the baked transfer of Halo 3 and ODST.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::rows_product;
use blam_tags::render_geometry::{GeometryMesh, GeometryMeshFlags, GeometryMeshes, GeometryParams, MeshLighting, RenderGeometry};
use blam_tags::render_model::MeshVertexType;
use blam_tags::{TagKey, TagLoadError};

use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapValidity};
use crate::structures::structure_prefabs_halo4::{PrefabBsp, StructurePrefabMerge};
use crate::structures::structures::{StructureBspModel, StructureError};
use crate::tag_files::Tags;

/// Where a BSP's drawn geometry was read from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GeometrySource {
    /// The lightmap tag's copy.
    #[default]
    LightmapCopy,
    /// The structure's own.
    Structure,
    /// The copy in the second lightmap tag of Halo 3 and ODST, whose light is
    /// by vertex.
    PerVertexSet,
}

/// A BSP's drawn meshes. Cheap to clone.
#[derive(Debug, Clone)]
pub struct LevelGeometry {
    pub source: GeometrySource,
    /// Of the tag that [`Self::source`] says.
    pub drawn: Arc<RenderGeometry>,
    /// The meshes of the merged prefabs, which come behind the structure's own.
    /// A lightmap's copy has them among its own; then there are none here.
    pub prefabs: Vec<Arc<RenderGeometry>>,
    /// By mesh of the merged structure.
    pub owners: Box<[MeshOwner]>,
    /// Since Reach, by mesh: where a cluster's own light starts in its block
    /// of light by vertex, which is read at `SV_VertexID - offset` (1-reach
    /// §3.4).
    pub vertex_light_offsets: Box<[Option<u32>]>,
}

impl LevelGeometry {
    /// By its number in the merged structure, as `cluster.mesh` and
    /// `definition.mesh` name it.
    pub fn mesh(&self, index: usize) -> Option<&GeometryMesh> {
        let mut index = index;
        for geometry in std::iter::once(&self.drawn).chain(&self.prefabs) {
            match index.checked_sub(geometry.meshes.len()) {
                None => return geometry.mesh(index),
                Some(behind) => index = behind,
            }
        }
        None
    }

    /// How many meshes the merged structure has.
    pub fn len(&self) -> usize {
        self.owners.len()
    }

    pub fn is_empty(&self) -> bool {
        self.owners.is_empty()
    }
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

/// The owner of a mesh no cluster or instance definition names.
pub const UNOWNED: MeshOwner = MeshOwner::Cluster(u16::MAX);

/// Each mesh's owner: the first cluster whose `mesh index` it is, else the
/// first instance definition's, else [`UNOWNED`].
fn mesh_owners(structure: &StructureBspModel) -> Box<[MeshOwner]> {
    let mut owners = vec![UNOWNED; structure.meshes.len()];
    let clusters = structure.clusters.iter().enumerate().map(|(c, cluster)| (cluster.mesh, MeshOwner::Cluster(c as u16)));
    let definitions =
        structure.definitions.iter().enumerate().map(|(d, definition)| (definition.mesh, MeshOwner::InstanceDefinition(d as u16)));
    for (mesh, owner) in clusters.chain(definitions) {
        if let Some(slot) = mesh.and_then(|mesh| owners.get_mut(usize::from(mesh)))
            && *slot == UNOWNED
        {
            *slot = owner;
        }
    }
    owners.into()
}

/// Group 0 is shared by meshes with no single cluster. Keep at most 31
/// locality groups; when there are more clusters, group consecutive rows.
fn cluster_vertex_groups(structure: &StructureBspModel) -> Arc<[u16]> {
    #[derive(Clone, Copy)]
    enum Use {
        Unowned,
        Cluster(usize),
        Shared,
    }

    let mut uses = vec![Use::Unowned; structure.meshes.len()];
    let mut instances: Vec<_> = structure.instances.iter().map(|info| {
        let mesh = info.definition.and_then(|definition| structure.definitions.get(usize::from(definition)))
            .and_then(|definition| definition.mesh).or(info.mesh);
        (mesh, false)
    }).collect();

    let mut claim = |mesh: Option<u16>, cluster| {
        if let Some(entry) = mesh.and_then(|mesh| uses.get_mut(usize::from(mesh))) {
            *entry = match *entry {
                Use::Unowned => Use::Cluster(cluster),
                Use::Cluster(first) if first == cluster => Use::Cluster(first),
                Use::Cluster(_) | Use::Shared => Use::Shared,
            };
        }
    };
    for (index, cluster) in structure.clusters.iter().enumerate() {
        claim(cluster.mesh, index);
        for &instance in cluster.instance_buckets.iter().flat_map(|bucket| &bucket.instances) {
            if let Some((mesh, listed)) = instances.get_mut(usize::from(instance)) {
                claim(*mesh, index);
                *listed = true;
            }
        }
    }
    // An instance missing from the buckets may still draw outside any
    // cluster that otherwise claims its mesh.
    for (mesh, listed) in instances {
        if !listed && let Some(entry) = mesh.and_then(|mesh| uses.get_mut(usize::from(mesh))) {
            *entry = Use::Shared;
        }
    }

    let clusters = structure.clusters.len();
    let groups = clusters.min(31);
    uses.into_iter().map(|usage| match usage {
        Use::Cluster(cluster) => (1 + cluster * groups / clusters) as u16,
        Use::Unowned | Use::Shared => 0,
    }).collect()
}

fn level_geometry_params(structure: &StructureBspModel, source: GeometrySource) -> GeometryParams {
    let mut params = GeometryParams::level();
    if source != GeometrySource::Structure
        && matches!(structure.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
    {
        #[cfg(feature = "test-support")]
        if std::env::var_os("BLAM_DISTINCT_VERTEX_GROUPS").as_deref() == Some(std::ffi::OsStr::new("0")) {
            return params;
        }
        params.meshes = GeometryMeshes::Grouped(cluster_vertex_groups(structure));
    }
    params
}

/// The meshes that the level draws, of the BSP `sbsp` or of its lightmap.
/// `structure`: the form of `sbsp`, for Halo 4 and Halo 2 Anniversary with its
/// prefabs merged, and `prefabs` what that merge did. `lightmap`: the lightmap
/// tag and its checks against `structure`.
///
/// The lightmap tag's `imported geometry` is drawn when the lightmap is
/// valid (`scenario_structure_bsp_get_render_geometry`, MCC `0x18024E880` /
/// Reach M `0x14016D710` / Halo 4 M `0x14018EDF0`): the same meshes and
/// triangles as the structure's, with vertices split along chart seams and
/// the lightmap UVs filled. Its parts can be merged by shader and in another
/// order (Reach `m10_050` mesh 676: four, not six), which settles depth ties.
///
/// A structure that is there for its collision alone draws nothing and is no
/// error. A prefab whose meshes cannot be read is left out with a note.
pub fn level_geometry(
    tags: &Tags,
    sbsp: &TagKey,
    structure: &StructureBspModel,
    lightmap: Option<(&TagKey, &LightmapValidity)>,
    prefabs: Option<&StructurePrefabMerge>,
) -> Result<LevelGeometry, StructureError> {
    let source = lightmap.map_or(GeometrySource::Structure, |(_, validity)| source_of(structure.game, validity));
    let tag = match lightmap {
        Some((lightmap, _)) if source != GeometrySource::Structure => lightmap,
        Some(_) | None => sbsp,
    };
    let own_meshes = prefabs.map_or(structure.meshes.len(), |merge| merge.own.meshes);
    let drawn = match tags.runtime::<RenderGeometry>(tag, &level_geometry_params(structure, source)) {
        Ok(drawn) => drawn,
        Err(TagLoadError::NotUsable { .. }) if source == GeometrySource::Structure && !structure.has_render_geometry => {
            Arc::new(RenderGeometry { meshes: vec![undrawn(); own_meshes].into() })
        }
        Err(error) => return Err(StructureError::Tag(error)),
    };
    let prefabs = match prefabs {
        Some(merge) if source == GeometrySource::Structure => {
            merge.prefab_bsps.iter().map(|prefab| prefab_geometry(tags, prefab)).collect::<Result<_, _>>()?
        }
        Some(_) | None => Vec::new(),
    };
    let owners = mesh_owners(structure);
    let vertex_light_offsets = vertex_light_offsets(tags, structure.game, source, tag, &owners)?;
    Ok(LevelGeometry { source, drawn, prefabs, owners, vertex_light_offsets })
}

/// Which tag's meshes a lightmap with these checks has the level draw.
fn source_of(game: GameId, validity: &LightmapValidity) -> GeometrySource {
    match game {
        // One tag holds the meshes and the lightmap.
        GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => GeometrySource::Structure,
        // By the checksum alone, with bitmaps or without (M `0x410320`).
        GameId::Halo2 if validity.checksum => GeometrySource::LightmapCopy,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp if validity.per_pixel_valid(game) => {
            GeometrySource::LightmapCopy
        }
        GameId::Halo3 | GameId::Halo3Odst if validity.per_vertex_set_valid() => GeometrySource::PerVertexSet,
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => GeometrySource::Structure,
    }
}

/// A mesh that draws nothing. It keeps the numbers of those behind it.
pub(super) fn undrawn() -> GeometryMesh {
    GeometryMesh {
        vertex_type: MeshVertexType::default(),
        lighting: MeshLighting::Probe,
        flags: GeometryMeshFlags::default(),
        rigid_node: None,
        bounds: [[f32::MAX; 3], [f32::MIN; 3]],
        pieces: Box::default(),
    }
}

/// The meshes of one merged prefab, for a level that is drawn from its
/// structures: as the merge changes them, with its materials' numbers in the
/// merged structure. Their buffers are the prefab's own, whichever levels it
/// is in.
fn prefab_geometry(tags: &Tags, prefab: &PrefabBsp) -> Result<Arc<RenderGeometry>, StructureError> {
    let mut meshes = match tags.runtime::<RenderGeometry>(&prefab.bsp, &GeometryParams::level()) {
        Ok(geometry) => geometry.meshes.to_vec(),
        Err(TagLoadError::Cancelled) => return Err(StructureError::Tag(TagLoadError::Cancelled)),
        Err(error) => {
            tags.note(format!("prefab geometry: {error}"));
            Vec::new()
        }
    };
    meshes.resize(usize::from(prefab.mesh_count), undrawn());
    for mesh in &mut meshes {
        // M `0x1401553B0`: a prefab's mesh is lit by instance.
        mesh.flags = GeometryMeshFlags { vertex_color: false, per_instance_lighting: true, no_lightmap: false, ..mesh.flags };
        if mesh.lighting == MeshLighting::VertexColor {
            mesh.lighting = MeshLighting::Probe;
        }
        for part in mesh.pieces.iter_mut().flat_map(|piece| piece.parts.iter_mut()) {
            if let Some(&material) = prefab.material_remap.get(usize::from(part.material_index)) {
                part.material_index = material;
            }
        }
    }
    Ok(Arc::new(RenderGeometry { meshes: meshes.into() }))
}

/// [`LevelGeometry::vertex_light_offsets`]. `drawn`: the lightmap tag, but for
/// [`GeometrySource::Structure`].
fn vertex_light_offsets(
    tags: &Tags,
    game: GameId,
    source: GeometrySource,
    drawn: &TagKey,
    owners: &[MeshOwner],
) -> Result<Box<[Option<u32>]>, StructureError> {
    let by_offset = match game {
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => source != GeometrySource::Structure,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    };
    if !by_offset {
        return Ok(vec![None; owners.len()].into());
    }
    let lightmap = tags.runtime::<LightmapBsp>(drawn, &()).map_err(StructureError::Tag)?;
    let offset = |owner: &MeshOwner| match *owner {
        MeshOwner::Cluster(cluster) => {
            let record = lightmap.clusters.get(usize::from(cluster)).filter(|record| record.pervertex_block.is_some())?;
            Some(record.pervertex_offset as u32)
        }
        MeshOwner::InstanceDefinition(_) => None,
    };
    Ok(owners.iter().map(offset).collect())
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
mod tests {
    use super::*;
    use crate::structures::structures::{InstanceBucket, InstanceDefinitionInfo, InstanceInfo, MeshInfo, StructureClusterInfo};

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

    fn structure(clusters: &[Option<u16>], definitions: &[u16], meshes: usize) -> StructureBspModel {
        let mut structure = StructureBspModel::empty(GameId::Halo4, 0);
        structure.clusters = clusters.iter().map(|&mesh| StructureClusterInfo { mesh, ..StructureClusterInfo::default() }).collect();
        structure.definitions =
            definitions.iter().map(|&mesh| InstanceDefinitionInfo { mesh: Some(mesh), ..InstanceDefinitionInfo::default() }).collect();
        structure.meshes = vec![MeshInfo::default(); meshes];
        structure
    }

    #[test]
    fn the_first_cluster_owns_a_mesh_and_a_definition_only_what_no_cluster_has() {
        let owners = mesh_owners(&structure(&[Some(1), None, Some(1)], &[1, 2, 9], 4));
        assert_eq!(*owners, [UNOWNED, MeshOwner::Cluster(0), MeshOwner::InstanceDefinition(1), UNOWNED]);
    }

    #[test]
    fn vertex_groups_follow_cluster_meshes_and_the_meshes_of_listed_instances() {
        let mut structure = structure(&[Some(0), Some(1), Some(99)], &[2, 3, 4], 8);
        let instance = |definition, mesh| InstanceInfo { definition, mesh, ..InstanceInfo::default() };
        structure.instances = vec![
            instance(Some(0), Some(7)),
            instance(None, Some(5)),
            instance(Some(1), None),
            instance(Some(1), None),
            instance(Some(2), None),
            instance(Some(2), None), // This placement is not in any bucket.
            instance(Some(99), Some(6)),
        ];
        structure.clusters[0].instance_buckets = vec![InstanceBucket {
            instances: vec![0, 0, 1, 2, 4, 99],
            ..InstanceBucket::default()
        }];
        structure.clusters[1].instance_buckets = vec![InstanceBucket {
            instances: vec![3, 6],
            ..InstanceBucket::default()
        }];
        assert_eq!(&*cluster_vertex_groups(&structure), [1, 2, 1, 0, 0, 1, 2, 0]);
    }

    #[test]
    fn larger_bsps_coalesce_consecutive_clusters_but_keep_shared_meshes_separate() {
        let clusters: Vec<_> = (0..64).map(Some).collect();
        let mut structure = structure(&clusters, &[], 65);
        // These clusters land in the same locality group, but their shared
        // mesh still goes in group 0.
        structure.clusters[1].mesh = Some(0);
        let groups = cluster_vertex_groups(&structure);
        assert_eq!(&groups[..4], [0, 0, 1, 2]);
        assert_eq!(groups[63], 31);
        assert_eq!(groups[64], 0);
        assert!(groups.iter().all(|&group| group <= 31));
    }

    #[test]
    fn structure_geometry_and_classic_lightmaps_do_not_request_vertex_groups() {
        let mut structure = structure(&[Some(0)], &[], 1);
        assert_eq!(level_geometry_params(&structure, GeometrySource::Structure), GeometryParams::level());
        structure.game = GameId::Halo2;
        assert_eq!(level_geometry_params(&structure, GeometrySource::LightmapCopy), GeometryParams::level());
    }

    /// Two own meshes, a prefab of one and a prefab of three: numbers run
    /// through all of them.
    #[test]
    fn prefab_meshes_are_numbered_behind_the_own_ones() {
        let numbered = |nodes: std::ops::Range<i16>| {
            Arc::new(RenderGeometry { meshes: nodes.map(|node| GeometryMesh { rigid_node: Some(node), ..undrawn() }).collect() })
        };
        let geometry = LevelGeometry {
            source: GeometrySource::Structure,
            drawn: numbered(0..2),
            prefabs: vec![numbered(2..3), numbered(3..6)],
            owners: vec![UNOWNED; 6].into(),
            vertex_light_offsets: vec![None; 6].into(),
        };
        let found: Vec<Option<i16>> = (0..geometry.len() + 1).map(|mesh| geometry.mesh(mesh).and_then(|mesh| mesh.rigid_node)).collect();
        assert_eq!(found, [Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), None]);
    }

    #[test]
    fn only_a_lightmap_that_fits_gives_the_meshes() {
        let pixels = LightmapValidity { checksum: true, mesh_count: true, bitmaps: true, ..LightmapValidity::default() };
        let vertices = LightmapValidity { bitmaps: false, per_vertex: true, ..pixels };
        assert_eq!(source_of(GameId::Halo3, &pixels), GeometrySource::LightmapCopy);
        assert_eq!(source_of(GameId::Halo3, &vertices), GeometrySource::PerVertexSet);
        assert_eq!(source_of(GameId::HaloReach, &vertices), GeometrySource::LightmapCopy);
        // Halo 4 counts instances, materials and compression infos too.
        assert_eq!(source_of(GameId::Halo4, &pixels), GeometrySource::Structure);
        assert_eq!(source_of(GameId::Halo2, &LightmapValidity { checksum: true, ..LightmapValidity::default() }), GeometrySource::LightmapCopy);
        assert_eq!(source_of(GameId::HaloCe, &pixels), GeometrySource::Structure);
        assert_eq!(source_of(GameId::Halo3, &LightmapValidity { checksum: false, ..pixels }), GeometrySource::Structure);
    }
}
