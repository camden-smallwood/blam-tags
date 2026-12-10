//! A BSP's meshes, keeping each one's cluster, instance and part identity
//! (Ares `geometry/geometry_definitions.cpp`). Vertices come through
//! `blam_tags::render_model`: the lightmap tag's copy where it is valid,
//! else the structure's own. Halo 3 onward. Owned by package E-B.

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint2d, RealPoint3d, RealVector3d};
use blam_tags::render_model::{GeometryPartType, MeshVertexType, RenderMeshSubpart, SortingPosition};

use crate::geometry::lightprobe_definitions::PrtStream;
use crate::structures::structures::StructureError;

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
}

/// A BSP's geometry, from the lightmap tag's copy (`lbsp`) where given and
/// valid, else the structure's.
pub fn level_geometry_read(sbsp: &TagFile, lbsp: Option<&TagFile>, game: GameId) -> Result<LevelGeometry, StructureError> {
    let _ = (sbsp, lbsp, game);
    todo!("E-B")
}
