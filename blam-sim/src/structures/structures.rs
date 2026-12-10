//! A structure BSP's metadata: clusters, instances and their definitions,
//! materials, leaves and markers (Ares `structures/structures.cpp`). Decoded
//! per block; geometry is read by `geometry::geometry_definitions`. Halo 3
//! onward; Halo CE and Halo 2 in their own files. Owned by package E-B.

use blam_tags::TagFile;
use blam_tags::game::GameId;

use crate::tag_files::{TagLoadError, TagRef};

/// A structure BSP's metadata, owned and `Send`.
#[derive(Debug, Clone)]
pub struct StructureBspModel {
    pub game: GameId,
    pub import_checksum: u32,
    /// Mesh, portal indices, sky index, stored atmosphere, camera fx and
    /// weather, flags, instance buckets, decorator groups, seam indices.
    pub clusters: Vec<StructureClusterInfo>,
    /// Definition, transform and scale, flags, lightmapping policy, lightmap
    /// texcoord block, cubemap index, world sphere, fade pixels, name.
    pub instances: Vec<InstanceInfo>,
    /// Mesh, compression index, bounds.
    pub definitions: Vec<InstanceDefinitionInfo>,
    pub materials: Vec<TagRef>,
    /// Leaf to cluster.
    pub leaves: Vec<u8>,
    pub markers: Vec<StructureMarker>,
    pub environment_objects: Vec<EnvironmentObject>,
    pub water: Vec<WaterPartRef>,
}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct StructureClusterInfo {}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct InstanceInfo {}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct InstanceDefinitionInfo {}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct StructureMarker {}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct EnvironmentObject {}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct WaterPartRef {}

/// Why a structure, its geometry or its lightmap couldn't be read. Variants
/// beyond these: E-B.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructureError {
    Tag(TagLoadError),
    /// A block or field the reader needs is missing.
    Missing(String),
}

/// A structure BSP's metadata, Halo 3 onward.
pub fn structure_bsp_read(sbsp: &TagFile, game: GameId) -> Result<StructureBspModel, StructureError> {
    let _ = (sbsp, game);
    todo!("E-B")
}
