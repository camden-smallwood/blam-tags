//! Halo CE structure BSPs read natively: metadata, geometry from the
//! uncompressed vertex blob (56 + 20 bytes a vertex) and the lightmap pages.
//! No Ares counterpart. Owned by package E-B.

use blam_tags::TagFile;

use crate::geometry::geometry_definitions::LevelGeometry;
use crate::scenario::scenario_lightmap::LightmapBsp;
use crate::structures::structures::{StructureBspModel, StructureError};

/// A Halo CE structure BSP with its geometry and lightmap.
pub fn structure_bsp_read_halo1(sbsp: &TagFile) -> Result<(StructureBspModel, LevelGeometry, LightmapBsp), StructureError> {
    let _ = sbsp;
    todo!("E-B")
}
