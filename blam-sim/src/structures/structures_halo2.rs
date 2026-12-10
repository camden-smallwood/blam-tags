//! Halo 2 structure BSPs read natively: metadata, section geometry (the
//! lightmap tag's copy where its checksum matches, parts as lists) and the
//! lightmap. No Ares counterpart. Owned by package E-B.

use blam_tags::TagFile;

use crate::geometry::geometry_definitions::LevelGeometry;
use crate::scenario::scenario_lightmap::LightmapBsp;
use crate::structures::structures::{StructureBspModel, StructureError};

/// A Halo 2 structure BSP with its geometry and lightmap (`ltmp`).
pub fn structure_bsp_read_halo2(sbsp: &TagFile, ltmp: Option<&TagFile>) -> Result<(StructureBspModel, LevelGeometry, LightmapBsp), StructureError> {
    let _ = (sbsp, ltmp);
    todo!("E-B")
}
