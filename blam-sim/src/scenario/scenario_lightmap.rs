//! The lightmap: `sLdT` and `Lbsp` records, and the choice of a valid copy
//! (Ares `scenario/scenario_lightmap_definitions.cpp`). Halo 3, ODST, Reach
//! and Halo 4; Halo CE and Halo 2 are read with their structure. Owned by
//! package E-B.

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::render_model::PerInstanceLightmapUvs;

use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::structures::structures::{StructureBspModel, StructureError};
use crate::tag_files::TagRef;

/// How a BSP is lit, by family.
#[derive(Debug, Clone)]
pub enum LightmapKind {
    Halo1Pages { bitmap: TagRef },
    Halo2 { bitmaps: TagRef, truecolor: Option<TagRef> },
    Halo3Sh { lightprobe: TagRef, intensity: TagRef, compression: [[f32; 4]; 5] },
    ReachDualVmf { a: TagRef, b: TagRef, scale: f32 },
    Halo4Vmf { textures: Vec<TagRef> },
}

/// One BSP's lightmap.
#[derive(Debug, Clone)]
pub struct LightmapBsp {
    pub kind: LightmapKind,
    pub clusters: Vec<LightmapRecord>,
    pub instances: Vec<LightmapRecord>,
    pub per_vertex: Vec<PerVertexBlock>,
    pub probes: Vec<Sh9Rgb>,
    pub airprobes: Vec<AirProbe>,
    pub scenery_probes: Vec<ObjectProbe>,
    pub machine_probes: Vec<ObjectProbe>,
    pub per_instance_uvs: Vec<PerInstanceLightmapUvs>,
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
    pub kind: LightmapRecordKind,
}

/// A per-vertex lighting block: 15 halves a vertex, raw. Fields beyond
/// these: E-B.
#[derive(Debug, Clone, Default)]
pub struct PerVertexBlock {
    pub halves: Vec<u16>,
}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct AirProbe {}

/// Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct ObjectProbe {}

/// Whether `lbsp` is a valid copy for `sbsp`: checksum, mesh counts, both
/// bitmaps set.
pub fn lightmap_bsp_valid(sbsp: &StructureBspModel, lbsp: &TagFile) -> bool {
    let _ = (sbsp, lbsp);
    todo!("E-B")
}

/// A BSP's lightmap from its `Lbsp` tag.
pub fn lightmap_bsp_read(lbsp: &TagFile, game: GameId) -> Result<LightmapBsp, StructureError> {
    let _ = (lbsp, game);
    todo!("E-B")
}
