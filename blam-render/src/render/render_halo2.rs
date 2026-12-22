//! What a frame holds of Halo 2's.

use crate::render::render::ModelGpuFrame;
use blam_sim::geometry::geometry_definitions_halo2::h2_prt_object_lights;

/// What a frame holds of Halo 2's.
#[derive(Clone, Default)]
pub struct H2Frame {
    /// A PRT model's constants on the object path: lit, then in shadow.
    pub prt_clusters: Option<[Vec<[f32; 4]>; 2]>,
    /// The variant shown, whose `sort order`s move its regions among the
    /// transparents; none for a choice of permutations that is no variant.
    pub variant: Option<usize>,
}

/// The frame's PRT constants, once the rest of it is set.
pub fn prepare(frame: &mut ModelGpuFrame) {
    frame.h2.prt_clusters = object_prt_clusters(frame);
}

fn object_prt_clusters(frame: &ModelGpuFrame) -> Option<[Vec<[f32; 4]>; 2]> {
    let prt = frame
        .preview
        .h2
        .prt
        .as_ref()
        .filter(|_| frame.prt && frame.game_shaders && !frame.default_lights)?;
    let (lights, ambient) = h2_prt_object_lights(frame.dx9_object_light());
    Some([
        prt.clusters_lit_by(&lights, ambient),
        prt.clusters_lit_by(&lights[..1], ambient),
    ])
}
