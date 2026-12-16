//! Halo 2 Anniversary multiplayer's water volumes: a scenario's
//! `structure_design` water instances and the one the camera is in
//! (`c_water_renderer::setup_for_frame`). Reach reads the same block with
//! more of it (`water_physics_reach`); these keep only what H2AMP's
//! underwater pass reads.

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_loader::TagReader;

/// One `structure_design` water volume (`physics / water instances block`):
/// its planes, fog colour and murkiness.
#[derive(Debug, Clone, PartialEq)]
pub struct H2aWaterVolume {
    /// `(i, j, k, d)`: inside where `n·p − d ≤ 0`.
    pub planes: Vec<[f32; 4]>,
    pub fog_colour: [f32; 3],
    pub murkiness: f32,
}

/// The scenario's water volumes: every `structure designs[]` tag's
/// `physics / water instances block`, in order.
pub fn read_water_volumes(reader: &TagReader, scenario: &str) -> Vec<H2aWaterVolume> {
    let Ok(scenario) = reader.load(scenario, "scenario", *b"scnr") else { return Vec::new() };
    let mut out = Vec::new();
    for design in elements(scenario.root(), "structure designs") {
        let Some(path) = design.read_tag_ref_path("structure design").filter(|path| !path.is_empty()) else { continue };
        let Ok(tag) = reader.load(&path, "structure_design", *b"sddt") else { continue };
        let Some(physics) = tag.root().field("physics").and_then(|field| field.as_struct()) else { continue };
        for instance in elements(physics, "water instances block") {
            let planes = elements(instance, "water planes block")
                .iter()
                .map(|plane| {
                    let p = plane.read_plane3d("plane");
                    [p.i, p.j, p.k, p.d]
                })
                .collect();
            let fog_colour = match instance.field("fog color").and_then(|field| field.value()) {
                Some(blam_tags::TagFieldData::RealArgbColor(c)) => [c.red, c.green, c.blue],
                _ => [0.0; 3],
            };
            out.push(H2aWaterVolume { planes, fog_colour, murkiness: instance.read_real("fog murkiness").unwrap_or(0.0) });
        }
    }
    out
}

/// The volume the camera at `p` is in (`c_water_renderer::setup_for_frame`
/// A 0x14089E8C0 → A 0x1400A0AE0 → A 0x14016E3C0 with radius 0): the first
/// whose every plane has `n·p − d ≤ 0` and which has a plane facing up
/// (`k > 0.001`, its surface). MCC also needs the point inside the
/// instance's bounds (+60, A 0x1400B0360); every kit tag stores them 0..0
/// and no fill was found in halo2a_tag_test, so they are taken to enclose
/// the planes' volume (the water physics could not work otherwise).
pub fn camera_volume(volumes: &[H2aWaterVolume], p: [f32; 3]) -> Option<&H2aWaterVolume> {
    volumes.iter().find(|volume| {
        !volume.planes.is_empty()
            && volume.planes.iter().all(|q| q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - q[3] <= 0.0)
            && volume.planes.iter().any(|q| q[2] > 0.001)
    })
}

/// Constant 0x900001 (`WaterRipplePS` c1): the murkiness × log2(e)
