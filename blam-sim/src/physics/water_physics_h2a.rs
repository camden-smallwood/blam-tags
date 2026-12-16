//! Halo 2 Anniversary MP's water volumes (`structure_design`'s `physics /
//! water instances block`) and the one the camera is in
//! (`c_water_renderer::setup_for_frame`; from Baboon's
//! `next/games/halo4/h2a_water`). Halo 4's water physics share the layout;
//! only Halo 2 Anniversary MP's renderer reads it for the underwater pass.

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_loader::TagLoader;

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
pub fn read_water_volumes(reader: &TagLoader, scenario: &str) -> Vec<H2aWaterVolume> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A point inside every plane of a volume with an up-facing plane is
    /// under water. The controls: a point above
    /// the surface plane, and a volume with no up-facing plane (a wall
    /// only), are not.
    #[test]
    fn the_camera_is_under_water_inside_a_volumes_planes() {
        let water = H2aWaterVolume {
            // x in −10..10, z in −14.7..−4.7 (the surface's normal up).
            planes: vec![[1.0, 0.0, 0.0, 10.0], [-1.0, 0.0, 0.0, 10.0], [0.0, 0.0, 1.0, -4.7], [0.0, 0.0, -1.0, 14.7]],
            fog_colour: [0.1, 0.2, 0.3],
            murkiness: 0.8,
        };
        let walls = H2aWaterVolume { planes: vec![[1.0, 0.0, 0.0, 10.0], [-1.0, 0.0, 0.0, 10.0]], ..water };
        let volumes = [walls, water.clone()];
        assert_eq!(camera_volume(&volumes, [0.0, 5.0, -8.0]), Some(&water));
        assert_eq!(camera_volume(&volumes, [0.0, 5.0, -2.7]), None, "control: above the surface");
        assert_eq!(camera_volume(&volumes[..1], [0.0, 5.0, -8.0]), None, "control: a volume without a surface");
    }
}
