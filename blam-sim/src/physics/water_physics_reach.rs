//! Reach's water volumes (REACH-RIPPLE): its scenario's `structure designs`
//! (not Halo 3's `structure bsps[]/structure design`), each instance's flow
//! its `flow velocity` as stored (the result
//! `water_physics_test_sphere_result_write`, `0x83011858`, copies from the
//! instance's word 1), and its underwater fog the instance's. Every design
//! the scenario names is taken as active, as `rain_reach`'s occluders take
//! them `[inferred]`; Reach's `water_physics_test_primitive` (the
//! per-instance sphere test) is taken as Halo 3's
//! ([`WaterVolumes::test_sphere`]).

use blam_tags::TagStruct;

use crate::physics::water_physics::{WaterVolume, WaterVolumes};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;

fn point(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let p = s.read_point3d(name);
    [p.x, p.y, p.z]
}

/// One `structure_design`'s water instances (`physics/water instances
/// block`, `s_structure_physics_water_instance`, 84 bytes): its group's
/// name, its planes, its debug triangles' corners, and its `flow velocity`
/// as the instance's flow. `design` stands in [`WaterVolume::bsp`].
fn read_reach_design(root: &TagStruct<'_>, design: u8, out: &mut Vec<WaterVolume>) {
    let groups: Vec<Option<String>> = root
        .field_path("physics/water groups block")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|g| g.read_string_id("name")).collect())
        .unwrap_or_default();
    let Some(instances) = root.field_path("physics/water instances block").and_then(|f| f.as_block()) else { return };
    for instance in instances.iter() {
        let group = usize::try_from(instance.read_block_index("group")).ok().and_then(|g| groups.get(g).cloned().flatten());
        let planes = instance
            .field("water planes block")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|e| {
                        let p = e.read_plane3d("plane");
                        [p.i, p.j, p.k, p.d]
                    })
                    .collect()
            })
            .unwrap_or_default();
        let debug_points = instance
            .field("water debug triangles block")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().flat_map(|t| ["point0", "point1", "point2"].map(|n| point(&t, n))).collect())
            .unwrap_or_default();
        let flow = instance.read_vec3("flow velocity");
        // `scenario_position_underwater` (the 360's 0x82D195D8): the
        // instance's `fog color` (r, g, b) and `fog murkiness`.
        let fog = match instance.field("fog color").and_then(|field| field.value()) {
            Some(blam_tags::TagFieldData::RealArgbColor(color)) => instance.read_real("fog murkiness").map(|murkiness| ([color.red, color.green, color.blue], murkiness)),
            _ => None,
        };
        out.push(WaterVolume { bsp: design, group, planes, debug_points, velocity: [flow.i, flow.j, flow.k], fog });
    }
}

/// The water volumes of `scenario`'s structure designs (every one it
/// names, in block order), with no underwater settings (Reach
/// keeps its fog on the instance, which this does not read).
pub fn reach_water_volumes_read(p: &BackendTags, scenario: &str) -> WaterVolumes {
    // `setup_for_frame` (the 360's 0x8277E4B8): the frame's murkiness × log2 e.
    let mut out = WaterVolumes { murkiness_scale: Some(std::f32::consts::LOG2_E), ..WaterVolumes::default() };
    let designs: Vec<String> = match p.read_tag("scenario", scenario) {
        Ok(tag) => tag
            .root()
            .field("structure designs")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().filter_map(|e| e.read_tag_ref_path("structure design")).filter(|path| !path.is_empty()).collect())
            .unwrap_or_default(),
        Err(error) => {
            out.warnings.push(format!("reach water volumes: {scenario} did not read: {error:?}"));
            return out;
        }
    };
    for (index, path) in designs.iter().enumerate() {
        match p.read_tag("structure_design", path) {
            Ok(design) => read_reach_design(&design.root(), u8::try_from(index).unwrap_or(u8::MAX), &mut out.instances),
            Err(error) => out.warnings.push(format!("reach water volumes: {path} did not read: {error:?}")),
        }
    }
    out
}

/// [`reach_water_volumes_read`] for `level`'s scenario.
pub fn reach_water_volumes_load(p: &BackendTags, level: &Level) -> WaterVolumes {
    reach_water_volumes_read(p, &level.scenario.path)
}

