//! What a Halo 4 level draw reads from the level's lighting before any
//! GPU work (Ares `render/lighting_interface`; Halo 4 `c_structure_renderer`
//! and `render_static_lighting`): the lit clear (the game's default and the
//! zone set's override), a cluster part's lit entry, a probe's SH constants
//! and an instance's analytic light. Halo 2 Anniversary multiplayer takes
//! Halo 4's with its own default clear.

use crate::render_methods::render_method_types::Gen3Value;
use crate::scenario::scenario_lightmap_halo4::Halo4Entry;
use crate::structures::structure_lighting_info_halo4::Halo4AnalyticLight;

/// The lit clear (`render_static_lighting`, M 0x1408B8930): ARGB 0x00010408
/// with no zone-set override.
pub const DEFAULT_LIT_CLEAR: [f64; 4] = [1.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0, 0.0];

/// Halo 2 Anniversary multiplayer's lit clear: ARGB 0x002080FF, (32, 128,
/// 255)/255 (`render_static_lighting`, H2AMP MCC Sapien 0x140C71050 and
/// halo2a_tag_test 0x1408B5770; the zone-set rule around it is Halo 4's).
pub const HALO2AMP_LIT_CLEAR: [f64; 4] = [32.0 / 255.0, 128.0 / 255.0, 1.0, 0.0];

/// The game's default lit clear: Halo 4's or H2AMP's.
pub fn default_lit_clear(game: blam_tags::game::GameId) -> [f64; 4] {
    match game {
        blam_tags::game::GameId::Halo2Amp => HALO2AMP_LIT_CLEAR,
        _ => DEFAULT_LIT_CLEAR,
    }
}

/// `render_static_lighting`'s zone-set rule (H2AMP MCC Sapien 0x140C71050,
/// Halo 4's the same): the current zone set's `override sky clear color`
/// (bit 4) clears to its `sky clear color` taken through
/// `gamma_to_linear` (Sapien 0x1404F8880: each channel saturated, then
/// `pow(x, 2.2)`), alpha 0; otherwise the default, or black on map ids
/// 12000 and 12100. Bit 3 `disable sky clearing` skips the clear in the
/// game; the frame here always clears (no H2AMP zone set sets it).
pub fn zone_set_lit_clear(default: [f64; 4], override_sky: Option<[f32; 3]>, map_id: i32) -> [f64; 4] {
    match override_sky {
        Some(c) => {
            let linear = |x: f32| f64::from(x.clamp(0.0, 1.0)).powf(2.2);
            [linear(c[0]), linear(c[1]), linear(c[2]), 0.0]
        }
        None if map_id == 12000 || map_id == 12100 => [0.0; 4],
        None => default,
    }
}


/// A cluster part's entry (`render_cluster_mesh_part`, M 0x14088C6F0): with
/// a valid lightmap and a material not `rmfl`, per vertex where the part
/// says so, else per pixel; without one, the mesh's lighting policy (which
/// for every sampled sbsp mesh is `vertex color`).
pub fn cluster_entry(lightmapped: bool, per_vertex_part: bool) -> Halo4Entry {
    match (lightmapped, per_vertex_part) {
        (false, _) => Halo4Entry::VertexColorLighting,
        (true, true) => Halo4Entry::StaticPerVertex,
        (true, false) => Halo4Entry::StaticPerPixel,
    }
}



/// `ps_model_sh_lighting[8]` for a structure instance's probe `sh`, as
/// `update_cluster_instance_stream_and_determine_lighting_attributes` (M
/// `0x14088ECB0`) sets it: `SetLightmapSHConstants(sh, NULL, 1.0)` (M
/// `0x1408C38F0`), no normal, the confidence 1, so row 7 is `(0, 0, −1, 0)`.
pub fn probe_sh_constants(sh: &crate::scenario::scenario_lightmap_halo4::Sh27) -> [[f32; 4]; 8] {
    crate::render::render_objects_static_lighting_halo4::halo4_pack_sh_constants(sh, None, 1.0)
}

/// `c_structure_renderer::SetAnalyticLightConstants` (M `0x14088AD70`) for
/// one instance's light: the five vectors at id `0x22000F`
/// (`GetAnalyticLightData`): `ps_analytic_light_position` the `stli`
/// instance's origin (w 0), `ps_analytic_light_intensity` its colour ×
/// intensity (w 0, de-gammaed for Analytic instances), the gobo rows (zero:
/// no gobo, so `ps_boolean_using_analytic_light_gobo` stays 0); and
/// `ps_boolean_using_analytic_light` (boolean 1) set. No light: none of it
/// (the booleans 0, the vectors zero, so `add_analytic_light_to_light_data`
/// adds nothing).
pub fn analytic_light_value(light: Option<&Halo4AnalyticLight>, name: &str) -> Option<Gen3Value> {
    match (name, light) {
        ("ps_boolean_using_analytic_light", light) => Some(Gen3Value::Integer(i32::from(light.is_some()))),
        ("ps_analytic_light_position", Some(l)) => Some(Gen3Value::Floats([l.vector[0], l.vector[1], l.vector[2], 0.0])),
        ("ps_analytic_light_intensity", Some(l)) => Some(Gen3Value::Floats([l.colour[0], l.colour[1], l.colour[2], 0.0])),
        ("ps_analytic_light_position" | "ps_analytic_light_intensity", None) => Some(Gen3Value::Floats([0.0; 4])),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The zone set's override colour, gamma to linear; the default without
    /// it (the control); black on the two reserved map ids.
    #[test]
    fn the_zone_set_picks_the_lit_clear() {
        let c = zone_set_lit_clear(HALO2AMP_LIT_CLEAR, Some([0.5, 1.5, -1.0]), 15030);
        assert!((c[0] - 0.5f64.powf(2.2)).abs() < 1e-6 && c[1] == 1.0 && c[2] == 0.0 && c[3] == 0.0, "{c:?}");
        assert_eq!(zone_set_lit_clear(HALO2AMP_LIT_CLEAR, None, 15030), HALO2AMP_LIT_CLEAR, "control");
        assert_eq!(zone_set_lit_clear(HALO2AMP_LIT_CLEAR, None, 12000), [0.0; 4]);
    }
}
