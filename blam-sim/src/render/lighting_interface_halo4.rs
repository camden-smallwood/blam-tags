//! What a Halo 4 level draw reads from the level's lighting before any
//! GPU work (Ares `render/lighting_interface`; Halo 4 `c_structure_renderer`
//! and `render_static_lighting`): the lit clear (the game's default and the
//! zone set's override), a cluster part's lit entry, a probe's SH constants
//! and the analytic light of an instance or an object with its gobo. Halo 2
//! Anniversary multiplayer takes Halo 4's with its own default clear.

use blam_tags::game::GameId;

use crate::scenario::scenario_lightmap_halo4::Halo4Entry;
use crate::structures::structure_lighting_info_halo4::{Halo4AnalyticLight, Halo4LightMode, Halo4LightingInfo, degamma};

/// The lit clear (`render_static_lighting`, M 0x1408B8930): ARGB 0x00010408
/// with no zone-set override.
pub const DEFAULT_LIT_CLEAR: [f64; 4] = [1.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0, 0.0];

/// Halo 2 Anniversary multiplayer's lit clear: ARGB 0x002080FF, (32, 128,
/// 255)/255 (`render_static_lighting`, H2AMP MCC Sapien 0x140C71050 and
/// halo2a_tag_test 0x1408B5770; the zone-set rule around it is Halo 4's).
pub const HALO2AMP_LIT_CLEAR: [f64; 4] = [32.0 / 255.0, 128.0 / 255.0, 1.0, 0.0];

/// The game's default lit clear: Halo 4's or H2AMP's.
pub fn default_lit_clear(game: GameId) -> [f64; 4] {
    if game == GameId::Halo2Amp { HALO2AMP_LIT_CLEAR } else { DEFAULT_LIT_CLEAR }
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

/// The baked analytic light of an instance or an object as a draw reads it:
/// `c_structure_renderer::SetAnalyticLightConstants` (M `0x14088AD70`; objects
/// S `0x140C4E760`) with the rows of `GetAnalyticLightData` (S `0x140C4CD80`,
/// halo4_tag_test `0x1408C2550`).
///
/// - 0: `ps_analytic_light_position`, the `stli` instance's origin; w 0.
/// - 1: `ps_analytic_light_intensity`, color x intensity; w 0.
/// - 2 to 4: `ps_analytic_light_gobo_rotation_matrix_0` to `_2`.
/// - 5: x `ps_boolean_using_analytic_light`, y
///   `ps_boolean_using_analytic_light_gobo` (S `0x140C4E3C0`, which binds the
///   gobo's cube map too).
/// - 6 and 7: 0.
///
/// The definition's intensity and gobo rotation run with the game's clock, as
/// those of a light created at time 0. `info` is that of the light's BSP;
/// without it the light keeps the color it was baked with. No light: all 0, so
/// `add_analytic_light_to_light_data` adds nothing. The sun is never this
/// light: `ps_boolean_using_floating_sun` turns it on.
pub fn analytic_light_rows(light: Option<&Halo4AnalyticLight>, info: Option<&Halo4LightingInfo>, game_seconds: f32) -> [[f32; 4]; 8] {
    let mut rows = [[0.0; 4]; 8];
    let Some(light) = light.filter(|light| !light.is_sun) else { return rows };
    let placed = info.and_then(|info| {
        let instance = info.instances.get(usize::try_from(light.index).ok()?)?;
        Some((instance, info.definitions.get(light.definition? as usize)?))
    });
    let mut color = light.colour;
    if let Some((instance, definition)) = placed {
        let now = definition.at(game_seconds, 0.0);
        // The stored color holds the intensity at time 0, and for an object the
        // share of the authored probe too.
        color = if definition.intensity == 0.0 {
            let base = if instance.mode == Halo4LightMode::Analytic { degamma(definition.color) } else { definition.color };
            base.map(|channel| channel * now.intensity)
        } else {
            color.map(|channel| channel * (now.intensity / definition.intensity))
        };
        if definition.gobo.is_some() {
            rows[2..5].copy_from_slice(&gobo_rotation(instance.forward, now.gobo_placement.rotation));
            rows[5][1] = 1.0;
        }
    }
    let ([x, y, z], [r, g, b]) = (light.vector, color);
    rows[0] = [x, y, z, 0.0];
    rows[1] = [r, g, b, 0.0];
    rows[5][0] = 1.0;
    rows
}

/// The turn about `axis` by `angle` radians, right-handed, a row for each of
/// the shader's three constants (S `0x1404BBF70`).
fn gobo_rotation([x, y, z]: [f32; 3], angle: f32) -> [[f32; 4]; 3] {
    let (s, c) = angle.sin_cos();
    let d = 1.0 - c;
    [
        [(1.0 - x * x) * c + x * x, x * y * d - z * s, z * x * d + y * s, 0.0],
        [x * y * d + z * s, (1.0 - y * y) * c + y * y, z * y * d - x * s, 0.0],
        [z * x * d - y * s, z * y * d + x * s, (1.0 - z * z) * c + z * z, 0.0],
    ]
}

#[cfg(test)]
mod tests {
    use blam_tags_definitions::runtime::TagReference;

    use super::*;
    use crate::structures::structure_lighting_info_halo4::{Halo4GoboPlacement, Halo4LightDefinition, Halo4LightInstance};

    /// The zone set's override colour, gamma to linear; the default without
    /// it (the control); black on the two reserved map ids.
    #[test]
    fn the_zone_set_picks_the_lit_clear() {
        let c = zone_set_lit_clear(HALO2AMP_LIT_CLEAR, Some([0.5, 1.5, -1.0]), 15030);
        assert!((c[0] - 0.5f64.powf(2.2)).abs() < 1e-6 && c[1] == 1.0 && c[2] == 0.0 && c[3] == 0.0, "{c:?}");
        assert_eq!(zone_set_lit_clear(HALO2AMP_LIT_CLEAR, None, 15030), HALO2AMP_LIT_CLEAR, "control");
        assert_eq!(zone_set_lit_clear(HALO2AMP_LIT_CLEAR, None, 12000), [0.0; 4]);
    }

    /// Light 0 of a BSP with one definition: green at half intensity, with a
    /// gobo that stands a quarter turn about the vertical.
    fn lamp(gobo: Option<TagReference>) -> (Halo4AnalyticLight, Halo4LightingInfo) {
        let definition = Halo4LightDefinition {
            color: [0.0, 1.0, 0.0],
            intensity: 0.5,
            gobo,
            gobo_placement: Halo4GoboPlacement { rotation: std::f32::consts::FRAC_PI_2, ..Halo4GoboPlacement::default() },
            ..Halo4LightDefinition::default()
        };
        let instance = Halo4LightInstance { definition: Some(0), mode: Halo4LightMode::Analytic, forward: [0.0, 0.0, 1.0], ..Halo4LightInstance::default() };
        let light = Halo4AnalyticLight { vector: [1.0, 2.0, 3.0], colour: [0.0, 0.5, 0.0], is_sun: false, index: 0, definition: Some(0) };
        (light, Halo4LightingInfo { definitions: vec![definition], instances: vec![instance] })
    }

    /// A lamp gives its place, its color and its gobo's turn: after a quarter
    /// turn the first row takes the world's -y. The control has no gobo.
    #[test]
    fn a_lamp_gives_its_rows() {
        let gobo = TagReference { group: None, path: r"levels\test\gobo".to_owned() };
        let (light, info) = lamp(Some(gobo));
        let rows = analytic_light_rows(Some(&light), Some(&info), 12.0);
        assert_eq!(rows[..2], [[1.0, 2.0, 3.0, 0.0], [0.0, 0.5, 0.0, 0.0]]);
        for (row, expected) in rows[2..5].iter().zip([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]) {
            assert!(row.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6), "{row:?} against {expected:?}");
        }
        assert_eq!(rows[5..], [[1.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]);

        let (light, info) = lamp(None);
        let plain = analytic_light_rows(Some(&light), Some(&info), 12.0);
        assert_eq!(plain[2..], [[0.0; 4], [0.0; 4], [0.0; 4], [1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]);
    }

    /// No light and the sun give nothing; a light whose BSP is not at hand
    /// keeps its baked color.
    #[test]
    fn only_a_lamp_is_an_analytic_light() {
        let (light, info) = lamp(None);
        let sun = Halo4AnalyticLight { is_sun: true, index: 0xFFFF, definition: None, ..light };
        assert_eq!(analytic_light_rows(None, Some(&info), 0.0), [[0.0; 4]; 8]);
        assert_eq!(analytic_light_rows(Some(&sun), Some(&info), 0.0), [[0.0; 4]; 8]);
        assert_eq!(analytic_light_rows(Some(&light), None, 0.0)[1], [0.0, 0.5, 0.0, 0.0]);
    }
}
