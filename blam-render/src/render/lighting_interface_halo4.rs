//! Halo 4's engine constants around an object with no level (`docs/h4-preview-research/
//! lighting.md`): the default lighting `c_lighting_interface::
//! setup_default_lighting(true)` leaves in the constants (X360 0x82A72368,
//! MCC `sub_1408C3E60`), exposure, and the final composite.

use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::render::render::ModelGpuFrame;
use blam_sim::render::camera_fx_settings_halo4::{H4_DARK_MULTIPLIER, H4_OBJECT_VIEW_STOPS, h4_exposure};
use blam_sim::render::render_objects_static_lighting_halo4::{default_sh, h4_illum_scale, h4_turned_vmf};
use blam_sim::scenario::scenario_lightmap_halo4::DEFAULT_LIGHTING;
/// Both shader stages receive the scaled value for the dark target and
/// the full value (H4 MCC `0x140858AD0`, H2AMP Sapien `0x140BFE430`).
pub(crate) fn self_illum_exposure(exposure: f32, illum: f32) -> [f32; 4] {
    let full = exposure * illum;
    [illum, full / H4_DARK_MULTIPLIER, full, 1.0]
}

/// A Halo 4 engine constant's value for an object here, by name.
/// Halo 4's `FrameValues` (`crate::rasterizer::hlsl_constant_mapping_gen3`):
/// its engine constants have names of their own, and none fall back to
/// Halo 3's.
pub fn h4_frame_values(
    frame: &ModelGpuFrame,
    name: &str,
    _size: [i32; 2],
    _stops: f32,
) -> Option<Gen3Value> {
    if name == "ps_lighting_constants" && frame.light_follows_camera {
        let camera = crate::rasterizer::hlsl_constant_mapping_gen3::camera_to_world(frame);
        let backward = [camera[2], camera[6], camera[10]];
        return Some(Gen3Value::FloatArray(h4_turned_vmf(backward).to_vec()));
    }
    h4_frame_value(name)
}

pub fn h4_frame_value(name: &str) -> Option<Gen3Value> {
    let floats = |value: [f32; 4]| Some(Gen3Value::Floats(value));
    match name {
        "ps_lighting_constants" => Some(Gen3Value::FloatArray(DEFAULT_LIGHTING.to_vec())),
        "ps_model_sh_lighting" => Some(Gen3Value::FloatArray(default_sh())),
        // `setup_render_target_globals_with_exposure`: (e / 2^Y, 2^Y, e, alpha).
        "ps_view_exposure" | "vs_view_exposure" => {
            let exposure = h4_exposure(H4_OBJECT_VIEW_STOPS);
            floats([
                exposure / H4_DARK_MULTIPLIER,
                H4_DARK_MULTIPLIER,
                exposure,
                1.0,
            ])
        }
        "ps_view_self_illum_exposure" | "vs_view_self_illum_exposure" => {
            let illum = h4_illum_scale(H4_OBJECT_VIEW_STOPS);
            floats(self_illum_exposure(h4_exposure(H4_OBJECT_VIEW_STOPS), illum))
        }
        // Uncompressed: the preview's vertices are already in model units.
        "vs_mesh_position_compression_scale" => floats([1.0, 1.0, 1.0, 0.0]),
        "vs_mesh_position_compression_offset" => floats([0.0; 4]),
        "vs_mesh_uv_compression_scale_offset" => floats([1.0, 1.0, 0.0, 0.0]),
        // No level: no sun, no analytic light, no floating shadow, no
        // lightmap (written only by `setup_object_lighting_for_pass`, which
        // returns first). Their constants stay zero [inferred for MCC: O3].
        "ps_boolean_using_floating_sun"
        | "ps_boolean_using_analytic_light"
        | "ps_boolean_using_analytic_light_gobo"
        | "ps_boolean_using_static_lightmap_only" => Some(Gen3Value::Integer(0)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_stages_keep_the_full_and_scaled_self_illumination() {
        use crate::render::views::render_player_view_halo4::H4Exposure;
        let preview = H4Exposure::preview();
        for name in ["ps_view_self_illum_exposure", "vs_view_self_illum_exposure"] {
            let Some(Gen3Value::Floats(v)) = h4_frame_value(name) else { panic!("{name}") };
            let full = h4_exposure(H4_OBJECT_VIEW_STOPS) * h4_illum_scale(H4_OBJECT_VIEW_STOPS);
            assert_eq!(v, [h4_illum_scale(H4_OBJECT_VIEW_STOPS), full / 8.0, full, 1.0]);
            assert_eq!(preview.value(name), Some(Gen3Value::Floats(v)));
            let level = H4Exposure::new(1.5, 0.25);
            let full = h4_exposure(1.5) * 0.25;
            assert_eq!(level.value(name), Some(Gen3Value::Floats([0.25, full / 8.0, full, 1.0])));
        }
    }

    #[test]
    fn exposure_at_zero_stops_is_the_settings_scale() {
        assert!((h4_exposure(0.0) - 0.669_433).abs() < 1e-6);
        assert!((h4_exposure(1.0) - 2.0 * 0.669_433).abs() < 1e-5);
        let Some(Gen3Value::Floats(exposure)) = h4_frame_value("ps_view_exposure") else {
            panic!()
        };
        assert_eq!(exposure[1], 8.0);
        let expected = h4_exposure(H4_OBJECT_VIEW_STOPS);
        assert!(
            (exposure[0] * exposure[1] - expected).abs() < 1e-6,
            "the dark target times its multiplier is the exposure"
        );
    }
}
