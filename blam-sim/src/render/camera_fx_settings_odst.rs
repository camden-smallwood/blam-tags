//! ODST's camera effects: Halo 3's ([`camera_fx_settings`](super::camera_fx_settings)) with the one
//! difference ODST's `c_camera_fx_values::update` (Sapien `0x140889180`,
//! against Ares `render/camera_fx_settings.cpp:616`) shows, a fifth source: `choose_valid_parameter`
//! (`0x1408884C0`) walks script → **the vision mode's `camera fx overlay`** →
//! cluster palette tag → scenario → globals default. The overlay is passed only
//! while the screen effect's vision mode is above 0.9
//! (`c_player_view::setup_camera_fx_parameters(boost, vision > 0.9)`,
//! `0x140878310`); the tag is the scenario's `vision mode override`, else
//! `rasterizer_globals`' `Vision Mode Settings` (the ODST VISR settings' `vision_mode_path`).
//!
//! ODST's tag has no SSAO, colour grading or light shafts. The exposure maths, the bloom chain and the
//! still view's clamp are Halo 3's (the same `2^S / 1.4938016`).

#[cfg(test)]
mod tests {
    use super::super::camera_fx_settings::{CameraFxLayer, Exposure, ExposureRules, PaletteOverride, Param, choose_values};

    #[test]
    fn vision_precedes_cluster_and_falls_through_by_parameter() {
        let mut overlay = CameraFxLayer::engine_defaults();
        overlay.exposure = Param::new(false, Exposure { stops: -1.0, ..overlay.exposure.value });
        overlay.exposure_sensitivity = Param::new(true, 0.2);
        let mut cluster = CameraFxLayer::engine_defaults();
        cluster.exposure_sensitivity = Param::new(false, 0.6);
        let values = choose_values(&[Some(&overlay), Some(&cluster)], None, &ExposureRules::ODST);
        assert_eq!(values.exposure.stops, -1.0);
        assert_eq!(values.exposure_sensitivity, 0.6);
        assert!(!values.ssao.enabled && !values.grading.enabled && !values.lightshafts.enabled);
    }

    #[test]
    fn odst_reads_the_palettes_bloom_and_forced_exposure() {
        let palette = PaletteOverride::from_bits(0x09, -3.0, (0.0, 0.0), 1.5, 0.0);
        let odst = choose_values(&[], Some(&palette), &ExposureRules::ODST);
        assert_eq!((odst.bloom_inherent, odst.bloom_intensity), (1.5, 0.0));
        assert_eq!(odst.exposure.stops, -3.0);
    }
}
