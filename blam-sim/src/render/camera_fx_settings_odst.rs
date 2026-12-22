//! ODST's camera effects: Halo 3's ([`camera_fx_settings`](super::camera_fx_settings)) with the two
//! differences ODST's `c_camera_fx_values::update` (`0x14091C830`, against
//! Ares `render/camera_fx_settings.cpp:616`) shows, 1-odst-level.md 4.6:
//!
//! - a fifth source: `choose_valid_parameter` (`0x14091B950`) walks script →
//!   **the vision mode's `camera fx overlay`** → cluster palette tag →
//!   scenario → globals default. The overlay is passed only while the
//!   screen effect's vision mode is above 0.9
//!   (`c_player_view::setup_camera_fx_parameters(boost, vision > 0.9)`,
//!   `0x14093A8F0`); the tag is the scenario's `vision mode override`, else
//!   `rasterizer_globals`' `Vision Mode Settings` (the ODST VISR settings' `vision_mode_path`).
//! - the palette entry's `override inherent bloom` / `bloom intensity` are
//!   never read (Ares `:681`, `:693` apply them in Halo 3).
//!
//! ODST's tag has no SSAO, colour grading or light shafts, which the Halo 3
//! frame does not draw either. The exposure maths, the bloom chain and the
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
    fn odst_ignores_palette_bloom_but_honors_forced_exposure() {
        let palette = PaletteOverride::from_bits(0x09, -3.0, (0.0, 0.0), 1.5, 0.0);
        let odst = choose_values(&[], Some(&palette), &ExposureRules::ODST);
        let halo3 = choose_values(&[], Some(&palette), &ExposureRules::HALO3);
        assert_eq!((odst.bloom_inherent, odst.bloom_intensity), (0.06, 1.0));
        assert_eq!((halo3.bloom_inherent, halo3.bloom_intensity), (1.5, 0.0));
        assert_eq!(odst.exposure.stops, -3.0);
    }
}
