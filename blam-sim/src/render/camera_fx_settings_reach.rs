//! Reach's load-time camera effects fixups.

use super::camera_fx_settings::{CameraFxSettings, camera_fx_settings_postprocess_with};

pub(super) fn postprocess(settings: &mut CameraFxSettings) {
    // Reach Sapien 0x140B305F0 sets a minimum delay of two 60 Hz steps.
    camera_fx_settings_postprocess_with(settings, false, 30);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_delays_exposure_at_least_two_meter_steps() {
        let mut settings = CameraFxSettings::default();
        postprocess(&mut settings);
        assert_eq!(settings.exposure.auto_exposure_delay, 1.0 / 30.0);
        settings.exposure.auto_exposure_delay = 0.5;
        postprocess(&mut settings);
        assert_eq!(settings.exposure.auto_exposure_delay, 0.5);
    }
}
