//! The frame's per-view exposure rule.

use blam_sim::game::game_rules::GameRules;
use blam_sim::render::camera_fx_settings::{CameraFxValues, Exposure, ExposureMeter, ExposureRules, Measured, WHITE_POINT_SCALE};
use blam_sim::render::camera_fx_settings_halo4::H4_OBJECT_VIEW_STOPS;
use blam_tags::game::GameId;

use crate::render::render_game_frame::ExposureRule;
use crate::render::views::render_view_frame::{ExposureValue, GameView};

pub struct CameraExposure {
    meter: ExposureMeter,
    white_point: f32,
    default: Exposure,
    untagged: Exposure,
}

impl CameraExposure {
    pub fn of(game: GameId) -> Option<Self> {
        let rules = *GameRules::of(Some(game)).exposure;
        if rules.history == ExposureRules::NONE.history {
            return None;
        }
        let white_point = if game == GameId::HaloReach { 1.0 } else { WHITE_POINT_SCALE };
        let untagged = CameraFxValues::default().exposure;
        let mut default = untagged;
        if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
            default.stops = H4_OBJECT_VIEW_STOPS;
        }
        Some(Self { meter: ExposureMeter::new(rules), white_point, default, untagged })
    }

    fn settings(&mut self, view: &GameView) -> Exposure {
        let camera = match view {
            GameView::Halo1(_) | GameView::Halo2(_) => None,
            GameView::Halo3(view) => Some(&view.camera_effects),
            GameView::Reach(view) => Some(&view.camera_effects),
            GameView::Halo4(view) => Some(&view.camera_effects),
        };
        self.meter.set_movement(camera.and_then(|values| values.exposure_move));
        camera.map_or(self.default, |values| {
            if values.exposure_move.is_none() && values.exposure == self.untagged {
                self.default
            } else {
                values.exposure
            }
        })
    }

    fn value(&self, stops: f32, settled: bool) -> ExposureValue {
        ExposureValue { value: stops.exp2() * self.white_point, stops, settled }
    }
}

impl ExposureRule for CameraExposure {
    fn update(&mut self, measured: &[Measured], _dt: f32, camera_effects: &GameView) -> ExposureValue {
        let settings = self.settings(camera_effects);
        let stops = self.meter.update(&settings, measured);
        self.value(stops, true)
    }

    fn snap(&mut self, measured: &[Measured], camera_effects: &GameView) -> ExposureValue {
        let settings = self.settings(camera_effects);
        let (stops, settled) = self.meter.snap(&settings, measured);
        self.value(stops, settled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_halo4_object_uses_its_fixed_preview_stops_without_readback() {
        let Some(mut rule) = CameraExposure::of(GameId::Halo4) else {
            panic!("Halo 4 has exposure");
        };
        let exposure = rule.snap(&[], &GameView::Halo4(Box::default()));
        assert!(exposure.settled);
        assert_eq!(exposure.stops, H4_OBJECT_VIEW_STOPS);
        assert_eq!(exposure.value, H4_OBJECT_VIEW_STOPS.exp2() * WHITE_POINT_SCALE);
    }
}
