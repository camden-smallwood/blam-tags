//! Per-view weather feeds. The game that owns a population also owns its clock.

use std::sync::Arc;

use blam_sim::sky_atm::weather_shelter::WeatherShelter;

use crate::render::render_frame_ids::TargetId;
use crate::render::render_quad_batches::QuadList;
use crate::render::render_weather_halo2::Halo2WeatherState;

use super::rain_reach::{RainParameters, ReachRainState};
use super::weather_particle_systems::Halo3WeatherState;
use super::weather_particle_systems_halo1::CeWeatherState;

pub use super::weather_particle_systems::Halo3Weather;

pub enum WeatherDraw {
    Quads { feed: Arc<QuadList>, weight: f32 },
    System { set: u32, weight: f32 },
    Rain { constants: [[f32; 4]; 8], count: u32 },
}

pub enum ShelterMap {
    Gpu(TargetId),
    Cpu(Arc<WeatherShelter>),
}

#[derive(Default)]
pub struct WeatherState {
    pub(crate) halo1: CeWeatherState,
    pub(crate) halo2: Halo2WeatherState,
    pub(super) gen3: Halo3WeatherState,
    pub(super) reach: ReachRainState,
}

/// The per-window wetness accumulator (Reach MCC 0x140B6A240).
#[derive(Default)]
pub(super) struct WetnessEase {
    time: Option<f64>,
    amount: f32,
}

impl WetnessEase {
    pub(super) fn advance(&mut self, time: f64, rain: &RainParameters) -> f32 {
        let dt = match self.time.replace(time) {
            Some(previous) if time >= previous => (time - previous) as f32,
            Some(_) => {
                *self = Self { time: Some(time), ..Self::default() };
                0.0
            }
            None => 0.0,
        };
        let delta = if rain.amount > 0.0001 {
            rain.wetness_fade_in.max(0.1) * dt
        } else {
            -rain.wetness_fade_out.max(0.1) * dt
        };
        self.amount = (self.amount + delta).clamp(0.0, 1.0);
        self.amount
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wetness_is_clocked_and_even_light_rain_can_saturate_it() {
        let rain = RainParameters { amount: 0.2, wetness_fade_in: 0.5, ..RainParameters::default() };
        let drying = RainParameters { wetness_fade_out: 0.25, ..RainParameters::default() };
        let mut state = WetnessEase::default();
        assert_eq!(state.advance(10.0, &rain), 0.0);
        assert_eq!(state.advance(11.0, &rain), 0.5);
        assert_eq!(state.advance(11.0, &drying), 0.5);
        assert_eq!(state.advance(12.0, &drying), 0.25);
        assert_eq!(state.advance(13.0, &drying), 0.0);
        assert_eq!(state.advance(16.0, &rain), 1.0);
    }
}
