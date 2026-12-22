//! Reach's clouds: the shadow of the scenario's drifting cloud pictures on
//! everything a sky light or a decorator's sun lights. Which sky a light reads
//! and its transform are the engine's
//! (`blam_sim::render::lighting_interface_reach::{gel_sky, gel_xform}`).

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::game::game_clock::{TimeWrap, game_time_input};
use blam_sim::render::lighting_interface_reach::gel_xform;
use blam_sim::render_methods::render_method_forms::DefaultImage;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::render_method_submit::MaterialTexture;

/// The clouds of the scenario's skies at one time.
#[derive(Debug, Clone)]
pub struct ReachGel {
    /// The cloud picture by sky. A sky light's own is that of
    /// `gel_sky(id, count)`; `None` is white.
    pub images: Arc<[Option<MaterialTexture>]>,
    /// World units a picture covers, the first sky's for every sky.
    pub scale: f32,
    pub speed: f32,
    /// Degrees.
    pub direction: f32,
    /// Seconds of the view, wrapped after four hours.
    pub time: f32,
    /// The decorators' `v_cloud_motion`: `(0, 1 / s, cos a * time * speed / s,
    /// sin a * time * speed / s)` with `s = max(scale, 1)` and `a` the
    /// direction in radians. All 0 while the first sky has no picture: the game
    /// then leaves the row alone (`0x140B1D450`, `0x140BD28B0`).
    pub motion: [f32; 4],
}

impl ReachGel {
    /// The clouds of the load's level at time 0; `None` without a level or
    /// without a sky in its scenario.
    pub fn load(cx: &LoadCx<'_>) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let skies = &level.scenario.skies;
        if skies.is_empty() {
            return Ok(None);
        }
        let textures = cx.materials()?.textures;
        let images = skies
            .iter()
            .map(|sky| {
                let texture = sky.cloud.as_ref()?.texture.as_ref().filter(|texture| !texture.is_none())?;
                Some(textures.bitmap(cx.tags, Some(texture), DefaultImage::White, TextureKind::D2, SamplerState::wrap()))
            })
            .collect();
        let first = skies.first().and_then(|sky| sky.cloud.as_ref());
        let [scale, speed, direction] = first.map_or([1.0, 0.0, 0.0], |cloud| [cloud.scale, cloud.speed, cloud.direction]);
        Ok(Some(Self { images, scale, speed, direction, time: 0.0, motion: [0.0; 4] }.at(0.0)))
    }

    /// The same clouds at `seconds` of the view's clock.
    pub fn at(&self, seconds: f64) -> Self {
        let time = game_time_input(TimeWrap::Seconds7200, seconds);
        let motion = if self.image(0).is_some() { cloud_motion(self.scale, self.speed, self.direction, time) } else { [0.0; 4] };
        Self { time, motion, ..self.clone() }
    }

    pub fn image(&self, sky: u8) -> Option<&MaterialTexture> {
        self.images.get(usize::from(sky)).and_then(Option::as_ref)
    }

    /// `p_analytical_gel_xform` for a light toward `toward`.
    pub fn rows(&self, toward: [f32; 3]) -> [[f32; 4]; 3] {
        gel_xform(self.scale, self.speed, self.direction, toward, self.time)
    }
}

/// `v_cloud_motion` (`0x140BD2800`). The game never writes x, and no shader
/// reads it.
fn cloud_motion(scale: f32, speed: f32, direction: f32, time: f32) -> [f32; 4] {
    let per_unit = 1.0 / scale.max(1.0);
    let (sin, cos) = direction.to_radians().sin_cos();
    let way = time * speed * per_unit;
    [0.0, per_unit, cos * way, sin * way]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gel(images: Vec<Option<MaterialTexture>>) -> ReachGel {
        ReachGel { images: images.into(), scale: 40.0, speed: 2.0, direction: 90.0, time: 0.0, motion: [0.0; 4] }
    }

    /// The decorators' row and the materials' transform drift alike: the same
    /// scale, and the same way at the same time.
    #[test]
    fn decorators_and_materials_drift_alike() {
        let time = 30.0;
        let motion = cloud_motion(40.0, 2.0, 90.0, time);
        let rows = gel_xform(40.0, 2.0, 90.0, [0.0, 0.0, 1.0], time);
        assert_eq!(motion[1], rows[0][0]);
        assert!((motion[2] - rows[0][3]).abs() < 1e-5 && (motion[3] - rows[1][3]).abs() < 1e-5, "{motion:?} {rows:?}");
        assert!((motion[3] - 1.5).abs() < 1e-5, "60 units along y of 40 a picture: {motion:?}");
    }

    /// Without a picture on the first sky the row stays 0, and the clock starts
    /// again after four hours.
    #[test]
    fn the_first_sky_without_clouds_moves_nothing() {
        let no_clouds = gel(vec![None]);
        let later = no_clouds.at(14_405.0);
        assert_eq!(later.motion, [0.0; 4]);
        assert_eq!(later.time, 5.0);
        assert_eq!(no_clouds.at(7205.0).time, -7195.0);
        assert!(later.image(0).is_none() && later.image(9).is_none());
    }
}
