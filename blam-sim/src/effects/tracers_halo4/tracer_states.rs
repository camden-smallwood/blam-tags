//! A tracer's profiles and frame: each profile's state, the properties
//! that set it, and a tracer's state for a frame.

use super::tracer_definitions::TracerElement;
use blam_tags::math::real_math::{BoundingSphere, length, minus, plus_scaled};
use crate::effects::effect_world::CarriedNow;
use crate::effects::tracer_properties_halo4::MOST_PROFILES;
use crate::effects::tracer_properties_halo4::TracerState;
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::render::render_view::View;

#[derive(Debug)]
pub struct TracerFrame {
    pub elements: Vec<TracerElementFrame>,
}

#[derive(Debug)]
pub struct TracerElementFrame {
    pub element: u16,
    pub state: TracerState,
    pub since: f32,
    pub live: bool,
    /// The sphere a view tests: round the location, as far as the tracer is long
    /// and what it has still to lay down. The game leaves out its offset and its
    /// profiles' size (Halo 4 Sapien 0x1409BF100, Halo 2 Anniversary
    /// 0x1409BD6A0).
    pub bounds: BoundingSphere,
    pub rows: Vec<Vec<ProfileState>>,
}

/// `TracerProfileState`, as the card holds it between frames.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ProfileState {
    pub position: [f32; 3],
    /// 0 to 1 over its lifespan; the vertex shader drops it at 1.
    pub age: f32,
    pub velocity: [f32; 3],
    pub initial_alpha: f32,
    pub random: [f32; 4],
    pub size: f32,
    pub intensity: f32,
    pub offset: [f32; 2],
    /// Turns.
    pub rotation: f32,
    pub black_point: f32,
    pub palette: f32,
    pub percentile: f32,
    /// How far along the tracer it is, in world units.
    pub length: f32,
    pub lifespan: f32,
    pub color: [f32; 4],
    /// `a` is an exponent: the colour goes by `2^a`.
    pub initial_color: [f32; 4],
}

impl TracerElement {
    /// The `system lod` at `at`: the greatest of all `eyes`, each by its
    /// distance times the observer's own scale, and 0 without any (Halo 4 Sapien
    /// 0x1409BD4D0, Halo 2 Anniversary 0x1409BBA70).
    pub(super) fn lod_from(&self, eyes: &[View], at: [f32; 3]) -> f32 {
        self.lod.map_or(1.0, |lod| {
            eyes.iter().map(|eye| lod.at(length(minus(at, eye.position)) * eye.observer_scale)).fold(0.0, f32::max)
        })
    }

    pub(super) fn state(
        &self, now: &CarriedNow<'_>, tracer_seeds: [f32; 2], progress: f32, lod: f32, speed: f32, length: f32,
    ) -> TracerState {
        TracerState {
            game_time: game_time_input(TimeWrap::Fraction, now.time),
            tracer_seeds,
            speed,
            length,
            system_age: progress,
            lod,
            effect_a: now.scales[0].or_zero(),
            effect_b: now.scales[1].or_zero(),
            ..TracerState::default()
        }
    }

    pub(super) fn stateless(&self, state: &mut TracerState, start: [f32; 3], end: [f32; 3]) -> Vec<ProfileState> {
        let span = minus(end, start);
        let cap = length(span);
        let prescribed = self.length.scalar(state);
        let (direction, capped) = if cap > 0.0 {
            (span.map(|axis| axis / cap), prescribed.min(cap))
        } else {
            ([1.0, 0.0, 0.0], prescribed)
        };
        state.length = capped;
        let offset = self.offset.scalar(state);
        let density = self.density.scalar(state);
        let count = profile_count(capped, density);
        let step = percentile_step(capped, density);
        let mut profile_state = *state;
        (0..count).map(|index| {
            let percentile = if index + 1 == count { 1.0 } else { index as f32 * step };
            profile_state.percentile = percentile;
            let mut profile = ProfileState {
                position: plus_scaled(start, direction, offset + capped * percentile),
                initial_alpha: 1.0,
                percentile,
                length: capped * percentile,
                initial_color: [1.0; 4],
                ..ProfileState::default()
            };
            self.apply_properties(&profile_state, &mut profile);
            profile
        }).collect()
    }

    /// What `tracer_stateless_setup.fx` and `tracer_update.fx` both set from
    /// the properties: rotation, colour, size, offset, intensity, black
    /// point and palette.
    pub fn apply_properties(&self, state: &TracerState, profile: &mut ProfileState) {
        let [red, green, blue] = self.color.color(state);
        let [x, y, _] = self.profile_offset.around(state);
        profile.rotation = self.rotation.scalar(state).rem_euclid(1.0);
        profile.color = [
            red,
            green,
            blue,
            self.alpha.scalar(state) * self.alpha2.scalar(state),
        ];
        profile.size = self.size.scalar(state);
        profile.offset = [x, y];
        profile.intensity = self.intensity.scalar(state);
        profile.black_point = self.black_point.scalar(state).rem_euclid(1.0);
        profile.palette = self.palette.scalar(state).rem_euclid(1.0);
    }
}

/// `1 / (length · density)`, held to 0..1, an infinite step 1.
pub fn percentile_step(length: f32, density: f32) -> f32 {
    let step = (length * density).recip();
    if step.is_nan() || step <= 0.0 {
        0.0
    } else {
        step.min(1.0)
    }
}

/// `clamp(ceil(length · density), 2, 128)`.
pub fn profile_count(length: f32, density: f32) -> usize {
    let wanted = (length * density).ceil();
    if wanted.is_nan() {
        2
    } else {
        (wanted.max(2.0) as usize).min(MOST_PROFILES)
    }
}
