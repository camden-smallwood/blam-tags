//! A tracer's profiles and frame: each profile's state, the properties
//! that set it, and a tracer's state for a frame.

#[allow(unused_imports)]
use crate::effects::tracer_properties_halo4::TracerPropertyExt;
use super::tracer_definitions::TracerDefinition;
use crate::effects::tracer_properties_halo4::MOST_PROFILES;
use crate::effects::tracer_properties_halo4::TracerState;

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

impl TracerDefinition {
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

// A tracer's state for a frame.

use super::tracer_definitions::TracerPath;
use super::H4TracerAt;
use super::{FunctionValues, length};

/// The per-tracer part of a frame: its states, and the seconds its system
/// has run.
pub struct TracerFrame {
    pub state: TracerState,
    pub since: f32,
    /// Its event is running and its effect on: it lays profiles down.
    pub live: bool,
}

impl H4TracerAt {
    pub fn scale_names(&self) -> [&str; 2] {
        [&self.scale_by, &self.secondary_by]
    }

    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    pub fn sort_layer(&self) -> crate::render::render_quads::GlobalSortLayer {
        self.definition.sort_layer
    }

    /// World units nearer the camera it sorts.
    pub fn sort_bias(&self) -> f32 {
        self.definition.tracer.sort_bias
    }

    /// Its location this frame, and its forward.
    pub fn location(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        let forward = match self.path {
            TracerPath::Trailing { forward } => forward,
            TracerPath::PointToPoint { .. } => [1.0, 0.0, 0.0],
        };
        self.follow.pose(self.start.0, self.start.1, forward, bones)
    }

    /// Its sort position: `Tracer::Submit` hands over its location's.
    pub fn origin(&self, bones: Option<&[[f32; 4]]>) -> [f32; 3] {
        self.location(bones).0
    }

    /// `TracerStates::UpdateStates` (X 0x82991E10) at `time`, from `at`.
    pub fn frame(
        &self,
        values: Option<&FunctionValues>,
        at: [f32; 3],
        eye: [f32; 3],
        time: f32,
        onset: f32,
    ) -> TracerFrame {
        let read = |name: &str| {
            if name.is_empty() {
                return 1.0;
            }
            values
                .and_then(|values| values.get(name))
                .copied()
                .unwrap_or(0.0)
        };
        let since = time - onset;
        let effect_a = read(&self.scale_by);
        let age = self.times.age(self.event, since);
        let from_eye: [f32; 3] = std::array::from_fn(|axis| at[axis] - eye[axis]);
        TracerFrame {
            state: TracerState {
                game_time: time,
                tracer_seeds: self.seeds,
                system_age: age.unwrap_or(1.0),
                lod: self.lod.at(length(from_eye)),
                effect_a,
                effect_b: read(&self.secondary_by),
                ..Default::default()
            },
            since,
            live: effect_a > 0.0 && age.is_some(),
        }
    }

    /// Whether it trails its location, and so runs in an [`H4TracerField`].
    pub fn trails(&self) -> bool {
        matches!(self.path, TracerPath::Trailing { .. })
    }

    /// The strips its shape draws (`TracerDefinition::strips`): the trail
    /// mesh is laid out before any draw says it (OF-H4).
    pub fn strips(&self) -> u32 {
        self.definition.tracer.strips()
    }


}
