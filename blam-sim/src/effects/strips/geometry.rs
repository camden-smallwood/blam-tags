//! What a beam and a contrail draw at one moment: their profiles, as the games'
//! update shaders leave them for the vertex shader, which makes the corners.

use blam_tags::math::real_math::{Aabb, BoundingSphere, clamped_unit, cross, dot, length, minus, plus_scaled};

use crate::effects::effect_lightprobe::lightmap_tint;
use crate::render::render_exposure::probe_of_lighting;
use crate::effects::strips::contrail::RunningContrail;
use crate::effects::strips::field::StripMoment;
use crate::effects::strips::load::{
    BEAM_SCROLL_PERIOD, BeamDefinition, CONTRAIL_SCROLL_PERIOD, ContrailDefinition, FEWEST_PROFILES, H2BeamDefinition, MOST_PROFILES,
    OWN_SEEDS, StripLook, StripProperty, StripState,
};
use crate::render::render_view::View;
use crate::effects::trail_world::TrailQuad;

impl H2BeamDefinition {
    pub(in crate::effects) fn radius(&self, age: f32) -> f32 {
        self.length.evaluate(age, 0.0).max(0.0) + self.width.evaluate(age, 0.0).abs() * 0.5
    }

    /// 0x7D0FA0 turns the marker by yaw and pitch in degrees. 0x7D12E0
    /// samples the beam's dimensions and tint at the same event fraction.
    pub(in crate::effects) fn quad(&self, moment: &StripMoment<'_>, view: &View) -> Option<TrailQuad> {
        let age = moment.progress?;
        let length = self.length.evaluate(age, 0.0);
        let half_width = self.width.evaluate(age, 0.0) * 0.5;
        if length <= 0.0 || half_width <= 0.0 { return None; }
        let start = moment.place();
        let yaw = self.yaw.evaluate(age, 0.0).to_radians();
        let pitch = self.pitch.evaluate(age, 0.0).to_radians();
        // Sapien applies the turn to the marker's already posed forward.
        let [x, y, z] = moment.forward();
        let forward = if yaw.abs() < 0.0001 && pitch.abs() < 0.0001 {
            [x, y, z]
        } else {
            let (yaw_sin, yaw_cos) = yaw.sin_cos();
            let (pitch_sin, pitch_cos) = pitch.sin_cos();
            let along = pitch_cos * x - pitch_sin * z;
            [yaw_cos * along - yaw_sin * y, yaw_sin * along + yaw_cos * y, pitch_sin * x + pitch_cos * z]
        };
        let forward = clamped_unit(forward);
        let end = plus_scaled(start, forward, length);
        let middle = plus_scaled(start, forward, length * 0.5);
        let side = clamped_unit(cross(forward, minus(view.position, middle)));
        let side = if side == [0.0; 3] { world_basis(forward)[0] } else { side };
        let corner = |center, sign, u, v| {
            let [x, y, z] = plus_scaled(center, side, sign * half_width);
            [x, y, z, u, v]
        };
        let tint = self.color.evaluate_color(age, 0.0);
        let color = [tint.red, tint.green, tint.blue, self.alpha.evaluate(age, 0.0)].map(|channel| channel.clamp(0.0, 1.0));
        Some(TrailQuad {
            corners: [corner(start, -1.0, 0.0, 0.0), corner(start, 1.0, 0.0, 1.0), corner(end, -1.0, 1.0, 0.0), corner(end, 1.0, 1.0, 1.0)],
            colors: [color; 4],
            image: [0; 2],
        })
    }
}

#[cfg(any(test, feature = "test-support"))]
impl H2BeamDefinition {
    /// Three units long and two wide, a quarter turn off its marker.
    pub fn for_test() -> Self {
        let constant = |value| {
            crate::math::function_definitions::clamped_function(blam_tags::tag_function::FunctionType::Identity, value).expect("a constant")
        };
        Self {
            shader: crate::render_methods::surface_shader::SurfaceShader::Failed { shader: None, why: "geometry fixture".into() },
            color: constant(1.0),
            alpha: constant(1.0),
            width: constant(2.0),
            length: constant(3.0),
            yaw: constant(90.0),
            pitch: constant(0.0),
        }
    }
}

#[cfg(test)]
mod halo2_beam_tests {
    use super::*;
    use blam_tags::math::matrix_math::translation;
    use crate::effects::effect_world::CarriedNow;
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};

    #[test]
    fn a_halo2_beam_turns_its_marker_and_uses_its_event_fraction() {
        let beam = H2BeamDefinition::for_test();
        let now = CarriedNow {
            object: None,
            frame: translation([2.0, 3.0, 4.0]),
            functions: FunctionsAt::EMPTY,
            change_color: None,
            scales: [FunctionValue::ON; 2],
            time: 0.0,
            age: 0.0,
            made_by_effect: true,
        };
        let view = View { position: [2.0, 4.0, 10.0], ..View::default() };
        assert!(beam.quad(&StripMoment { now, progress: None, end: None }, &view).is_none());
        let quad = beam.quad(&StripMoment { now, progress: Some(0.5), end: None }, &view).unwrap();
        let midpoint = |start: usize, axis: usize| (quad.corners[start][axis] + quad.corners[start + 1][axis]) * 0.5;
        assert!((midpoint(2, 0) - 2.0).abs() < 1e-5);
        assert!((midpoint(2, 1) - 6.0).abs() < 1e-5);
        assert!((midpoint(0, 1) - 3.0).abs() < 1e-5);
    }
}

/// Two directions across `direction`, the first of them level.
fn world_basis(direction: [f32; 3]) -> [[f32; 3]; 2] {
    let product = cross(direction, [0.0, 0.0, 1.0]);
    if product == [0.0; 3] {
        return [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    }
    let first = clamped_unit(product);
    [first, clamped_unit(cross(first, direction))]
}

/// One profile's state, `s_profile_state` of both systems, before its packing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StripProfile {
    pub place: [f32; 3],
    /// A beam's `m_percentile`, a contrail's `m_age`.
    pub along: f32,
    /// A contrail's `m_length`, how far along it the profile lies. A beam's
    /// shader works its own out.
    pub length: f32,
    pub offset: [f32; 2],
    pub size: f32,
    pub rotation: f32,
    pub color: [f32; 4],
    pub intensity: f32,
    pub palette: f32,
    pub black_point: f32,
    /// A contrail's `m_initial_alpha` and `m_initial_color`, multiplied out.
    pub initial_alpha: f32,
    pub initial_color: [f32; 3],
}

/// A beam or a contrail as its vertex shader reads it: the profiles, and the
/// members of `s_overall_state` that change. The rest is the look's. The
/// `m_inputs` are for the update shaders alone, whose work is done here.
#[derive(Debug, Clone, Default)]
pub struct StripFrame {
    pub profiles: Vec<StripProfile>,
    /// Beams: `m_offset`, `m_percentile_step`, `m_capped_length` and
    /// `m_cap_percentage`.
    pub offset: f32,
    pub percentile_step: f32,
    pub capped_length: f32,
    pub cap_percentage: f32,
    /// `m_game_time`, which only the scrolling reads.
    pub game_time: f32,
    /// Contrails: `m_uv_offset`.
    pub uv_offset: [f32; 2],
    pub origin: [f32; 3],
    pub direction: [f32; 3],
}

/// `pulse`'s split of a beam: how many profiles it has.
fn beam_profiles(capped: f32, density: f32) -> usize {
    (capped * density)
        .ceil()
        .clamp(FEWEST_PROFILES, MOST_PROFILES as f32) as usize
}

/// How a beam lies.
struct BeamSpan {
    direction: [f32; 3],
    /// `length`, and what is left of it where its end stops it.
    uncapped: f32,
    capped: f32,
}

impl BeamSpan {
    fn of(beam: &BeamDefinition, moment: &StripMoment<'_>, state: &StripState) -> Self {
        let uncapped = beam.length.scalar(state);
        let (direction, cap) = match moment.end {
            Some(end) => {
                let reach = minus(end, moment.place());
                (clamped_unit(reach), dot(reach, reach).sqrt())
            }
            None => (clamped_unit(moment.forward()), 0.0),
        };
        let capped = if cap != 0.0 && cap <= uncapped { cap } else { uncapped };
        Self { direction, uncapped, capped }
    }
}

/// One of a beam's properties for its profiles: worked out once where it reads
/// nothing that changes along the beam.
enum Along<'a> {
    Same(f32),
    Each(&'a StripProperty),
}

impl<'a> Along<'a> {
    fn of(property: &'a StripProperty, state: &StripState) -> Self {
        if property.varies_along() { Self::Each(property) } else { Self::Same(property.scalar(state)) }
    }

    fn at(&self, state: &StripState) -> f32 {
        match self {
            Self::Same(value) => *value,
            Self::Each(property) => property.scalar(state),
        }
    }
}

pub(super) fn beam_bounds(beam: &BeamDefinition, moment: &StripMoment<'_>, seeds: [f32; OWN_SEEDS]) -> BoundingSphere {
    let radius = moment.state(seeds).map_or(0.0, |state| BeamSpan::of(beam, moment, &state).capped.abs());
    BoundingSphere { center: moment.place(), radius }
}

/// Nothing while its event isn't running: a beam goes with it. The profiles are
/// what `beam_update.hlsl` leaves; the packing saturates them.
pub(super) fn beam_frame(beam: &BeamDefinition, look: &StripLook, moment: &StripMoment<'_>, seeds: [f32; OWN_SEEDS]) -> Option<StripFrame> {
    let mut state = moment.state(seeds)?;
    let origin = moment.place();
    let BeamSpan { direction, uncapped, capped } = BeamSpan::of(beam, moment, &state);
    state.length = capped;
    let density = beam.density.scalar(&state);
    let count = beam_profiles(capped, density);
    let step = (density * capped).max(1e-6).recip();
    let cap_percentage = if uncapped != 0.0 { capped / uncapped } else { 1.0 };
    let offset = beam.offset.scalar(&state);
    let (alpha, intensity) = (Along::of(&beam.alpha, &state), Along::of(&beam.intensity, &state));
    let (thickness, rotation) = (Along::of(&beam.thickness, &state), Along::of(&beam.rotation, &state));
    let (palette, black_point) = (Along::of(&beam.palette, &state), Along::of(&beam.black_point, &state));
    let color = (!beam.color.varies_along()).then(|| beam.color.color(&state));
    let profiles = (0..count)
        .map(|index| {
            let percentile = if index == count - 1 { 1.0 } else { index as f32 * step };
            state.position = percentile;
            state.uncapped_position = percentile * cap_percentage;
            let along = offset + capped * percentile;
            let [red, green, blue] = color.unwrap_or_else(|| beam.color.color(&state));
            StripProfile {
                place: std::array::from_fn(|axis| origin[axis] + direction[axis] * along),
                along: percentile,
                length: (percentile * capped).abs(),
                size: thickness.at(&state),
                rotation: rotation.at(&state),
                color: [red, green, blue, alpha.at(&state)],
                intensity: intensity.at(&state),
                palette: palette.at(&state),
                black_point: black_point.at(&state),
                offset: [0.0; 2],
                initial_alpha: 1.0,
                initial_color: [1.0; 3],
            }
        })
        .collect();
    Some(StripFrame {
        profiles,
        offset,
        percentile_step: step,
        capped_length: capped,
        cap_percentage,
        game_time: look.scroll_time(BEAM_SCROLL_PERIOD, moment.now.time),
        uv_offset: [0.0; 2],
        origin,
        direction,
    })
}

/// The states each of a contrail's profiles is drawn with, but for the
/// profile's own.
fn contrail_state(running: &RunningContrail, moment: &StripMoment<'_>, seeds: [f32; OWN_SEEDS]) -> StripState {
    let state = moment.state(seeds).unwrap_or_else(|| moment.rest(seeds));
    StripState { speed: running.speed, ..state }
}

pub(super) fn contrail_bounds(
    contrail: &ContrailDefinition,
    running: &RunningContrail,
    moment: &StripMoment<'_>,
    seeds: [f32; OWN_SEEDS],
) -> BoundingSphere {
    if running.profiles.is_empty() {
        return BoundingSphere { center: moment.place(), radius: 0.0 };
    }
    let center = Aabb::from_points(running.profiles.iter().map(|profile| profile.place)).center();
    let base = contrail_state(running, moment, seeds);
    let radius = running.profiles.iter().fold(0.0_f32, |radius, profile| {
        let state = StripState { profile_age: profile.age, profile_seeds: profile.seeds, ..base };
        let [x, y, _] = contrail.offset.vector(&state);
        // A corner is half the size from the profile, in every shape.
        radius.max(length(minus(profile.place, center)) + x.hypot(y) + contrail.size.scalar(&state).abs() * 0.5)
    });
    BoundingSphere { center, radius }
}

/// What `contrail_update.hlsl` leaves of the profiles, which are at least two.
/// `lighting`: the ten lighting constants of the effect's sample, for a
/// contrail tinted from the lightmap whose profiles kept no tint.
pub(super) fn contrail_frame(
    contrail: &ContrailDefinition,
    look: &StripLook,
    running: &RunningContrail,
    moment: &StripMoment<'_>,
    seeds: [f32; OWN_SEEDS],
    lighting: &[[f32; 4]; 10],
) -> Option<StripFrame> {
    let live = &running.profiles;
    if live.len() < 2 {
        return None;
    }
    let base = contrail_state(running, moment, seeds);
    // Reach's (`own_terms`) lighting is its effect lightprobe's
    // (`effect_lightprobe_get_lightmap_tint_rgbe`, Sapien 0x14092B0B0).
    let initial = match (contrail.tint_from_lightmap, look.own_terms) {
        (false, _) => [1.0; 3],
        (true, false) => lightmap_tint(lighting),
        (true, true) => probe_of_lighting(lighting).lightmap_tint(),
    };
    let profiles = live
        .iter()
        .map(|profile| {
            let state = StripState { profile_age: profile.age, profile_seeds: profile.seeds, ..base };
            let alpha = contrail.alpha.scalar(&state).clamp(0.0, 1.0) * contrail.secondary_alpha.scalar(&state).clamp(0.0, 1.0);
            let [x, y, _] = contrail.offset.vector(&state);
            let [red, green, blue] = contrail.color.color(&state);
            StripProfile {
                place: profile.place,
                along: profile.age,
                length: profile.length,
                offset: [x, y],
                size: contrail.size.scalar(&state),
                rotation: contrail.rotation.scalar(&state).rem_euclid(1.0),
                color: [red, green, blue, alpha],
                intensity: contrail.intensity.scalar(&state),
                palette: contrail.palette.scalar(&state).rem_euclid(1.0),
                black_point: contrail.black_point.scalar(&state).rem_euclid(1.0),
                initial_alpha: profile.alpha,
                initial_color: profile.tint.unwrap_or(initial),
            }
        })
        .collect();
    Some(StripFrame {
        profiles,
        game_time: look.scroll_time(CONTRAIL_SCROLL_PERIOD, moment.now.time),
        uv_offset: [
            if contrail.random_u { seeds[0] } else { 0.0 },
            if contrail.random_v { seeds[1] } else { 0.0 },
        ],
        origin: moment.place(),
        ..StripFrame::default()
    })
}

#[cfg(test)]
mod strip_tests {
    use super::*;

    /// `pulse`'s split: two profiles at least, at most a beam's 128, the
    /// product rounded up.
    #[test]
    fn a_beam_always_has_two_profiles_and_never_more_than_its_rows() {
        assert_eq!(beam_profiles(0.1, 0.1), 2);
        assert_eq!(beam_profiles(3.0, 2.2), 7);
        assert_eq!(beam_profiles(100.0, 100.0), MOST_PROFILES);
    }

    #[test]
    fn straight_up_has_a_basis_of_its_own() {
        assert_eq!(world_basis([0.0, 0.0, 1.0]), [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
        assert_eq!(world_basis([1.0, 0.0, 0.0])[0], [0.0, -1.0, 0.0]);
    }
}

#[cfg(test)]
mod contrail_tint_tests {
    use blam_tags::math::matrix_math::translation;

    use super::*;
    use crate::effects::effect_world::CarriedNow;
    use crate::effects::strips::contrail::ContrailRun;
    use crate::effects::strips::tests::{contrail, reach_look};
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
    use crate::render::render_exposure::{DEFAULT_DUAL_VMF, ProbeParticleLight, pack_probe_lighting, probe_particle_light};

    /// The first profile's tinted red of a two-profile contrail, `tinted` from the
    /// lightmap or not, with `look`, lit by `lighting`.
    fn red(look: &StripLook, lighting: &[[f32; 4]; 10], tinted: bool) -> f32 {
        red_laid(look, lighting, tinted, None)
    }

    /// [`red`] with its profiles laid down keeping `laid`. The contrail is
    /// white: [`contrail`]'s constant colour has a graph of no stops and reads
    /// black, which no tint changes.
    fn red_laid(look: &StripLook, lighting: &[[f32; 4]; 10], tinted: bool, laid: Option<[f32; 3]>) -> f32 {
        let white = StripProperty::fixed_color(0xFFFF_FFFF).expect("a white");
        let contrail = ContrailDefinition { tint_from_lightmap: tinted, color: white, ..contrail(20.0, 10.0) };
        let mut running = RunningContrail::default();
        for at in [[0.0; 3], [1.0, 0.0, 0.0]] {
            running.pulse(ContrailRun { contrail: &contrail, look, most_profiles: MOST_PROFILES, tint: laid }, &StripState::default(), at, 0.1);
        }
        let now = CarriedNow {
            object: None,
            frame: translation([1.0, 0.0, 0.0]),
            functions: FunctionsAt::EMPTY,
            change_color: None,
            scales: [FunctionValue::ON; 2],
            time: 0.0,
            age: 0.0,
            made_by_effect: true,
        };
        let moment = StripMoment { now, progress: Some(0.5), end: None };
        let frame = contrail_frame(&contrail, look, &running, &moment, [0.0; OWN_SEEDS], lighting).expect("a drawn contrail");
        let profile = &frame.profiles[0];
        let red = profile.color[0] * profile.initial_color[0];
        assert!(red > 0.0, "a white contrail shows: {red}");
        red
    }

    /// Reach tints a contrail by its effect lightprobe
    /// (`effect_lightprobe_get_lightmap_tint_rgbe`, Sapien 0x14092B0B0, read at
    /// 0x14092FFB6): by a dim probe's tint against the default's. Control: an
    /// untinted contrail is the same in either light.
    #[test]
    fn a_reach_contrail_is_tinted_by_its_effect_lightprobe() {
        let mut dim_terms = DEFAULT_DUAL_VMF;
        for row in [1, 3] {
            for value in &mut dim_terms[row][..3] {
                *value *= 0.25;
            }
        }
        let dim = ProbeParticleLight::of_sample(&dim_terms, [0.0, 0.0, 1.0], [0.0; 3]);
        let default = probe_particle_light();
        let reach = reach_look(None);
        let (dim_lighting, default_lighting) = (pack_probe_lighting(&dim), pack_probe_lighting(&default));
        let ratio = red(&reach, &dim_lighting, true) / red(&reach, &default_lighting, true);
        let expected = dim.lightmap_tint()[0] / default.lightmap_tint()[0];
        assert!(expected < 0.9 && (ratio - expected).abs() < 1e-4, "{ratio} against {expected}");
        assert_eq!(red(&reach, &dim_lighting, false), red(&reach, &default_lighting, false));
    }

    /// Halo 3 Sapien 0x1406E2126, ODST 0x140771976: a profile keeps the tint
    /// it was laid down with. Control: one laid with none is tinted as drawn.
    #[test]
    fn a_halo_3_contrail_profile_keeps_the_tint_it_was_laid_down_with() {
        let halo3 = crate::effects::strips::tests::look(None);
        let lit = |value: f32| {
            let mut lighting = [[0.0; 4]; 10];
            lighting[0] = [value, value, value, 0.0];
            lighting
        };
        let (dim, bright) = (lit(0.5), lit(2.0));
        let laid = Some([0.5; 3]);
        assert_eq!(red_laid(&halo3, &dim, true, laid), red_laid(&halo3, &bright, true, laid));
        assert_ne!(red_laid(&halo3, &dim, true, None), red_laid(&halo3, &bright, true, None), "control");
    }

    /// Reach Sapien 0x14092FFA3: a profile keeps the tint of the moment it
    /// was laid down, whatever the light it is drawn in. Control: one laid
    /// with none is tinted as it is drawn.
    #[test]
    fn a_reach_contrail_profile_keeps_the_tint_it_was_laid_down_with() {
        let mut dim_terms = DEFAULT_DUAL_VMF;
        for row in [1, 3] {
            for value in &mut dim_terms[row][..3] {
                *value *= 0.25;
            }
        }
        let dim = ProbeParticleLight::of_sample(&dim_terms, [0.0, 0.0, 1.0], [0.0; 3]);
        let reach = reach_look(None);
        let (dim_lighting, default_lighting) = (pack_probe_lighting(&dim), pack_probe_lighting(&probe_particle_light()));
        let laid = Some([0.5; 3]);
        assert_eq!(red_laid(&reach, &dim_lighting, true, laid), red_laid(&reach, &default_lighting, true, laid));
        assert_ne!(red_laid(&reach, &dim_lighting, true, None), red_laid(&reach, &default_lighting, true, None), "control");
        let half = red_laid(&reach, &default_lighting, true, laid) / red_laid(&reach, &default_lighting, true, Some([1.0; 3]));
        assert!((half - 0.5).abs() < 1e-4, "{half}");
    }
}
