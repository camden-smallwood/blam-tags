//! A strip's geometry: its basis, profiles and vertices, and what a beam and a
//! contrail draw at one moment.

use blam_tags::math::real_math::{Aabb, BoundingSphere, clamped_unit, cross, dot, length, minus, plus_scaled};

use crate::effects::particles::shader::{ParticleCorner, ParticleDraw, particle_exposure};
use crate::effects::particles::vertices::lightmap_tint;
use crate::effects::strips::contrail::RunningContrail;
use crate::effects::strips::field::StripMoment;
use crate::effects::strips::load::{
    BEAM_SCROLL_PERIOD, BeamDefinition, CONTRAIL_SCROLL_PERIOD, ContrailDefinition, FEWEST_PROFILES, H2BeamDefinition, MOST_PROFILES,
    OWN_SEEDS, StripLook, StripProperty, StripShape, StripState, saturate,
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

#[cfg(test)]
mod halo2_beam_tests {
    use super::*;
    use blam_tags::math::matrix_math::translation;
    use blam_tags::tag_function::FunctionType;
    use crate::effects::effect_world::CarriedNow;
    use crate::math::function_definitions::clamped_function;
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
    use crate::render_methods::surface_shader::SurfaceShader;

    #[test]
    fn a_halo2_beam_turns_its_marker_and_uses_its_event_fraction() {
        let constant = |value| clamped_function(FunctionType::Identity, value).unwrap();
        let beam = H2BeamDefinition {
            shader: SurfaceShader::Failed { shader: None, why: "geometry fixture".into() },
            color: constant(1.0),
            alpha: constant(1.0),
            width: constant(2.0),
            length: constant(3.0),
            yaw: constant(90.0),
            pitch: constant(0.0),
        };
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

/// `cross_section_world_basis`. Reach's has no guard for straight up, where
/// `normalize(0)` takes every corner to NaN and the strip does not draw; the
/// preview keeps Halo 3's basis for it.
fn world_basis(direction: [f32; 3]) -> [[f32; 3]; 2] {
    let product = cross(direction, [0.0, 0.0, 1.0]);
    if product == [0.0; 3] {
        return [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    }
    let first = clamped_unit(product);
    [first, clamped_unit(cross(first, direction))]
}

/// One profile, as both systems' vertex shaders read it.
#[derive(Debug, Clone, Copy, Default)]
struct Profile {
    place: [f32; 3],
    direction: [f32; 3],
    offset: [f32; 2],
    size: f32,
    rotation: f32,
    /// Lengthwise in world units, for the texture.
    length: f32,
    color: [f32; 4],
    palette: f32,
    black_point: f32,
}

/// `default_vs`, for a run of profiles. `scrolled` and `uv_offset`: how far the
/// texture is moved, by time and by the strip's own numbers.
#[allow(clippy::too_many_arguments, reason = "the two systems' vertex shaders differ in these")]
fn strip_vertices(
    look: &StripLook,
    profiles: &[Profile],
    view: &View,
    scrolled: [f32; 2],
    uv_offset: [f32; 2],
    origin_fade: impl Fn(&Profile, [f32; 3]) -> f32,
    edge_view: impl Fn([f32; 3]) -> [f32; 3],
    out: &mut Vec<ParticleCorner>,
) {
    let shape = look.shape;
    // Each profile's world basis and its turned cross-section basis, which
    // every corner of it reads: worked out once, not once a corner.
    let bases: Vec<[[[f32; 3]; 2]; 2]> = profiles
        .iter()
        .map(|profile| {
            let world = world_basis(profile.direction);
            let basis = if shape == StripShape::Ribbon {
                let first = clamped_unit(cross(minus(profile.place, view.position), profile.direction));
                [first, clamped_unit(cross(first, profile.direction))]
            } else {
                world
            };
            let (sin, cos) = (std::f32::consts::TAU * profile.rotation).sin_cos();
            let basis: [[f32; 3]; 2] = [
                std::array::from_fn(|axis| cos * basis[0][axis] + sin * basis[1][axis]),
                std::array::from_fn(|axis| -sin * basis[0][axis] + cos * basis[1][axis]),
            ];
            [world, basis]
        })
        .collect();
    let vertex = |at: usize, strip: usize, offset: usize| {
        let profile = &profiles[at];
        let [world, basis] = bases[at];
        let [x, y] = shape.across(strip, offset).map(|side| side * profile.size);
        let place: [f32; 3] = std::array::from_fn(|axis| {
            profile.place[axis]
                + basis[0][axis] * x
                + basis[1][axis] * y
                + world[0][axis] * profile.offset[0]
                + world[1][axis] * profile.offset[1]
        });
        let shifted = [profile.length, shape.v_shift(strip, offset)];
        let uv: [f32; 2] = std::array::from_fn(|axis| {
            shifted[axis] * look.tiling[axis]
                + [0.0, 0.5][axis]
                + scrolled[axis]
                + uv_offset[axis]
        });
        let mut color = profile.color;
        color[3] *= origin_fade(profile, place);
        if let Some([range, cutoff]) = look.edge_fade {
            let normal = clamped_unit(cross(basis[0], basis[1]));
            let angle = dot(edge_view(place), normal).abs().min(1.0).acos();
            color[3] *= look.fade(range * (angle - cutoff));
        }
        if let Some([range, cutoff]) = look.angle_fade {
            color[3] *= angle_fade(place, profile, view.position, range, cutoff);
        }
        ParticleCorner {
            place,
            sprite: uv,
            next_sprite: uv,
            billboard: uv,
            color,
            extra: [0.0, profile.palette, profile.black_point],
            lean: [[0.0; 3]; 2],
            normal: [0.0, 0.0, 1.0],
            add: [0.0; 3],
        }
    };
    out.reserve(profiles.len() * shape.strips() * 6);
    for strip in 0..shape.strips() {
        for (first, profile) in profiles.iter().enumerate().take(profiles.len().saturating_sub(1)) {
            let second = first + 1;
            // The n-gon's sides wind so the inward ones cull.
            if let (StripShape::Ngon(_), false) = (shape, look.double_sided) {
                let middle: [f32; 3] = {
                    let side = vertex(first, strip, 0).place;
                    let other = vertex(first, strip, 1).place;
                    std::array::from_fn(|axis| (side[axis] + other[axis]) * 0.5)
                };
                if dot(minus(middle, profile.place), minus(view.position, middle)) < 0.0 {
                    continue;
                }
            }
            let quad = [
                vertex(first, strip, 0),
                vertex(first, strip, 1),
                vertex(second, strip, 1),
                vertex(second, strip, 0),
            ];
            out.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
        }
    }
}

/// Reach's beam angle fade (`effects__beam.hlsl` l.296–305), at a corner
/// `place` of `profile`: by how far from face on the corner's side is seen,
/// across the beam's direction. Angle 0 faces the camera.
fn angle_fade(place: [f32; 3], profile: &Profile, eye: [f32; 3], range: f32, cutoff: f32) -> f32 {
    let profile_normal = clamped_unit(minus(place, profile.place));
    let camera_to_vertex = clamped_unit(minus(place, eye));
    let profile_ortho = clamped_unit(cross(camera_to_vertex, profile.direction));
    let profile_camera_ortho = clamped_unit(cross(profile_ortho, profile.direction));
    let angle = dot(profile_camera_ortho, profile_normal)
        .abs()
        .min(1.0)
        .acos();
    // A range of 0 divides by nothing, as the game does: a step at the begin
    // angle, and a NaN on it.
    saturate(1.0 - (angle - cutoff) / range)
}

/// What `default_vs` exposes a strip's colors by: `particle_exposure`'s rule, at
/// the exposure of the frame.
fn exposure_of(look: &StripLook, draw: &ParticleDraw<'_>) -> f32 {
    particle_exposure(look.shader.blend, true, look.own_terms, draw.exposure)
}

/// A profile's color as `default_vs` hands it on.
fn exposed(exposure: f32, color: [f32; 3], alpha: f32, intensity: f32) -> [f32; 4] {
    let [red, green, blue] = color.map(|channel| channel.clamp(0.0, 1.0) * intensity * exposure);
    [red, green, blue, alpha.clamp(0.0, 1.0) * intensity]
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

/// Nothing while its event isn't running: a beam goes with it.
pub(super) fn beam_vertices(
    beam: &BeamDefinition,
    look: &StripLook,
    moment: &StripMoment<'_>,
    seeds: [f32; OWN_SEEDS],
    draw: &ParticleDraw<'_>,
    out: &mut Vec<ParticleCorner>,
) {
    let Some(mut state) = moment.state(seeds) else { return };
    let origin = moment.place();
    let BeamSpan { direction, uncapped, capped } = BeamSpan::of(beam, moment, &state);
    state.length = capped;
    let density = beam.density.scalar(&state);
    let count = beam_profiles(capped, density);
    let step = (density * capped).max(1e-6).recip();
    let cap_percentage = if uncapped != 0.0 { capped / uncapped } else { 1.0 };
    let offset = beam.offset.scalar(&state);
    let exposure = exposure_of(look, draw);
    let (alpha, intensity) = (Along::of(&beam.alpha, &state), Along::of(&beam.intensity, &state));
    let (thickness, rotation) = (Along::of(&beam.thickness, &state), Along::of(&beam.rotation, &state));
    let (palette, black_point) = (Along::of(&beam.palette, &state), Along::of(&beam.black_point, &state));
    let color = (!beam.color.varies_along()).then(|| beam.color.color(&state));
    let profiles: Vec<Profile> = (0..count)
        .map(|index| {
            let percentile = if index == count - 1 { 1.0 } else { index as f32 * step };
            state.position = percentile;
            state.uncapped_position = percentile * cap_percentage;
            let along = offset + capped * percentile;
            let color = color.unwrap_or_else(|| beam.color.color(&state));
            Profile {
                place: std::array::from_fn(|axis| origin[axis] + direction[axis] * along),
                direction,
                size: thickness.at(&state),
                rotation: rotation.at(&state),
                length: (percentile * capped).abs(),
                color: exposed(exposure, color, alpha.at(&state), intensity.at(&state)),
                palette: palette.at(&state).clamp(0.0, 0.9999),
                black_point: black_point.at(&state).clamp(0.0, 0.9999),
                ..Default::default()
            }
        })
        .collect();
    strip_vertices(
        look,
        &profiles,
        draw.view,
        look.scrolled(BEAM_SCROLL_PERIOD, moment.now.time),
        [0.0; 2],
        |_, place| {
            look.origin_fade.map_or(1.0, |[range, cutoff]| {
                let from = minus(place, origin);
                look.fade(range * (dot(from, from).sqrt() - cutoff))
            })
        },
        |place| clamped_unit(minus(place, draw.view.position)),
        out,
    );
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

pub(super) fn contrail_vertices(
    contrail: &ContrailDefinition,
    look: &StripLook,
    running: &RunningContrail,
    moment: &StripMoment<'_>,
    seeds: [f32; OWN_SEEDS],
    draw: &ParticleDraw<'_>,
    out: &mut Vec<ParticleCorner>,
) {
    let live = &running.profiles;
    if live.len() < 2 {
        return;
    }
    let base = contrail_state(running, moment, seeds);
    let initial = if contrail.tint_from_lightmap { lightmap_tint(draw.lighting) } else { [1.0; 3] };
    let exposure = exposure_of(look, draw);
    let profiles: Vec<Profile> = live
        .iter()
        .enumerate()
        .map(|(index, profile)| {
            let state = StripState { profile_age: profile.age, profile_seeds: profile.seeds, ..base };
            let direction = match live.get(index + 1) {
                Some(next) => minus(next.place, profile.place),
                None => minus(profile.place, live[index - 1].place),
            };
            let alpha = contrail.alpha.scalar(&state).clamp(0.0, 1.0)
                * contrail.secondary_alpha.scalar(&state).clamp(0.0, 1.0)
                * profile.alpha;
            let [x, y, _] = contrail.offset.vector(&state);
            let intensity = contrail.intensity.scalar(&state);
            let mut color = exposed(exposure, contrail.color.color(&state), alpha, intensity);
            (0..3).for_each(|channel| color[channel] *= initial[channel]);
            Profile {
                place: profile.place,
                direction,
                offset: [x, y],
                size: contrail.size.scalar(&state),
                rotation: contrail.rotation.scalar(&state).rem_euclid(1.0),
                length: profile.length,
                color,
                palette: contrail.palette.scalar(&state).rem_euclid(1.0),
                black_point: contrail.black_point.scalar(&state).rem_euclid(1.0),
            }
        })
        .collect();
    let uv_offset = [
        if contrail.random_u { seeds[0] } else { 0.0 },
        if contrail.random_v { seeds[1] } else { 0.0 },
    ];
    strip_vertices(
        look,
        &profiles,
        draw.view,
        look.scrolled(CONTRAIL_SCROLL_PERIOD, moment.now.time),
        uv_offset,
        |profile, _| look.origin_fade.map_or(1.0, |[range, cutoff]| look.fade(range * (profile.length - cutoff))),
        |_| draw.view.forward,
        out,
    );
}
