//! The corners that Halo 2 works out on the processor for a particle's sprite or
//! model. Every later game does this in its vertex shader.

use blam_tags::math::real_math::{basis_apply, clamped_unit, cross, dot, minus, plus};

use crate::effects::particles::look::{Billboard, h2_system_color};
use crate::effects::particles::shader::{ParticleCorner, frame_variant};
use crate::effects::particles::sim::EmitterNow;
use crate::effects::particles::system::ParticleSystemDefinition;
use crate::render::render_view::{View, ViewFrame, view_frame_of};

/// A sprite's right and up. The fixed axes are the world's.
fn billboard(style: Billboard, place: [f32; 3], velocity: [f32; 3], view: &ViewFrame) -> [[f32; 3]; 2] {
    let eye = minus(place, view.eye);
    let [world_x, world_y, world_z] = blam_tags::math::real_math::IDENTITY3;
    match style {
        Billboard::ScreenParallel => {
            let along = clamped_unit(velocity);
            [along, clamped_unit(cross(along, eye))]
        }
        Billboard::ScreenPerpendicular => {
            let motion = clamped_unit(velocity);
            let other = if dot(motion, world_z).abs() < 0.99 { world_z } else { world_x };
            let across = clamped_unit(cross(motion, other));
            [across, cross(motion, across)]
        }
        Billboard::ScreenVertical => [world_z, clamped_unit(cross(world_z, eye))],
        Billboard::ScreenHorizontal => [world_x, world_y],
        // Halo 2 has none of the later games' styles.
        Billboard::ScreenFacing | Billboard::CameraFacing | Billboard::LocalVertical
        | Billboard::LocalHorizontal | Billboard::World | Billboard::VelocityHorizontal => [view.right, view.up],
    }
}

/// Halo 2's model orientation (0x645A00), before applying the authored
/// rotation around model Y or Z and the independent X/Y/Z scales.
fn h2_model_basis(style: Billboard, velocity: [f32; 3], view: &ViewFrame) -> ([[f32; 3]; 3], [f32; 3]) {
    const Y: [f32; 3] = [0.0, 1.0, 0.0];
    const Z: [f32; 3] = [0.0, 0.0, 1.0];
    match style {
        Billboard::ScreenParallel | Billboard::ScreenPerpendicular => {
            let up = clamped_unit(velocity);
            let [x, y, z] = up;
            // `sub_585030` crosses with the least-aligned world axis.
            let forward = if x.abs() <= y.abs() && x.abs() <= z.abs() {
                [0.0, z, -y]
            } else if z.abs() < y.abs() {
                [y, -x, 0.0]
            } else {
                [-z, 0.0, x]
            };
            let axis = if style == Billboard::ScreenParallel { Y } else { Z };
            ([forward, cross(up, forward), up], axis)
        }
        Billboard::ScreenVertical | Billboard::ScreenHorizontal => {
            let left = cross(Z, view.forward);
            let axis = if style == Billboard::ScreenVertical { Y } else { Z };
            ([cross(left, Z), left, Z], axis)
        }
        Billboard::ScreenFacing | Billboard::CameraFacing | Billboard::LocalVertical
        | Billboard::LocalHorizontal | Billboard::World | Billboard::VelocityHorizontal => {
            let forward = view.forward.map(|component| -component);
            ([forward, cross(forward, view.up), view.up], Y)
        }
    }
}

/// `matrix3x3_rotation_from_axis_and_angle`.
fn axis_rotation(axis: [f32; 3], angle: f32) -> [[f32; 3]; 3] {
    let (sin, cos) = angle.sin_cos();
    let [x, y, z] = axis;
    let rest = axis.map(|value| value * (1.0 - cos));
    [
        [
            rest[0] * x + cos,
            rest[1] * x + sin * z,
            rest[2] * x - sin * y,
        ],
        [
            rest[0] * y - sin * z,
            rest[1] * y + cos,
            rest[2] * y + sin * x,
        ],
        [
            rest[0] * z + sin * y,
            rest[1] * z - sin * x,
            rest[2] * z + cos,
        ],
    ]
}

/// Where `uv` of the quad is in the sprite `frame`.
fn sprite_uv([left, top, width, height]: [f32; 4], [u, v]: [f32; 2]) -> [f32; 2] {
    [u * width + left, v * height + top]
}

impl ParticleSystemDefinition {
    /// The corners of one emitter's particles as `view` sees them, in spawn
    /// order: six for a sprite, three for a model's triangle.
    pub(super) fn emitter_vertices(&self, now: &EmitterNow<'_>, view: &View, vertices: &mut Vec<ParticleCorner>) {
        let look = &*self.look;
        if look.frames.is_empty() {
            return;
        }
        let EmitterNow { emitter, particles, state: base, frame: (offset, turned), surroundings, .. } = *now;
        let [near_range, near_cutoff] = self.near_fade(view);
        let view = &view_frame_of(view);
        let diffuse = surroundings.map_or([1.0; 3], |light| light.diffuse);
        let ambient = surroundings.map_or([0.25; 3], |light| light.ambient);
        let initial = h2_system_color(look.h2_lighting, ambient, diffuse).map(|value| (2.0 * value).min(1.0));
        for particle in particles {
            let state = particle.state(base);
            let place = plus(offset, basis_apply(&turned, particle.position));
            let velocity = basis_apply(&turned, particle.velocity);
            let size = emitter.size.scalar(&state) * emitter.scale.scalar(&state);
            let manual = emitter.rotation.scalar(&state).rem_euclid(1.0);
            let tint = emitter.tint.color(&state);
            let color = look.color.color(&state);
            let alpha = (emitter.alpha.scalar(&state) * look.alpha.scalar(&state)).clamp(0.0, 1.0);
            // Wholly transparent is dead, whatever the blend.
            if alpha == 0.0 {
                continue;
            }
            let [red, green, blue]: [f32; 3] =
                std::array::from_fn(|channel| (tint[channel] * color[channel]).clamp(0.0, 1.0) * initial[channel]);
            let (frames, corner) = match look.sequences.get(particle.sequence) {
                Some((frames, corner)) => (frames, *corner),
                None => (&look.frames, look.corner),
            };
            let count = frames.len();
            let frame_at = particle.frame + look.frame.scalar(&state).rem_euclid(1.0);
            let frame = frame_variant(frame_at, count, look.one_shot, look.backwards && particle.flip[2]);
            let sprite_at = |frame: f32| frames[frame.floor().rem_euclid(count as f32) as usize % count];
            let (first, second) = (sprite_at(frame), sprite_at(frame + 1.0));
            let blend = if look.shader.frame_blend { frame.fract() } else { 0.0 };
            let at_spot = |spot: [f32; 3], mut uv: [f32; 2]| {
                // The near fade is each corner's own, by its depth.
                let depth = dot(view.forward, minus(spot, view.eye));
                let near = near_range * (depth - near_cutoff);
                let near = if near.is_nan() { 0.0 } else { near.clamp(0.0, 1.0) };
                if look.flip_u && particle.flip[0] {
                    uv[0] = 1.0 - uv[0];
                }
                if look.flip_v && particle.flip[1] {
                    uv[1] = 1.0 - uv[1];
                }
                ParticleCorner {
                    place: spot,
                    sprite: sprite_uv(first, uv),
                    next_sprite: sprite_uv(second, uv),
                    billboard: uv,
                    color: [red, green, blue, alpha * near],
                    blend,
                }
            };
            if let (Some(meshes), Some(own)) = (&look.model, &look.halo2) {
                // `0x645A00` takes a model by the particle's number.
                let mesh = &meshes[((particle.id >> 16) % meshes.len() as u64) as usize];
                let scales: [f32; 3] = std::array::from_fn(|axis| own.scale[axis].scalar(&state));
                let (plane, axis) = h2_model_basis(look.billboard, velocity, view);
                let plane = axis_rotation(axis, std::f32::consts::TAU * manual).map(|row| basis_apply(&plane, row));
                let along = |vector: [f32; 3]| -> [f32; 3] {
                    std::array::from_fn(|axis| (0..3).map(|at| vector[at] * plane[at][axis]).sum())
                };
                // Both sides go out: which one draws is the `cull state` of the
                // shader's pass, `none` in most of the kit's (0x645A00 tests nothing).
                for triangle in mesh.as_chunks::<3>().0 {
                    for vertex in triangle {
                        let at = vertex.position.to_array();
                        let moved = along(std::array::from_fn(|axis| at[axis] * scales[axis]));
                        let spot = std::array::from_fn(|axis| place[axis] + moved[axis] * size);
                        vertices.push(at_spot(spot, [vertex.texcoord.x, vertex.texcoord.y]));
                    }
                }
                continue;
            }
            let [x, y, width, height] = corner;
            let basis = billboard(look.billboard, place, velocity, view);
            let turned_up = if look.vertical { 0.25 } else { 0.0 };
            let (sin, cos) = (std::f32::consts::TAU * (manual + turned_up)).sin_cos();
            let spun: [[f32; 3]; 2] = [
                std::array::from_fn(|axis| cos * basis[0][axis] + sin * basis[1][axis]),
                std::array::from_fn(|axis| -sin * basis[0][axis] + cos * basis[1][axis]),
            ];
            let quad = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|[u, v]: [f32; 2]| {
                let planar = [u * width + x, v * height + y];
                let spot = std::array::from_fn(|axis| place[axis] + (spun[0][axis] * planar[0] + spun[1][axis] * planar[1]) * size);
                at_spot(spot, [u, v])
            });
            vertices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use blam_tags::math::real_math::IDENTITY3;

    use crate::effects::particles::emitter::Emitter;
    use crate::effects::particles::look::ParticleLook;
    use crate::effects::particles::property::{ParticleProperty, ParticleState};
    use crate::effects::particles::rules::ParticleRules;
    use crate::effects::particles::sim::Particle;
    use crate::render::render_view::look_along;

    #[test]
    fn a_turn_about_x_carries_y_to_z_and_leaves_x() {
        let turned = axis_rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
        assert!((turned[0][0] - 1.0).abs() < 1e-6);
        assert!((turned[1][2] - 1.0).abs() < 1e-6, "{turned:?}");
        assert!((turned[2][1] + 1.0).abs() < 1e-6, "{turned:?}");
    }

    /// Ten units back from the origin along y, looking at it.
    fn side_view() -> View {
        let (eye, forward, up) = ([0.0, -10.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        View { position: eye, view: look_along(eye, forward, up), forward, ..View::default() }
    }

    /// A Halo 2 system that draws: whole alpha, white, one frame, its near fade
    /// open from where [`side_view`] stands.
    fn drawing_system(look: ParticleLook) -> ParticleSystemDefinition {
        let white = || ParticleProperty::fixed_color(0xFFFF_FFFF).expect("a constant color");
        let emitter = Emitter { tint: white(), ..Emitter::for_test() };
        let look = ParticleLook { frames: vec![[0.0, 0.0, 1.0, 1.0]], color: white(), ..look };
        ParticleSystemDefinition {
            look: Arc::new(look),
            near_range: 1.0,
            near_cutoff: -100.0,
            ..ParticleSystemDefinition::for_test(&ParticleRules::HALO2, vec![emitter])
        }
    }

    /// The corners `system` draws of `count` particles along x, one a unit, its
    /// first emitter's, from [`side_view`].
    fn corners(system: &ParticleSystemDefinition, count: usize) -> Vec<ParticleCorner> {
        let particles: Vec<Particle> = (0..count)
            .map(|at| Particle { id: at as u64, position: [at as f32, 0.0, 0.0], inverse_lifespan: 0.5, ..Particle::default() })
            .collect();
        let now = EmitterNow {
            emitter: &system.emitters[0],
            particles: &particles,
            state: ParticleState::default(),
            frame: ([0.0; 3], IDENTITY3),
            center: [0.0; 3],
            time: 0.5,
            surroundings: None,
        };
        let mut out = Vec::new();
        system.emitter_vertices(&now, &side_view(), &mut out);
        out
    }

    /// Two triangles, six corners, for each live particle, and none for a wholly
    /// transparent one.
    #[test]
    fn each_live_particle_draws_six_corners() {
        assert_eq!(corners(&drawing_system(ParticleLook::for_test()), 4).len(), 6 * 4);
        let clear = ParticleLook { alpha: ParticleProperty::fixed(0.0).expect("a constant"), ..ParticleLook::for_test() };
        assert!(corners(&drawing_system(clear), 4).is_empty(), "a transparent particle drew");
    }

    /// A world-flat quad seen along its plane spans depths: with the cutoff at its
    /// middle its far corners show and its near ones are clear.
    #[test]
    fn the_near_fade_is_per_corner() {
        let view = side_view();
        let flat = |cutoff: f32| ParticleSystemDefinition {
            near_cutoff: cutoff,
            ..drawing_system(ParticleLook {
                corner: [-0.5, -0.5, 1.0, 1.0],
                billboard: Billboard::ScreenHorizontal,
                ..ParticleLook::for_test()
            })
        };
        let depth = |corner: &ParticleCorner| dot(view.forward, minus(corner.place, view.position));
        let whole = corners(&flat(-100.0), 1);
        assert_eq!(whole.len(), 6);
        let base = whole[0].color[3];
        assert!(base > 0.0 && whole.iter().all(|corner| corner.color[3] == base), "control: the same alpha at every corner");
        let middle = whole.iter().map(depth).sum::<f32>() / 6.0;
        let (nearest, farthest) = whole.iter().map(depth).fold((f32::MAX, f32::MIN), |(a, b), d| (a.min(d), b.max(d)));
        assert!(farthest - nearest > 0.1, "the quad spans depths: {nearest}..{farthest}");
        let faded = corners(&flat(middle), 1);
        assert_eq!(faded.len(), whole.len());
        for corner in &faded {
            let expected = base * (depth(corner) - middle).clamp(0.0, 1.0);
            assert!((corner.color[3] - expected).abs() < 1e-4, "corner at depth {} has alpha {}, not {expected}", depth(corner), corner.color[3]);
        }
        assert!(faded.iter().any(|corner| corner.color[3] == 0.0) && faded.iter().any(|corner| corner.color[3] > 0.0), "clear near and showing far");
    }
}
