//! The live particles of a system, each as the card's update shader leaves
//! it, for a game that draws its particles through a material of its own.

use crate::effects::particles::sim::{ParticleField, RunningEmitter, location};
use crate::effects::particles::system::ParticleSystem;
use crate::effects::particles::{FunctionValues, ViewFrame};

/// One live particle as the card's update shader leaves it
/// (`s_particle_state`), for a game that draws its particles from their
/// states to pack.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiveParticle {
    /// In emitter space.
    pub position: [f32; 3],
    /// Half the quad's extent.
    pub size: f32,
    pub velocity: [f32; 3],
    pub aspect: f32,
    pub random: [f32; 4],
    pub random2: [f32; 4],
    pub physical_rotation: f32,
    pub manual_rotation: f32,
    pub animated_frame: f32,
    pub manual_frame: f32,
    pub birth_time: f32,
    pub inverse_lifespan: f32,
    /// Of its life, 0 to 1.
    pub age: f32,
    pub intensity: f32,
    pub rotation_rate: f32,
    pub frame_rate: f32,
    pub simulation: [f32; 2],
    pub black_point: f32,
    pub white_point: f32,
    pub palette: f32,
    pub axis: [f32; 3],
    /// Tint times colour, and alpha.
    pub color: [f32; 4],
    /// The spawn colour, and the exposure exponent in `.3`.
    pub initial_color: [f32; 4],
}

/// One emitter's live particles at one location, and the matrix from their
/// space to the world.
#[derive(Debug, Clone)]
pub struct LiveEmitter {
    /// `vs_emitter_to_world_matrix`: forward, left, up and position.
    pub to_world: [[f32; 3]; 4],
    pub particles: Vec<LiveParticle>,
    /// `near fade range` and its cutoff.
    pub near: [f32; 2],
    /// `psBlackOrWhitePointEnabled`: set unless the black point is ever 0
    /// and the white point 1 (`c_particle_emitter_definition` postprocess).
    pub black_or_white: bool,
}

/// What a system's live emitters are read at this frame: its object's
/// function values and bones, the view, the time and the effect's onset.
#[derive(Clone, Copy)]
pub struct LiveFrame<'a> {
    pub values: Option<&'a FunctionValues>,
    pub bones: Option<&'a [[f32; 4]]>,
    pub view: &'a ViewFrame,
    pub time: f32,
    pub onset: f32,
}

impl ParticleField {
    /// Each emitter of `system`'s live particles, at each of its locations,
    /// for its material to draw.
    pub fn live_emitters(
        &self,
        index: usize,
        system: &ParticleSystem,
        at: LiveFrame<'_>,
    ) -> Vec<LiveEmitter> {
        let LiveFrame {
            values,
            bones,
            view,
            time,
            onset,
        } = at;
        let mut draws = Vec::new();
        if system.hidden || system.look.material.is_none() {
            return draws;
        }
        if system.child {
            for run in self.instances.get(index).into_iter().flatten() {
                let Some(lod) = self.draw_location_lod(system, run.origin, view.eye, run.lod) else { continue };
                system.live_emitters_at(
                    &run.running,
                    (run.origin, run.axes, run.start, Some(run.terms())),
                    values,
                    time,
                    (self.seen.as_deref().map(|planes| (planes, 0.0)), lod),
                    &mut draws,
                );
            }
            return draws;
        }
        let Some(running) = self.running.get(index) else {
            return draws;
        };
        let (origin, axes) = location(system, bones);
        let Some(lod) = self.draw_location_lod(system, origin, view.eye, self.stepped_lod(index)) else { return draws };
        let cull = self.seen.as_deref().map(|planes| (planes, self.bounds.get(index).copied().flatten().map_or(0.0, |(_, radius)| radius)));
        system.live_emitters_at(
            running,
            (origin, axes, onset, None),
            values,
            time,
            (cull, lod),
            &mut draws,
        );
        draws
    }
}

impl ParticleSystem {
    /// `particle_update.fx`'s outputs for each live particle of a location.
    #[allow(clippy::too_many_arguments, reason = "moved from Baboon as it was: the engine call it mirrors takes these")]
    fn live_emitters_at(
        &self,
        running: &[RunningEmitter],
        (origin, axes, onset, run): ([f32; 3], [[f32; 3]; 3], f32, Option<crate::effects::particles::sim::RunTerms>),
        values: Option<&FunctionValues>,
        time: f32,
        (cull, lod): (crate::effects::particles::sim::DrawCull<'_>, f32),
        draws: &mut Vec<LiveEmitter>,
    ) {
        let system = self;
        let look = &*system.look;
        let location = crate::effects::particles::sim::resting_state_with_lod(system, values, run, lod, time, time - onset);
        for (emitter, running) in system.emitters.iter().zip(running) {
            let (base, offset, turned) = system.emitter_space(emitter, running, (origin, axes), location);
            // `submit` draws nothing of an emitter out of view.
            let at = if system.world { crate::effects::particles::sim::emitter_frame(emitter, origin, axes, &base).0 } else { offset };
            if !crate::effects::particles::sim::emitter_drawn(system, emitter, at, cull) {
                continue;
            }
            // `random u/v mirror` reads bit 0 of `256·random`.
            let mirror = |flip: bool| if flip { 1.5 / 256.0 } else { 0.5 / 256.0 };
            let mut live = Vec::with_capacity(running.particles.len());
            for particle in &running.particles {
                let state = particle.state(base);
                let tint = emitter.tint.color(&state);
                let color = look.color.color(&state);
                let alpha =
                    (emitter.alpha.scalar(&state) * look.alpha.scalar(&state)).clamp(0.0, 1.0);
                let rgb: [f32; 3] =
                    std::array::from_fn(|axis| (tint[axis] * color[axis]).clamp(0.0, 1.0));
                let [size_factor, aspect_factor] = emitter
                    .update_terms
                    .as_ref()
                    .map_or([1.0; 2], |terms| terms.size_and_aspect(&state));
                let white_point = emitter
                    .update_terms
                    .as_ref()
                    .and_then(|terms| terms.white_point())
                    .map_or(1.0, |white| white.scalar(&state));
                live.push(LiveParticle {
                    position: particle.position,
                    size: emitter.size.scalar(&state) * emitter.scale.scalar(&state) * size_factor,
                    velocity: particle.velocity,
                    aspect: look.aspect.scalar(&state) * aspect_factor,
                    random: [
                        mirror(particle.flip[0]),
                        mirror(particle.flip[1]),
                        particle.seeds[0],
                        particle.seeds[1],
                    ],
                    random2: [
                        particle.seeds[2],
                        particle.seeds[3],
                        particle.seeds[4],
                        particle.seeds[5],
                    ],
                    physical_rotation: if emitter.rotation_given {
                        0.0
                    } else {
                        particle.rotation.rem_euclid(1.0)
                    },
                    manual_rotation: emitter.rotation.scalar(&state).rem_euclid(1.0),
                    animated_frame: particle.frame.rem_euclid(1.0),
                    manual_frame: look.frame.scalar(&state).rem_euclid(1.0),
                    birth_time: particle.emission_time,
                    inverse_lifespan: particle.inverse_lifespan,
                    age: particle.age,
                    intensity: look.intensity.scalar(&state),
                    rotation_rate: particle.rotation_rate,
                    frame_rate: particle.frame_rate,
                    simulation: [0.0; 2],
                    // A black point of 1 would pick a sixth corner set, past
                    // the five; GLSL reads nothing sound there.
                    black_point: emitter.black_point.scalar(&state).clamp(0.0, 0.998),
                    white_point: white_point.clamp(0.0, 1.0),
                    palette: look.palette.scalar(&state).clamp(0.0, 1.0),
                    axis: particle.axis,
                    color: [rgb[0], rgb[1], rgb[2], alpha],
                    initial_color: [1.0, 1.0, 1.0, 0.0],
                });
            }
            if live.is_empty() {
                continue;
            }
            draws.push(LiveEmitter {
                to_world: [turned[0], turned[1], turned[2], offset],
                particles: live,
                near: [system.near_range.recip(), system.near_cutoff],
                black_or_white: emitter
                    .black_point
                    .function
                    .as_constant()
                    .is_none_or(|value| value != 0.0)
                    || emitter
                        .update_terms
                        .as_ref()
                        .and_then(|terms| terms.white_point())
                        .is_some_and(|white| {
                            white
                                .function
                                .as_constant()
                                .is_none_or(|value| value != 1.0)
                        }),
            });
        }
    }
}
