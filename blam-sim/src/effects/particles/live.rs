//! The live particles of a system, each as the card's update shader leaves it:
//! what a renderer packs and expands into sprites itself.

use crate::effects::effect_lightprobe::lightmap_tint;
use crate::effects::particles::property::ParticleProperty;
use crate::effects::particles::shader::below_one;
use crate::effects::particles::sim::EmitterNow;
use crate::effects::particles::system::ParticleSystemDefinition;
use crate::render::render_exposure::probe_of_lighting;
use crate::render::render_view::View;

/// One live particle as the card's update shader leaves it
/// (`s_particle_state`).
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
    /// Sort center, even when `to_world` is the identity for world-space particles.
    pub center: [f32; 3],
    /// Reach's low-resolution sort queue, regardless of the render target used.
    pub bucketed: bool,
    /// `frame_texcoord`'s scroll at the simulation clock, in sprite units.
    pub scroll: [f32; 2],
    /// The placement's ten probe constants, when it has a sample.
    pub lighting: Option<[[f32; 4]; 10]>,
    /// In the order the game draws them.
    pub particles: Vec<LiveParticle>,
    /// The near fade and its cutoff: inverse range for the shared billboard
    /// shader, range for the Halo 4/H2A material.
    pub near: [f32; 2],
    /// `psBlackOrWhitePointEnabled`: set unless the black point is ever 0
    /// and the white point 1 (`c_particle_emitter_definition` postprocess).
    pub black_or_white: bool,
}

/// Whether `property` is `rest` whatever happens.
fn stays(property: &ParticleProperty, rest: f32) -> bool {
    property.function.as_constant() == Some(rest)
}

impl ParticleSystemDefinition {
    /// `particle_update.fx`'s outputs for the particles of one emitter as `view`
    /// draws them.
    pub(super) fn live_emitter(&self, now: &EmitterNow<'_>, view: &View) -> LiveEmitter {
        let look = &*self.look;
        let EmitterNow { emitter, particles, state: base, frame: (place, [forward, left, up]), surroundings, .. } = *now;
        let white = emitter.update_terms.as_ref().and_then(|terms| terms.white_point());
        let initial = surroundings.map_or([1.0; 3], |light| {
            let tint = match (look.tint_from_lightmap, look.later_look) {
                (false, _) => [1.0; 3],
                (true, false) => lightmap_tint(&light.probe),
                (true, true) => probe_of_lighting(&light.probe).lightmap_tint(),
            };
            if look.tint_from_diffuse { std::array::from_fn(|axis| tint[axis] * light.diffuse[axis]) } else { tint }
        });
        // `random u/v mirror` reads bit 0 of `256·random`.
        let mirror = |flip: bool| if flip { 1.5 / 256.0 } else { 0.5 / 256.0 };
        let count = particles.len();
        let in_order = (0..count).map(|at| &particles[if self.newest_first { count - 1 - at } else { at }]);
        // One under the weather occlusion has no color (`m_color.w` 0), and
        // `default_vs` drops it.
        let live = in_order.filter(|particle| !particle.sheltered).map(|particle| {
            let state = particle.state(base);
            let (tint, color) = (emitter.tint.color(&state), look.color.color(&state));
            let [red, green, blue] = std::array::from_fn(|channel| {
                let value = (tint[channel] * color[channel]).clamp(0.0, 1.0);
                if self.rules.actual_material { value } else { value * initial[channel] }
            });
            let alpha = (emitter.alpha.scalar(&state) * look.alpha.scalar(&state)).clamp(0.0, 1.0);
            let [size_factor, aspect_factor] = emitter.update_terms.as_ref().map_or([1.0; 2], |terms| terms.size_and_aspect(&state));
            let [first, second, third, fourth, fifth, sixth, ..] = particle.seeds;
            LiveParticle {
                position: particle.position,
                size: emitter.size.scalar(&state) * emitter.scale.scalar(&state) * size_factor,
                velocity: particle.velocity,
                aspect: look.aspect.scalar(&state) * aspect_factor,
                random: [mirror(particle.flip[0]), mirror(particle.flip[1]), first, second],
                random2: [third, fourth, fifth, sixth],
                physical_rotation: if emitter.rotation_given { 0.0 } else { particle.rotation.rem_euclid(1.0) },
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
                black_point: below_one(emitter.black_point.scalar(&state)),
                white_point: white.map_or(1.0, |white| white.scalar(&state)).clamp(0.0, 1.0),
                palette: if look.cheap { 0.5 } else { below_one(look.palette.scalar(&state)) },
                axis: particle.axis,
                color: [red, green, blue, alpha],
                initial_color: [initial[0], initial[1], initial[2], 0.0],
            }
        });
        let [range, cutoff] = self.near_fade(view);
        LiveEmitter {
            to_world: [forward, left, up, place],
            center: now.center,
            bucketed: self.reach_resolution.is_some_and(|resolution| resolution.bucketed(now.center, view)),
            scroll: emitter.scroll.map(|speed| speed * now.time as f32),
            lighting: surroundings.map(|light| light.probe),
            particles: live.collect(),
            near: [if self.rules.actual_material { range.recip() } else { range }, cutoff],
            black_or_white: !stays(&emitter.black_point, 0.0) || white.is_some_and(|white| !stays(white, 1.0)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::math::real_math::IDENTITY3;

    use super::*;
    use crate::effects::effect_world::PartKey;
    use crate::effects::particles::emitter::Emitter;
    use crate::effects::particles::look::ParticleLook;
    use crate::effects::particles::property::ParticleState;
    use crate::effects::particles::rules::{ParticlePool, ParticleRules};
    use crate::effects::particles::sim::{Particle, ParticleWorld};
    use crate::effects::surroundings::SurroundingLight;

    /// What is live of `count` white particles along x, one a unit, oldest first,
    /// of a Halo 3 system with `look`.
    fn live(look: ParticleLook, newest_first: bool, count: usize, surroundings: Option<SurroundingLight>) -> Vec<LiveParticle> {
        let white = || ParticleProperty::fixed_color(0xFFFF_FFFF).expect("a constant color");
        let emitter = Emitter { tint: white(), ..Emitter::for_test() };
        let system = ParticleSystemDefinition {
            look: Arc::new(ParticleLook { color: white(), ..look }),
            newest_first,
            ..ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![emitter])
        };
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
            surroundings,
        };
        system.live_emitter(&now, &View::default()).particles
    }

    /// Reach's particles draw newest first (its card rows,
    /// `c_particle_emitter_gpu::render`), unless `render in spawn order`: the
    /// spawn order reversed. Control: the spawn-order draw.
    #[test]
    fn a_newest_first_system_draws_its_particles_in_reverse_spawn_order() {
        let drawn = |newest_first: bool| live(ParticleLook::for_test(), newest_first, 5, None).iter().map(|particle| particle.position[0]).collect::<Vec<_>>();
        assert_eq!(drawn(true), [4.0, 3.0, 2.0, 1.0, 0.0]);
        assert_eq!(drawn(false), [0.0, 1.0, 2.0, 3.0, 4.0], "control: the spawn order");
        const { assert!(ParticleRules::REACH.draws_newest_first && !ParticleRules::HALO3.draws_newest_first) };
    }

    /// With `BLAM_TEST_H3EK`: brute_mist sets `tint from diffuse texture`
    /// (its appearance flags in the kit), brute_fluid_spray does not, and a
    /// tinted particle's color is multiplied by the lighting sample's diffuse
    /// (`initialize_particle`, Ares `particle_definitions.cpp:230`).
    #[test]
    fn kit_halo3_brute_mist_is_tinted_by_the_diffuse_sample() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo3) else { return };
        let tags = kit.tags();
        let look = |path: &str| tags.runtime::<ParticleLook>((b"prt3", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        assert!(look(r"fx\particles\material\blood\brute_mist").tint_from_diffuse, "brute_mist is tinted from the diffuse texture");
        assert!(!look(r"fx\particles\material\blood\brute_fluid_spray").tint_from_diffuse, "control: brute_fluid_spray is not");

        let colors = |tinted: bool, diffuse: [f32; 3]| -> Vec<[f32; 4]> {
            let light = SurroundingLight { diffuse, ambient: [0.25; 3], probe: [[0.0; 4]; 10], intensity: None, color: None };
            let look = ParticleLook { tint_from_diffuse: tinted, ..ParticleLook::for_test() };
            live(look, false, 3, Some(light)).iter().map(|particle| particle.color).collect()
        };
        let all = |drawn: Vec<[f32; 4]>, wanted: [f32; 4]| {
            drawn.len() == 3 && drawn.iter().flat_map(|color| color.iter().zip(&wanted)).all(|(a, b)| (a - b).abs() < 1e-5)
        };
        assert!(all(colors(true, [1.0; 3]), [1.0; 4]));
        assert!(all(colors(true, [0.5, 0.25, 1.0]), [0.5, 0.25, 1.0, 1.0]));
        assert!(all(colors(false, [0.5, 0.25, 1.0]), [1.0; 4]), "control: no flag, no tint");
    }

    /// A system's live particles are handed over every one, in one emitter at
    /// its location, with their alpha whole.
    #[test]
    fn a_material_system_hands_over_every_live_particle() {
        let constant = |value: f32| ParticleProperty::fixed(value).expect("a constant");
        let emitter = Emitter { rate: constant(60.0), lifespan: constant(2.0), ..Emitter::for_test() };
        let system = ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![emitter]);
        let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system, [0.0; 3])]);
        let eye = View { position: [-10.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], observer_scale: 1.0, ..View::default() };
        world.step_alone(&[eye], 0.5, 1.0);
        let key = PartKey { run: 0, slot: 0 };
        let count = world.count(key);
        assert!(count > 0, "the system emits");
        let mut live = Vec::new();
        world.live(key, &eye, &mut live);
        assert_eq!(live.len(), 1, "one emitter at one location");
        assert_eq!(live[0].particles.len(), count);
        assert!(live[0].particles.iter().all(|particle| particle.color[3] == 1.0));
        assert_eq!(live[0].to_world[3], [0.0; 3], "at the system's own place");
    }
}
