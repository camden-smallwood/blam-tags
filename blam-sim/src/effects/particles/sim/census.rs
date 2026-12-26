//! Every running emitter as a test compares it between two worlds: what it
//! holds and what each gate said of it last.

use blam_tags::math::real_math::BoundingSphere;

use std::collections::HashMap;

use super::{ParticleWorld, RunningSystem, Source, found, in_world, place_of};
use crate::effects::effect_world::{PartKey, PartLocation};
use crate::effects::effects::started::{RunId, StartedEffects};
use crate::effects::particles::emitter::Emitter;
use crate::render::render_view::View;

/// One emitter at one location.
#[derive(Debug, Clone)]
pub struct EmitterCensus {
    /// Its location's.
    pub key: PartKey,
    /// The effect it comes of in the end.
    pub run: RunId,
    /// The effect's part at that marker, itself or what started it.
    pub root: PartKey,
    /// The event of that part and its index in the tag's `particle systems`.
    pub part: Option<(usize, u16)>,
    /// From the part's system down, the place of each in the `children` of the
    /// one before. Empty for the part's own.
    pub path: Vec<u16>,
    /// Its place among the emitters its system has.
    pub emitter: usize,
    pub emitters: usize,
    /// Where it stands in the world.
    pub origin: [f32; 3],
    /// What the view's PVS tests; Halo 2: what its portals do, with `sphere`.
    pub location: PartLocation,
    /// Its location's, as the last step measured it.
    pub sphere: Option<BoundingSphere>,
    /// Halo 2's rules, which have no sphere for each emitter.
    pub halo2: bool,
    /// [`Emitter::bounding_radius`] and what its location adds to it.
    pub radius: f32,
    pub location_radius: f32,
    /// The level of detail of the last step, and the view's own.
    pub lod: f32,
    pub view_lod: f32,
    /// What the last step's views saw of it; Halo 2: for how many frames none
    /// has.
    pub seen: bool,
    pub unseen: u8,
    /// It pulses off the screen, by the level's throttle too.
    pub continues: bool,
    pub freezes: bool,
    /// Its event runs.
    pub runs: bool,
    /// The longest life of a particle, in seconds.
    pub life: f32,
    /// It makes its starting count and nothing after it.
    pub burst: bool,
    /// How many particles it has.
    pub held: usize,
    /// Whether [`ParticleWorld::emitters`] gives it to the view.
    pub drawn: bool,
    /// Where those of its particles are that have a size and are not clear, in
    /// the world.
    pub places: Vec<[f32; 3]>,
}

impl ParticleWorld {
    /// Every emitter of every system that is drawn, as `view` finds it. Leaves
    /// out what a particle started whose own system is gone: nothing says any
    /// more which effect it is of.
    pub fn census(&self, started: &StartedEffects, view: &View) -> Vec<EmitterCensus> {
        let parts: HashMap<PartKey, (usize, u16)> = started.parts().map(|part| (part.key, (part.event, part.part.index))).collect();
        let mut out = Vec::new();
        for system in self.systems.iter().filter(|system| !system.definition.hidden && !system.definition.weather) {
            for (at, location) in system.locations.iter().enumerate() {
                let Some((run, root, path)) = self.root_of(system, at) else { continue };
                let definition = &*system.definition;
                let key = system.key_at(at);
                let stand = place_of(&location.world);
                let stands = location.cluster.unwrap_or_default();
                let drawn: Vec<&Emitter> = self.emitters(key, view).map(|now| now.emitter).collect();
                for (index, (emitter, running)) in definition.emitters.iter().zip(&location.emitters).enumerate() {
                    let frame = running.frame.unwrap_or((stand, location.axes));
                    let shows = |particle: &&super::Particle| {
                        let state = particle.state(location.state);
                        !particle.sheltered
                            && emitter.size.scalar(&state) * emitter.scale.scalar(&state) > 0.0
                            && emitter.alpha.scalar(&state) * definition.look.alpha.scalar(&state) > 0.0
                    };
                    let place = |particle: &super::Particle| if definition.world { particle.position } else { in_world(frame, particle.position, [0.0; 3]).0 };
                    out.push(EmitterCensus {
                        key,
                        run,
                        root,
                        part: parts.get(&root).copied(),
                        path: path.clone(),
                        emitter: index,
                        emitters: definition.emitters.len(),
                        origin: frame.0,
                        location: if system.passes_walls(stands) { PartLocation::Unknown } else { definition.walk_location(stands) },
                        sphere: if definition.rules.halo2_layout { Some(location.bounds) } else { location.sphere },
                        halo2: definition.rules.halo2_layout,
                        radius: emitter.bounding_radius,
                        location_radius: location.sphere.map_or(0.0, |sphere| sphere.radius),
                        lod: location.lod,
                        view_lod: definition.lod_from(stand, view, self.distance_scale),
                        seen: running.seen,
                        unseen: location.unseen.unwrap_or(0),
                        continues: definition.offscreen.goes_on(self.none_offscreen),
                        freezes: definition.offscreen.freezes,
                        runs: system.now.is_some_and(|now| now.running.is_some()),
                        life: emitter.lifespan.range_most(),
                        burst: emitter.rate.range_most() <= 0.0,
                        held: running.particles.len(),
                        drawn: drawn.iter().any(|shown| std::ptr::eq(*shown, &**emitter)),
                        places: running.particles.iter().filter(shows).map(place).collect(),
                    });
                }
            }
        }
        out
    }

    /// The effect, the part and the way from it to location `at` of `system`.
    fn root_of<'a>(&'a self, mut system: &'a RunningSystem, mut at: usize) -> Option<(RunId, PartKey, Vec<u16>)> {
        let mut path = Vec::new();
        loop {
            match &system.source {
                Source::Event { run, .. } => {
                    path.reverse();
                    return Some(((*run)?, system.key_at(at), path));
                }
                Source::Particle { parent, child, .. } => {
                    path.push(*child);
                    let (next, location) = found(&self.systems, *parent)?;
                    (system, at) = (self.systems.get(next)?, location);
                }
            }
        }
    }
}
