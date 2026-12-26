//! What the one pool on the card is to do. The game keeps every cheap particle
//! in a buffer that compute shaders write: here each step is noted with what it
//! spawns, for as long as something of it lives, and a renderer runs the notes
//! it has not run yet. One that has no buffer yet, or a new device, or was away,
//! runs them all from an empty pool and has every particle that lives.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use super::cheap_particle_type_library::{CheapLibrary, CheapTexels};
use crate::objects::object_placement::ObjectIndex;

/// `s_cheap_particle_system::k_max_particles`.
pub const MOST_PARTICLES: usize = 0x2000;
/// `shader_setup_global_state` (Reach Sapien 0x1405BB210, Halo 4 0x1406A74A0):
/// the shaders' `delta_time.x` is the frame's, at most this.
const MOST_SHADER_STEP: f32 = 0.5;
/// How much longer than its longest life the pool runs on after a spawn (Reach
/// Sapien 0x1405BB5B0, Halo 4 0x1406A77E0).
const LAST_BREATH: f32 = 0.1;

/// What an emitter spawns in one step, by the names of the spawn shaders.
#[derive(Debug, Clone, PartialEq)]
pub struct CheapSpawn {
    /// The position's, velocity's and time's parameters, the thresholds of the
    /// types and their constants.
    pub parameters: [[f32; 4]; 5],
    /// Into the random, position and velocity textures.
    pub transforms: [[f32; 4]; 3],
    pub normalize: bool,
    pub position_local: bool,
    pub velocity_local: bool,
    /// Where, and the packed lighting.
    pub place: [f32; 4],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub position: Arc<CheapTexels>,
    pub velocity: Arc<CheapTexels>,
    /// The slots of the pool that it writes.
    pub slots: Vec<Range<u32>>,
    /// How long the longest of them lives.
    pub lifetime: f32,
}

/// One frame of the pool: first every particle moves, then the new ones come.
#[derive(Debug, Clone, PartialEq)]
pub struct CheapStep {
    /// One more than the step's before it. A gap: the pool was emptied between.
    pub serial: u64,
    /// As the shaders take it.
    pub dt: f32,
    /// Each kind of turbulence's `(du_dp, dv_dp, phase u, phase v)`. `None`
    /// while nothing lives: the game then has no update.
    pub update: Option<Vec<[f32; 4]>>,
    pub spawns: Vec<CheapSpawn>,
}

#[derive(Default)]
pub(super) struct CheapPool {
    /// The steps whose particles may live, each with when its last is gone.
    steps: VecDeque<(f64, Arc<CheapStep>)>,
    /// The time that the pool has run.
    now: f64,
    serial: u64,
    /// `spawn_offset`.
    cursor: usize,
    /// Each kind of turbulence's `(u, v)` phase.
    phases: Vec<[f32; 2]>,
    /// Not the game's: by slot, the object whose emitter spawned it, so that a
    /// view that hides its type leaves it out. Empty before the first spawn.
    owners: Vec<Option<ObjectIndex>>,
}

fn frac(x: f32) -> f32 {
    x - x.floor()
}

impl CheapPool {
    /// Nothing lives, and the next particle takes the first slot.
    pub(super) fn clear(&mut self) {
        // The number left out tells a renderer to empty its buffer.
        *self = Self { serial: self.serial + 1, ..Self::default() };
    }

    pub(super) fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The next `count` slots of the ring, over whatever was there. Reach's rows
    /// (0x1405BBAD0) go on counting from the start of the spawn where the ring
    /// begins again, so that many of its first slots are passed over
    /// (`skips`); Halo 4 (0x1406A7AF0) starts at the first.
    pub(super) fn allot(&mut self, count: usize, owner: Option<ObjectIndex>, skips: bool) -> Vec<Range<u32>> {
        self.owners.resize(MOST_PARTICLES, None);
        let mut runs = Vec::new();
        let mut taken = 0;
        while taken < count {
            let pass = (count - taken).min(MOST_PARTICLES - self.cursor);
            let first = if skips { self.cursor + taken } else { self.cursor };
            let run = first.min(MOST_PARTICLES)..(first + pass).min(MOST_PARTICLES);
            if !run.is_empty() {
                self.owners[run.clone()].fill(owner);
                runs.push(run.start as u32..run.end as u32);
            }
            self.cursor = (self.cursor + pass) % MOST_PARTICLES;
            taken += pass;
        }
        runs
    }

    /// Notes a step (Reach Sapien 0x1405BBF90, Halo 4 0x1406A7C30): the pool is
    /// updated while anything may live, then spawned into.
    pub(super) fn step(&mut self, library: &CheapLibrary, dt: f32, spawns: Vec<CheapSpawn>) {
        self.now += f64::from(dt);
        while self.steps.front().is_some_and(|(gone, _)| *gone <= self.now) {
            self.steps.pop_front();
        }
        let update = (!self.steps.is_empty()).then(|| self.turbulence(library, dt));
        if update.is_none() && spawns.is_empty() {
            return;
        }
        let gone = spawns.iter().map(|spawn| self.now + f64::from(spawn.lifetime + LAST_BREATH)).fold(self.now, f64::max);
        self.serial += 1;
        let step = CheapStep { serial: self.serial, dt: dt.min(MOST_SHADER_STEP), update, spawns };
        self.steps.push_back((gone, Arc::new(step)));
    }

    /// The phases move by the frame, unlike the shaders without a limit (Reach
    /// Sapien 0x1405BC150, Halo 4 0x1406A7E60).
    fn turbulence(&mut self, library: &CheapLibrary, dt: f32) -> Vec<[f32; 4]> {
        self.phases.resize(library.turbulence.len(), [0.0; 2]);
        let kinds = library.turbulence.iter().zip(&mut self.phases);
        kinds
            .map(|(&[du_dt, dv_dt, du_dp, dv_dp], phase)| {
                *phase = [frac(phase[0] + du_dt * dt), frac(phase[1] + dv_dt * dt)];
                [du_dp, dv_dp, phase[0], phase[1]]
            })
            .collect()
    }

    pub(super) fn steps(&self) -> Vec<Arc<CheapStep>> {
        self.steps.iter().map(|(_, step)| Arc::clone(step)).collect()
    }

    /// The slots of the pool whose object `shown` keeps, in runs; none before
    /// the first spawn. A slot that no object spawned is always kept.
    pub(super) fn slots_where(&self, shown: &dyn Fn(ObjectIndex) -> bool) -> Vec<Range<u32>> {
        let mut runs: Vec<Range<u32>> = Vec::new();
        for (slot, owner) in (0_u32..).zip(&self.owners) {
            if owner.is_some_and(|owner| !shown(owner)) {
                continue;
            }
            match runs.last_mut() {
                Some(run) if run.end == slot => run.end += 1,
                _ => runs.push(slot..slot + 1),
            }
        }
        runs
    }
}

#[cfg(test)]
#[path = "cheap_particle_pool_tests.rs"]
mod tests;
