//! Reach's particle collision budget: one heap for the whole level, which
//! decides the few particles a step's colliders test.
//!
//! `update_particles_collider` (the 360's 0x82EDF348) scores every
//! particle its collider moves with `get_particle_priority` (0x82EDFCE0)
//! and inserts it into `c_particle_system::x_particle_collision_heap`
//! (`s_particle_heap::insert`, 0x82EDF7F8), which keeps the [`HEAP_SIZE`]
//! highest. The next frame `c_particle_system::frame_advance_all`
//! (0x82ECF880) flags those (particle flag 0x20) and clears the heap; only a
//! flagged particle runs `collide_particle` (0x82EDE3B8). The score reads
//! the render camera; with several views a particle has the best score of any.
//!
//! A particle is keyed by its emitter's number in the world and its own id. What
//! the heap keeps depends on the scores and keys alone, not on the order they
//! come in, so emitters may be stepped side by side.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard, PoisonError};

use blam_tags::math::real_math::{clamped_unit, dot, length, minus};

use crate::render::render_view::View;

/// `s_particle_heap`'s room: `insert` keeps 7.
const HEAP_SIZE: usize = 7;

/// `get_particle_priority`'s multipliers (0x85271644–0x8527164C): ×10 for a
/// particle due to hit within the frame, ×0.01 for one not due to hit
/// within it, or one that found nothing ahead longer than a frame ago.
const COLLISION_PRIORITY_INCREASE: f32 = 10.0;
const NO_COLLISION_PRIORITY_REDUCTION: f32 = 0.01;

/// A particle: its emitter's number and its own.
pub(crate) type HeapKey = (u64, u64);

/// A view as a step scores by it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Eye {
    position: [f32; 3],
    forward: [f32; 3],
    /// `render_camera::vertical_field_of_view` (radians).
    vertical_fov: f32,
    /// `render_camera::field_of_view_scale`.
    fov_scale: f32,
}

impl From<&View> for Eye {
    fn from(view: &View) -> Self {
        Self {
            position: view.position,
            forward: view.forward,
            vertical_fov: 2.0 * view.projection[1][1].recip().atan(),
            fov_scale: view.fov_scale,
        }
    }
}

#[derive(Debug, Default)]
struct HeapState {
    /// This step's best, highest first.
    best: Vec<(f32, HeapKey)>,
    /// The last step's: they collide in this one.
    picked: BTreeSet<HeapKey>,
    /// Whether anything was scored since the step began.
    scored: bool,
    eyes: Vec<Eye>,
}

/// One world's collision heap.
#[derive(Debug, Default)]
pub struct ParticleHeap {
    state: Mutex<HeapState>,
}

impl ParticleHeap {
    fn lock(&self) -> MutexGuard<'_, HeapState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `frame_advance_all`'s start: the last step's best become this one's
    /// picks, the heap empties, and `eyes` score. Of two calls with nothing
    /// scored between them the second only takes the eyes.
    pub(crate) fn begin_step(&self, eyes: &[View]) {
        let mut state = self.lock();
        if std::mem::take(&mut state.scored) {
            state.picked = state.best.drain(..).map(|(_, key)| key).collect();
        }
        state.eyes.clear();
        state.eyes.extend(eyes.iter().map(Eye::from));
    }

    /// Whether particle `key` was picked to collide in this step.
    pub(crate) fn picked(&self, key: HeapKey) -> bool {
        self.lock().picked.contains(&key)
    }

    /// Scores a particle at `position` in the world (its other terms are
    /// [`particle_priority`]'s), and keeps it while it is among the best. With no
    /// eye nothing scores.
    pub(crate) fn score(&self, key: HeapKey, position: [f32; 3], wait: f32, params: &[f32; 9], dt: f32) {
        let mut state = self.lock();
        let scores = state.eyes.iter().map(|eye| particle_priority(position, wait, params, eye, dt));
        let Some(score) = scores.max_by(f32::total_cmp) else { return };
        state.scored = true;
        // `s_particle_heap::insert`; two of one score go by their keys.
        let at = state.best.partition_point(|kept| better(kept, &(score, key)) == Ordering::Less);
        if at < HEAP_SIZE {
            state.best.insert(at, (score, key));
            state.best.truncate(HEAP_SIZE);
        }
    }
}

/// The higher score first.
fn better(a: &(f32, HeapKey), b: &(f32, HeapKey)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// `get_particle_priority` for a particle at `position` (world) whose
/// time-to-hit is `wait` (`+27`; above 0 a hit is due in that long, below 0
/// nothing was found ahead that long ago), the collider's constant
/// parameters `params` (2: base, 3: off-view factor, 5 and 6: the distance
/// ramp's near and far), its base `1` (`+26`, 1 at spawn), and the frame's
/// `dt`. 0 where the ramp's far is not past its near.
fn particle_priority(position: [f32; 3], wait: f32, params: &[f32; 9], eye: &Eye, dt: f32) -> f32 {
    let mut score = params[2];
    let (near, far) = (params[5], params[6]);
    if far <= near {
        return score;
    }
    let to = minus(position, eye.position);
    let ramp = ((far - length(to) * eye.fov_scale) / (far - near)).clamp(0.0, 1.0);
    score *= ramp;
    let facing = dot(clamped_unit(to), eye.forward);
    let in_view = (eye.vertical_fov * 0.5).cos() * 0.7;
    score *= if facing >= in_view { 1.0 } else { params[3] };
    if wait > 0.0 {
        score *= if wait <= dt { COLLISION_PRIORITY_INCREASE } else { NO_COLLISION_PRIORITY_REDUCTION };
    } else if wait < 0.0 && -wait > dt {
        score *= NO_COLLISION_PRIORITY_REDUCTION;
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    const EYE: Eye = Eye { position: [0.0; 3], forward: [1.0, 0.0, 0.0], vertical_fov: 1.0, fov_scale: 1.0 };
    /// The defaults: base 1, nothing off view, near 0, far 10.
    const PARAMS: [f32; 9] = [0.0, 1.0, 1.0, 0.0, 0.7, 0.0, 10.0, 0.0, 2.0];
    const STEP: f32 = 1.0 / 30.0;

    fn heap() -> ParticleHeap {
        let heap = ParticleHeap::default();
        heap.lock().eyes.push(EYE);
        heap
    }

    /// The heap keeps the 7 best, in whatever order they come; they collide in
    /// the next step, and in the one after nothing does that was not scored
    /// again.
    #[test]
    fn the_seven_best_collide_in_the_next_step_whatever_their_order() {
        let ahead = |at: u64| [at as f32 + 1.0, 0.0, 0.0];
        let picks = |order: &mut dyn Iterator<Item = u64>| {
            let heap = heap();
            for at in order {
                heap.score((0, at), ahead(at), 0.0, &PARAMS, STEP);
            }
            heap.begin_step(&[]);
            heap.begin_step(&[]);
            let picked: Vec<u64> = (0..9).filter(|at| heap.picked((0, *at))).collect();
            picked
        };
        assert_eq!(picks(&mut (0..9)), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(picks(&mut (0..9).rev()), [0, 1, 2, 3, 4, 5, 6]);
    }

    /// A particle 5 ahead in view scores 0.5, one due to hit within the step ten
    /// times that, one behind the eye and one at the far distance nothing.
    #[test]
    fn priority_ramps_with_distance_view_and_the_hit_ahead() {
        let score = |x: f32, wait: f32| particle_priority([x, 0.0, 0.0], wait, &PARAMS, &EYE, STEP);
        assert!((score(5.0, 0.0) - 0.5).abs() < 1e-6);
        assert!((score(5.0, 0.01) - 5.0).abs() < 1e-5);
        assert_eq!(score(-5.0, 0.0), 0.0);
        assert_eq!(score(10.0, 0.0), 0.0);
    }
}
