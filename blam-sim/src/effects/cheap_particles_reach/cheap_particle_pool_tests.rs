//! The notes of the pool: how long a step is kept, how the ring turns, and which
//! slots a view leaves out.

use super::*;
use crate::effects::cheap_particles_reach::CheapTurbulenceMap;

fn texels() -> Arc<CheapTexels> {
    Arc::new(CheapTexels { width: 1, height: 1, texels: vec![[0.0; 4]] })
}

/// One turbulence that turns by a quarter a second.
fn library() -> CheapLibrary {
    CheapLibrary {
        names: Vec::new(),
        types: Vec::new(),
        random: texels(),
        turbulence: vec![[0.25, -0.25, 0.5, 0.125]],
        turbulence_map: CheapTurbulenceMap::One(texels()),
        render: None,
        turbulence_per_type: false,
        type_offset: 0,
    }
}

fn spawn(slots: Vec<Range<u32>>, lifetime: f32) -> CheapSpawn {
    CheapSpawn {
        parameters: [[0.0; 4]; 5],
        transforms: [[0.0; 4]; 3],
        normalize: false,
        position_local: false,
        velocity_local: false,
        place: [0.0; 4],
        forward: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        position: texels(),
        velocity: texels(),
        slots,
        lifetime,
    }
}

fn serials(pool: &CheapPool) -> Vec<u64> {
    pool.steps().iter().map(|step| step.serial).collect()
}

/// A step is kept until its longest life and a tenth of a second are over, and
/// with it all that came after. The first has nothing to update; a pool in
/// which nothing lives notes nothing.
#[test]
fn a_step_is_kept_while_its_particles_may_live() {
    let library = library();
    let mut pool = CheapPool::default();
    pool.step(&library, 0.5, Vec::new());
    assert!(pool.is_empty(), "nothing lives");
    pool.step(&library, 0.5, vec![spawn(Vec::new(), 1.0)]);
    pool.step(&library, 0.5, Vec::new());
    pool.step(&library, 0.5, vec![spawn(Vec::new(), 0.25)]);
    assert_eq!(serials(&pool), [1, 2, 3], "a second is over, the tenth is not");
    let steps = pool.steps();
    assert!(steps[0].update.is_none());
    assert_eq!(steps[1].update.as_deref(), Some(&[[0.5, 0.125, 0.125, 0.875]][..]), "the phase goes round");
    pool.step(&library, 0.125, Vec::new());
    assert_eq!(serials(&pool), [3, 4], "the first is gone, and the update that moved nothing else");
    pool.step(&library, 0.25, Vec::new());
    assert!(pool.is_empty());
}

/// The shaders take half a second at most; what lives is counted by the whole.
#[test]
fn a_long_frame_is_half_a_second_to_the_shaders() {
    let library = library();
    let mut pool = CheapPool::default();
    pool.step(&library, 2.0, vec![spawn(Vec::new(), 3.0)]);
    pool.step(&library, 3.0, Vec::new());
    assert_eq!(pool.steps()[1].dt, 0.5);
    pool.step(&library, 0.2, Vec::new());
    assert!(pool.is_empty());
}

/// An emptied pool leaves a number out, which tells a renderer that what its
/// buffer holds is not what the next step goes on from.
#[test]
fn an_emptied_pool_leaves_a_gap() {
    let library = library();
    let mut pool = CheapPool::default();
    pool.step(&library, 0.1, vec![spawn(pool_slots(3), 1.0)]);
    pool.allot(3, None, false);
    pool.clear();
    assert!(pool.is_empty());
    assert_eq!(pool.allot(1, None, false), pool_slots(1), "from the first slot again");
    pool.step(&library, 0.1, vec![spawn(Vec::new(), 1.0)]);
    assert_eq!(serials(&pool), [3]);
}

fn pool_slots(end: u32) -> Vec<Range<u32>> {
    std::iter::once(0..end).collect()
}

/// Past its end the ring begins again: at its first slot in Halo 4, after as
/// many slots as the spawn had taken in Reach. The next spawn goes on from the
/// same place in both.
#[test]
fn the_ring_begins_again_as_each_game_has_it() {
    let end = MOST_PARTICLES as u32;
    for (skips, wrapped) in [(false, 0..6), (true, 4..10)] {
        let mut pool = CheapPool::default();
        assert_eq!(pool.allot(MOST_PARTICLES - 4, None, skips), pool_slots(end - 4));
        assert_eq!(pool.allot(10, None, skips), [end - 4..end, wrapped]);
        assert_eq!(pool.allot(1, None, skips).first(), Some(&(6..7)));
    }
}

/// A view that hides an object's type leaves out what that object's emitters
/// spawned, and keeps the rest and what no object spawned.
#[test]
fn a_hidden_objects_slots_are_left_out() {
    let mut pool = CheapPool::default();
    assert!(pool.slots_where(&|_| true).is_empty(), "before the first spawn");
    for owner in [Some(ObjectIndex(1)), Some(ObjectIndex(2)), None] {
        pool.allot(2, owner, false);
    }
    let end = MOST_PARTICLES as u32;
    assert_eq!(pool.slots_where(&|_| true), pool_slots(end));
    assert_eq!(pool.slots_where(&|object| object != ObjectIndex(2)), [0..2, 4..end]);
    assert_eq!(pool.slots_where(&|_| false).first(), Some(&(4..end)));
}
