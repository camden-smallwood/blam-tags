//! How many dynamic lights and lightmap shadows a Halo 2 view draws, and how
//! the rest fade (the game's `render_light_suppression.cpp`; MCC Sapien
//! addresses).
//!
//! `render_lights` (`0x8136B0`) and the lightmap shadows (`0x813300`) hand
//! what the camera collected to a list of the same kind, one of each per
//! window ([`Halo2SuppressionTracker`]), each frame: an update (`0x834640`),
//! then a limit (`0x834BC0`). The lights keep three, the shadows four.
//!
//! The player's own first-person lights go ahead of the rest in the game;
//! the preview has no player.

use crate::game::game_rules::MCC_TICK_RATE;

/// The most lights or shadows a list follows (`0x834640`).
const COLLECT: usize = 32;

/// The most frames [`Followed::settle`] runs (a fade from 1 takes 20 at the
/// slower step).
const SETTLE_FRAMES: usize = 256;

/// What one of the two hands the limit (`0x834BC0`'s last arguments).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2SuppressionLimit {
    /// How many stay at full strength.
    pub kept: usize,
    /// How much a fade speeds up a frame.
    pub step: f32,
}

impl Halo2SuppressionLimit {
    /// `0x8136B0`.
    pub const LIGHTS: Self = Self { kept: 3, step: 0.01 };
    /// `0x813300`.
    pub const SHADOWS: Self = Self { kept: 4, step: 0.005 };
}

/// One light or shadow the camera collected.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Halo2SuppressionCandidate {
    /// Any id stable from frame to frame.
    pub key: u64,
    /// The strength it fades in to: its fade by distance.
    pub alpha: f32,
    /// How large it shows, [`View::sphere_pixels`] (`0x7FA6D0`). That goes by
    /// the depth in the view, not the distance: of two the same distance away
    /// the one off to the side ranks higher.
    ///
    /// [`View::sphere_pixels`]: crate::render::render_view::View::sphere_pixels
    pub size: f32,
    /// The ultimate parent of the object it hangs on.
    pub parent: Option<u32>,
    /// It hangs on a weapon.
    pub on_weapon: bool,
    /// The light's `light framerate killer`: never faded out, and never put
    /// out for another light of its object.
    pub framerate_killer: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Tracked {
    candidate: Halo2SuppressionCandidate,
    /// What it draws at (`+24`) and the speed that changes by (`+20`).
    strength: f32,
    velocity: f32,
    /// No limit has run since it joined.
    joined: bool,
}

/// The lights or the shadows of one window. Each frame [`Self::update`] matches
/// what was collected by key: a known one takes the new values and keeps its
/// strength and speed, a new one joins at full strength (its alpha), and one
/// not collected is dropped at once. Then [`Self::limit`] picks who fades.
#[derive(Debug, Clone, Default, PartialEq)]
struct Followed {
    entries: Vec<Tracked>,
    /// On the level's clock.
    stepped_at: Option<f64>,
}

impl Followed {
    /// `0x834640`: at most [`COLLECT`] followed. The last entry takes a dropped
    /// one's place.
    fn update(&mut self, collected: &[Halo2SuppressionCandidate]) {
        let mut matched = vec![false; collected.len()];
        let mut kept = vec![false; self.entries.len()];
        for (e, entry) in self.entries.iter_mut().enumerate() {
            if let Some(k) = collected.iter().position(|c| c.key == entry.candidate.key) {
                entry.candidate = collected[k];
                matched[k] = true;
                kept[e] = true;
            }
        }
        let mut e = 0;
        while e < self.entries.len() {
            if kept[e] {
                e += 1;
            } else {
                self.entries.swap_remove(e);
                kept.swap_remove(e);
            }
        }
        for (k, candidate) in collected.iter().enumerate() {
            if !matched[k] && self.entries.len() < COLLECT {
                self.entries.push(Tracked { candidate: *candidate, strength: candidate.alpha, velocity: 0.0, joined: true });
            }
        }
    }

    /// `0x834BC0`: one frame. One that hangs on a weapon and joins where
    /// there are too many starts dark, behind the rest. An object keeps one
    /// (the entry swapped into a put-out one's place is not itself looked
    /// at, so three on one object take two frames). The largest on screen
    /// then stay or fade in, and the ones past the limit fade out.
    fn limit(&mut self, limit: Halo2SuppressionLimit) {
        // Those past `live` have been put out this frame.
        let mut live = self.entries.len();
        if live > limit.kept {
            let mut at = 0;
            while at < live {
                if self.entries[at].joined && self.entries[at].candidate.on_weapon {
                    self.entries[at].strength = 0.0;
                    live -= 1;
                    self.entries.swap(at, live);
                } else {
                    at += 1;
                }
            }
        }
        // `0x835F50`'s exchange sorts keep equal entries in order.
        self.entries[..live].sort_by_key(|entry| std::cmp::Reverse(entry.candidate.parent));
        let mut at = 1;
        while at < live {
            let candidate = self.entries[at].candidate;
            if candidate.parent.is_some() && candidate.parent == self.entries[at - 1].candidate.parent && !candidate.framerate_killer {
                // Its fade in this frame is then no move at all.
                (self.entries[at].strength, self.entries[at].velocity) = (0.0, -limit.step);
                live -= 1;
                self.entries.swap(at, live);
            }
            at += 1;
        }
        self.entries[..live].sort_by(|a, b| b.candidate.size.total_cmp(&a.candidate.size));
        for (rank, entry) in self.entries.iter_mut().enumerate() {
            entry.joined = false;
            let alpha = entry.candidate.alpha;
            if rank >= limit.kept {
                if entry.candidate.framerate_killer || entry.strength <= 0.0 {
                    entry.velocity = 0.0;
                    continue;
                }
                entry.velocity -= limit.step;
            } else {
                if alpha <= entry.strength {
                    entry.velocity = 0.0;
                    continue;
                }
                entry.velocity += limit.step;
            }
            entry.strength = (entry.strength + entry.velocity).max(0.0).min(alpha);
        }
    }

    /// The settled state for `collected`: updated, then limited until no
    /// fade moves (a still view's picture).
    fn settle(&mut self, collected: &[Halo2SuppressionCandidate], limit: Halo2SuppressionLimit) {
        self.update(collected);
        for _ in 0..SETTLE_FRAMES {
            let before = self.clone();
            self.limit(limit);
            if *self == before {
                break;
            }
        }
    }

    /// The strengths after the frame at `time`: limited once for each frame of
    /// the game since it last stepped, or settled where the clock stands.
    fn frame(&mut self, collected: &[Halo2SuppressionCandidate], limit: Halo2SuppressionLimit, time: f64, dt: f32) -> Vec<f32> {
        if dt <= 0.0 {
            self.settle(collected, limit);
        } else {
            let frames = self.stepped_at.map_or(1, |at| frames_between(at, time));
            self.update(collected);
            for _ in 0..frames {
                self.limit(limit);
            }
        }
        self.stepped_at = Some(time);
        let strength = |candidate: &Halo2SuppressionCandidate| self.entries.iter().find(|entry| entry.candidate.key == candidate.key).map_or(0.0, |entry| entry.strength);
        collected.iter().map(strength).collect()
    }
}

/// The frames the game draws between `from` and `to` (seconds) `[inferred: a
/// list steps once a drawn frame; taken at the game's tick]`: whole frames
/// crossed, none going back.
fn frames_between(from: f64, to: f64) -> usize {
    let frame = |time: f64| (time.max(0.0) * f64::from(MCC_TICK_RATE)).floor() as i64;
    (frame(to) - frame(from)).max(0) as usize
}

/// What one window remembers of its lights and of its shadows, so that both
/// fade over time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2SuppressionTracker {
    lights: Followed,
    shadows: Followed,
}

impl Halo2SuppressionTracker {
    /// How strongly each of `collected` shines this frame, in their order.
    /// `time`: the level's clock; `dt`: what passed since the window's last
    /// frame, 0 for a still picture, which shows every fade at its end.
    pub fn lights(&mut self, collected: &[Halo2SuppressionCandidate], time: f64, dt: f32) -> Vec<f32> {
        self.lights.frame(collected, Halo2SuppressionLimit::LIGHTS, time, dt)
    }

    /// How dark the shadow of each of `collected` is this frame.
    pub fn shadows(&mut self, collected: &[Halo2SuppressionCandidate], time: f64, dt: f32) -> Vec<f32> {
        self.shadows.frame(collected, Halo2SuppressionLimit::SHADOWS, time, dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Halo2SuppressionLimit = Halo2SuppressionLimit::LIGHTS;

    fn candidate(key: u64, size: f32) -> Halo2SuppressionCandidate {
        Halo2SuppressionCandidate { key, alpha: 1.0, size, ..Halo2SuppressionCandidate::default() }
    }

    fn on(key: u64, size: f32, parent: u32) -> Halo2SuppressionCandidate {
        Halo2SuppressionCandidate { parent: Some(parent), ..candidate(key, size) }
    }

    /// The strengths by key; none for one not tracked.
    fn strengths(tracker: &Followed, keys: u64) -> Vec<Option<f32>> {
        (0..keys).map(|key| tracker.entries.iter().find(|entry| entry.candidate.key == key).map(|entry| entry.strength)).collect()
    }

    fn fading(tracker: &Followed) -> bool {
        tracker.entries.iter().any(|entry| entry.velocity != 0.0)
    }

    fn settled(collected: &[Halo2SuppressionCandidate]) -> Vec<Option<f32>> {
        let mut tracker = Followed::default();
        tracker.settle(collected, LIMIT);
        strengths(&tracker, collected.len() as u64)
    }

    /// Of any number of lights the largest three on screen stay; ownerless
    /// ones do not count as one object's.
    #[test]
    fn the_largest_on_screen_stay() {
        let sizes = [1.0, 5.0, 2.0, 4.0, 3.0];
        let collected: Vec<_> = (0..).zip(sizes).map(|(key, size)| candidate(key, size)).collect();
        assert_eq!(settled(&collected), [0.0, 1.0, 0.0, 1.0, 1.0].map(Some));
        assert_eq!(settled(&collected[..3]), [1.0; 3].map(Some), "the control: three fit");
    }

    /// An object draws one of its lights, whether or not there are too many.
    /// A `light framerate killer` stays beside a larger one; larger itself, it
    /// goes ahead of the other, which is then the one put out.
    #[test]
    fn an_object_keeps_one_light() {
        assert_eq!(settled(&[on(0, 1.0, 7), on(1, 2.0, 7), on(2, 0.5, 8)]), [Some(1.0), Some(0.0), Some(1.0)], "the first collected");
        let killer = |size: f32| Halo2SuppressionCandidate { framerate_killer: true, ..on(1, size, 7) };
        assert_eq!(settled(&[on(0, 1.0, 7), killer(0.5)]), [Some(1.0); 2]);
        assert_eq!(settled(&[on(0, 1.0, 7), killer(2.0)]), [Some(0.0), Some(1.0)]);
    }

    /// A third light of one object takes the put-out one's place without
    /// being looked at, so it goes a frame later.
    #[test]
    fn a_third_light_of_an_object_goes_a_frame_later() {
        let mut tracker = Followed::default();
        tracker.update(&[on(0, 3.0, 7), on(1, 2.0, 7), on(2, 1.0, 7)]);
        tracker.limit(LIMIT);
        assert_eq!(strengths(&tracker, 3), [Some(1.0), Some(0.0), Some(1.0)]);
        tracker.limit(LIMIT);
        assert_eq!(strengths(&tracker, 3)[2], Some(0.0));
    }

    /// One past the limit fades out faster each frame, at the step it is
    /// given; a `light framerate killer` stays as it is.
    #[test]
    fn one_past_the_limit_fades_out_unless_it_is_a_framerate_killer() {
        let killer = Halo2SuppressionCandidate { framerate_killer: true, ..candidate(4, 0.5) };
        let collected = [candidate(0, 5.0), candidate(1, 4.0), candidate(2, 3.0), candidate(3, 1.0), killer];
        let mut tracker = Followed::default();
        tracker.update(&collected);
        tracker.limit(LIMIT);
        tracker.limit(LIMIT);
        let strengths = strengths(&tracker, 5);
        assert!((strengths[3].unwrap() - 0.97).abs() < 1e-6, "{strengths:?}");
        assert_eq!(strengths[4], Some(1.0));
        assert!(fading(&tracker));
    }

    /// A weapon's light that joins where there are too many comes up from
    /// dark; where there is room it joins at full.
    #[test]
    fn a_weapons_light_joins_dark_where_there_are_too_many() {
        let weapon = Halo2SuppressionCandidate { on_weapon: true, ..on(3, 9.0, 7) };
        let mut tracker = Followed::default();
        tracker.update(&[candidate(0, 3.0), candidate(1, 2.0), candidate(2, 1.0), weapon]);
        tracker.limit(LIMIT);
        assert_eq!(strengths(&tracker, 4)[3], Some(0.0));
        tracker.limit(LIMIT);
        assert!((strengths(&tracker, 4)[3].unwrap() - 0.01).abs() < 1e-6, "the largest now, it fades in");
        let mut room = Followed::default();
        room.update(&[candidate(0, 3.0), weapon]);
        room.limit(LIMIT);
        assert_eq!(strengths(&room, 4)[3], Some(1.0));
    }

    /// Four shadows stay. The fifth fades out with a growing speed (1 − 0.005 x
    /// n(n+1)/2: 0.895 after 6 frames, gone in 20); ranked back in it fades in
    /// alike, while the one that is now the fifth goes. A shadow no longer
    /// collected is dropped at once, a new one joins at its full alpha.
    #[test]
    fn a_fifth_shadow_fades_out_and_back_in() {
        let near = |a: Option<f32>, b: f32| a.is_some_and(|a| (a - b).abs() < 1e-5);
        let sized = |sizes: [f32; 5]| -> Vec<_> { (0..).zip(sizes).map(|(key, size)| candidate(key, size)).collect() };
        let mut t = Followed::default();
        let run = |t: &mut Followed, frames: usize| (0..frames).for_each(|_| t.limit(Halo2SuppressionLimit::SHADOWS));
        t.update(&sized([5.0, 4.0, 3.0, 2.0, 1.0]));
        assert_eq!(strengths(&t, 5), [Some(1.0); 5], "new ones join at full");
        run(&mut t, 6);
        assert!(near(strengths(&t, 5)[4], 1.0 - 0.005 * 21.0));
        assert_eq!(strengths(&t, 4), [Some(1.0); 4]);
        run(&mut t, 14);
        assert_eq!(strengths(&t, 5)[4], Some(0.0), "gone after 20 frames");
        // Its speed is cleared a frame later (`0x6DF410` of the test build), so
        // the way back starts from rest.
        run(&mut t, 1);
        assert!(!fading(&t));
        let swapped = sized([5.0, 4.0, 3.0, 2.0, 6.0]);
        t.update(&swapped);
        run(&mut t, 2);
        assert!(near(strengths(&t, 5)[4], 0.015) && near(strengths(&t, 5)[3], 0.985));
        run(&mut t, 18);
        assert_eq!(strengths(&t, 5)[3..], [Some(0.0), Some(1.0)]);
        t.update(&[swapped[0], swapped[1], Halo2SuppressionCandidate { alpha: 0.8, ..candidate(9, 0.5) }]);
        assert_eq!((strengths(&t, 10)[4], strengths(&t, 10)[9]), (None, Some(0.8)));
    }

    /// A window steps one frame per tick of the level's clock crossed, and
    /// settles where the clock stands. Its shadows do not count as lights.
    #[test]
    fn a_window_steps_on_the_levels_clock() {
        assert_eq!([(0.0, 0.1), (0.1, 0.1), (0.5, 0.1)].map(|(from, to)| frames_between(from, to)), [6, 0, 0], "never back");
        let collected: Vec<_> = (0..4).map(|key| candidate(key, 4.0 - key as f32)).collect();
        let mut window = Halo2SuppressionTracker::default();
        let mut last = |time: f64, dt: f32| window.lights(&collected, time, dt)[3];
        assert!((last(1.0, 0.1) - 0.99).abs() < 1e-6, "its first frame");
        assert!((last(1.0, 0.1) - 0.99).abs() < 1e-6, "no tick crossed");
        assert!((last(1.0 + 1.5 / f64::from(MCC_TICK_RATE), 0.1) - 0.97).abs() < 1e-6);
        assert_eq!(last(1.1, 0.0), 0.0);
        assert_eq!(window.shadows(&collected, 1.1, 0.0), [1.0; 4]);
    }
}
