//! How many dynamic lights and lightmap shadows a Halo 2 view draws, and how
//! the rest fade (the game's `render_light_suppression.cpp`; MCC Sapien
//! addresses).
//!
//! `render_lights` (`0x8136B0`) and the lightmap shadows (`0x813300`) hand
//! what the camera collected to a tracker of the same kind, one per window
//! ([`Halo2WindowSuppression`]), each frame: an update (`0x834640`), then a
//! limit (`0x834BC0`). The lights keep three, the shadows four.
//!
//! The player's own first-person lights go ahead of the rest in the game;
//! the preview has no player.

use crate::game::game_rules::MCC_TICK_RATE;
use crate::render::render_view::View;

/// The most lights or shadows a tracker follows (`0x834640`).
pub const HALO2_SUPPRESSION_COLLECT: usize = 32;

/// Frames a second the tracker steps at `[inferred: it steps once a drawn
/// frame; taken at the game's tick, game_rules::MCC_TICK_RATE]`.
pub const HALO2_SUPPRESSION_RATE: f32 = MCC_TICK_RATE;

/// The most frames [`Halo2SuppressionTracker::settle`] runs (a fade from 1
/// takes 20 at the slower step).
const SETTLE_FRAMES: usize = 256;

/// What one of the two hands the limit (`0x834BC0`'s last arguments).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2SuppressionLimit {
    /// How many stay at full strength.
    pub kept: usize,
    /// How much a fade speeds up a frame.
    pub step: f32,
}

/// One light or shadow the camera collected.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Halo2SuppressionCandidate {
    /// Any id stable from frame to frame.
    pub key: usize,
    /// The strength it fades in to: its fade by distance.
    pub alpha: f32,
    /// [`halo2_projected_size`].
    pub size: f32,
    /// The ultimate parent of the object it hangs on.
    pub parent: Option<usize>,
    /// It hangs on a weapon.
    pub on_weapon: bool,
    /// The light's `light framerate killer`: never faded out, and never put
    /// out for another light of its object.
    pub framerate_killer: bool,
}

/// How large a sphere of `radius` whose centre lies `depth` along the view
/// direction shows (`0x7FA6D0`: `2·r·k / max(|depth|, 0.1)`, k the
/// projection's pixel scale, the same for a whole view and dropped here).
/// The view depth, not the distance: two the same distance away rank by how
/// far ahead they lie.
pub fn halo2_projected_size(radius: f32, depth: f32) -> f32 {
    radius / depth.abs().max(0.1)
}

/// [`halo2_projected_size`] of the sphere round `center` in `view`.
pub fn halo2_projected_size_in(view: &View, center: [f32; 3], radius: f32) -> f32 {
    let depth: f32 = (0..3).map(|k| (center[k] - view.position[k]) * view.forward[k]).sum();
    halo2_projected_size(radius, depth)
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

/// The tracker. Each frame [`Self::update`] matches what was collected by
/// key: a known one takes the new values and keeps its strength and speed, a
/// new one joins at full strength (its alpha), and one not collected is
/// dropped at once. Then [`Self::limit`] picks who fades.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2SuppressionTracker {
    entries: Vec<Tracked>,
}

impl Halo2SuppressionTracker {
    /// `0x834640`: at most [`HALO2_SUPPRESSION_COLLECT`] followed. The last
    /// entry takes a dropped one's place.
    pub fn update(&mut self, collected: &[Halo2SuppressionCandidate]) {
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
            if !matched[k] && self.entries.len() < HALO2_SUPPRESSION_COLLECT {
                self.entries.push(Tracked { candidate: *candidate, strength: candidate.alpha, velocity: 0.0, joined: true });
            }
        }
    }

    /// `0x834BC0`: one frame. One that hangs on a weapon and joins where
    /// there are too many starts dark, behind the rest. An object keeps one
    /// (the entry swapped into a put-out one's place is not itself looked
    /// at, so three on one object take two frames). The largest on screen
    /// then stay or fade in, and the ones past the limit fade out.
    pub fn limit(&mut self, limit: Halo2SuppressionLimit) {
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
    pub fn settle(&mut self, collected: &[Halo2SuppressionCandidate], limit: Halo2SuppressionLimit) {
        self.update(collected);
        for _ in 0..SETTLE_FRAMES {
            let before = self.clone();
            self.limit(limit);
            if *self == before {
                break;
            }
        }
    }

    /// Each tracked key's strength.
    pub fn strengths(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.entries.iter().map(|e| (e.candidate.key, e.strength))
    }

    /// Whether a fade is under way (a live view keeps drawing).
    pub fn fading(&self) -> bool {
        self.entries.iter().any(|e| e.velocity != 0.0)
    }
}

/// The tracker frames between level times `from` and `to` (seconds) at
/// [`HALO2_SUPPRESSION_RATE`]: whole frames crossed, none going back.
pub fn halo2_suppression_frames(from: f32, to: f32) -> usize {
    let frame = |t: f32| (t.max(0.0) * HALO2_SUPPRESSION_RATE).floor() as i64;
    (frame(to) - frame(from)).max(0) as usize
}

/// One window's tracker on the level's clock.
#[derive(Debug, Clone, Default)]
pub struct Halo2WindowSuppression {
    tracker: Halo2SuppressionTracker,
    stepped_at: Option<f32>,
    time: f32,
    dt: f32,
}

impl Halo2WindowSuppression {
    /// This frame's moment: `dt` 0 is a still.
    pub fn set_moment(&mut self, time: f32, dt: f32) {
        (self.time, self.dt) = (time, dt);
    }

    /// The level time of this frame.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// The tracker after this frame: limited once per tracker frame crossed
    /// since it last stepped, or settled for a still.
    pub fn frame(&mut self, collected: &[Halo2SuppressionCandidate], limit: Halo2SuppressionLimit) -> &Halo2SuppressionTracker {
        if self.dt <= 0.0 {
            self.tracker.settle(collected, limit);
        } else {
            let frames = self.stepped_at.map_or(1, |at| halo2_suppression_frames(at, self.time));
            self.tracker.update(collected);
            for _ in 0..frames {
                self.tracker.limit(limit);
            }
        }
        self.stepped_at = Some(self.time);
        &self.tracker
    }

    pub fn fading(&self) -> bool {
        self.tracker.fading()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Halo2SuppressionLimit = Halo2SuppressionLimit { kept: 3, step: 0.01 };

    fn candidate(key: usize, size: f32) -> Halo2SuppressionCandidate {
        Halo2SuppressionCandidate { key, alpha: 1.0, size, ..Halo2SuppressionCandidate::default() }
    }

    fn on(key: usize, size: f32, parent: usize) -> Halo2SuppressionCandidate {
        Halo2SuppressionCandidate { parent: Some(parent), ..candidate(key, size) }
    }

    /// The strengths by key; none for one not tracked.
    fn strengths(tracker: &Halo2SuppressionTracker, keys: usize) -> Vec<Option<f32>> {
        (0..keys).map(|key| tracker.strengths().find(|&(k, _)| k == key).map(|(_, strength)| strength)).collect()
    }

    fn settled(collected: &[Halo2SuppressionCandidate]) -> Vec<Option<f32>> {
        let mut tracker = Halo2SuppressionTracker::default();
        tracker.settle(collected, LIMIT);
        strengths(&tracker, collected.len())
    }

    /// The ordering key divides by the view depth (floored at 0.1), not the
    /// distance: one off to the side at the same distance ranks larger.
    #[test]
    fn the_ordering_key_is_the_view_depth() {
        assert_eq!(halo2_projected_size(0.5, 5.0), 0.1);
        assert_eq!(halo2_projected_size(0.5, -5.0), 0.1);
        assert_eq!(halo2_projected_size(0.5, 0.0), 5.0);
        // Distance 5 both, one ahead (depth 5), one 60° off (depth 2.5).
        assert!(halo2_projected_size(0.5, 2.5) > halo2_projected_size(0.5, 5.0));
        let view = View { position: [1.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], ..View::default() };
        assert_eq!(halo2_projected_size_in(&view, [6.0, 9.0, 0.0], 0.5), 0.1);
    }

    /// Of any number of lights the largest three on screen stay; ownerless
    /// ones do not count as one object's.
    #[test]
    fn the_largest_on_screen_stay() {
        let sizes = [1.0, 5.0, 2.0, 4.0, 3.0];
        let collected: Vec<_> = sizes.iter().enumerate().map(|(key, &size)| candidate(key, size)).collect();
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
        let mut tracker = Halo2SuppressionTracker::default();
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
        let mut tracker = Halo2SuppressionTracker::default();
        tracker.update(&collected);
        tracker.limit(LIMIT);
        tracker.limit(LIMIT);
        let strengths = strengths(&tracker, 5);
        assert!((strengths[3].unwrap() - 0.97).abs() < 1e-6, "{strengths:?}");
        assert_eq!(strengths[4], Some(1.0));
        assert!(tracker.fading());
    }

    /// A weapon's light that joins where there are too many comes up from
    /// dark; where there is room it joins at full.
    #[test]
    fn a_weapons_light_joins_dark_where_there_are_too_many() {
        let weapon = Halo2SuppressionCandidate { on_weapon: true, ..on(3, 9.0, 7) };
        let mut tracker = Halo2SuppressionTracker::default();
        tracker.update(&[candidate(0, 3.0), candidate(1, 2.0), candidate(2, 1.0), weapon]);
        tracker.limit(LIMIT);
        assert_eq!(strengths(&tracker, 4)[3], Some(0.0));
        tracker.limit(LIMIT);
        assert!((strengths(&tracker, 4)[3].unwrap() - 0.01).abs() < 1e-6, "the largest now, it fades in");
        let mut room = Halo2SuppressionTracker::default();
        room.update(&[candidate(0, 3.0), weapon]);
        room.limit(LIMIT);
        assert_eq!(strengths(&room, 4)[3], Some(1.0));
    }

    /// A window steps one frame per tick of the level's clock crossed, and
    /// settles where the clock stands.
    #[test]
    fn a_window_steps_on_the_levels_clock() {
        // 0.1 s at the tracker's rate (MCC's 60 ticks a second: six frames).
        assert_eq!([(0.0, 0.1), (0.1, 0.1), (0.5, 0.1)].map(|(from, to)| halo2_suppression_frames(from, to)), [6, 0, 0], "never back");
        let collected: Vec<_> = (0..4).map(|key| candidate(key, 4.0 - key as f32)).collect();
        let last = |window: &mut Halo2WindowSuppression| strengths(window.frame(&collected, LIMIT), 4)[3].unwrap();
        let mut window = Halo2WindowSuppression::default();
        window.set_moment(1.0, 0.1);
        assert!((last(&mut window) - 0.99).abs() < 1e-6, "its first frame");
        assert!((last(&mut window) - 0.99).abs() < 1e-6, "no tick crossed");
        window.set_moment(1.0 + 1.5 / HALO2_SUPPRESSION_RATE, 0.1);
        assert!((last(&mut window) - 0.97).abs() < 1e-6);
        assert!(window.fading());
        window.set_moment(1.1, 0.0);
        assert_eq!(last(&mut window), 0.0);
        assert!(!window.fading());
    }
}
