//! Projectiles that effects' parts let go, and their flights.
//!
//! `event_generate_part` (halo3.dll 0x180154288, Ares `effects.cpp` 6297-6420)
//! creates a part whose tag is an object at the part's frame, its translational
//! velocity `velocity orientation` in that frame times a speed in `velocity
//! bounds`. `projectile_new` (Ares `projectiles.cpp` 484-568) adds `initial
//! velocity` along the forward and starts its detonation timer;
//! `projectile_translate` (halo3.dll 0x180385860, Ares 2011-2330) then moves it
//! a tick at a time: gravity at `air gravity scale`, the odometer against
//! `maximum range` (it goes the rest of the way and detonates), the timer
//! against `timer`. A detonated projectile is deleted, and the effects it
//! carries with it; what those let go into the world lives on.
//!
//! Halo CE lets go any object a part names (0x4D6A90, its case `obje`
//! 0x4D6FD2): garbage and equipment fall like anything.
//!
//! Here a flight ends at the first surface it meets. What the game does there
//! instead (material responses, bounces, sticking, detonation effects and
//! damage) is left out, and so are guidance, the thrust from `initial velocity`
//! to `final velocity`, gravity in water, a timer that starts on a bounce or at
//! rest, and the random draws: a speed is the middle of its bounds, and the
//! cone is nothing.

use crate::effects::effects::definition::{EffectPartKind, is_set, named};
use crate::effects::effects::started::{PartAt, RunId, StartedEffects};
use crate::effects::surroundings::{SurfaceTest, Surroundings};
use crate::game::game_rules::GameRules;
use crate::objects::object_definitions::{ObjectAttachment, object_struct, read_attachments};
use crate::objects::object_placement::{ObjectIndex, ObjectKinds};
use crate::objects::object_states::{ObjectMoment, ObjectStates};
use crate::physics::point_physics::PhysicsConstants;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{frame, transform_vector};
use blam_tags::math::real_math::{cross, dot, length, lerp_points, perpendicular, plus, plus_scaled, scaled, unit_by_reciprocal};
use blam_tags::{TagLoadError, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// The longest flight, in seconds: one with no range, no timer and nothing in
/// its way has no end of its own.
pub const MOST_FLIGHT_SECONDS: f32 = 60.0;

/// What of a `projectile` tag moves it (module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectileMotion {
    /// `initial velocity`, added along the forward at creation.
    pub initial_velocity: f32,
    /// `final velocity`: with `initial velocity`, the thrust (left out).
    pub final_velocity: f32,
    /// `air gravity scale` of the world's gravity.
    pub air_gravity_scale: f32,
    /// `maximum range`: 0 never detonates by distance.
    pub maximum_range: f32,
    /// `timer`'s middle, while it starts `immediately`: 0 is untimed.
    pub timer: f32,
    /// `oriented along velocity`.
    pub oriented_along_velocity: bool,
}

impl ProjectileMotion {
    /// Of a tag's root. Garbage and equipment have none of these fields.
    fn read(root: TagStruct<'_>) -> Self {
        let [lower, upper] = root.bounds("timer");
        // A `detonation timer starts` other than `immediately` waits for a
        // bounce or a rest, which no flight here comes to.
        let starts = root.option("detonation timer starts");
        let immediately = starts.is_empty() || starts == "immediately";
        Self {
            initial_velocity: root.real_or("initial velocity", 0.0),
            final_velocity: root.real_or("final velocity", 0.0),
            air_gravity_scale: root.real_or("air gravity scale", 1.0),
            maximum_range: root.real_or("maximum range", 0.0),
            timer: if immediately { (lower + upper) * 0.5 } else { 0.0 },
            oriented_along_velocity: is_set(root, "flags", "oriented along velocity"),
        }
    }
}

/// A `projectile` tag, and in Halo CE a `garbage` or `equipment` one: what an
/// effect can let fly.
#[derive(Debug, Clone)]
pub struct ProjectileDefinition {
    pub tag: TagReference,
    pub motion: ProjectileMotion,
    /// What the shot carries.
    pub attached: Vec<ObjectAttachment>,
}

impl RuntimeTag for ProjectileDefinition {
    type Params = ();
    /// Below the effects that let it fly. It names the effects it carries and
    /// opens none.
    const LAYER: u8 = layer::EFFECT - 2;

    fn build(cx: &BuildContext<'_>, _: &Self::Params) -> Result<Self, TagLoadError> {
        let unusable = |why: &str| TagLoadError::NotUsable { file: format!("{}", cx.key().name), why: why.into() };
        let game = cx.game().ok_or_else(|| unusable("the kit's game is not known"))?;
        let tag = cx.own()?;
        let root = tag.root();
        let object = object_struct(root, 0).ok_or_else(|| unusable("it holds no object"))?;
        Ok(Self {
            tag: named(TagReferenceAt { group: cx.key().group, name: cx.key().name.as_str() }),
            motion: ProjectileMotion::read(root),
            attached: read_attachments(&object, game),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.attached.iter().map(|attached| size_of::<ObjectAttachment>() + attached.tag.path.capacity() + attached.marker.capacity()).sum()
    }
}

/// Where a projectile is and how fast it goes.
type Moving = ([f32; 3], [f32; 3]);

/// One projectile's way, worked out tick by tick once.
#[derive(Debug, Clone)]
struct Travel {
    motion: ProjectileMotion,
    /// Downward, in world units a second squared.
    gravity: f32,
    /// Ticks a second.
    rate: f32,
    /// Ticks run.
    ticks: u32,
    /// After the last tick, and after the one before.
    now: Moving,
    before: Moving,
    odometer: f32,
    /// The tick it is gone on.
    ends: Option<u32>,
}

impl Travel {
    fn new(motion: ProjectileMotion, game: GameId, start: Moving) -> Self {
        let gravity = PhysicsConstants::of(game).gravity * motion.air_gravity_scale;
        let rate = GameRules::of(Some(game)).time.tick_rate;
        Self { motion, gravity, rate, ticks: 0, now: start, before: start, odometer: 0.0, ends: None }
    }

    /// Runs it on to tick `ticks`. `meets`: where the way from a point over a
    /// move is barred.
    ///
    /// Gravity acts on the velocity, and half of it on the tick's move; the
    /// odometer goes by the speed the tick began with, and the last tick is cut
    /// short at `maximum range`. The timer detonates it before the move of the
    /// tick it fills (`detonation_timer_delta` is `1 / ticks`, the timer's
    /// seconds at the tick rate, `game_seconds_to_ticks_real`, Ares
    /// `projectiles.cpp:535`).
    fn run_to(&mut self, ticks: u32, meets: &mut dyn FnMut([f32; 3], [f32; 3]) -> Option<[f32; 3]>) {
        let tick = 1.0 / self.rate;
        let timer = (self.motion.timer * self.rate).round() as u32;
        let most = (MOST_FLIGHT_SECONDS * self.rate) as u32;
        while self.ends.is_none() && self.ticks < ticks {
            let next = self.ticks + 1;
            if (self.motion.timer > 0.0 && timer >= 1 && next >= timer) || next > most {
                self.ends = Some(next);
                return;
            }
            let (place, velocity) = self.now;
            let step = length(velocity) * tick;
            let mut share = 1.0;
            let mut ends = false;
            if self.motion.maximum_range != 0.0 && self.odometer + step > self.motion.maximum_range {
                share = if step != 0.0 { ((self.motion.maximum_range - self.odometer) / step).max(0.0) } else { 0.0 };
                ends = true;
            }
            let fall = [0.0, 0.0, -self.gravity * tick];
            let way = scaled(plus_scaled(velocity, fall, 0.5), share * tick);
            let met = meets(place, way);
            self.before = self.now;
            self.now = (met.unwrap_or_else(|| plus(place, way)), plus(velocity, fall));
            self.odometer += step * share;
            self.ticks = next;
            // It is there for the tick it came to.
            if ends || met.is_some() {
                self.ends = Some(next + 1);
            }
        }
    }

    /// Where it is `since` it was made, between its ticks' places, once it has
    /// run to the tick after; none once it is gone.
    fn at(&self, since: f64) -> Option<Moving> {
        let ticks = since.max(0.0) * f64::from(self.rate);
        let at = ticks.floor() as u32;
        if self.ends.is_some_and(|ends| at >= ends) {
            return None;
        }
        if at >= self.ticks {
            return Some(self.now);
        }
        Some((lerp_points(self.before.0, self.now.0, (ticks - ticks.floor()) as f32), self.before.1))
    }

    /// How long it lives, in seconds, once that is known.
    fn lifetime(&self) -> Option<f64> {
        self.ends.map(|ends| f64::from(ends) / f64::from(self.rate))
    }
}

/// A projectile in the air.
#[derive(Debug, Clone)]
pub struct Flight {
    /// No other flight of the world ever has it.
    pub id: u32,
    pub definition: Arc<ProjectileDefinition>,
    /// Now, in the world.
    pub frame: [f32; 12],
    /// Seconds since it was made.
    pub age: f32,
    /// World clock.
    pub began: f64,
}

struct Flying {
    flight: Flight,
    travel: Travel,
    /// Forward, left and up as it was made.
    axes: [[f32; 3]; 3],
    /// Whose effect let it go: it never meets that one.
    from: Option<ObjectIndex>,
    /// What it carries.
    runs: Vec<RunId>,
}

impl Flying {
    /// What `part` lets go in `place`.
    fn new(part: &PartAt<'_>, definition: &Arc<ProjectileDefinition>, place: [f32; 12], aim: [f32; 2], began: f64) -> Self {
        let velocity = first_velocity(part.part.velocity, aim, &definition.motion, &place);
        let axis = |at: usize| unit_by_reciprocal([place[at], place[at + 1], place[at + 2]]);
        let start = ([place[9], place[10], place[11]], velocity);
        let mut flying = Self {
            flight: Flight { id: 0, definition: Arc::clone(definition), frame: place, age: 0.0, began },
            travel: Travel::new(definition.motion, part.run.definition.game, start),
            axes: [axis(0), axis(3), axis(6)],
            from: part.place.marker().map(|at| at.object),
            runs: Vec::new(),
        };
        flying.flight.frame = flying.frame_of(start);
        flying
    }

    /// Brings it to `time`: whether it is still in the air.
    fn fly_to(&mut self, time: f64, around: &dyn Surroundings) -> bool {
        let since = (time - self.flight.began).max(0.0);
        let test = SurfaceTest {
            structure: true,
            media: false,
            objects: ObjectKinds(u32::MAX),
            layer: None,
            ignore: self.from,
            two_sided: false,
        };
        let ticks = (since * f64::from(self.travel.rate)).floor() as u32;
        self.travel.run_to(ticks.saturating_add(1), &mut |place, way| around.first_hit(place, way, &test).map(|hit| hit.point));
        let at = self.travel.at(since);
        self.flight.age = since as f32;
        self.flight.frame = self.frame_of(at.unwrap_or(self.travel.now));
        at.is_some()
    }

    fn frame_of(&self, (place, velocity): Moving) -> [f32; 12] {
        let axes = if self.flight.definition.motion.oriented_along_velocity && dot(velocity, velocity) > 0.0 {
            // Forward along it, up kept square.
            let forward = unit_by_reciprocal(velocity);
            let left = cross(self.axes[2], forward);
            let left = unit_by_reciprocal(if dot(left, left) > 1e-8 { left } else { perpendicular(forward) });
            [forward, left, cross(forward, left)]
        } else {
            self.axes
        };
        frame(axes, place, 1.0)
    }

    /// When it is gone, on the world's clock, once that is known.
    fn gone_at(&self) -> Option<f64> {
        self.travel.lifetime().map(|lifetime| self.flight.began + lifetime)
    }
}

/// The velocity a part makes its object with: `aim` (yaw, pitch) as a vector in
/// the part's frame `place` (`vector3d_from_euler_angles2d`, inline at halo3.dll
/// 0x180154288) times the middle of `speed`, plus `initial velocity` along the
/// forward.
fn first_velocity(speed: [f32; 2], aim: [f32; 2], motion: &ProjectileMotion, place: &[f32; 12]) -> [f32; 3] {
    let [(sin_yaw, cos_yaw), (sin_pitch, cos_pitch)] = aim.map(f32::sin_cos);
    let along = transform_vector(place, [cos_yaw * cos_pitch, sin_yaw * cos_pitch, sin_pitch]);
    let forward = transform_vector(place, [1.0, 0.0, 0.0]);
    plus_scaled(scaled(along, (speed[0] + speed[1]) * 0.5), forward, motion.initial_velocity)
}

/// The projectiles of a world. Each has one path for all that hangs on it.
#[derive(Default)]
pub struct ProjectileWorld {
    flights: Vec<Flying>,
    next: u32,
    last: Option<f64>,
}

impl ProjectileWorld {
    /// After [`StartedEffects::step`]: every event that began since lets go
    /// what its parts name, and all in the air moves on. What a projectile
    /// carries starts and ends with it.
    pub(crate) fn step(&mut self, started: &mut StartedEffects, states: &ObjectStates, around: &dyn Surroundings, moment: &ObjectMoment<'_>) {
        let time = moment.time;
        let first = self.last.is_none_or(|last| time < last);
        if first {
            self.flights.clear();
        }
        self.last = Some(time);
        for flying in &mut self.flights {
            flying.fly_to(time, around);
        }
        let mut shots = Vec::new();
        for onset in started.onsets() {
            for part in started.parts_at(onset) {
                let EffectPartKind::Projectile(definition) = &part.part.kind else { continue };
                let place = part.left.unwrap_or_else(|| started.frame(part.run, &part.place, states));
                shots.push(Flying::new(&part, definition, place, started.aim(&part), onset.at));
            }
        }
        shots.sort_by(|a, b| a.flight.began.total_cmp(&b.flight.began));
        for mut shot in shots {
            // Gone before the world's first moment: nobody sees it.
            if !shot.fly_to(time, around) && first {
                continue;
            }
            shot.flight.id = self.next;
            self.next += 1;
            shot.runs = started.launch(&shot.flight.definition, shot.flight.id, shot.flight.began);
            self.flights.push(shot);
        }
        // One that ends in this step still says where.
        let places = self.flights.iter().map(|flying| (flying.flight.id, flying.flight.frame)).collect();
        self.flights.retain(|flying| {
            let Some(gone) = flying.gone_at().filter(|&gone| gone <= time) else { return true };
            for run in &flying.runs {
                started.stop(*run, gone);
            }
            false
        });
        started.fly(places, states);
    }

    /// Whether any is in the air.
    pub(crate) fn moves(&self) -> bool {
        !self.flights.is_empty()
    }

    /// Every projectile in the air, the oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &Flight> {
        self.flights.iter().map(|flying| &flying.flight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn motion(range: f32, gravity: f32, timer: f32) -> ProjectileMotion {
        ProjectileMotion {
            initial_velocity: 0.0,
            final_velocity: 0.0,
            air_gravity_scale: gravity,
            maximum_range: range,
            timer,
            oriented_along_velocity: true,
        }
    }

    fn travel(motion: ProjectileMotion, velocity: [f32; 3]) -> Travel {
        Travel::new(motion, GameId::Halo3, ([0.0; 3], velocity))
    }

    /// Riverworld's tower pulse: 30 up, no gravity, a range of 300: ten seconds
    /// to the top, then deleted. Without a range it runs on, to the longest
    /// flight there is.
    #[test]
    fn a_ranged_projectile_stops_at_its_range() {
        let mut ranged = travel(motion(300.0, 0.0, 0.0), [0.0, 0.0, 30.0]);
        ranged.run_to(u32::MAX, &mut |_, _| None);
        // 600 ticks at 60 a second, and a sliver more where the odometer's sum
        // of `1/60` steps falls short in single precision, as the game's does.
        assert!((600..=601).contains(&ranged.ticks), "{} ticks", ranged.ticks);
        assert!((ranged.now.0[2] - 300.0).abs() < 1e-2);
        let mut free = travel(motion(0.0, 0.0, 0.0), [0.0, 0.0, 30.0]);
        free.run_to(u32::MAX, &mut |_, _| None);
        assert_eq!(free.ticks, 3600);
    }

    /// Gravity bends it down, by half a tick's on each move; the timer
    /// detonates it on the tick it fills.
    #[test]
    fn gravity_takes_its_scale() {
        let mut falling = travel(motion(0.0, 1.0, 1.0), [10.0, 0.0, 0.0]);
        falling.run_to(1, &mut |_, _| None);
        let gravity = PhysicsConstants::of(GameId::Halo3).gravity;
        let (place, velocity) = falling.now;
        assert!((velocity[2] + gravity / 60.0).abs() < 1e-5);
        assert!((place[2] + 0.5 * gravity / 3600.0).abs() < 1e-6);
        falling.run_to(u32::MAX, &mut |_, _| None);
        assert_eq!(falling.lifetime(), Some(1.0));
    }

    /// It ends at the first thing in its way, and is seen there for a tick.
    #[test]
    fn a_projectile_ends_at_the_first_surface() {
        let mut shot = travel(motion(0.0, 0.0, 0.0), [0.0, 0.0, 30.0]);
        // A ceiling 3 up.
        shot.run_to(u32::MAX, &mut |place, way| (place[2] + way[2] >= 3.2).then_some([0.0, 0.0, 3.2]));
        assert_eq!(shot.now.0, [0.0, 0.0, 3.2]);
        assert_eq!(shot.lifetime(), Some(f64::from(shot.ticks + 1) / 60.0));
    }

    /// Where it is does not hang on how often it is asked.
    #[test]
    fn a_flight_is_placed_on_the_clock() {
        let seen = |steps: u32| {
            let mut shot = travel(motion(300.0, 1.0, 0.0), [5.0, 0.0, 30.0]);
            let mut last = None;
            for step in 1..=steps {
                let since = 2.0 * f64::from(step) / f64::from(steps);
                shot.run_to((since * 60.0).floor() as u32 + 1, &mut |_, _| None);
                last = shot.at(since);
            }
            last
        };
        let once = seen(1);
        assert!(once.is_some_and(|(place, _)| (place[0] - 10.0).abs() < 1e-3));
        assert_eq!(once, seen(37));
    }
}
