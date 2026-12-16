//! Projectiles an effect's parts make, and their flights.
//!
//! Confirmed in MCC halo3.dll: `event_generate_part` 0x180154288 (the
//! object case's velocity), `projectile_translate` 0x180385860 (the thrust
//! gate on both velocities, gravity, `maximum range`).
//!
//! `event_generate_parts` hands a part whose tag is an object to
//! `event_generate_part` (Ares `effects/effects.cpp` 6297-6420), which
//! creates it at the part's frame (`effect_get_part_to_world`): its forward
//! and up are the part's, and its translational velocity is the part's
//! `velocity orientation` turned into that frame, scaled by a speed in
//! `velocity bounds` and spread inside `velocity cone angle`
//! (`effect_random_translational_velocity`, 3812-3828), plus the effect's
//! own velocity (none for an effect at rest). `projectile_new` (Ares
//! `items/projectiles.cpp` 484-568) adds `initial velocity` along the
//! forward and starts its detonation timer; `projectile_translate`
//! (2011-2330) then moves it a tick at a time: no thrust unless both
//! `initial velocity` and `final velocity` are set, gravity at `air gravity
//! scale`, the odometer against `maximum range` (it moves the rest of the
//! way and detonates), and the timer against `timer`. A detonated
//! projectile is deleted, and the effects it carries with it; contrails
//! already laid keep ageing (`c_contrail_system::frame_advance_all`).
//!
//! The flight is worked from the level's clock alone: each onset of the
//! part's event ([`EffectTimes::begins_within`]) fires one, and its place at
//! any later time is the ticks it has run, so a still at any moment is the
//! same picture.
//!
//! Left out (named): collision with the level and objects (material
//! responses, bounces, `minimum velocity`, attaching), guidance, the
//! thrust between `initial velocity` and `final velocity` over
//! `acceleration range`, water gravity, a `timer` that starts on a bounce or
//! at rest, `arming time`, damage, sounds and detonation effects, and the
//! random draws: a speed takes its bounds' middle and the cone none, as
//! [`EffectTimes`] takes a bound's middle.

use crate::effects::effects::parts::for_each_attached_part;
use crate::effects::effects::placement::{part_frame, read_part_placement};
use crate::effects::effects::times::{EffectTimes, ONE_TICK};
use crate::effects::effects::{MarkerFrame, has_flag};
use crate::game::game_rules::MCC_TICK_RATE;
use blam_tags::math::real_math::{cross, dot, perpendicular, unit_by_reciprocal};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::physics::point_physics::GRAVITY;
use crate::render::render_view::{PartFollow, PlacementTurn};
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagStruct;
use std::sync::Arc;

/// `game_tick_length`: what `projectile_translate` moves a projectile by
/// (Ares `projectiles.cpp:2017`), a tick at MCC's 60 a second.
pub const PROJECTILE_TICK: f32 = 1.0 / MCC_TICK_RATE;

/// The most ticks a flight is worked for: one with no range, timer or
/// gravity has no end of its own (the game ends it on a collision, which is
/// left out), so it is held to this.
pub const MOST_FLIGHT_TICKS: usize = 60 * MCC_TICK_RATE as usize;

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
    /// The fields of a `projectile` tag's root.
    pub fn read(projectile: TagStruct<'_>) -> Self {
        let timer = projectile.read_real_bounds("timer");
        // `detonation timer starts` other than `immediately` waits on a
        // bounce or a rest, which a flight without collision never has.
        let immediately = projectile
            .read_enum_option("detonation timer starts")
            .is_none_or(|name| name.is_empty() || name == "immediately");
        Self {
            initial_velocity: projectile.read_real("initial velocity").unwrap_or(0.0),
            final_velocity: projectile.read_real("final velocity").unwrap_or(0.0),
            air_gravity_scale: projectile.read_real("air gravity scale").unwrap_or(0.0),
            maximum_range: projectile.read_real("maximum range").unwrap_or(0.0),
            timer: if immediately { (timer.lower + timer.upper) * 0.5 } else { 0.0 },
            oriented_along_velocity: has_flag(projectile, "flags", "oriented along velocity"),
        }
    }

    /// The ticks a projectile fired at `velocity` runs, and its place after
    /// each (the first its creation place, `origin`), as `projectile_translate`
    /// moves it: gravity on the velocity and half of it on the tick's move,
    /// the odometer at the tick's starting speed, the last tick cut short at
    /// `maximum range`. The timer detonates it before the move of the tick
    /// it fills (`detonation_timer_delta` is `1 / ticks`, the timer's seconds at
    /// the tick rate, `game_seconds_to_ticks_real`, Ares `projectiles.cpp:535`).
    pub fn path(&self, origin: [f32; 3], velocity: [f32; 3]) -> Vec<([f32; 3], [f32; 3])> {
        let gravity = GRAVITY * self.air_gravity_scale;
        let timer_ticks = (self.timer * MCC_TICK_RATE).round() as usize;
        let mut path = vec![(origin, velocity)];
        let (mut place, mut velocity, mut odometer) = (origin, velocity, 0.0f32);
        for tick in 1..=MOST_FLIGHT_TICKS {
            if self.timer > 0.0 && timer_ticks >= 1 && tick >= timer_ticks {
                break;
            }
            let speed = dot(velocity, velocity).sqrt();
            let mut average = velocity;
            velocity[2] -= gravity * PROJECTILE_TICK;
            average[2] -= 0.5 * gravity * PROJECTILE_TICK;
            let mut scale = 1.0;
            let mut ends = false;
            if self.maximum_range != 0.0 && odometer + speed * PROJECTILE_TICK > self.maximum_range {
                scale = if speed != 0.0 { (self.maximum_range - odometer) / (speed * PROJECTILE_TICK) } else { 0.0 };
                scale = scale.max(0.0);
                ends = true;
            }
            place = std::array::from_fn(|axis| place[axis] + average[axis] * scale * PROJECTILE_TICK);
            odometer += speed * scale * PROJECTILE_TICK;
            path.push((place, velocity));
            if ends {
                break;
            }
        }
        path
    }
}

/// An effect part that makes a projectile, at a marker of the object the
/// effect is attached to.
#[derive(Debug, Clone)]
pub struct ProjectilePartAt {
    pub object: u8,
    pub node: usize,
    pub follow: PartFollow,
    /// The part's frame (`effect_get_part_to_world`) in the object's space.
    pub frame: MarkerFrame,
    /// The velocity it is made with, in the object's space: `velocity
    /// orientation` in the part's frame at its bounds' middle.
    pub velocity: [f32; 3],
    /// The `projectile` tag.
    pub path: String,
    pub motion: ProjectileMotion,
    pub scale_by: String,
    pub times: Arc<EffectTimes>,
    pub event: usize,
}

impl ProjectilePartAt {
    /// Itself on an object placed with `turn`, if it kept the world's axes
    /// when its effect was made ([`PartFollow::placed_by`]): its frame and
    /// velocity; none if it turns with its object.
    pub fn placed_by(&self, turn: &PlacementTurn) -> Option<Self> {
        let placed = self.follow.placed_by(turn)?;
        let frame = MarkerFrame {
            position: placed.point(self.frame.position),
            axes: self.frame.axes.map(|axis| placed.direction(axis)),
            ..self.frame
        };
        Some(Self { frame, velocity: placed.direction(self.velocity), ..self.clone() })
    }
}

/// One projectile a part has fired: when, and its places tick by tick.
#[derive(Debug, Clone)]
pub struct Flight {
    /// The level time it was made (the event's onset).
    pub fired: f32,
    /// Its place and velocity after each tick in the object's space, the
    /// first its creation; it is deleted after the last.
    pub path: Vec<([f32; 3], [f32; 3])>,
    /// Its axes at creation: forward, left, up.
    pub axes: [[f32; 3]; 3],
    pub oriented_along_velocity: bool,
}

impl Flight {
    /// How long it lives, in seconds.
    pub fn lifetime(&self) -> f32 {
        self.path.len() as f32 * PROJECTILE_TICK
    }

    /// Whether it is alive at `time`: made by then, not yet deleted.
    pub fn alive(&self, time: f32) -> bool {
        time >= self.fired && time < self.fired + self.lifetime()
    }

    /// Its frame at `time` in the object's space, between its ticks' places
    /// (the frame drawn between two updates), while it is alive.
    pub fn frame_at(&self, time: f32) -> Option<MarkerFrame> {
        if !self.alive(time) {
            return None;
        }
        let ticks = (time - self.fired) / PROJECTILE_TICK;
        let at = (ticks.floor() as usize).min(self.path.len() - 1);
        let next = (at + 1).min(self.path.len() - 1);
        let t = (ticks - at as f32).clamp(0.0, 1.0);
        let (a, velocity) = self.path[at];
        let b = self.path[next].0;
        let position = std::array::from_fn(|axis| a[axis] + (b[axis] - a[axis]) * t);
        let axes = if self.oriented_along_velocity && dot(velocity, velocity) > 0.0 {
            // `oriented along velocity`: forward along it, up kept square.
            let forward = unit_by_reciprocal(velocity);
            let left = cross(self.axes[2], forward);
            let left = if dot(left, left) > 1e-8 { unit_by_reciprocal(left) } else { unit_by_reciprocal(perpendicular(forward)) };
            [forward, left, cross(forward, left)]
        } else {
            self.axes
        };
        Some(MarkerFrame { axes, position, node: 0, bind: None })
    }
}

impl Flight {
    /// Its frame at `time` as one node's bone rows (`posed_on`'s), while it
    /// is alive: what its own effect's parts, read at its origin on node 0,
    /// ride on.
    pub fn bones_at(&self, time: f32) -> Option<Vec<[f32; 4]>> {
        let frame = self.frame_at(time)?;
        Some((0..3).map(|row| [frame.axes[0][row], frame.axes[1][row], frame.axes[2][row], frame.position[row]]).collect())
    }
}

/// A flight as the pose a particle field rides on, on a clock that starts
/// when it is fired: its own effect is made with it (`attachments_new`), so
/// its systems' events run from there.
#[derive(Debug, Clone)]
pub struct FlightPose(pub Flight);

impl crate::effects::particles::ParticleMover for FlightPose {
    fn bones_at(&self, time: f32) -> Option<Vec<[f32; 4]>> {
        self.0.bones_at(self.0.fired + time)
    }
}

impl ProjectilePartAt {
    /// The projectiles it has fired from `from` (exclusive) to `to`, oldest
    /// first: one at each onset of its event.
    pub fn flights(&self, from: f32, to: f32) -> Vec<Flight> {
        let mut flights = Vec::new();
        let mut after = from;
        while let Some(onset) = self.times.begins_within(self.event, after, to) {
            // `begins_within` answers half a tick in.
            let fired = onset - ONE_TICK * 0.5;
            flights.push(Flight {
                fired,
                path: self.motion.path(self.frame.position, self.velocity),
                axes: self.frame.axes,
                oriented_along_velocity: self.motion.oriented_along_velocity,
            });
            after = onset;
        }
        flights
    }

    /// The flights alive at `time` or ended within `trail` seconds before
    /// it (what a contrail still shows), counting onsets from `start`.
    pub fn flights_near(&self, start: f32, time: f32, trail: f32) -> Vec<Flight> {
        self.flights(start, time)
            .into_iter()
            .filter(|flight| flight.fired + flight.lifetime() + trail >= time)
            .collect()
    }
}

/// The step a contrail on a flight is run at: the preview's frame
/// ([`crate::effects::particles::PRE_ROLL`]'s fields step at 60 a second).
pub const CONTRAIL_STEP: f32 = 1.0 / 60.0;

/// A contrail the projectile's own effect runs (`strip`, in the projectile's
/// space), run along `flight` up to `time` in the space the flight is in:
/// pulsed at the projectile's place while it lives and its event runs (the
/// effect is made with the projectile, `attachments_new`), then only aged,
/// as `c_contrail_system::frame_advance_all` ages a system whose effect is
/// gone. Worked from the flight's start each time, so any moment is the same.
pub fn contrail_along(
    strip: &crate::effects::strips::Gen3StripAt,
    contrail: &crate::effects::strips::ContrailDefinition,
    flight: &Flight,
    time: f32,
) -> crate::effects::strips::contrail::RunningContrail {
    use crate::effects::strips::StripState;
    use crate::effects::strips::contrail::RunningContrail;
    let mut running = RunningContrail {
        random: ((flight.fired / CONTRAIL_STEP).round() as i64 as u32).wrapping_mul(977) | 1,
        ..Default::default()
    };
    let steps = ((time - flight.fired) / CONTRAIL_STEP).floor();
    if steps < 0.0 {
        return running;
    }
    for step in 0..=steps as usize {
        let now = flight.fired + step as f32 * CONTRAIL_STEP;
        let dt = if step == 0 { 0.0 } else { CONTRAIL_STEP };
        let frame = flight.frame_at(now);
        let at = frame.as_ref().map(|frame| {
            std::array::from_fn(|k| frame.position[k] + (0..3).map(|axis| frame.axes[axis][k] * strip.position[axis]).sum::<f32>())
        });
        let state = at.and_then(|_| strip.state(None, now, flight.fired));
        match (at, state) {
            (Some(at), Some(state)) => {
                let last = running.location.replace(at);
                if last.is_none() {
                    running.previous = at;
                }
                running.speed = match last {
                    Some(last) if dt > 0.0 => {
                        let moved: [f32; 3] = std::array::from_fn(|k| at[k] - last[k]);
                        dot(moved, moved).sqrt() / dt
                    }
                    _ => 0.0,
                };
                let state = StripState { speed: running.speed, ..state };
                running.pulse(contrail, &strip.look, &state, at, dt);
                if dt > 0.0 {
                    running.update(contrail, &state, dt);
                }
            }
            _ if dt > 0.0 => {
                running.location = None;
                let rest = StripState { game_time: now.rem_euclid(1.0), age: 1.0, seeds: strip.seeds, ..Default::default() };
                running.update(contrail, &rest, dt);
                if frame.is_none() && now > flight.fired && running.profiles.is_empty() {
                    // The projectile is gone and nothing is left to age.
                    break;
                }
            }
            _ => {}
        }
    }
    running
}

/// The velocity a part makes its object with, in the part's frame turned to
/// the object's space: `velocity orientation (yaw, pitch)` as a vector
/// (`vector3d_from_euler_angles2d`), times the bounds' middle, plus
/// `initial velocity` along the forward (`projectile_new`).
pub fn part_velocity(part: TagStruct<'_>, frame: &MarkerFrame, motion: &ProjectileMotion) -> [f32; 3] {
    let bounds = part.read_real_bounds("velocity bounds");
    let speed = (bounds.lower + bounds.upper) * 0.5;
    let angles = part.read_euler2d("velocity orientation (yaw, pitch)");
    // `vector3d_from_euler_angles2d` (MCC halo3.dll 0x180154288 builds it
    // inline: cos yaw cos pitch, sin yaw cos pitch, sin pitch).
    let (sin_yaw, cos_yaw) = angles.yaw.sin_cos();
    let (sin_pitch, cos_pitch) = angles.pitch.sin_cos();
    let axis = [cos_yaw * cos_pitch, sin_yaw * cos_pitch, sin_pitch];
    let turned: [f32; 3] = std::array::from_fn(|k| (0..3).map(|at| frame.axes[at][k] * axis[at]).sum());
    std::array::from_fn(|k| turned[k] * speed + frame.axes[0][k] * motion.initial_velocity)
}

/// The projectile parts of an object's attached effects, one at each marker
/// of a location.
pub fn read_projectile_parts(
    reader: &TagLoader,
    object: &blam_tags::TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<ProjectilePartAt> {
    let mut parts = Vec::new();
    let projectile_group = u32::from_be_bytes(*b"proj");
    for_each_attached_part(reader, object, |part| {
        if part.group != projectile_group {
            return;
        }
        let Ok(tag) = reader.load(&part.path, "projectile", *b"proj") else {
            return;
        };
        let motion = ProjectileMotion::read(tag.root());
        let (offset, yaw, pitch) = read_part_placement(part.part);
        for marker in &part.effect.locations(markers, &part.marker, &frame) {
            let (place, node) = frame(marker);
            let (place, node, follow) = part.placed(place, node);
            let place = part_frame(&place, offset, yaw, pitch);
            parts.push(ProjectilePartAt {
                object: owner,
                node,
                follow,
                velocity: part_velocity(part.part, &place, &motion),
                frame: place,
                path: part.path.clone(),
                motion,
                scale_by: part.effect.scale_by.clone(),
                times: Arc::clone(&part.times),
                event: part.event,
            });
        }
    });
    parts
}

/// What a set of a projectile's own effect's systems follows: one of
/// `slots` sets of a projectile part, it shows every `slots`-th flight from
/// `slot`, on a clock started when that flight was fired, its systems on
/// the flight's pose ([`FlightPose`]). The slots let the last flight's
/// particles live on while the next flies.
#[derive(Debug, Clone)]
pub struct SetFlight {
    pub part: Arc<ProjectilePartAt>,
    pub slot: usize,
    pub slots: usize,
    /// The flight it shows at its time, by its index among the part's.
    pub current: Option<(usize, Flight)>,
}

impl SetFlight {
    pub fn new(part: Arc<ProjectilePartAt>, slot: usize, slots: usize) -> Self {
        Self { part, slot, slots, current: None }
    }

    /// The slots a part needs for no flight's particles to be cut short by
    /// the next one's in the same slot while that one flies: one per flight
    /// in the air at once, and one more, so a flight's particles last a
    /// whole period after it.
    pub fn slots_for(part: &ProjectilePartAt) -> usize {
        use crate::effects::particles::PRE_ROLL;
        let flights = part.flights(-PRE_ROLL, 600.0);
        let lifetime = flights.first().map_or(0.0, |flight| flight.lifetime());
        match flights.get(..2) {
            Some([first, second]) if second.fired > first.fired => (lifetime / (second.fired - first.fired)).ceil() as usize + 1,
            _ => 1,
        }
    }

    /// The flight this slot shows at `time` (the last of its own fired by then).
    pub fn at(&self, time: f32) -> Option<(usize, Flight)> {
        use crate::effects::particles::PRE_ROLL;
        self.part.flights(-PRE_ROLL, time).into_iter().enumerate().rfind(|(index, _)| index % self.slots == self.slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight_up(range: f32, gravity: f32, timer: f32) -> ProjectileMotion {
        ProjectileMotion {
            initial_velocity: 0.0,
            final_velocity: 0.0,
            air_gravity_scale: gravity,
            maximum_range: range,
            timer,
            oriented_along_velocity: true,
        }
    }

    /// Riverworld's tower pulse: 30 up, no gravity, a 300 range: ten
    /// seconds to the top, then deleted. Control: with no range it runs on.
    #[test]
    fn a_ranged_projectile_stops_at_its_range() {
        let path = straight_up(300.0, 0.0, 0.0).path([0.0; 3], [0.0, 0.0, 30.0]);
        // 600 ticks at 60 a second, and a sliver more where the odometer's
        // sum of `1/60` steps falls short in single precision, as the game's
        // does.
        assert!((601..=602).contains(&path.len()), "600 ticks after its creation, not {}", path.len());
        assert!((path.last().unwrap().0[2] - 300.0).abs() < 1e-2);
        let free = straight_up(0.0, 0.0, 0.0).path([0.0; 3], [0.0, 0.0, 30.0]);
        assert_eq!(free.len(), MOST_FLIGHT_TICKS + 1, "control: no range");
    }

    /// Gravity bends it down, by half a tick's on each move.
    #[test]
    fn gravity_takes_its_scale() {
        let path = straight_up(0.0, 1.0, 1.0).path([0.0; 3], [10.0, 0.0, 0.0]);
        let (place, velocity) = path[1];
        assert!((velocity[2] + GRAVITY * PROJECTILE_TICK).abs() < 1e-5);
        assert!((place[2] + 0.5 * GRAVITY * PROJECTILE_TICK * PROJECTILE_TICK).abs() < 1e-6);
        assert_eq!(path.len(), 60, "a one-second timer detonates on its 60th tick");
    }

    /// A flight is where its ticks put it, and gone once deleted.
    #[test]
    fn a_flight_is_placed_on_the_clock() {
        let flight = Flight {
            fired: 2.0,
            path: straight_up(300.0, 0.0, 0.0).path([0.0; 3], [0.0, 0.0, 30.0]),
            axes: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            oriented_along_velocity: true,
        };
        assert!(flight.frame_at(1.9).is_none(), "not yet made");
        let frame = flight.frame_at(4.0).unwrap();
        assert!((frame.position[2] - 60.0).abs() < 1e-3);
        assert!((frame.axes[0][2] - 1.0).abs() < 1e-5, "forward along the velocity");
        assert!(flight.frame_at(12.1).is_none(), "detonated at its range");
    }
}
