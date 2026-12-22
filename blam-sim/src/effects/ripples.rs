//! An object's water ripple parts: the `render_water_ripple` (`rwrd`) parts
//! of its attached effects, at their markers.
//!
//! Halo 3's `event_generate_part` (halo3.dll 0x180154288, case `rwrd`; Ares
//! `effects.cpp:6428-6447`) makes nothing to draw: it tests a 0.01 sphere
//! 0.025 below the part's origin against the water volumes
//! (`water_physics_test_sphere`), takes the point straight up by the found
//! surface distance, and when a player's camera is within 40 units of it
//! (`active_user_close_to_point_not_deterministic`) adds an interaction
//! event with the part's ripple (`game_interation_event_add`). The parts are
//! made as any part is: once as their event enters its duration, and every
//! tick of it under `make every tick` (`event_generate_parts`). The level
//! view turns them into ripples (`next::games::halo3::ripples`).

use crate::objects::object_markers::MarkerFrame;
use crate::render::render_view::{PartFollow, PlacementTurn};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_frame;
use crate::effects::effects::read_part_placement;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_loader::TagLoader;
use std::sync::Arc;

/// `_effect_part_definition_make_every_tick_bit`, by its option's name.
const EVERY_TICK: &str = "make every tick";

/// One ripple part at one marker of the object its effect is attached to.
#[derive(Debug, Clone)]
pub struct Gen3RippleAt {
    pub node: usize,
    /// The part's origin in the object's space at rest.
    pub position: [f32; 3],
    pub follow: PartFollow,
    /// The attachment's `primary scale`, which decides whether it starts.
    pub scale_by: String,
    /// The `render_water_ripple` tag.
    pub path: String,
    /// `make every tick`: made each tick of its event's duration, not only
    /// as it enters it.
    pub every_tick: bool,
    pub times: Arc<EffectTimes>,
    pub event: usize,
}

impl Gen3RippleAt {
    /// Its origin in the object's space, at rest.
    pub fn origin(&self) -> [f32; 3] {
        self.follow.place(self.node, self.position, None)
    }

    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Itself on an object placed with `turn`, if it kept the world's axes
    /// when its effect was made ([`PartFollow::placed_by`]); none if it
    /// turns with its object.
    pub fn placed_by(&self, turn: &PlacementTurn) -> Option<Self> {
        let placed = self.follow.placed_by(turn)?;
        Some(Self { position: placed.point(self.position), ..self.clone() })
    }

    /// Whether the event makes it in the step `(from, to]` of the effect's
    /// clock: its event begins in it, or under `make every tick` the event
    /// is in its duration at `to`.
    pub fn made_within(&self, from: f32, to: f32) -> bool {
        if self.every_tick {
            return self.times.age(self.event, to).is_some();
        }
        self.times.begins_within(self.event, from, to).is_some()
    }
}

/// The ripple parts an object's attached effects run, one at each marker of
/// a location.
pub fn read_h3_ripples(
    reader: &TagLoader,
    object: &blam_tags::TagFile,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<Gen3RippleAt> {
    let mut ripples = Vec::new();
    let ripple_group = u32::from_be_bytes(*b"rwrd");
    for_each_attached_part(reader, object, |part| {
        if part.group != ripple_group {
            return;
        }
        let (offset, yaw, pitch) = read_part_placement(part.part);
        let every_tick = has_flag(part.part, "flags", EVERY_TICK);
        for marker in &part.effect.locations(markers, &part.marker, &frame) {
            let (place, node) = frame(marker);
            let (place, node, follow) = part.placed(place, node);
            let place = part_frame(&place, offset, yaw, pitch);
            ripples.push(Gen3RippleAt {
                node,
                position: place.position,
                follow,
                scale_by: part.effect.scale_by.clone(),
                path: part.path.clone(),
                every_tick,
                times: Arc::clone(&part.times),
                event: part.event,
            });
        }
    });
    ripples
}

// ---------------------------------------------------------------------------
// The ripple ring: `render_water.cpp`'s interaction events and ripple
// particles (`ripple_check_new`, `ripple_add`, `ripple_update`), Halo 3's and
// Reach's (`RippleRules`), and a level's ripple parts feeding it

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::PoisonError;

use blam_tags::TagStruct;

use crate::effects::effects::ONE_TICK;
use crate::game::game_time::STILL_TIME;
use crate::math::random_math::Random;
use crate::game::game_rules::MCC_TICK_RATE;
use crate::objects::object_functions::live::EffectValues;
use crate::physics::water_physics::{WaterVolumes, game_ticks};
use crate::tag_files::BackendTags;
use crate::visibility::hidden_objects::HiddenObjects;
use blam_tags::math::real_math::length;

/// `k_real_epsilon`.
const REAL_EPSILON: f32 = 0.0001;

/// `k_maximum_ripple_particle_count`.
pub const MAXIMUM_RIPPLE_PARTICLES: usize = 2048;
/// `k_maximum_new_interaction_event_number_for_one_frame`.
pub const MAXIMUM_NEW_INTERACTION_EVENTS: usize = 128;
/// `k_maximum_ripple_life_count`, game ticks.
pub const MAXIMUM_RIPPLE_LIFE_TICKS: i64 = 300;
/// `sizeof(s_ripple_particle)`.
pub const RIPPLE_PARTICLE_BYTES: usize = 116;
/// Reach's `s_ripple`: 32 words, `ripple_add`'s 128-byte step.
pub const REACH_RIPPLE_PARTICLE_BYTES: usize = 128;
/// `k_ripple_time_per_frame` on the CPU (`render_water.cpp`) and in the
/// shader (`water_ripple_hlsl`): the two differ in the source.
const RIPPLE_TIME_PER_FRAME: f32 = 0.033;
const SHADER_RIPPLE_TIME_PER_FRAME: f32 = 0.03;

/// A `render_water_ripple` tag (`s_render_water_ripple_definition`, 76
/// bytes; Ares `render_water_definitions.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RippleDefinition {
    /// `ripple_behavior_flags`: drift, pendulum, foam, foam in game units.
    pub flags: u32,
    pub radius: f32,
    pub amplitude: f32,
    pub spread: f32,
    pub speed_bias: f32,
    pub position_random_range: f32,
    /// Reach's `max visibility distance` (the 80-byte definition's word 6;
    /// Halo 3's 76 bytes have none, so 0 there): how near a player's camera
    /// must be for a part to add the ripple ([`Self::interaction_max_distance`]).
    pub interaction_distance: f32,
    pub duration_max: f32,
    pub duration_min: f32,
    pub rise_period_ratio: f32,
    pub rise_function: i16,
    pub descend_function: i16,
    pub phase_revolution_speed: f32,
    pub phase_repeat_along_radius: f32,
    pub pattern_start: f32,
    pub pattern_end: f32,
    pub pattern_transition: i16,
    pub foam_out_radius: f32,
    pub foam_fade_distance: f32,
    pub foam_duration: f32,
    pub foam_fade_function: i16,
}

impl RippleDefinition {
    /// Read from a `render_water_ripple` tag's root.
    pub fn read(root: &TagStruct<'_>) -> Self {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        let short = |name: &str| root.read_int_any(name).unwrap_or(0) as i16;
        Self {
            flags: root.read_int_any("flags").unwrap_or(0) as u32,
            radius: real("initial radius"),
            amplitude: real("initial amplitude"),
            spread: real("spread speed"),
            speed_bias: real("speed bias"),
            position_random_range: real("position random range"),
            interaction_distance: real("max visibility distance"),
            duration_max: real("duration max"),
            duration_min: real("duration min"),
            rise_period_ratio: real("rise period ratio"),
            rise_function: short("rise function"),
            descend_function: short("descend function"),
            phase_revolution_speed: real("phase revolution speed"),
            phase_repeat_along_radius: real("phase repeat along radius"),
            pattern_start: real("pattern start idx"),
            pattern_end: real("pattern end idx"),
            pattern_transition: short("pattern transition"),
            foam_out_radius: real("foam out radius"),
            foam_fade_distance: real("foam fade distance"),
            foam_duration: real("foam duration"),
            foam_fade_function: short("foam fade function"),
        }
    }

    /// The tag at `path`.
    pub fn load(p: &BackendTags, path: &str) -> Result<Self, String> {
        let tag = p.read_tag("render_water_ripple", path).map_err(|error| format!("{path}: {error:?}"))?;
        Ok(Self::read(&tag.root()))
    }

    /// How near a player's camera must be for a ripple part to add an
    /// event: Reach's `water_physics_get_water_ripple_interaction_max_distance`
    /// (360 `0x83014D28`) is the tag's distance when above 0, else 40;
    /// Halo 3's `event_generate_part` passes
    /// `k_water_ripple_interaction_distance_maximum` (40) and its tags have
    /// no distance, so the rule gives 40 there too.
    pub fn interaction_max_distance(&self) -> f32 {
        if self.interaction_distance > 0.0 { self.interaction_distance } else { 40.0 }
    }
}

/// Where Reach's ripple code differs from Halo 3's (Ares `render_water.cpp`),
/// read from the 360 build (`render_water.cpp` of Reach, module
/// `next::games::reach::ripples`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RippleRules {
    #[default]
    Halo3,
    /// `game_interation_event_add` (`0x8277E068`) writes `20·|flow|²` over
    /// the event's flow z when `|flow|² > 1e-4`; `ripple_check_new`
    /// (`0x8277F118`) wants `game_dt > 1e-5`; `ripple_add` (`0x8277F260`)
    /// advances the ring's count by the events twice, once after the copy
    /// into the staging buffer and once after the export into the ring
    /// (which lands at the once-advanced count); `ripple_update_main`
    /// (kit `water_ripple.hlsl`) ages a particle while `life > −0.1`;
    /// `is_active_ripple_exist` (`0x8277F1E8`) is `now − last ≤ 300`; the
    /// structured buffer holds `s_ripple` (kit `ripple.hlsl`) with its three
    /// pads, 32 words.
    Reach,
}

impl RippleRules {
    /// `game_interation_event_add`'s event for a part's surface point and
    /// flows.
    pub fn interaction_event(self, position: [f32; 3], object_velocity: [f32; 3], water_velocity: [f32; 3]) -> InteractionEvent {
        let mut water_velocity = water_velocity;
        if self == Self::Reach {
            let squared: f32 = water_velocity.iter().map(|v| v * v).sum();
            if squared > 0.0001 {
                water_velocity[2] = 20.0 * squared;
            }
        }
        InteractionEvent { position, object_velocity, water_velocity }
    }
}

/// `s_new_interaction_event`, as `game_interation_event_add` takes it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InteractionEvent {
    pub position: [f32; 3],
    pub object_velocity: [f32; 3],
    pub water_velocity: [f32; 3],
}

/// `s_ripple_particle` (116 bytes, in the structured buffer the GPU passes
/// read).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RippleParticle {
    pub position: [f32; 2],
    pub flow: [f32; 2],
    pub life: f32,
    pub duration: f32,
    pub rise_period: f32,
    pub height: f32,
    pub shock: [f32; 2],
    pub size: f32,
    pub spread: f32,
    pub pendulum_phase: f32,
    pub pendulum_phase_revolution: f32,
    pub pendulum_phase_repeat: f32,
    pub pattern_start_index: f32,
    pub pattern_end_index: f32,
    pub foam_out_radius: f32,
    pub foam_fade_distance: f32,
    pub foam_life: f32,
    pub foam_duration: f32,
    pub flag_drift: bool,
    pub flag_pendulum: bool,
    pub flag_foam: bool,
    pub flag_foam_unit: bool,
    pub func_rise: i32,
    pub func_descend: i32,
    pub func_pattern: i32,
    pub func_foam: i32,
}

impl RippleParticle {
    /// `initialize`'s empty slot: `life = −1`.
    pub const DEAD: RippleParticle = RippleParticle {
        position: [0.0; 2],
        flow: [0.0; 2],
        life: -1.0,
        duration: 0.0,
        rise_period: 0.0,
        height: 0.0,
        shock: [0.0; 2],
        size: 0.0,
        spread: 0.0,
        pendulum_phase: 0.0,
        pendulum_phase_revolution: 0.0,
        pendulum_phase_repeat: 0.0,
        pattern_start_index: 0.0,
        pattern_end_index: 0.0,
        foam_out_radius: 0.0,
        foam_fade_distance: 0.0,
        foam_life: 0.0,
        foam_duration: 0.0,
        flag_drift: false,
        flag_pendulum: false,
        flag_foam: false,
        flag_foam_unit: false,
        func_rise: 0,
        func_descend: 0,
        func_pattern: 0,
        func_foam: 0,
    };

    /// `ripple_add`'s particle for `event` (Ares `render_water.cpp:715-781`).
    /// `random(lo, hi)` stands for `_real_random_range`, called for the
    /// position's x and y, the life, then the pendulum phase.
    pub fn new(definition: &RippleDefinition, event: &InteractionEvent, random: &mut dyn FnMut(f32, f32) -> f32) -> Self {
        let water = event.water_velocity.map(|x| x * 0.03);
        let object = event.object_velocity.map(|x| x * 0.03);
        let mut shock = [object[0] - water[0], object[1] - water[1], object[2] - water[2]];
        let impact = (length(object) + length(shock)) * 25.0;
        let impact = ((impact - 1.0) * definition.speed_bias + 1.0).sqrt();
        let amplitude = definition.amplitude * 10.0;
        let spread = definition.spread * RIPPLE_TIME_PER_FRAME;
        let range = definition.position_random_range;
        let x = event.position[0] + random(-range, range);
        let y = event.position[1] + random(-range, range);
        let life_random = random(0.0, 1.0);
        let duration = (definition.duration_max - definition.duration_min) * (life_random * life_random) + definition.duration_min;
        // `normalize3d`: a vector shorter than `k_real_epsilon` is kept.
        let length = length(shock);
        if length.abs() >= REAL_EPSILON {
            shock = shock.map(|v| v / length);
        }
        let tau = std::f32::consts::TAU;
        Self {
            position: [x, y],
            flow: [water[0], water[1]],
            life: duration,
            duration,
            rise_period: definition.rise_period_ratio,
            height: if amplitude * impact < 2.0 { amplitude * impact } else { 2.0 },
            shock: [shock[0], shock[1]],
            size: definition.radius,
            spread: (impact * spread).clamp(0.0, 0.03),
            pendulum_phase: random(0.0, tau),
            pendulum_phase_revolution: tau * definition.phase_revolution_speed * RIPPLE_TIME_PER_FRAME,
            pendulum_phase_repeat: tau * definition.phase_repeat_along_radius,
            pattern_start_index: definition.pattern_start,
            pattern_end_index: definition.pattern_end,
            foam_out_radius: definition.foam_out_radius,
            foam_fade_distance: definition.foam_fade_distance,
            foam_life: definition.foam_duration,
            foam_duration: definition.foam_duration,
            flag_drift: definition.flags & 1 != 0,
            flag_pendulum: definition.flags & 2 != 0,
            flag_foam: definition.flags & 4 != 0,
            flag_foam_unit: definition.flags & 8 != 0,
            func_rise: i32::from(definition.rise_function),
            func_descend: i32::from(definition.descend_function),
            func_pattern: i32::from(definition.pattern_transition),
            func_foam: i32::from(definition.foam_fade_function),
        }
    }

    /// `ripple_update_main` (`water_ripple_hlsl`) for one step of `ratio`
    /// frames.
    #[cfg(test)]
    pub fn update(&mut self, ratio: f32) {
        self.update_alive_above(ratio, 0.0);
    }

    /// `Self::update` for a particle that ages while `life > floor`:
    /// Halo 3's shader takes 0, Reach's −0.1 ([`RippleRules::Reach`]).
    pub fn update_alive_above(&mut self, ratio: f32, floor: f32) {
        if self.life > floor {
            self.size += self.spread * ratio;
            self.pendulum_phase += self.pendulum_phase_revolution * ratio;
            if self.flag_drift {
                self.position[0] += self.flow[0] * ratio;
                self.position[1] += self.flow[1] * ratio;
            }
            self.life -= SHADER_RIPPLE_TIME_PER_FRAME * ratio;
            self.foam_life -= SHADER_RIPPLE_TIME_PER_FRAME * ratio;
        }
    }

    /// Its 128 bytes as Reach's `s_ripple` lays them out (kit
    /// `water\ripple.hlsl`, and `ripple_add`'s writes at `0x8277F260`):
    /// [`Self::bytes`]' words with a pad after `pendulum_repeat` (word 15)
    /// and two after `pattern_end_index` (18, 19), so the foam starts at
    /// word 20, the flags at 24 and the functions at 28.
    pub fn reach_bytes(&self) -> [u8; REACH_RIPPLE_PARTICLE_BYTES] {
        let halo3 = self.bytes();
        let mut out = [0u8; REACH_RIPPLE_PARTICLE_BYTES];
        // Words 0..15 as Halo 3's, then pattern (2), then foam, flags and
        // functions (16) after the pads.
        out[..60].copy_from_slice(&halo3[..60]);
        out[64..72].copy_from_slice(&halo3[60..68]);
        out[80..].copy_from_slice(&halo3[68..]);
        out
    }

    /// Its 116 bytes, as `s_ripple_particle` lays them out.
    pub fn bytes(&self) -> [u8; RIPPLE_PARTICLE_BYTES] {
        let floats = [
            self.position[0],
            self.position[1],
            self.flow[0],
            self.flow[1],
            self.life,
            self.duration,
            self.rise_period,
            self.height,
            self.shock[0],
            self.shock[1],
            self.size,
            self.spread,
            self.pendulum_phase,
            self.pendulum_phase_revolution,
            self.pendulum_phase_repeat,
            self.pattern_start_index,
            self.pattern_end_index,
            self.foam_out_radius,
            self.foam_fade_distance,
            self.foam_life,
            self.foam_duration,
        ];
        let ints = [
            i32::from(self.flag_drift),
            i32::from(self.flag_pendulum),
            i32::from(self.flag_foam),
            i32::from(self.flag_foam_unit),
            self.func_rise,
            self.func_descend,
            self.func_pattern,
            self.func_foam,
        ];
        let mut out = [0u8; RIPPLE_PARTICLE_BYTES];
        for (k, value) in floats.iter().map(|f| f.to_le_bytes()).chain(ints.iter().map(|i| i.to_le_bytes())).enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&value);
        }
        out
    }
}

/// The ripple ring (`g_ripple_buffer`) and the last time a ripple was
/// added (`g_last_ripple_add_time`).
#[derive(Debug, Clone)]
pub struct RippleState {
    pub particles: Vec<RippleParticle>,
    /// `g_ripple_particle_count`: where the next particle goes.
    cursor: usize,
    last_add: Option<i64>,
    /// Halo 3's or Reach's ([`RippleRules`]).
    pub rules: RippleRules,
}

impl Default for RippleState {
    fn default() -> Self {
        Self::with_rules(RippleRules::Halo3)
    }
}

impl RippleState {
    /// An empty ring run by `rules`'s code. Reach's ring starts as Halo 3's,
    /// every particle dead (`life = −1`) [inferred: Reach's `initialize` is
    /// not read; a zeroed ring would draw nothing either, its sizes 0].
    pub fn with_rules(rules: RippleRules) -> Self {
        Self { particles: vec![RippleParticle::DEAD; MAXIMUM_RIPPLE_PARTICLES], cursor: 0, last_add: None, rules }
    }

    /// One frame's events at game tick `tick` (`ripple_check_new` then
    /// `ripple_add`): nothing when `game_dt` is under 1e-5; at most 128
    /// events; each becomes a particle written round the ring; any event
    /// stamps the add time. Returns the particles added.
    pub fn add(&mut self, tick: i64, game_dt: f32, events: &[(RippleDefinition, InteractionEvent)], random: &mut dyn FnMut(f32, f32) -> f32) -> usize {
        let reach = self.rules == RippleRules::Reach;
        if game_dt < 0.00001 || (reach && game_dt <= 0.00001) {
            return 0;
        }
        let events = &events[..events.len().min(MAXIMUM_NEW_INTERACTION_EVENTS)];
        if events.is_empty() {
            return 0;
        }
        self.last_add = Some(tick);
        // Reach: the count moves past the batch before the export writes
        // it, and again after ([`RippleRules::Reach`]).
        if reach {
            self.cursor = (self.cursor + events.len()) % MAXIMUM_RIPPLE_PARTICLES;
        }
        for (definition, event) in events {
            self.particles[self.cursor] = RippleParticle::new(definition, event, random);
            self.cursor = (self.cursor + 1) % MAXIMUM_RIPPLE_PARTICLES;
        }
        events.len()
    }

    /// `ripple_update`: every particle one step of `game_dt · 30.30303`
    /// frames, skipped under 1e-5.
    pub fn update(&mut self, game_dt: f32) {
        if game_dt < 0.00001 {
            return;
        }
        let ratio = game_dt * 30.30303;
        let floor = if self.rules == RippleRules::Reach { -0.1 } else { 0.0 };
        for particle in &mut self.particles {
            particle.update_alive_above(ratio, floor);
        }
    }

    /// `is_active_ripple_exist` at game tick `tick`: a ripple added within
    /// the last 300 ticks.
    pub fn is_active(&self, tick: i64) -> bool {
        match self.rules {
            RippleRules::Halo3 => self.last_add.is_some_and(|last| tick - last < MAXIMUM_RIPPLE_LIFE_TICKS),
            RippleRules::Reach => self.last_add.is_some_and(|last| tick - last <= MAXIMUM_RIPPLE_LIFE_TICKS),
        }
    }

    /// The ring as the structured buffer holds it: Halo 3's
    /// `s_ripple_particle`s, or Reach's padded `s_ripple`s.
    pub fn bytes(&self) -> Vec<u8> {
        match self.rules {
            RippleRules::Halo3 => self.particles.iter().flat_map(|p| p.bytes()).collect(),
            RippleRules::Reach => self.particles.iter().flat_map(|p| p.reach_bytes()).collect(),
        }
    }
}

/// `k_water_surface_epsilon` (halo3.dll 0x180846A30): how far below the
/// part the sphere is tested.
pub const WATER_SURFACE_EPSILON: f32 = 0.025;
/// `k_water_physics_epsilon` (0x1808469DC): the tested sphere's radius.
pub const WATER_PHYSICS_EPSILON: f32 = 0.01;
/// How far before a moment the ring is run from when it starts over: the
/// activity window, past which nothing earlier shows.
const PRE_ROLL: f32 = MAXIMUM_RIPPLE_LIFE_TICKS as f32 / MCC_TICK_RATE;
/// The ring's draws: `local_random`'s in the game, fixed so a preview repeats.
const RIPPLE_SEED: u32 = 0x5249_5050;

/// One ripple part on the water: where its events land and what it adds.
#[derive(Debug, Clone)]
pub struct RippleSource {
    /// `Level::objects` index of the object whose effect makes it.
    pub object: usize,
    pub part: Gen3RippleAt,
    /// The surface point above the part (`point_from_line3d(position, up,
    /// surface_distance)`).
    pub surface: [f32; 3],
    pub water_velocity: [f32; 3],
    pub definition: RippleDefinition,
    /// The object's function values, which start and stop its effect; none
    /// for an effect that always runs.
    pub values: Option<EffectValues>,
}

/// A ripple part of a placed object: the object's `Level::objects` index,
/// the part, its origin in the world, and the object's function values.
pub type PlacedRipple = (usize, Gen3RippleAt, [f32; 3], Option<EffectValues>);

impl RippleSource {
    /// The part at `origin` (world) over `volumes`: none when the sphere
    /// 0.025 below it is in no water.
    pub fn on_water((object, part, origin, values): PlacedRipple, definition: RippleDefinition, volumes: &WaterVolumes) -> Option<Self> {
        let position = [origin[0], origin[1], origin[2] - WATER_SURFACE_EPSILON];
        let hit = volumes.test_sphere(position, WATER_PHYSICS_EPSILON)?;
        let surface = [position[0], position[1], position[2] + hit.surface_distance];
        Some(Self { object, part, surface, water_velocity: hit.water_velocity, definition, values })
    }

    /// Whether its effect runs and makes the part in the step `(from, to]`
    /// of the effects' clock.
    fn made_within(&self, from: f32, to: f32) -> bool {
        let onset = self.values.as_ref().map_or(Some(0.0), |values| values.onset(self.part.scale_name(), to));
        onset.is_some_and(|onset| self.part.made_within(from - onset, to - onset))
    }

    /// `active_user_close_to_point_not_deterministic(surface, distance)`
    /// for a camera at `eye`: 40 in Halo 3, the ripple's own in Reach
    /// ([`RippleDefinition::interaction_max_distance`]; Reach's test itself
    /// is not read and is taken as Halo 3's \[inferred\]).
    pub fn close_to(&self, eye: [f32; 3]) -> bool {
        let d2: f32 = (0..3).map(|k| (self.surface[k] - eye[k]).powi(2)).sum();
        let distance = self.definition.interaction_max_distance();
        d2 < distance * distance
    }

    fn event(&self, rules: RippleRules) -> (RippleDefinition, InteractionEvent) {
        (self.definition, rules.interaction_event(self.surface, [0.0; 3], self.water_velocity))
    }
}

#[derive(Debug)]
struct Clock {
    /// The level time the ring stands at.
    time: f32,
    random: Random,
    /// Which sources' objects the ring was run without.
    left_out: Vec<bool>,
}

/// A level's ripple parts and the ring they feed (module doc).
#[derive(Debug)]
pub struct Halo3Ripples {
    pub sources: Vec<RippleSource>,
    /// Shared with the renderer's water (its ripple passes read the ring).
    pub state: Arc<Mutex<RippleState>>,
    clock: Mutex<Option<Clock>>,
    /// Halo 3's ripple code or Reach's.
    rules: RippleRules,
    hidden: HiddenObjects,
}

impl Halo3Ripples {
    /// Over `sources`; none without any.
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(sources: Vec<RippleSource>) -> Option<Self> {
        Self::with_rules(sources, RippleRules::Halo3)
    }

    /// Over `sources`, run by `rules`'s code; none without any.
    pub fn with_rules(sources: Vec<RippleSource>, rules: RippleRules) -> Option<Self> {
        (!sources.is_empty()).then(|| Self { sources, state: Arc::new(Mutex::new(RippleState::with_rules(rules))), clock: Mutex::new(None), rules, hidden: HiddenObjects::default() })
    }

    /// Leave out the ripples of the objects `hidden` holds, as it stands at
    /// each [`Self::advance_to`].
    pub fn follow(&mut self, hidden: &HiddenObjects) {
        self.hidden = hidden.clone();
    }

    /// Whether each source's object is hidden.
    fn left_out(&self) -> Vec<bool> {
        let hidden = self.hidden.current_created();
        self.sources.iter().map(|source| u32::try_from(source.object).is_ok_and(|object| hidden.contains(&object))).collect()
    }

    /// The ripple parts `parts` (the level's started attachments') that
    /// stand over `volumes`, their definitions read through `p`, run by
    /// `rules`'s code. Parts over no water, or whose ripple does not read,
    /// are noted and left out.
    pub fn load_with(parts: impl IntoIterator<Item = PlacedRipple>, p: &BackendTags, volumes: &WaterVolumes, notes: &mut Vec<String>, rules: RippleRules) -> Option<Self> {
        let mut definitions: HashMap<String, Option<RippleDefinition>> = HashMap::new();
        let mut sources = Vec::new();
        for (object, part, origin, values) in parts {
            let definition = definitions
                .entry(part.path.clone())
                .or_insert_with(|| match RippleDefinition::load(p, &part.path) {
                    Ok(definition) => Some(definition),
                    Err(error) => {
                        notes.push(format!("ripples: {error}"));
                        None
                    }
                })
                .as_ref()
                .copied();
            let Some(definition) = definition else { continue };
            let path = part.path.clone();
            match RippleSource::on_water((object, part, origin, values), definition, volumes) {
                Some(source) => sources.push(source),
                None => notes.push(format!("ripples: {path} (object {object}) at {origin:?} is over no water")),
            }
        }
        Self::with_rules(sources, rules)
    }

    /// The events made in the step `(from, to]` of the level clock, seen
    /// from `eye`, by the sources not `left_out`.
    fn events_within(&self, left_out: &[bool], from: f32, to: f32, eye: [f32; 3]) -> Vec<(RippleDefinition, InteractionEvent)> {
        self.sources
            .iter()
            .zip(left_out)
            .filter(|(source, out)| !**out && source.made_within(STILL_TIME + from, STILL_TIME + to) && source.close_to(eye))
            .map(|(source, _)| source.event(self.rules))
            .collect()
    }

    /// Run the ring to level time `time` seen from `eye` (module doc): on
    /// from where it stands, or over from [`PRE_ROLL`] before `time` when
    /// asked for an earlier moment or one further on than that, or once a
    /// source's object hides or shows: its ripples go or come at once, also
    /// while the clock stands.
    pub fn advance_to(&self, time: f32, eye: [f32; 3]) {
        let left_out = self.left_out();
        let mut clock = self.clock.lock().unwrap_or_else(PoisonError::into_inner);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let restart = clock.as_ref().is_none_or(|c| time < c.time || time - c.time > PRE_ROLL || c.left_out != left_out);
        if restart {
            *state = RippleState::with_rules(self.rules);
            *clock = Some(Clock { time: time - PRE_ROLL, random: Random(RIPPLE_SEED), left_out });
        }
        let Some(clock) = clock.as_mut() else { return };
        while clock.time < time {
            let next = (clock.time + ONE_TICK).min(time);
            let dt = next - clock.time;
            let events = self.events_within(&clock.left_out, clock.time, next, eye);
            let tick = game_ticks(next);
            let random = &mut clock.random;
            // `ripple_check_new` stamps the add, then while a ripple is
            // active `ripple_add` and `ripple_update` run with the frame's dt.
            state.add(tick, dt, &events, &mut |low, high| random.range(low, high));
            if state.is_active(tick) {
                state.update(dt);
            }
            clock.time = next;
        }
    }
}

#[cfg(test)]
mod ripple_ring_tests {
    use super::*;
    use crate::render::render_view::PartFollow;
    use crate::effects::effects::EffectTimes;
    use crate::physics::water_physics::WaterVolume;

    /// A box of water whose top is at `z = 0`, flowing along +x.
    fn pool() -> WaterVolumes {
        let volume = WaterVolume {
            planes: vec![
                [1.0, 0.0, 0.0, 10.0],
                [-1.0, 0.0, 0.0, 10.0],
                [0.0, 1.0, 0.0, 10.0],
                [0.0, -1.0, 0.0, 10.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0, 5.0],
            ],
            velocity: [1.0, 0.0, 0.0],
            ..WaterVolume::default()
        };
        WaterVolumes { instances: vec![volume], ..WaterVolumes::default() }
    }

    fn part(times: EffectTimes) -> Gen3RippleAt {
        Gen3RippleAt {
            node: 0,
            position: [0.0; 3],
            follow: PartFollow::Turned,
            scale_by: String::new(),
            path: "fx\\water\\test".into(),
            every_tick: false,
            times: Arc::new(times),
            event: 0,
        }
    }

    fn definition() -> RippleDefinition {
        RippleDefinition { radius: 0.6, amplitude: 0.05, duration_min: 0.5, duration_max: 1.2, ..RippleDefinition::default() }
    }

    /// `event_generate_part`'s `rwrd` test: a part at the surface (as the
    /// splash's null marker sits) finds the water 0.025 below and lands on
    /// the surface, with the instance's flow; a part above the water by
    /// more than the sphere finds none (control), and one 1 unit under it
    /// still lands on the surface (the nearest upward plane within 2).
    #[test]
    fn a_ripple_part_lands_on_the_water_surface_as_the_game_tests_it() {
        let volumes = pool();
        let times = EffectTimes::lasting();
        let at = |z: f32| RippleSource::on_water((0, part(times.clone()), [1.0, 2.0, z], None), definition(), &volumes);
        let on = at(0.0).expect("a part on the surface tests in the water");
        assert!((on.surface[2] - -WATER_PHYSICS_EPSILON).abs() < 1e-5, "surface: {:?}", on.surface);
        assert_eq!(on.water_velocity, [1.0, 0.0, 0.0]);
        assert!(at(0.1).is_none(), "control: above the water by more than the sphere, no water");
        let under = at(-1.0).expect("under the surface");
        assert!((under.surface[2] - -WATER_PHYSICS_EPSILON).abs() < 1e-4, "surface from under: {:?}", under.surface);
    }

    /// The splash's looping 0.35 s event adds a ripple each pass while the
    /// camera is within 40 units, and turns the water's interaction on;
    /// past 40 units (control) none is added and interaction stays off.
    #[test]
    fn a_looping_ripple_part_feeds_the_ring_within_forty_units() {
        let volumes = pool();
        let times = EffectTimes::of_events(&[([0.0, 0.0], [0.35, 0.35])], false);
        let source = RippleSource::on_water((0, part(times), [0.0; 3], None), definition(), &volumes).unwrap();
        let ripples = Halo3Ripples::new(vec![source]).unwrap();
        ripples.advance_to(1.0, [0.0, 0.0, 10.0]);
        let live = |r: &Halo3Ripples| r.state.lock().unwrap().particles.iter().filter(|p| p.life > 0.0 || p.duration > 0.0).count();
        let added = live(&ripples);
        // 10 s of pre-roll and 1 s on: one a pass from the effect's onset
        // (level time -2: `STILL_TIME`) to 1.
        assert!((7..=10).contains(&added), "one ripple a 0.35 s pass: {added}");
        assert!(ripples.state.lock().unwrap().is_active(game_ticks(1.0)));
        let far = Halo3Ripples::new(ripples.sources).unwrap();
        far.advance_to(1.0, [0.0, 41.0, 0.0]);
        assert_eq!(live(&far), 0, "control: 41 units off, no ripple");
        assert!(!far.state.lock().unwrap().is_active(game_ticks(1.0)));
    }

    /// A hidden object's ripples leave the water at once, also while the
    /// clock stands, and another object's stay; shown again, they are back.
    #[test]
    fn a_hidden_objects_ripples_leave_the_ring() {
        let volumes = pool();
        let source = |object: usize, x: f32| {
            let times = EffectTimes::of_events(&[([0.0, 0.0], [0.35, 0.35])], false);
            RippleSource::on_water((object, part(times), [x, 0.0, 0.0], None), definition(), &volumes).unwrap()
        };
        let hidden = HiddenObjects::default();
        let mut ripples = Halo3Ripples::new(vec![source(2, -5.0), source(6, 5.0)]).unwrap();
        ripples.follow(&hidden);
        // Which of the two the ring's particles stand at.
        let seen = || {
            ripples.advance_to(1.0, [0.0, 0.0, 10.0]);
            let state = ripples.state.lock().unwrap();
            let made = |side: f32| state.particles.iter().any(|p| p.duration > 0.0 && p.position[0] * side > 0.0);
            [made(-1.0), made(1.0)]
        };
        assert_eq!(seen(), [true, true], "nothing hidden");
        hidden.set_created(std::collections::HashSet::from([6]));
        assert_eq!(seen(), [true, false], "object 6 hidden at the same moment");
        hidden.set_created(std::collections::HashSet::new());
        assert_eq!(seen(), [true, true], "shown again");
    }

    /// An effect a scale starts and stops makes its ripples only while the
    /// scale is on, its events from where it came on: with `blink` on for
    /// the later half of every second, one 0.1 s in lands 0.6 s in. One
    /// whose scale holds off makes none, one whose holds on makes them from
    /// the level's start.
    #[test]
    fn a_ripples_effect_follows_its_scale() {
        use crate::objects::object_functions::live::blinking_test_level;
        let object = Arc::clone(blinking_test_level().live.get(0).expect("it moves"));
        let scales = ["blink", "steady", "missing"].map(str::to_owned);
        let values = EffectValues::following(object, &scales).expect("two come on");
        let made = |scale: &str, every_tick: bool, from: f32, to: f32| {
            // A run of its event lasts longer than the scale is on.
            let part = Gen3RippleAt { scale_by: scale.to_owned(), every_tick, ..part(EffectTimes::of_events(&[([0.1, 0.1], [9.0, 9.0])], false)) };
            let source = RippleSource::on_water((0, part, [0.0; 3], Some(values.clone())), definition(), &pool()).unwrap();
            source.made_within(STILL_TIME + from, STILL_TIME + to)
        };
        for second in [0.0, 1.0, 5.0] {
            let within = |from: f32, to: f32| made("blink", false, second + from, second + to);
            assert_eq!([within(0.05, 0.15), within(0.52, 0.55), within(0.55, 0.7), within(0.7, 0.9)], [false, false, true, false], "second {second}");
            assert_eq!([0.3, 0.55, 0.8].map(|at| made("blink", true, second + at - 0.01, second + at)), [false, false, true], "every tick, second {second}");
        }
        assert!(made("steady", false, 0.05 - STILL_TIME, 0.15 - STILL_TIME) && !made("steady", false, 0.55, 0.7));
        assert!(!made("missing", true, 0.0, 0.5) && !made("missing", true, 0.5, 1.0));
    }
}

#[cfg(test)]
mod ripple_particle_tests {
    use super::*;

    /// Ripples: an event becomes a particle (`ripple_add`'s formulas), the
    /// window stays active for 299 ticks after the add and not at 300, a
    /// frame without events or with no game time adds nothing, the update
    /// ages by 0.03 a frame and drifts only with the drift flag, and the
    /// ring wraps after 2,048. The controls: the inactive cases.
    #[test]
    fn ripples_age_drift_and_gate_interaction_like_the_engine() {
        let definition = RippleDefinition {
            flags: 1,
            radius: 0.5,
            amplitude: 0.1,
            spread: 0.2,
            speed_bias: 1.0,
            duration_max: 2.0,
            duration_min: 1.0,
            ..RippleDefinition::default()
        };
        let event = InteractionEvent { position: [1.0, 2.0, 3.0], object_velocity: [0.0, 0.0, -2.0], water_velocity: [1.0, 0.0, 0.0] };
        let mut half = |lo: f32, hi: f32| (lo + hi) * 0.5;
        let mut state = RippleState::default();
        assert!(!state.is_active(0), "no ripple yet");
        assert_eq!(state.add(100, 0.0, &[(definition, event)], &mut half), 0, "no game time, no add");
        assert_eq!(state.add(100, 1.0 / 30.0, &[], &mut half), 0);
        assert!(!state.is_active(100));
        assert_eq!(state.add(100, 1.0 / 30.0, &[(definition, event)], &mut half), 1);
        assert!(state.is_active(100) && state.is_active(399));
        assert!(!state.is_active(400), "300 ticks later the water is calm");
        let p = state.particles[0];
        // Mid-range randoms: no offset, life_random 0.5, phase π.
        assert_eq!(p.position, [1.0, 2.0]);
        assert!((p.life - 1.25).abs() < 1e-6 && p.duration == p.life);
        assert_eq!(p.flow, [0.03, 0.0]);
        assert!(p.flag_drift && !p.flag_foam);
        // shock = (−0.03, 0, −0.06) normalized; impact = √((0.06 + |shock|)·25)
        let shock = (0.03f32 * 0.03 + 0.06 * 0.06).sqrt();
        let impact = ((0.06 + shock) * 25.0f32).sqrt();
        assert!((p.height - (1.0 * impact).min(2.0)).abs() < 1e-5, "{} vs {}", p.height, impact);
        assert!((p.shock[0] + 0.03 / shock).abs() < 1e-5);
        assert!((p.spread - (impact * 0.2 * 0.033).clamp(0.0, 0.03)).abs() < 1e-6);
        state.update(1.0 / 30.30303);
        let q = state.particles[0];
        assert!((q.life - (1.25 - 0.03)).abs() < 1e-5, "{}", q.life);
        assert!((q.position[0] - 1.03).abs() < 1e-5, "drifted by the flow");
        let mut still = RippleParticle { flag_drift: false, ..p };
        still.update(1.0);
        assert_eq!(still.position, p.position, "no drift flag, no drift");
        assert_eq!(state.particles[1], RippleParticle::DEAD, "the rest stay dead");
        let dead_before = state.particles[1];
        state.update(1.0 / 30.0);
        assert_eq!(state.particles[1], dead_before, "a dead particle does not age");
        // 2,048 more wrap round to slot 1.
        let batch = vec![(definition, event); MAXIMUM_NEW_INTERACTION_EVENTS + 10];
        let mut added = 0;
        while added < MAXIMUM_RIPPLE_PARTICLES {
            added += state.add(200, 1.0 / 30.0, &batch, &mut half);
        }
        assert_eq!(added, MAXIMUM_RIPPLE_PARTICLES, "128 a frame");
        assert!(state.particles.iter().all(|p| p.life > 0.0), "the ring is full");
        assert_eq!(state.bytes().len(), MAXIMUM_RIPPLE_PARTICLES * RIPPLE_PARTICLE_BYTES);
        assert_eq!(&p.bytes()[16..20], &p.life.to_le_bytes(), "life at 0x10");
        assert_eq!(&p.bytes()[84..88], &1i32.to_le_bytes(), "flag_drift at 0x54");
    }
}
