//! Ripples on water: the ring of `render_water.cpp` (`ripple_check_new`,
//! `ripple_add`, `ripple_update`), of Halo 3 and later (`RippleRules`), fed
//! by the `render_water_ripple` (`rwrd`) parts of the effects that run.
//!
//! Halo 3's `event_generate_part` (halo3.dll 0x180154288, case `rwrd`; Ares
//! `effects.cpp:6428-6447`) makes nothing to draw: it tests a 0.01 sphere
//! 0.025 below the part's origin against the water volumes
//! (`water_physics_test_sphere`), takes the point straight up by the found
//! surface distance, and when a player's camera is within 40 units of it
//! (`active_user_close_to_point_not_deterministic`) adds an interaction
//! event with the part's ripple (`game_interation_event_add`). The parts are
//! made as any part is: once as their event enters its duration, and every
//! tick of it under `make every tick` (`event_generate_parts`).
//!
//! While no ripple lives, nothing is stepped, copied or drawn.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::{distance, length};
use blam_tags::{TagLoadError, TagStruct};

use crate::effects::effect_world::{PartKey, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::started::{PartAt, RunId};
use crate::effects::surroundings::{SurfaceTest, Surroundings};
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::game::game_rules::MCC_TICK_RATE;
use crate::math::random_math::Random;
use crate::objects::object_placement::{ObjectIndex, ObjectKinds};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `k_real_epsilon`.
const REAL_EPSILON: f32 = 0.0001;

/// `k_maximum_ripple_particle_count`.
pub const MAXIMUM_RIPPLE_PARTICLES: usize = 2048;
/// `k_maximum_new_interaction_event_number_for_one_frame`.
const MAXIMUM_NEW_INTERACTION_EVENTS: usize = 128;
/// `k_maximum_ripple_life_count`, game ticks.
const MAXIMUM_RIPPLE_LIFE_TICKS: i64 = 300;
/// Halo 4's: 10 seconds of its ticks (Sapien `0x140C41FA0`, `0x140C3FDF0`).
const HALO4_MAXIMUM_RIPPLE_LIFE_TICKS: i64 = 10 * MCC_TICK_RATE as i64;
/// `sizeof(s_ripple_particle)`, a row of [`RippleWorld::rows`].
pub const RIPPLE_PARTICLE_BYTES: usize = 116;
/// A row of Reach's: `s_ripple`, 32 words, `ripple_add`'s 128-byte step.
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
    /// must be for a part to add the ripple.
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

impl RuntimeTag for RippleDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl RippleDefinition {
    fn read(root: TagStruct<'_>) -> Self {
        let short = |name: &str| root.int(name) as i16;
        Self {
            flags: root.int("flags") as u32,
            radius: root.real("initial radius"),
            amplitude: root.real("initial amplitude"),
            spread: root.real("spread speed"),
            speed_bias: root.real("speed bias"),
            position_random_range: root.real("position random range"),
            interaction_distance: root.real("max visibility distance"),
            duration_max: root.real("duration max"),
            duration_min: root.real("duration min"),
            rise_period_ratio: root.real("rise period ratio"),
            rise_function: short("rise function"),
            descend_function: short("descend function"),
            phase_revolution_speed: root.real("phase revolution speed"),
            phase_repeat_along_radius: root.real("phase repeat along radius"),
            pattern_start: root.real("pattern start idx"),
            pattern_end: root.real("pattern end idx"),
            pattern_transition: short("pattern transition"),
            foam_out_radius: root.real("foam out radius"),
            foam_fade_distance: root.real("foam fade distance"),
            foam_duration: root.real("foam duration"),
            foam_fade_function: short("foam fade function"),
        }
    }

    /// How near a player's camera must be for a ripple part to add an
    /// event: Reach's `water_physics_get_water_ripple_interaction_max_distance`
    /// (360 `0x83014D28`) is the tag's distance when above 0, else 40;
    /// Halo 3's `event_generate_part` passes
    /// `k_water_ripple_interaction_distance_maximum` (40) and its tags have
    /// no distance, so the rule gives 40 there too.
    fn interaction_max_distance(&self) -> f32 {
        if self.interaction_distance > 0.0 { self.interaction_distance } else { 40.0 }
    }
}

/// Where Reach's ripple code differs from Halo 3's (Ares `render_water.cpp`),
/// read from the 360 build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum RippleRules {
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
    /// Halo 4 Sapien: events want `game_dt > 1e-5` (`0x140C40CE0`); the event
    /// adder (`0x140C40EC0`, Halo 2 Anniversary's `0x140C40280` the same) writes
    /// `20·trunc(|flow|²)` over the flow z when `|flow|² > 1e-4`; `ripple_add`
    /// (`0x140C42A80`) moves the ring once and writes Halo 3's 116 bytes; a
    /// particle ages while `life > 0` (kit `d3d11_ripple_update.fx`); a ripple
    /// is active for 10 seconds (`0x140C41FA0`). That window is taken as Halo 2
    /// Anniversary's too [inferred: its own was not found].
    Halo4,
}

impl RippleRules {
    fn of(game: GameId) -> Self {
        match game {
            GameId::HaloReach => Self::Reach,
            GameId::Halo4 | GameId::Halo2Amp => Self::Halo4,
            GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => Self::Halo3,
        }
    }

    /// What a particle's life has to be above to go on.
    fn floor(self) -> f32 {
        match self {
            Self::Halo3 | Self::Halo4 => 0.0,
            Self::Reach => -0.1,
        }
    }

    /// How many game ticks a ripple keeps the water active.
    fn active_ticks(self) -> i64 {
        match self {
            Self::Halo3 | Self::Reach => MAXIMUM_RIPPLE_LIFE_TICKS,
            Self::Halo4 => HALO4_MAXIMUM_RIPPLE_LIFE_TICKS,
        }
    }

    /// How far before a moment the ring is run from when it starts over: the
    /// activity window, past which nothing earlier shows.
    fn pre_roll(self) -> f32 {
        self.active_ticks() as f32 / MCC_TICK_RATE
    }

    /// `game_interation_event_add`'s event for a part's surface point and
    /// flows.
    fn interaction_event(self, position: [f32; 3], object_velocity: [f32; 3], water_velocity: [f32; 3]) -> InteractionEvent {
        let mut water_velocity = water_velocity;
        let squared: f32 = water_velocity.iter().map(|v| v * v).sum();
        if squared > 0.0001 {
            match self {
                Self::Halo3 => {}
                Self::Reach => water_velocity[2] = 20.0 * squared,
                Self::Halo4 => water_velocity[2] = 20.0 * squared.trunc(),
            }
        }
        InteractionEvent { position, object_velocity, water_velocity, owner: None }
    }
}

/// `s_new_interaction_event`, as `game_interation_event_add` takes it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct InteractionEvent {
    position: [f32; 3],
    object_velocity: [f32; 3],
    water_velocity: [f32; 3],
    /// Not the game's: the object of the effect that made it, so a view that
    /// hides its type leaves its ripple out ([`RippleWorld::rows_shown`]).
    owner: Option<ObjectIndex>,
}

/// `s_ripple_particle` (116 bytes, in the structured buffer the GPU passes
/// read).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct RippleParticle {
    position: [f32; 2],
    flow: [f32; 2],
    life: f32,
    duration: f32,
    rise_period: f32,
    height: f32,
    shock: [f32; 2],
    size: f32,
    spread: f32,
    pendulum_phase: f32,
    pendulum_phase_revolution: f32,
    pendulum_phase_repeat: f32,
    pattern_start_index: f32,
    pattern_end_index: f32,
    foam_out_radius: f32,
    foam_fade_distance: f32,
    foam_life: f32,
    foam_duration: f32,
    flag_drift: bool,
    flag_pendulum: bool,
    flag_foam: bool,
    flag_foam_unit: bool,
    func_rise: i32,
    func_descend: i32,
    func_pattern: i32,
    func_foam: i32,
    /// [`InteractionEvent::owner`]; not in the buffer.
    owner: Option<ObjectIndex>,
}

impl RippleParticle {
    /// `initialize`'s empty slot: `life = −1`.
    const DEAD: RippleParticle = RippleParticle {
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
        owner: None,
    };

    /// `ripple_add`'s particle for `event` (Ares `render_water.cpp:715-781`).
    /// `random(lo, hi)` stands for `_real_random_range`, called for the
    /// position's x and y, the life, then the pendulum phase.
    fn new(definition: &RippleDefinition, event: &InteractionEvent, random: &mut dyn FnMut(f32, f32) -> f32) -> Self {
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
            owner: event.owner,
        }
    }

    /// `ripple_update_main` (`water_ripple_hlsl`) for one step of `ratio`
    /// frames, for a particle that ages while `life > floor`
    /// ([`RippleRules::floor`]).
    fn update(&mut self, ratio: f32, floor: f32) {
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
    fn reach_bytes(&self) -> [u8; REACH_RIPPLE_PARTICLE_BYTES] {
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
    fn bytes(&self) -> [u8; RIPPLE_PARTICLE_BYTES] {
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
/// added (`g_last_ripple_add_time`). Its slots are there from the first ripple
/// on.
#[derive(Debug, Clone, Default)]
struct RippleRing {
    particles: Vec<RippleParticle>,
    /// Live slots in ring order, including Reach's negative-life tail.
    live: Vec<usize>,
    /// `g_ripple_particle_count`: where the next particle goes.
    cursor: usize,
    /// Game ticks.
    last_add: Option<i64>,
    rules: RippleRules,
}

impl RippleRing {
    /// An empty ring run by `rules`'s code. Reach's ring starts as Halo 3's,
    /// every particle dead (`life = −1`) [inferred: Reach's `initialize` is
    /// not read; a zeroed ring would draw nothing either, its sizes 0].
    fn new(rules: RippleRules) -> Self {
        Self { rules, ..Self::default() }
    }

    /// One frame's events at game tick `tick` (`ripple_check_new` then
    /// `ripple_add`): nothing when `game_dt` is under 1e-5; at most 128
    /// events; each becomes a particle written round the ring; any event
    /// stamps the add time. Returns the particles added.
    fn add(&mut self, tick: i64, game_dt: f32, events: &[(RippleDefinition, InteractionEvent)], random: &mut dyn FnMut(f32, f32) -> f32) -> usize {
        let reach = self.rules == RippleRules::Reach;
        if game_dt < 0.00001 || (self.rules != RippleRules::Halo3 && game_dt <= 0.00001) {
            return 0;
        }
        let events = &events[..events.len().min(MAXIMUM_NEW_INTERACTION_EVENTS)];
        if events.is_empty() {
            return 0;
        }
        self.particles.resize(MAXIMUM_RIPPLE_PARTICLES, RippleParticle::DEAD);
        self.last_add = Some(tick);
        // Reach: the count moves past the batch before the export writes
        // it, and again after ([`RippleRules::Reach`]).
        if reach {
            self.cursor = (self.cursor + events.len()) % MAXIMUM_RIPPLE_PARTICLES;
        }
        let floor = self.rules.floor();
        for (definition, event) in events {
            let particle = RippleParticle::new(definition, event, random);
            match (self.live.binary_search(&self.cursor), particle.life > floor) {
                (Ok(at), false) => { self.live.remove(at); }
                (Err(at), true) => self.live.insert(at, self.cursor),
                (Ok(_), true) | (Err(_), false) => {}
            }
            self.particles[self.cursor] = particle;
            self.cursor = (self.cursor + 1) % MAXIMUM_RIPPLE_PARTICLES;
        }
        events.len()
    }

    /// `ripple_update`: every particle one step of `game_dt · 30.30303`
    /// frames, skipped under 1e-5.
    fn update(&mut self, game_dt: f32) -> bool {
        if game_dt < 0.00001 || self.live.is_empty() {
            return false;
        }
        let ratio = game_dt * 30.30303;
        let floor = self.rules.floor();
        let particles = &mut self.particles;
        self.live.retain(|&slot| {
            let particle = &mut particles[slot];
            particle.update(ratio, floor);
            particle.life > floor
        });
        true
    }

    /// `is_active_ripple_exist` at game tick `tick`: a ripple added within
    /// the last 300 ticks, or 600 in Halo 4.
    fn is_active(&self, tick: i64) -> bool {
        match self.rules {
            RippleRules::Halo3 => self.last_add.is_some_and(|last| tick - last < self.rules.active_ticks()),
            RippleRules::Reach | RippleRules::Halo4 => self.last_add.is_some_and(|last| tick - last <= self.rules.active_ticks()),
        }
    }

    /// Those that live, in ring order.
    fn live(&self) -> impl Iterator<Item = &RippleParticle> {
        self.live.iter().map(|&slot| &self.particles[slot])
    }

    /// The live ones as the structured buffer holds them: Halo 3's
    /// `s_ripple_particle`s, or Reach's padded `s_ripple`s.
    fn rows(&self) -> Arc<[u8]> {
        self.rows_where(|_| true)
    }

    /// [`Self::rows`] of the live ones `keep` keeps.
    fn rows_where(&self, keep: impl Fn(&RippleParticle) -> bool) -> Arc<[u8]> {
        let live = self.live().filter(|particle| keep(particle));
        match self.rules {
            RippleRules::Halo3 | RippleRules::Halo4 => live.flat_map(RippleParticle::bytes).collect(),
            RippleRules::Reach => live.flat_map(RippleParticle::reach_bytes).collect(),
        }
    }
}

/// `k_water_surface_epsilon` (halo3.dll 0x180846A30): how far below the
/// part the sphere is tested.
const WATER_SURFACE_EPSILON: f32 = 0.025;
/// `k_water_physics_epsilon` (0x1808469DC): the tested sphere's radius.
const WATER_PHYSICS_EPSILON: f32 = 0.01;
/// How far up `water_physics_test_sphere` looks for the surface.
const SURFACE_SEARCH: f32 = 2.0;
/// The ring's draws: `local_random`'s in the game, fixed so a preview repeats.
const RIPPLE_SEED: Random = Random(0x5249_5050);
/// Two passes of an event never begin closer to each other than this, in
/// seconds.
const SAME_PASS: f64 = 1e-4;

/// Where a ripple part at `origin` puts its ripple, straight up on the
/// surface, and how the water flows there: none when it is in no water.
fn on_water(origin: [f32; 3], around: &dyn Surroundings) -> Option<([f32; 3], [f32; 3])> {
    let [x, y, z] = [origin[0], origin[1], origin[2] - WATER_SURFACE_EPSILON];
    let lowest = [x, y, z - WATER_PHYSICS_EPSILON];
    if !around.underwater(lowest) {
        return None;
    }
    let water = SurfaceTest { structure: false, media: true, objects: ObjectKinds::NONE, layer: None, ignore: None, two_sided: false };
    let surface = around.first_hit([x, y, z + SURFACE_SEARCH], [0.0, 0.0, -SURFACE_SEARCH], &water);
    Some((surface.map_or([x, y, z], |hit| hit.point), around.current(lowest)))
}

/// What is kept for a ripple part while its effect is there.
#[derive(Debug, Clone, Copy)]
struct RippleSource {
    /// Whether its object was drawn at the last step.
    shown: bool,
    /// When the pass of its event began that it was made in last.
    made: Option<f64>,
    last_tick: Option<i64>,
}

impl RippleSource {
    fn emit(&mut self, tick: i64, begun: f64, since: f64, dt: f32, continuous: bool) -> bool {
        if continuous {
            if self.last_tick == Some(tick) {
                return false;
            }
        } else if since >= f64::from(dt) + SAME_PASS || self.made.is_some_and(|made| (begun - made).abs() < SAME_PASS) {
            return false;
        }
        self.last_tick = Some(tick);
        self.made = Some(begun);
        true
    }
}

/// The ripples of a world: the ring, and the parts of running effects that
/// feed it. Only the later games have such parts; Halo CE's and Halo 2's
/// ripples are their waters' own.
pub struct RippleWorld {
    sources: BTreeMap<PartKey, RippleSource>,
    ring: RippleRing,
    random: Random,
    clock: SimClock,
    /// `game_time_get()` at the last step.
    tick: i64,
    rows: Arc<[u8]>,
    revision: u64,
}

impl Default for RippleWorld {
    fn default() -> Self {
        Self {
            sources: BTreeMap::new(),
            ring: RippleRing::default(),
            random: RIPPLE_SEED,
            clock: SimClock::default(),
            tick: 0,
            rows: Arc::default(),
            revision: 0,
        }
    }
}

impl RippleWorld {
    pub(crate) fn new(game: GameId) -> Self {
        Self { ring: RippleRing::new(RippleRules::of(game)), ..Self::default() }
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let Self { sources, ring, random, clock, tick, rows, revision } = self;
        sources.retain(|key, _| cx.started.get(RunId(key.run)).is_some());
        let mut parts: Vec<(PartAt<'_>, &RippleDefinition)> = Vec::new();
        for at in cx.started.parts() {
            let EffectPartKind::Ripple(ripple) = &at.part.kind else { continue };
            let shown = at.place.marker().is_none_or(|marker| cx.states.row(marker.object).shown);
            let source = sources.entry(at.key).or_insert(RippleSource { shown, made: None, last_tick: None });
            // The ripples of an object that is hidden or shown go or come at
            // once, also while the clock stands: the ring runs anew.
            if std::mem::replace(&mut source.shown, shown) != shown {
                *clock = SimClock::default();
            }
            if shown {
                parts.push((at, ripple.as_ref()));
            }
        }
        let anew = Cell::new(false);
        let pre_roll = ring.rules.pre_roll();
        let mut changed = false;
        clock.advance(cx.moment.time, 0, &StepPolicy::PerFrame, pre_roll, &mut || anew.set(true), &mut |now, dt| {
            if anew.take() {
                *ring = RippleRing::new(ring.rules);
                *random = RIPPLE_SEED;
                for source in sources.values_mut() {
                    source.made = None;
                    source.last_tick = None;
                }
                changed = true;
            }
            *tick = (now * f64::from(MCC_TICK_RATE)).floor() as i64;
            let mut events = Vec::new();
            for (at, ripple) in &parts {
                if at.run.ended.is_some_and(|ended| ended < now) {
                    continue;
                }
                let (Some(since), Some(source)) = (at.since_begun(now), sources.get_mut(&at.key)) else { continue };
                let begun = now - since;
                if !source.emit(*tick, begun, since, dt, at.makes_every_tick(now)) {
                    continue;
                }
                let frame = at.left.unwrap_or_else(|| cx.started.frame(at.run, &at.place, cx.states));
                let Some((surface, flow)) = on_water([frame[9], frame[10], frame[11]], cx.around) else { continue };
                // `active_user_close_to_point_not_deterministic`; Reach's
                // (Sapien 0x1405CB1E0: 0x14065D780, 0x14055DDE0) is the same,
                // from the water's surface and without the view's scale.
                let reach = ripple.interaction_max_distance();
                if cx.moment.eyes.iter().any(|eye| distance(eye.position, surface) < reach) {
                    let owner = at.place.marker().map(|marker| marker.object);
                    events.push((**ripple, InteractionEvent { owner, ..ring.rules.interaction_event(surface, [0.0; 3], flow) }));
                }
            }
            // `ripple_check_new` stamps the add, then while a ripple is active
            // `ripple_add` and `ripple_update` run with the frame's time.
            changed |= ring.add(*tick, dt, &events, &mut |low, high| random.range(low, high)) != 0;
            if ring.is_active(*tick) {
                changed |= ring.update(dt);
            }
        });
        let active = ring.is_active(*tick) && !ring.live.is_empty();
        if (active && !changed) || (!active && rows.is_empty()) {
            return;
        }
        *rows = if active { ring.rows() } else { Arc::default() };
        *revision += 1;
    }

    /// `is_active_ripple_exist`: whether the water has ripples to show. While
    /// it has none, neither ripple stage draws.
    pub fn is_active(&self) -> bool {
        !self.rows.is_empty()
    }

    /// The ripples that live, [`RIPPLE_PARTICLE_BYTES`] each, or
    /// [`REACH_RIPPLE_PARTICLE_BYTES`] in Reach.
    pub fn rows(&self) -> Arc<[u8]> {
        Arc::clone(&self.rows)
    }

    /// [`Self::rows`] without the ripples of the objects `shown` refuses, for
    /// a view that hides their types; `None` when it refuses none of the live
    /// ones' (then [`Self::rows`] stands).
    pub fn rows_shown(&self, shown: impl Fn(ObjectIndex) -> bool) -> Option<Arc<[u8]>> {
        if self.rows.is_empty() {
            return None;
        }
        let hidden = |particle: &RippleParticle| particle.owner.is_some_and(|owner| !shown(owner));
        if !self.ring.live().any(hidden) {
            return None;
        }
        Some(self.ring.rows_where(|particle| !hidden(particle)))
    }

    /// Goes up whenever [`Self::rows`] changes.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether the water changes by them. That another may come is
    /// `StartedEffects::moves`'.
    pub fn moves(&self) -> bool {
        self.is_active()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::surroundings::{GridSurroundings, SurfaceHit, SurroundingLight, WindUse};
    use crate::objects::light_locations::{LightListing, LightSearch};
    use crate::physics::point_physics::Medium;
    use crate::structures::structure_bsp_constants::ClusterReference;

    #[test]
    fn continuous_ripples_follow_game_ticks_and_ordinary_ones_follow_onsets() {
        let mut source = RippleSource { shown: true, made: None, last_tick: None };
        let dt = 1.0 / 60.0;
        assert!(source.emit(0, 0.0, 0.0, dt, true));
        assert!(!source.emit(0, 0.0, 0.008, dt, true));
        assert!(source.emit(1, 0.0, 0.017, dt, true));
        assert!(!source.emit(2, 0.0, 0.034, dt, false));
        assert!(source.emit(3, 0.05, 0.0, dt, false));
        assert!(!source.emit(4, 0.05, 0.016, dt, false));
    }

    /// Water below z = 0 that flows along x, and nothing else.
    #[derive(Debug)]
    struct Pool;

    impl Surroundings for Pool {
        fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
            let met = GridSurroundings { floor: 0.0 }.first_hit(from, step, &SurfaceTest { structure: test.media, ..*test })?;
            (from[2] > 0.0).then_some(met)
        }

        fn medium(&self, at: [f32; 3]) -> Medium {
            if at[2] < 0.0 { Medium::Water } else { Medium::Air }
        }

        fn current(&self, at: [f32; 3]) -> [f32; 3] {
            if self.underwater(at) { [1.0, 0.0, 0.0] } else { [0.0; 3] }
        }

        fn wind(&self, _: [f32; 3], _: f64, _: WindUse) -> [f32; 3] {
            [0.0; 3]
        }

        fn cluster(&self, _: [f32; 3]) -> Option<ClusterReference> {
            None
        }

        fn light(&self, at: [f32; 3]) -> SurroundingLight {
            GridSurroundings::default().light(at)
        }

        fn sheltered(&self, _: [f32; 3], _: f32) -> bool {
            false
        }

        fn light_listing(&self, _: &LightSearch) -> Option<LightListing> {
            None
        }
    }

    /// `event_generate_part`'s `rwrd` test: a part at the surface (as the
    /// splash's null marker sits) finds the water 0.025 below and lands on
    /// the surface, with the water's flow; a part above the water by more than
    /// the sphere finds none, and one 1 unit under it still lands on the
    /// surface. In a preview there is no water.
    #[test]
    fn a_ripple_part_lands_on_the_water_surface_as_the_game_tests_it() {
        let at = |z: f32| on_water([1.0, 2.0, z], &Pool);
        let lands = |z: f32| at(z).is_some_and(|([x, y, z], flow)| [x, y] == [1.0, 2.0] && z.abs() < 1e-5 && flow == [1.0, 0.0, 0.0]);
        assert!(lands(0.0) && lands(-1.0));
        assert_eq!(at(0.1), None);
        assert_eq!(on_water([1.0, 2.0, -1.0], &GridSurroundings::default()), None);
    }

    fn half(low: f32, high: f32) -> f32 {
        (low + high) * 0.5
    }

    /// Ripples: an event becomes a particle (`ripple_add`'s formulas), the
    /// window stays active for 299 ticks after the add and not at 300, a
    /// frame without events or with no game time adds nothing, the update
    /// ages by 0.03 a frame and drifts only with the drift flag, and the
    /// ring wraps after 2,048. Only those that live make a row.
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
        let event = InteractionEvent { position: [1.0, 2.0, 3.0], object_velocity: [0.0, 0.0, -2.0], water_velocity: [1.0, 0.0, 0.0], owner: None };
        let one = [(definition, event)];
        let mut ring = RippleRing::default();
        assert!(!ring.is_active(0), "no ripple yet");
        assert_eq!(ring.add(100, 0.0, &one, &mut half), 0, "no game time, no add");
        assert_eq!(ring.add(100, 1.0 / 30.0, &[], &mut half), 0);
        assert!(!ring.is_active(100) && ring.rows().is_empty());
        assert_eq!(ring.add(100, 1.0 / 30.0, &one, &mut half), 1);
        assert!(ring.is_active(100) && ring.is_active(399));
        assert!(!ring.is_active(400), "300 ticks later the water is calm");
        assert_eq!(ring.rows().len(), RIPPLE_PARTICLE_BYTES);
        let p = ring.particles[0];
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
        ring.update(1.0 / 30.30303);
        let q = ring.particles[0];
        assert!((q.life - (1.25 - 0.03)).abs() < 1e-5, "{}", q.life);
        assert!((q.position[0] - 1.03).abs() < 1e-5, "drifted by the flow");
        let mut still = RippleParticle { flag_drift: false, ..p };
        still.update(1.0, 0.0);
        assert_eq!(still.position, p.position, "no drift flag, no drift");
        assert_eq!(ring.particles[1], RippleParticle::DEAD, "the rest stay dead");
        // 2,048 more wrap round to slot 1.
        let batch = vec![(definition, event); MAXIMUM_NEW_INTERACTION_EVENTS + 10];
        let mut added = 0;
        while added < MAXIMUM_RIPPLE_PARTICLES {
            added += ring.add(200, 1.0 / 30.0, &batch, &mut half);
        }
        assert_eq!(added, MAXIMUM_RIPPLE_PARTICLES, "128 a frame");
        assert_eq!(ring.rows().len(), MAXIMUM_RIPPLE_PARTICLES * RIPPLE_PARTICLE_BYTES, "the ring is full");
        assert_eq!(&p.bytes()[16..20], &p.life.to_le_bytes(), "life at 0x10");
        assert_eq!(&p.bytes()[84..88], &1i32.to_le_bytes(), "flag_drift at 0x54");
    }

    /// `game_interation_event_add` (`0x8277E068`): Reach writes `20·|flow|²`
    /// over the flow's z when `|flow|² > 1e-4`; a still pool's event keeps
    /// its z; Halo 3's never changes it.
    #[test]
    fn reachs_event_writes_the_flows_square_over_its_z() {
        let flow = [0.416_025_13, 0.277_350_1, 0.0];
        let reach = RippleRules::Reach.interaction_event([1.0, 2.0, 3.0], [0.0; 3], flow);
        let squared = flow[0] * flow[0] + flow[1] * flow[1];
        assert_eq!(reach.water_velocity[..2], flow[..2]);
        assert!((reach.water_velocity[2] - 20.0 * squared).abs() < 1e-6, "{:?}", reach.water_velocity);
        let still = RippleRules::Reach.interaction_event([0.0; 3], [0.0; 3], [0.005, 0.0, 0.0]);
        assert_eq!(still.water_velocity, [0.005, 0.0, 0.0], "2.5e-5 is under the threshold");
        let halo3 = RippleRules::Halo3.interaction_event([1.0, 2.0, 3.0], [0.0; 3], flow);
        assert_eq!(halo3, InteractionEvent { position: [1.0, 2.0, 3.0], object_velocity: [0.0; 3], water_velocity: flow, owner: None });
    }

    /// Reach's ring (`ripple_add` `0x8277F260`, `is_active_ripple_exist`
    /// `0x8277F1E8`, `ripple_update_main`): a batch of 3 lands 3 slots on
    /// and the next batch 6 further (the count moves twice a batch); a
    /// ripple is active 300 ticks on; a particle at life −0.05 still ages and
    /// has a row. Halo 3's ring writes slots 0..3 and 3.., is calm at 300, and
    /// leaves that particle alone.
    #[test]
    fn reachs_ring_advances_twice_and_ages_past_zero() {
        let definition = RippleDefinition { radius: 0.15, duration_min: 2.5, duration_max: 3.0, ..RippleDefinition::default() };
        let event = InteractionEvent { position: [5.0, 6.0, 0.0], ..InteractionEvent::default() };
        let batch = vec![(definition, event); 3];
        let alive = |ring: &RippleRing| -> Vec<usize> { ring.particles.iter().enumerate().filter(|(_, p)| p.life > 0.0).map(|(i, _)| i).collect() };
        let mut reach = RippleRing::new(RippleRules::Reach);
        assert_eq!(reach.add(10, 1.0 / 30.0, &batch, &mut half), 3);
        assert_eq!(alive(&reach), [3, 4, 5]);
        reach.add(11, 1.0 / 30.0, &batch, &mut half);
        assert_eq!(alive(&reach), [3, 4, 5, 9, 10, 11]);
        assert!(reach.is_active(11 + MAXIMUM_RIPPLE_LIFE_TICKS) && !reach.is_active(12 + MAXIMUM_RIPPLE_LIFE_TICKS));
        let mut halo3 = RippleRing::default();
        halo3.add(10, 1.0 / 30.0, &batch, &mut half);
        halo3.add(11, 1.0 / 30.0, &batch, &mut half);
        assert_eq!(alive(&halo3), [0, 1, 2, 3, 4, 5]);
        assert!(!halo3.is_active(11 + MAXIMUM_RIPPLE_LIFE_TICKS));
        reach.particles[3].life = -0.05;
        halo3.particles[0].life = 0.01;
        halo3.update(1.0 / 30.30303);
        assert_eq!((reach.rows().len(), halo3.rows().len()), (6 * REACH_RIPPLE_PARTICLE_BYTES, 5 * RIPPLE_PARTICLE_BYTES));
        let expired = halo3.particles[0].life;
        reach.update(1.0 / 30.30303);
        halo3.update(1.0 / 30.30303);
        assert!((reach.particles[3].life - (-0.08)).abs() < 1e-5, "{}", reach.particles[3].life);
        assert_eq!(halo3.particles[0].life, expired);
        // A step of no game time adds nothing (`game_dt > 1e-5`; Halo 3 `≥`).
        assert_eq!(reach.add(12, 0.00001, &batch, &mut half), 0);
        assert_eq!(halo3.add(12, 0.00001, &batch, &mut half), 3);
    }

    /// Halo 4's ring (Sapien `0x140C42A80`, `0x140C41FA0`): a batch lands where
    /// the ring stands, in Halo 3's rows, and is active for 600 ticks, where
    /// Halo 3's is calm at 300. A flow's square loses its fraction.
    #[test]
    fn halo_4s_ripples_are_active_for_ten_seconds() {
        let definition = RippleDefinition { radius: 0.15, duration_min: 9.0, duration_max: 9.0, ..RippleDefinition::default() };
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let mut ring = RippleRing::new(RippleRules::of(game));
            assert_eq!(ring.add(10, 0.00001, &[(definition, InteractionEvent::default())], &mut half), 0);
            ring.add(10, 1.0 / 60.0, &[(definition, InteractionEvent::default())], &mut half);
            assert!(ring.particles[0].life > 0.0 && ring.is_active(610) && !ring.is_active(611), "{game}");
            assert_eq!(ring.rows().len(), RIPPLE_PARTICLE_BYTES);
            assert_eq!(ring.rules.pre_roll(), 10.0);
            let z = |x| ring.rules.interaction_event([0.0; 3], [0.0; 3], [x, 0.0, 0.0]).water_velocity[2];
            assert_eq!([0.5, 1.5].map(z), [0.0, 40.0]);
        }
    }

    /// A view that hides an object's type leaves the ripples its effects
    /// made out of the rows it draws, and keeps the others; hiding none
    /// leaves the shared rows. Control: the ring itself keeps them all.
    #[test]
    fn a_hidden_objects_ripples_leave_the_rows_of_that_view() {
        let definition = RippleDefinition { duration_min: 2.0, duration_max: 2.0, ..RippleDefinition::default() };
        let of = |owner| (definition, InteractionEvent { owner, ..InteractionEvent::default() });
        let mut world = RippleWorld::default();
        world.ring.add(0, 1.0 / 30.0, &[of(Some(ObjectIndex(1))), of(Some(ObjectIndex(2))), of(None)], &mut half);
        world.rows = world.ring.rows();
        assert_eq!(world.rows().len(), 3 * RIPPLE_PARTICLE_BYTES);
        assert_eq!(world.rows_shown(|_| true), None, "nothing hidden: the shared rows");
        let without = world.rows_shown(|object| object != ObjectIndex(1)).expect("one hidden");
        assert_eq!(without.len(), 2 * RIPPLE_PARTICLE_BYTES);
        assert_eq!(&without[..], &world.rows()[RIPPLE_PARTICLE_BYTES..], "the others as they were");
        assert_eq!(world.rows_shown(|_| false).map(|rows| rows.len()), Some(RIPPLE_PARTICLE_BYTES), "one made by no object stays");
    }

    #[test]
    fn an_empty_ring_stays_idle_inside_the_activity_window() {
        let mut ring = RippleRing::default();
        let brief = RippleDefinition { duration_min: 0.01, duration_max: 0.01, ..RippleDefinition::default() };
        let events = [(brief, InteractionEvent::default())];
        assert_eq!(ring.add(0, 1.0 / 30.0, &events, &mut half), 1);
        assert_eq!(ring.rows().len(), RIPPLE_PARTICLE_BYTES);
        assert!(ring.update(1.0 / 30.0));
        assert!(ring.is_active(1));
        assert!(ring.rows().is_empty());
        assert!(!ring.update(1.0 / 30.0));
        assert_eq!(ring.add(2, 1.0 / 30.0, &events, &mut half), 1);
        assert_eq!(ring.rows().len(), RIPPLE_PARTICLE_BYTES);
    }

    /// `s_ripple` (kit `water\ripple.hlsl`) as `ripple_add` writes it:
    /// pattern start at word 16, foam at 20..23, flags at 24 (a word each),
    /// functions at 28; words 15, 18 and 19 the pads (0). Halo 3's layout puts
    /// the pattern at word 15 and the drift flag at 21.
    #[test]
    fn reachs_particle_keeps_the_ripple_struct_pads() {
        let particle = RippleParticle {
            life: 2.0,
            pendulum_phase_repeat: 7.0,
            pattern_start_index: 1.5,
            pattern_end_index: 2.5,
            foam_out_radius: 0.3,
            foam_duration: 0.65,
            flag_drift: true,
            flag_foam_unit: true,
            func_rise: 2,
            func_foam: 3,
            ..RippleParticle::DEAD
        };
        fn word(bytes: &[u8], at: usize) -> [u8; 4] {
            std::array::from_fn(|byte| bytes[4 * at + byte])
        }
        let bytes = particle.reach_bytes();
        let f = |at: usize| f32::from_le_bytes(word(&bytes, at));
        let i = |at: usize| i32::from_le_bytes(word(&bytes, at));
        assert_eq!((f(4), f(14), f(16), f(17), f(20), f(23)), (2.0, 7.0, 1.5, 2.5, 0.3, 0.65));
        assert_eq!((f(15), f(18), f(19)), (0.0, 0.0, 0.0), "the pads");
        assert_eq!((i(24), i(25), i(27), i(28), i(31)), (1, 0, 1, 2, 3));
        let halo3 = particle.bytes();
        assert_eq!(f32::from_le_bytes(word(&halo3, 15)), 1.5);
        assert_eq!(i32::from_le_bytes(word(&halo3, 21)), 1);
    }

    /// The ripple's own distance (`water_physics_get_water_ripple_interaction_max_distance`):
    /// above 0 it is taken, else 40.
    #[test]
    fn the_interaction_distance_is_the_tags_or_forty() {
        assert_eq!(RippleDefinition { interaction_distance: 12.0, ..RippleDefinition::default() }.interaction_max_distance(), 12.0);
        assert_eq!(RippleDefinition::default().interaction_max_distance(), 40.0);
    }
}
