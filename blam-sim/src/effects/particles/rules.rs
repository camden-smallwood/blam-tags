//! What each game's particles do differently, and what a game works out from a
//! particle tag when it loads it: rest, fades, controllers, kinds of update.

use crate::effects::particles::look::Billboard;
use crate::effects::particles::property::{LodScaling, ParticleProperty};
use crate::tag_files::Tags;
use blam_tags::TagStruct;
use blam_tags::math::real_math::dot;

/// `s_sprite_frame_list`'s room.
pub const MOST_FRAMES: usize = blam_tags::bitmap::GPU_PARTICLE_MOST_FRAMES;

/// Seeds of a particle that properties read.
pub const SEEDS: usize = 8;

/// Seeds of a system that properties read.
pub const SYSTEM_SEEDS: usize = 4;

/// What the games' postprocesses take as nothing.
pub const POSTPROCESS_EPSILON: f32 = 0.0001;

/// What each game's particles do differently. Each rule holds for the games
/// named on it.
#[derive(Debug, Clone, Copy)]
pub struct ParticleRules {
    /// Halo 2: a system, its emitters and its particle are laid out in fields
    /// of their own, and its LOD, its culling and its movements are Halo 2's.
    pub halo2_layout: bool,
    /// Halo 4, Halo 2 Anniversary: drawn through the particle's own `actual
    /// material`; its `actual shader` is the deprecated render method's remains.
    pub actual_material: bool,
    /// Halo 4, Halo 2 Anniversary: an emitter's own terms past Reach's
    /// ([`EmitterTerms`](crate::effects::particles::emitter_terms_halo4::EmitterTerms)),
    /// and the `global force` movement.
    pub emitter_terms: bool,
    /// Reach: a sprite system's options read their parameters through the
    /// resolver, with Reach's depth fade, warp, palette shift and plasma.
    pub later_render_method: bool,
    /// Reach on: `c_particle_definition::postprocess` (tool 0x140DD6FA0) and
    /// `effect_postprocess` (0x140DD5070) seed the properties, controllers
    /// first.
    pub postprocess_seeds: bool,
    /// ODST on: `uses cheap shader` draws `particle_render_fast.hlsl` (ODST
    /// 0x1408BE9E2, where Halo 3's twin always passes 0).
    pub cheap_shader: bool,
    /// Reach on: the look's own game time and lighting (stored as
    /// `ParticleLook::later_look`), and a near fade over at least a hair.
    pub later_look: bool,
    /// Reach on: a particle's acceleration goes straight from one end to the
    /// other, on the card (Reach's `map_to_vector3d_range` has its turn
    /// commented out; Halo 4's `ParticleMapToVector3dLerp`) and on the processor
    /// (Reach 0x140966970, Halo 4 0x140A5DD40). Halo 3's and ODST's turns.
    pub card_lerps: bool,
    /// Reach on: `volume emitter particle velocities are random`.
    pub random_volume_velocities: bool,
    /// Reach on: the emitter's `axis scale`.
    pub scales_axes: bool,
    /// Reach on: the `jetwash` emission shape
    /// ([`jetwash`](crate::effects::particles::jetwash)).
    pub jetwash: bool,
    /// ODST and Reach (the 360's 0x82EE3C98): `initialize_particle` nudges a
    /// still particle to a speed only where it faces its velocity; Halo 3
    /// nudges every one.
    pub only_facing_still_particles_move: bool,
    /// Halo 4: a cheap particle library binds its per-type turbulence, rows,
    /// sizes and exposure.
    pub cheap_turbulence_types: bool,
    /// Halo 4: a cheap particle's type is kept less 128 in its signed byte, so
    /// it reaches all 256 of the type texture (`postprocess`, the 360's
    /// 0x831EA4E0, takes 128 off the first spawn step; H4EK
    /// `cheap_particle_core.fxh` adds it back). Reach keeps the type as is.
    pub cheap_type_offset: i32,
    /// Whether a cheap emitter's event must have a duration past 0 to submit it
    /// (Reach's `effects_submit_cheap_attachments`). Halo 4's
    /// `EffectsSubmitCheapAttachment` `cpem` case (MCC 0x14036B960) asks nothing
    /// of the event's duration, unlike its `gldf` and `ligh` cases.
    pub cheap_needs_event_duration: bool,
    /// Reach: a spawn that runs past the end of the ring of cheap particles
    /// leaves out the first slots, as many as it had taken before the end (its
    /// rows go on counting, Sapien 0x1405BBAD0). Halo 4 (0x1406A7AF0) does not.
    pub cheap_ring_skips: bool,
    /// Halo 3: parameter 5 casts against structure and instances directly
    /// from the particle's stored coordinates (Sapien 0x1405C3B50).
    pub swarm_avoidance_structure: bool,
    /// Halo 4 and H2A: parameter 5 casts on Havok layer 27
    /// (`physical_projectile`, Halo 4 Sapien 0x1406DDF80).
    pub swarm_avoidance_layer: Option<u8>,
    /// Halo 3 on: a system's seeds come from one stream of its own, seeded from
    /// its effect's in the order of the block (`SystemSeeding::Stream`; Halo 4
    /// 0x140656380, 0x1409B9490).
    pub system_streams: bool,
    /// Halo 3 on: what else makes a system's particles die when it is orphaned,
    /// besides its own `particles die when effect ends`. Its `particles freeze
    /// when offscreen`: `c_particle_system::create` (halo3.dll 0x180222434; ODST
    /// atlas_tag_test 0x1406D6120; Reach, the 360's 0x82ECE4D0) sets the
    /// die-when-orphaned bit for either flag (`& 0x1001`, Halo 4 `& 0x2001`).
    /// Its event's `particles die when effect ends`:
    /// `event_create_particle_systems` (Reach, the 360's 0x82EB1AF0; Halo 4
    /// 0x140656743; Halo 2 Anniversary 0x1409B7A70).
    pub orphan_flags: bool,
    /// Reach on: an emitter's particles are drawn newest first
    /// (`c_particle_emitter_gpu::allocate_particle`, the 360's 0x826C6B78, fills
    /// each 16-particle row from its end and puts a new row at the head;
    /// `render`, 0x826C79C8, draws the rows from the head; Halo 4 0x140C65A70,
    /// Halo 2 Anniversary 0x140C640D0), and oldest first under the system's
    /// `render in spawn order`. No particle is sorted by depth.
    pub draws_newest_first: bool,
    /// Reach on: a collider tests only the particles the level's collision heap
    /// picked (`particles::collision_heap`), casting five frames ahead
    /// (`collide_particle`, the 360's 0x82EDE3B8), with Reach's parameter
    /// defaults and flags, and a `wind` movement runs.
    pub collision_budget: bool,
    /// How an emitter's bounding radius is worked out when it is loaded.
    pub emitter_radius: EmitterRadius,
    /// How an emitter's `relative direction` is blended.
    pub direction: DirectionBlend,
    /// How a system's LOD takes the throttle's `x_distance_lod_scale`.
    pub lod_scaling: LodScaling,
    /// What a postprocess fills a system's LOD with.
    pub lod_defaults: LodDefaults,
    /// ODST: the near fade's range and cutoff go by the view's field of view
    /// (0x1408BE76C); Halo 3's twin has a constant 1 there (0x1408316D3).
    pub near_fade_by_view: bool,
    /// How many particles a level keeps.
    pub pool: ParticlePool,
}

impl ParticleRules {
    /// A game with none of its own: Campaign Evolved, Halo 5 and an unknown one.
    pub const PLAIN: Self = Self {
        halo2_layout: false,
        actual_material: false,
        emitter_terms: false,
        later_render_method: false,
        postprocess_seeds: false,
        cheap_shader: false,
        later_look: false,
        card_lerps: false,
        random_volume_velocities: false,
        scales_axes: false,
        jetwash: false,
        only_facing_still_particles_move: false,
        cheap_turbulence_types: false,
        cheap_type_offset: 0,
        cheap_needs_event_duration: true,
        cheap_ring_skips: true,
        swarm_avoidance_structure: false,
        swarm_avoidance_layer: None,
        system_streams: false,
        orphan_flags: false,
        draws_newest_first: false,
        collision_budget: false,
        emitter_radius: EmitterRadius::Stored,
        direction: DirectionBlend::Around,
        lod_scaling: LodScaling::Distance,
        lod_defaults: LodDefaults::HALO3,
        near_fade_by_view: false,
        pool: ParticlePool::BY_EMITTER,
    };

    /// Halo CE's effect particles have steppers of their own.
    pub const HALO1: Self = Self::PLAIN;

    pub const HALO2: Self = Self { halo2_layout: true, lod_defaults: LodDefaults::HALO2, lod_scaling: LodScaling::DistanceBakedInverse, ..Self::PLAIN };

    pub const HALO3: Self = Self {
        system_streams: true,
        orphan_flags: true,
        swarm_avoidance_structure: true,
        // `effect_postprocess` (0x1405BFAF0) works every emitter's radius out
        // again (`calc_bounding_radius`, 0x1406CC880), over the estimate; an
        // override that is not 0 then replaces it (0x1405C04B7).
        emitter_radius: EmitterRadius::Worked { friction: FrictionParameter::Second },
        // `calc_lod_amount` keeps `LOD in` and divides only the band above it by
        // `x_distance_lod_scale` (halo3.dll 0x180225298, Sapien 0x1406CC9F0).
        lod_scaling: LodScaling::Band,
        pool: ParticlePool::PROCESSOR,
        ..Self::PLAIN
    };

    pub const ODST: Self = Self {
        cheap_shader: true,
        only_facing_still_particles_move: true,
        swarm_avoidance_structure: false,
        // The whole distance, even with `lod same in splitscreen` (Sapien
        // 0x140753A10, atlas_tag_test 0x14067F900).
        lod_scaling: LodScaling::ScaledDistance,
        lod_defaults: LodDefaults::ODST,
        near_fade_by_view: true,
        ..Self::HALO3
    };

    /// What Reach's particles and Halo 4's share.
    const LATER: Self = Self {
        postprocess_seeds: true,
        cheap_shader: true,
        later_look: true,
        card_lerps: true,
        random_volume_velocities: true,
        scales_axes: true,
        jetwash: true,
        system_streams: true,
        orphan_flags: true,
        draws_newest_first: true,
        // Halo 4's X360 `s_particle_heap::insert` 0x831EBB50,
        // `get_particle_priority` 0x82B2B178, `collide_particle` 0x82B0D148 and
        // defaults 0x86DD4140 are Reach's.
        collision_budget: true,
        lod_defaults: LodDefaults::LATER,
        ..Self::PLAIN
    };

    pub const REACH: Self = Self {
        later_render_method: true,
        only_facing_still_particles_move: true,
        // 0x14063EBF0 through 0x14093CE20; an override that is not 0 then
        // replaces it (0x14063F5AF).
        emitter_radius: EmitterRadius::Worked { friction: FrictionParameter::ById },
        direction: DirectionBlend::Straight,
        pool: ParticlePool::REACH,
        ..Self::LATER
    };

    pub const HALO4: Self = Self {
        actual_material: true,
        emitter_terms: true,
        cheap_turbulence_types: true,
        cheap_type_offset: 128,
        cheap_needs_event_duration: false,
        cheap_ring_skips: false,
        swarm_avoidance_layer: Some(27),
        emitter_radius: EmitterRadius::Scaled,
        direction: DirectionBlend::Turns,
        // `effect_globals` postprocess overwrites overall budgets from its
        // table (H4 0x1406D9D10, H2A 0x1406D8400): 2,048 processor
        // particles, 448 card rows of 16, and 576 queued spawns.
        pool: ParticlePool::REACH,
        ..Self::LATER
    };

    /// Halo 4's engine.
    pub const H2A: Self = Self::HALO4;
}

/// Which parameter of the `physics` movement slows a particle in the estimate
/// of an emitter's radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrictionParameter {
    /// Halo 3 and ODST: the second of the block, whatever its id
    /// (0x1405C2D10).
    Second,
    /// Reach on: the one with id 1 (Reach 0x1406437B0).
    ById,
}

/// How [`Emitter::bounding_radius`](crate::effects::particles::emitter::Emitter::bounding_radius)
/// is determined at load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitterRadius {
    /// The tag's `bounding radius estimate`.
    Stored,
    /// The `bounding radius override`, or where that is 0 worked out again
    /// (Halo 3 Sapien 0x1406CC880, Reach 0x14093CE20).
    Worked { friction: FrictionParameter },
    /// Halo 4: the same, worked out with the effect's size scale and the
    /// emitter's scale x and y (Sapien 0x140A536A0).
    Scaled,
}

/// How an emitter's `relative direction` runs between its two ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectionBlend {
    /// Halo 2, Halo 3, ODST: two directions, turned from one to the other.
    Around,
    /// Reach (0x1409661E0): two directions, straight across and made a unit.
    Straight,
    /// Halo 4 (0x140A5D510): two pairs of yaw and pitch, a rotation of each
    /// (0x140442B60), blended as rotations (0x140443750).
    Turns,
}

/// How many particles a level keeps, all its emitters together. From Halo 3 on
/// an emitter has no limit of its own but its `particle max count`. What comes
/// when a pool is full is not made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParticlePool {
    /// Moved by the processor.
    pub stepped: usize,
    /// Moved by the card.
    pub card: usize,
    /// Made in one step.
    pub made: usize,
    /// Kept by one emitter.
    pub emitter: usize,
}

impl ParticlePool {
    /// Halo 2, whose pool was not read: an emitter alone is held to the 512 that
    /// Halo 3 keeps, so that `persistent particle`s, which never die, end
    /// somewhere.
    pub(crate) const BY_EMITTER: Self = Self { stepped: usize::MAX, card: usize::MAX, made: usize::MAX, emitter: 512 };

    /// Halo 3's and ODST's `c_particle::k_max_particles`. How many particles
    /// their cards keep was not read: the tag's `particle max count` holds them.
    const PROCESSOR: Self = Self { stepped: 512, emitter: usize::MAX, ..Self::BY_EMITTER };

    /// 448 rows of 16 on the card (0x140B8A270, 0x140B88180), 2,048 on the
    /// processor, at most 576 made a frame (0x140B8AC70).
    const REACH: Self = Self { stepped: 2_048, card: 7_168, made: 576, emitter: usize::MAX };
}

/// What a game's `c_particle_system_definition::postprocess` fills a system's
/// LOD with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodDefaults {
    /// `LOD out distance` and its feather where they are nothing.
    pub far: f32,
    pub feather_out: f32,
    /// A system `independent of camera mode` gets `LOD in distance` and its
    /// feather from how fast it emits.
    pub near_by_rate: bool,
    /// A feather left at nothing becomes 1.
    pub unset_feather_is_one: bool,
    /// How each emitter's rate counts toward how busy the system is.
    pub rate: LodRate,
}

/// How `near_by_rate` reads an emitter's `particle emission rate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodRate {
    /// The larger end of its mapping's range, constant or not, as it stands
    /// (Halo 2 Sapien's block postprocess `0x782F90`: `0x78302E` to
    /// `0x783055` through `0x6DED30` and `0x6DECD0`, summed, then less 2 and
    /// over 3 at `0x783082` to `0x783092`).
    Halo2,
    /// `get_max` over 30 (Halo 3 MCC Sapien `0x1406CC6E3` to `0x1406CC726`,
    /// `0x140741EA0`).
    PerThirty,
}

impl LodRate {
    /// What `rate` adds to the sum.
    pub fn of(self, rate: &ParticleProperty) -> f32 {
        match self {
            Self::Halo2 => rate.h2_range_ends_most(),
            Self::PerThirty => rate.range_most() / 30.0,
        }
    }
}

impl LodDefaults {
    /// Halo 2 Sapien `0x782F90`, the postprocess of
    /// `particle_system_definition_block` (`0xF5E704`).
    pub const HALO2: Self = Self { far: 30.0, feather_out: 10.0, near_by_rate: true, unset_feather_is_one: false, rate: LodRate::Halo2 };

    /// 20 and 5 in both MCC tools (Halo 3 0x1407E4A30, ODST 0x140828DE0); the
    /// tag's "defaults to 30.0 / 10.0" is Halo 2's text, carried over.
    pub const HALO3: Self = Self { far: 20.0, feather_out: 5.0, near_by_rate: true, unset_feather_is_one: true, rate: LodRate::PerThirty };

    /// ODST (atlas_tag_test 0x14067F1D0) keeps the feathers the gates use apart
    /// from their inverses, which `LodScaling::ScaledDistance` works out when it
    /// evaluates a fade.
    pub const ODST: Self = Self { unset_feather_is_one: false, ..Self::HALO3 };

    /// Reach tool's `postprocess_block_proc` (0x140AE3220): nothing more,
    /// whatever the camera mode. The feathers stay as authored, nothing
    /// included: `calc_lod_amount` (the 360's 0x82EE59C8) tests `in + feather
    /// in` with the raw one, and only multiplies by the inverse it bakes.
    pub const LATER: Self = Self { far: 20.0, feather_out: 5.0, near_by_rate: false, unset_feather_is_one: false, rate: LodRate::PerThirty };

    /// In, out, feather in and feather out, with these for what is nothing.
    /// `rates` are what each emitter adds to how busy it is ([`LodRate::of`]).
    pub fn baked(&self, raw: [f32; 4], any_camera: bool, rates: impl Iterator<Item = f32>) -> [f32; 4] {
        let empty = |value: f32| value.abs() < POSTPROCESS_EPSILON;
        let [mut near, mut far, mut feather_in, mut feather_out] = raw;
        if empty(far) {
            far = self.far;
        }
        if empty(feather_out) {
            feather_out = self.feather_out;
        }
        if any_camera && self.near_by_rate {
            let busy = ((rates.sum::<f32>() - 2.0) / 3.0).clamp(0.0, 1.0);
            if empty(near) {
                near = busy * -0.1;
            }
            if empty(feather_in) {
                feather_in = (1.0 - busy) + busy * 3.0;
            }
        }
        if !self.unset_feather_is_one {
            return [near, far, feather_in, feather_out];
        }
        // Its inverses, which a feather of nothing leaves at 1.
        let feather = |value: f32| if empty(value) { 1.0 } else { value };
        [near, far, feather(feather_in), feather(feather_out)]
    }
}

/// Whether one of `options` is set, options that some games or older layouts do
/// not have.
pub(crate) fn any_flag(holder: TagStruct<'_>, field: &str, options: &[&str]) -> bool {
    holder.field(field).is_some_and(|field| options.iter().any(|option| field.flag(option).is_some_and(|flag| flag.is_set())))
}

/// `frame_advance`: what has landed stops once it is this slow.
pub fn comes_to_rest(landed: bool, velocity: [f32; 3]) -> bool {
    landed && dot(velocity, velocity) <= SPEED_AT_REST * SPEED_AT_REST
}

/// `frame_advance`: 0.0625 of speed squared stops what has landed.
const SPEED_AT_REST: f32 = 0.25;

/// A `particle_physics` entry, in the order `update_particles` runs them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleController {
    Physics,
    Collider,
    Flock,
    /// Halo 2's `wind` (`sub_53FF00`), and Reach's and Halo 4's.
    Wind,
}

/// Where an emitter's particles are updated, as tool's `effect_postprocess`
/// decides it (`c_particle_emitter_definition::decide_whether_cpu_or_gpu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleUpdate {
    /// `c_particle_emitter::frame_advance`, with every movement.
    Cpu,
    /// `particle_update.hlsl`: no collision, and physics once per emitter.
    Gpu,
}

/// `decide_whether_cpu_or_gpu`, and whether a particle that comes to rest
/// moves on to the card (`becomes gpu when at rest`). `force cpu updating`
/// wins, then `force gpu updating`, and either rules out the move; otherwise an
/// emitter goes on the card when its particle lists no attachments (H3's
/// particle flag 0x20, ODST's 0x40) and its own movement asks for nothing past
/// `physics` (movement flag 0x100), and its resting particles move there when
/// the particle lists no attachments. The emitter's and the system's own "can
/// be gpu" bits are set by every postprocess, so always hold.
pub fn particle_update(
    system_flagged: impl Fn(&str) -> bool,
    any_attachments: bool,
    movement_flagged: impl Fn(&str) -> bool,
) -> (ParticleUpdate, bool) {
    let plain_movement = !(collides(&movement_flagged) || movement_flagged("swarm") || movement_flagged("wind"));
    if system_flagged("force cpu updating") {
        (ParticleUpdate::Cpu, false)
    } else if system_flagged("force gpu updating") {
        (ParticleUpdate::Gpu, false)
    } else if !any_attachments && plain_movement {
        (ParticleUpdate::Gpu, true)
    } else {
        (ParticleUpdate::Cpu, !any_attachments)
    }
}

/// The movements an emitter runs from Halo 3 on: tool's `postprocess_internal`
/// keeps one for each kind its own flags name (adding any the tag lacks) and
/// sorts them by `sub_140A846A0`'s table: physics, wind, swarm, collider
/// (Reach's `compare_controllers` table, the 360's 0x852716F8, then
/// turbulence). A wind runs only where the emitter read one.
pub fn flagged_controllers(flagged: impl Fn(&str) -> bool) -> Vec<ParticleController> {
    [
        (flagged("physics"), ParticleController::Physics),
        (flagged("wind"), ParticleController::Wind),
        (flagged("swarm"), ParticleController::Flock),
        (collides(&flagged), ParticleController::Collider),
    ]
    .into_iter()
    .filter_map(|(on, controller)| on.then_some(controller))
    .collect()
}

/// The movement flags that each add a collider (Halo 2 and 3 call water
/// `media`).
const COLLIDE_WITH: [&str; 6] = [
    "collide with structure",
    "collide with media",
    "collide with water",
    "collide with scenery",
    "collide with vehicles",
    "collide with bipeds",
];

fn collides(flagged: impl Fn(&str) -> bool) -> bool {
    COLLIDE_WITH.iter().any(|flag| flagged(flag))
}

/// One parameter of a flagged movement kind as the postprocess leaves it
/// (`sub_140A84700`): the emitter's own, else its template's and on up the
/// template chain (`sub_140A848F0`), else a constant 1. Its random inputs have
/// no seeds yet
/// ([`allocate_seeds`](crate::effects::particles::seeds::allocate_seeds)).
pub fn movement_parameter(tags: &Tags, movement: TagStruct<'_>, kind: &str, id: i64) -> Option<ParticleProperty> {
    movement_parameter_or(tags, movement, kind, id, 1.0)
}

/// [`movement_parameter`], with the constant the game fills in where it differs.
pub fn movement_parameter_or(tags: &Tags, movement: TagStruct<'_>, kind: &str, id: i64, default: f32) -> Option<ParticleProperty> {
    chained_parameter(tags, movement, kind, id, MOST_TEMPLATES).or_else(|| ParticleProperty::fixed(default))
}

/// How deep a template chain is followed, against one that names itself.
const MOST_TEMPLATES: usize = 8;

fn chained_parameter(tags: &Tags, holder: TagStruct<'_>, kind: &str, id: i64, depth: usize) -> Option<ParticleProperty> {
    let entry = holder.elements("movements").into_iter().find(|entry| entry.option("type") == kind);
    let parameters = entry.map(|entry| entry.elements("parameters")).unwrap_or_default();
    if let Some(found) = parameters.into_iter().find(|parameter| parameter.int_or("parameter id", -1) == id) {
        return found.descend("property").and_then(ParticleProperty::unallocated);
    }
    let template = holder.reference("template").filter(|_| depth > 0)?;
    let template = tags.noted(tags.tag(template))?;
    chained_parameter(tags, template.root(), kind, id, depth - 1)
}

/// A particle's physical rotation at birth, in turns: random with `random
/// starting rotation`, else Halo 4's three-quarter turn for `bitmap authored
/// vertically` (`c_particle_definition::initialize_particle`, the 360's
/// 0x82AFA548). Halo 4's shaders never read that flag, so this is its only
/// quarter turn; Halo 3 and Reach turn at the draw instead.
pub fn starting_rotation(random_rotation: bool, quarter_turn: bool, random: impl FnOnce() -> f32) -> f32 {
    if random_rotation {
        random()
    } else if quarter_turn {
        0.75
    } else {
        0.0
    }
}

/// `initialize_particle`'s nudge to a speed of none, which what faces its
/// velocity needs one to have; see
/// [`ParticleRules::only_facing_still_particles_move`].
pub fn still_particles_move(rules: &ParticleRules, billboard: Billboard) -> bool {
    use Billboard::{ScreenParallel, ScreenPerpendicular, VelocityHorizontal};
    !rules.only_facing_still_particles_move || matches!(billboard, ScreenParallel | ScreenPerpendicular | VelocityHorizontal)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four postprocesses, one function: what is nothing is filled in, and only
    /// Halo 2's, Halo 3's and ODST's look at the rate.
    #[test]
    fn a_lod_of_nothing_takes_its_games_defaults() {
        let baked = |defaults: LodDefaults, any| defaults.baked([0.0; 4], any, [5.0].into_iter());
        assert_eq!(baked(LodDefaults::HALO2, false), [0.0, 30.0, 0.0, 10.0]);
        assert_eq!(baked(LodDefaults::HALO2, true), [-0.1, 30.0, 3.0, 10.0]);
        assert_eq!(baked(LodDefaults::HALO3, false), [0.0, 20.0, 1.0, 5.0]);
        assert_eq!(baked(LodDefaults::ODST, false), [0.0, 20.0, 0.0, 5.0]);
        assert_eq!(baked(LodDefaults::HALO3, true), [-0.1, 20.0, 3.0, 5.0]);
        assert_eq!(baked(LodDefaults::LATER, true), [0.0, 20.0, 0.0, 5.0]);
        assert_eq!(LodDefaults::HALO3.baked([2.0, 9.0, 0.5, 0.25], true, std::iter::empty()), [2.0, 9.0, 0.5, 0.25]);
    }

    /// Halo 2 Sapien `0x782F90` sums each emitter's larger range end as it
    /// stands; Halo 3 MCC Sapien `0x1406CC6E3` takes `get_max` over 30. An
    /// emitter of 3.5 a second is half busy in Halo 2 and idle in Halo 3.
    #[test]
    fn halo_2_counts_an_emitters_rate_as_it_stands() {
        let rate = ParticleProperty::fixed(3.5).expect("a fixed rate");
        assert_eq!(LodRate::Halo2.of(&rate), 3.5);
        assert!((LodRate::PerThirty.of(&rate) - 3.5 / 30.0).abs() < 1e-6);
        let baked = |defaults: LodDefaults| defaults.baked([0.0; 4], true, std::iter::once(defaults.rate.of(&rate)));
        let [near, _, feather_in, _] = baked(LodDefaults::HALO2);
        assert!((near + 0.05).abs() < 1e-6 && (feather_in - 2.0).abs() < 1e-6, "{near} {feather_in}");
        assert_eq!(baked(LodDefaults::HALO3)[..3], [-0.0, 20.0, 1.0]);
    }

    /// ODST and Reach nudge only what faces its velocity to a speed; Halo 3
    /// nudges every particle.
    #[test]
    fn only_odst_and_reach_let_a_particle_that_faces_nothing_stay_still() {
        let (halo3, odst, reach) = (&ParticleRules::HALO3, &ParticleRules::ODST, &ParticleRules::REACH);
        assert!(still_particles_move(halo3, Billboard::ScreenFacing));
        assert!(!still_particles_move(odst, Billboard::ScreenFacing));
        assert!(still_particles_move(odst, Billboard::ScreenParallel));
        assert!(still_particles_move(odst, Billboard::VelocityHorizontal));
        assert!(!still_particles_move(reach, Billboard::ScreenFacing));
        assert!(still_particles_move(reach, Billboard::ScreenPerpendicular));
    }

    #[test]
    fn only_what_landed_slowly_rests() {
        assert!(comes_to_rest(true, [0.2, 0.0, 0.0]));
        assert!(!comes_to_rest(true, [0.3, 0.0, 0.0]));
        assert!(!comes_to_rest(false, [0.0; 3]));
    }

    /// `decide_whether_cpu_or_gpu`: forcing the processor wins, then forcing
    /// the card; otherwise the card takes a particle with no attachments whose
    /// movement asks for nothing past `physics`, and a particle with no
    /// attachments moves to the card when it rests unless something was forced.
    #[test]
    fn tool_puts_an_emitter_on_the_card_only_when_nothing_needs_the_processor() {
        use ParticleUpdate::{Cpu, Gpu};
        let named = |names: &'static [&'static str]| move |wanted: &str| names.contains(&wanted);
        let decide = |system: &'static [&'static str], attachments, movement: &'static [&'static str]| {
            particle_update(named(system), attachments, named(movement))
        };
        assert_eq!(decide(&[], false, &[]), (Gpu, true));
        assert_eq!(decide(&[], false, &["physics"]), (Gpu, true));
        assert_eq!(decide(&[], true, &["physics"]), (Cpu, false), "attachments play on the processor");
        assert_eq!(decide(&[], false, &["physics", "collide with structure"]), (Cpu, true), "on to the card at rest");
        assert_eq!(decide(&[], false, &["swarm"]), (Cpu, true));
        assert_eq!(decide(&["force gpu updating"], true, &["wind"]), (Gpu, false));
        assert_eq!(decide(&["force cpu updating"], false, &["collide with structure"]), (Cpu, false), "forced stays put");
        let both: &'static [&'static str] = &["force cpu updating", "force gpu updating"];
        assert_eq!(decide(both, false, &[]), (Cpu, false), "forcing the processor wins");
    }

    /// One movement for each flagged kind, in the table's order whatever order
    /// the tag lists them in.
    #[test]
    fn movements_follow_the_flags_in_tools_order() {
        use ParticleController::{Collider, Flock, Physics};
        let named = |names: &'static [&'static str]| move |wanted: &str| names.contains(&wanted);
        assert_eq!(flagged_controllers(named(&["collide with bipeds", "swarm", "physics"])), [Physics, Flock, Collider]);
        assert_eq!(flagged_controllers(named(&[])), []);
    }

    /// Halo 4 births a vertically authored sprite a three-quarter turn round; a
    /// random start wins, and nothing else turns.
    #[test]
    fn halo_4_vertical_sprites_start_three_quarters_round() {
        assert_eq!(starting_rotation(false, true, || 0.3), 0.75);
        assert_eq!(starting_rotation(true, true, || 0.3), 0.3);
        assert_eq!(starting_rotation(false, false, || 0.3), 0.0);
    }
}
