//! Halo 2 effects' `decal` and `colony` parts (H2-FX-AUDIT):
//! what `effect_generate_part` (MCC halo2_mcc_tool `0x7CEB90`, called by
//! `sub_7CF420` at each marker of the part's location) does with them, read
//! here for a level to place.
//!
//! - **Whether a decal is made.** When the part's `draw regardless of
//!   distance` flag is set (flags bit 4), or `sub_73AF10(position, 20, 1)`
//!   passes (a local player's camera within 20 world units, scaled by its
//!   field-of-view factor; the level preview has no player, so it fails), or
//!   a roll of the effect's random is below 0.25.
//! - **Its velocity** (`sub_7D19E0`): `velocity bounds` (the tool's effect
//!   postprocess, `sub_69EE10`, makes a `decal` part's `0..0` into
//!   `0.5..0.5`: "for decals the distance at which decal is created") rolled:
//!   the lower bound times the A and B scales where `A/B scales values` name
//!   `velocity`, plus a roll of the spread times them where they name
//!   `velocity delta`; along the location's forward (global down under `face
//!   down regardless of location`), turned by a roll of `velocity cone
//!   angle` (times the scales under `velocity cone angle`) about a random
//!   axis.
//! - **Its radius**: a roll of `radius modifier bounds`; then `decal_new`
//!   (`0x7D54C0`, blam-sim's `halo2_effect_decal_new`).
//! - **Colonies.** `colony_new` (`sub_8A9A50`, `colonies.cpp`) returns at
//!   once unless the `colonies` HaloScript global is set (`byte_1483BF4`: in
//!   the script globals table at `0x1024920` as `colonies`, beside
//!   `decals` = `byte_1013D3C`, initialised 1; `colonies` is zero-initialised
//!   and no code of the tool writes it, only the console or a script). No
//!   H2 kit tag is a `colony` and no kit scenario names the global, so a
//!   `colony` part makes nothing in a level, as in the game
//!   (`colony_new_makes`).
//!
//! `[deviation]` the rolls come from a stream of the part's own (its effect,
//! marker and part, and the pass): the game draws from the effect's random
//! stream, which a preview cannot know.

use crate::effects::effect_world::{DecalRequest, WorldStep};
use crate::effects::effects::definition::{EffectPartKind, PartFacing, PartScales};
use crate::math::random_math::Random;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{rotate_about_scaled_last, unit_or_unchanged};

/// The roll below which a `decal` part is made without its flag.
pub const DECAL_CHANCE: f32 = 0.25;

/// The `velocity bounds` the tool gives a `decal` part that has none
/// (`sub_69EE10`).
pub const DECAL_PART_VELOCITY: f32 = 0.5;

struct DecalPart {
    /// `face down regardless of location (decals)`: along global down.
    face_down: bool,
    /// `draw regardless of distance`.
    always: bool,
    /// `velocity bounds`, after the tool's default.
    velocity: [f32; 2],
    /// `velocity cone angle`, radians.
    cone: f32,
    radius_modifier: [f32; 2],
    /// `A scales values` and `B scales values`, the bits read here.
    scales: [PartScales; 2],
}

/// What one pass of a `decal` part asks of `decal_new`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DecalRoll {
    /// The cast: direction and reach, in the world.
    velocity: [f32; 3],
    radius_modifier: f32,
}

/// A `decal` part's `velocity bounds` as the tool leaves them (`sub_69EE10`:
/// a lower bound of 0 with an upper bound of 0 becomes 0.5 both).
pub fn decal_part_velocity(lower: f32, upper: f32) -> [f32; 2] {
    if lower == 0.0 && upper == 0.0 { [DECAL_PART_VELOCITY; 2] } else { [lower, upper] }
}

/// `colony_new` (`sub_8A9A50`): whether a `colony` part makes or grows a
/// colony: the `colonies` global on, a definition, and an origin in a
/// cluster. A level loads with the global off.
#[cfg(test)]
pub fn colony_new_makes(colonies: bool, definition: bool, in_cluster: bool) -> bool {
    colonies && definition && in_cluster
}

/// The `colonies` global as a level loads (module doc).
#[cfg(test)]
pub const COLONIES_AT_LOAD: bool = false;

/// Each event onset makes its parts once, at their posed locations and with
/// the scales supplied by the running effect.
pub(crate) fn request_decals_halo2(cx: &WorldStep<'_>, out: &mut Vec<DecalRequest>) {
    if cx.states.objects().game != GameId::Halo2 {
        return;
    }
    for onset in cx.started.onsets() {
        for at in cx.started.parts_at(onset) {
            let EffectPartKind::Decal(decal) = &at.part.kind else { continue };
            let part = at.part;
            let roll = DecalPart {
                face_down: part.place.face == PartFacing::Down,
                always: part.draw_regardless_of_distance,
                velocity: decal_part_velocity(part.velocity[0], part.velocity[1]),
                cone: part.cone_angle,
                radius_modifier: part.radius,
                scales: [part.scales_a, part.scales_b],
            };
            let now = cx.started.now(&at, cx.states);
            let frame = now.frame;
            let forward = unit_or_unchanged([frame[0], frame[1], frame[2]]);
            let origin = [frame[9], frame[10], frame[11]];
            let time_bits = onset.at.to_bits();
            let mut random = Random::seeded(&[at.run.times.seed(), at.key.slot, time_bits as u32, (time_bits >> 32) as u32]);
            let Some(roll) = roll.roll(&mut random, now.scales.map(|scale| scale.or_zero()), forward) else { continue };
            out.push(DecalRequest {
                decal: decal.clone(),
                origin,
                direction: roll.velocity,
                up: unit_or_unchanged([frame[6], frame[7], frame[8]]),
                scale: roll.radius_modifier,
                seed: random.0,
                bsp: cx.around.cluster(origin).map(|cluster| cluster.bsp),
                time: onset.at,
                owner: at.run.owner,
                priority: part.priority,
                object_ahead: None,
            });
        }
    }
}

impl DecalPart {
    fn roll(&self, random: &mut Random, scale: [f32; 2], forward: [f32; 3]) -> Option<DecalRoll> {
        if !self.always && random.real_random_range(0.0, 1.0) >= DECAL_CHANCE {
            return None;
        }
        let forward = if self.face_down { [0.0, 0.0, -1.0] } else { forward };
        let velocity = decal_velocity(random, self.velocity, self.cone, self.scales, scale, forward);
        let radius_modifier = random.real_random_range(self.radius_modifier[0], self.radius_modifier[1]);
        Some(DecalRoll { velocity, radius_modifier })
    }
}

/// `forward` at a speed within `bounds`, turned by up to `cone` (radians) about
/// a random axis; `scale` are the values of the part's A and B scales. Halo 2's
/// and Reach's decal parts.
pub(super) fn decal_velocity(
    random: &mut Random,
    bounds: [f32; 2],
    cone: f32,
    scales: [PartScales; 2],
    scale: [f32; 2],
    forward: [f32; 3],
) -> [f32; 3] {
    let mut unit = || random.real_random_range(0.0, 1.0);
    let by = |bit| scales.iter().zip(scale).filter(|(flags, _)| flags.has(bit)).map(|(_, scale)| scale).product::<f32>();
    let lower = bounds[0] * by(PartScales::VELOCITY);
    let spread = (bounds[1] - bounds[0]) * by(PartScales::VELOCITY_DELTA);
    let speed = lower + spread * unit();
    let cone = cone * by(PartScales::VELOCITY_CONE) * unit();
    let direction = if cone != 0.0 {
        let z = 2.0 * unit() - 1.0;
        let phi = std::f32::consts::TAU * unit();
        let r = (1.0 - z * z).max(0.0).sqrt();
        let (sine, cosine) = cone.sin_cos();
        rotate_about_scaled_last(forward, [r * phi.cos(), r * phi.sin(), z], sine, cosine)
    } else {
        forward
    };
    direction.map(|c| c * speed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decal(always: bool) -> DecalPart {
        DecalPart {
            face_down: false,
            always,
            velocity: decal_part_velocity(0.0, 0.0),
            cone: 0.0,
            radius_modifier: [1.0, 1.0],
            scales: [PartScales::default(); 2],
        }
    }

    /// `effect_generate_part`: a part flagged `draw regardless of distance`
    /// is made every pass; without the flag (no player near) about a quarter
    /// of passes make one (the control).
    #[test]
    fn a_halo2_decal_part_is_made_by_its_flag_or_a_quarter_roll() {
        let made = |always: bool| {
            (0..4000)
                .filter(|&pass| decal(always).roll(&mut Random::seeded(&[7, pass]), [1.0; 2], [1.0, 0.0, 0.0]).is_some())
                .count()
        };
        assert_eq!(made(true), 4000);
        let quarter = made(false);
        assert!((800..1200).contains(&quarter), "about a quarter: {quarter}");
    }

    /// `sub_69EE10` gives a decal part that names no velocity 0.5 (its
    /// reach); one that names any keeps it (the control). The roll's velocity
    /// runs along the forward, or global down when asked.
    #[test]
    fn a_halo2_decal_part_reaches_half_a_unit_unless_it_says() {
        assert_eq!(decal_part_velocity(0.0, 0.0), [0.5, 0.5]);
        assert_eq!(decal_part_velocity(0.0, 2.0), [0.0, 2.0]);
        let roll = decal(true).roll(&mut Random(7), [1.0; 2], [0.0, 1.0, 0.0]).unwrap();
        assert_eq!(roll.velocity, [0.0, 0.5, 0.0]);
        let down = DecalPart { face_down: true, ..decal(true) }.roll(&mut Random(7), [1.0; 2], [0.0, 1.0, 0.0]).unwrap();
        assert_eq!(down.velocity, [0.0, 0.0, -0.5]);
        let scaled = DecalPart { scales: [PartScales(PartScales::VELOCITY), PartScales::default()], ..decal(true) }
            .roll(&mut Random(7), [0.5, 1.0], [1.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(scaled.velocity, [0.25, 0.0, 0.0], "A scales its velocity");
        let coned = DecalPart { cone: 0.3, ..decal(true) }.roll(&mut Random(7), [1.0; 2], [1.0, 0.0, 0.0]).unwrap();
        let length = coned.velocity.iter().map(|c| c * c).sum::<f32>().sqrt();
        assert!((length - 0.5).abs() < 1e-5 && coned.velocity[0] >= 0.5 * 0.3f32.cos() - 1e-5, "within the cone: {:?}", coned.velocity);
    }

    /// `colony_new`: the `colonies` global is off as a level loads, so a
    /// colony part makes nothing; with it on, a part in a cluster would (the
    /// control), and none outside one.
    #[test]
    fn a_halo2_colony_part_makes_nothing_with_the_global_off() {
        assert!(!colony_new_makes(COLONIES_AT_LOAD, true, true));
        assert!(colony_new_makes(true, true, true));
        assert!(!colony_new_makes(true, true, false));
    }
}
