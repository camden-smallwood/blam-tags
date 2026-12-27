//! What a placed object plays without being told: its idle, a device's
//! position and power, a parked vehicle's hatch and suspension, a corpse's
//! frozen clip, and the pose Sapien stored with a placement.
//!
//! # The base
//!
//! - **Every object with a graph** is given the goal `combat:unarmed:any:idle`
//!   with every name falling back to `any` (Halo 2 `0x9CE8B0` → `0x7487A0`,
//!   Halo 3 `0x14094F080` → `0x1404BF830`, Reach `0x141084BD0` →
//!   `0x140577DF0`, Halo 4 `0x141213410` → `0x1405EBA60`, H2A `0x1411CF980` →
//!   `0x1405EC5E0`). Scenery also starts the clip called `idle`, which wins
//!   (Halo 2 `0xA3E7D0`, Halo 3 `0x1409B32E0`, Reach `0x141132060`, Halo 4
//!   `0x1412E1EE0`). A crate's clip is never stepped. In Halo CE only units,
//!   scenery and devices play anything: scenery its first animation chain
//!   (`0x65E350`), units the first animation of `stand` (`0x547940`,
//!   `0x54CAB0`).
//! - **Vehicles** by
//!   [`VehicleRestRule`]: Halo
//!   2, 3 and ODST jump to the end of `opening`, or of `closing` when placed
//!   closed (Halo 2 `0xA3A7C0` with `0x747AB0`, `0xA3AA10`; Halo 3
//!   `0x14099E2C0` with `0x1404BFD90`; ODST `0x140AAC290`, `0x140A3DF10`);
//!   from Reach on they sleep on the first frame of `idle` (`0x1410F7B90`,
//!   `0x14108E9B0`; Halo 4 `0x14124E200`; H2A `0x14123EA50`).
//! - **The dead** keep the pose stored with them. Without one, a biped of Halo
//!   3 on dies before its first tick, on the first frame of its idle (Reach
//!   `0x1410BC270`, Halo 4 `0x1411D4000`); Halo CE and Halo 2 stand their
//!   death clip four frames before its end (Halo CE `0x5477C0`, `0x54F320`;
//!   Halo 2 X `0x7DE20`, not read in MCC).
//! - **Devices** play the position clip at their position and the power clip
//!   over it (Halo CE `0x63CC40`, Halo 2 `0xA57490`, Reach `0x1411428E0`).
//!
//! # The overlays
//!
//! Halo 2, 3 and ODST lay the graph's `object overlays` over any object;
//! from Reach on the overlay group of the base clip names function overlays.
//! Vehicles add their suspension, and Halo 2's a few of their own
//! ([`object_rest_pose_halo2`](super::object_rest_pose_halo2)).

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::animation::AnimationType;
use blam_tags::animation::graph::{AnimationId, ModelAnimationGraph};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::Matrix4;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};

use crate::animations::clip_poses::ObjectClips;
use crate::animations::model_animations::{AnimationGraphChain, ClipRef};
use crate::devices::devices::{GearRates, PositionClipRule};
use crate::game::game_rules::GameRules;
use crate::items::weapons::WeaponDefinition;
use crate::math::random_math::Random;
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel, ObjectRole};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_placement::{LevelObject, ObjectOrigin, ObjectType};
use crate::objects::object_rest_pose_halo2 as halo2;
use crate::objects::object_rules::VehicleRestRule;
use crate::objects::placed_state::{Life, Opening, PlacedState};
use crate::scenario::scenario::{ScenarioModel, StoredPose};
use crate::tag_files::Tags;

pub use crate::objects::object_rest_pose_halo2::rest_suspension;

/// The mode of a unit nobody drives.
const COMBAT: &str = "combat";
/// The class of a unit that holds nothing.
const UNARMED: &str = "unarmed";
/// What every name of a graph's search falls back to.
const ANY: &str = "any";

/// What a placed object plays without being told: idle, device position,
/// gear, suspension, stored pose. One entry per definition, shared.
#[derive(Debug, Clone, PartialEq)]
pub struct RestAnimation {
    pub base: RestBase,
    /// Over the base in this order, each at its place.
    pub overlays: Vec<RestOverlay>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RestBase {
    /// The model's default pose.
    Default,
    /// The pose stored with the placement
    /// ([`LevelObject::pose`]). [`rest_animation`] knows no placement and
    /// never gives it: whoever holds the object takes it where there is one.
    Stored,
    /// Runs from its first frame, all copies together. The clip heads its
    /// chain of variations; whoever plays it rolls along
    /// `GraphClip::{next, weight}`.
    Idle(ClipRef),
    /// One frame that stays.
    Held { clip: ClipRef, frame: HeldFrame },
    /// The position clip at the device's position, then the power clip over
    /// it at its power.
    Device { position: Option<ClipRef>, power: Option<ClipRef>, gear: Option<GearRates>, position_clip: PositionClipRule },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldFrame {
    First,
    Last,
    /// This many frames before the clip's frame count, not before its first:
    /// a dead unit of Halo CE and Halo 2.
    FromEnd(u16),
}

impl HeldFrame {
    /// The frame it is in a clip of `frames` frames.
    pub fn of(self, frames: u16) -> u16 {
        match self {
            Self::First => 0,
            Self::Last => frames.saturating_sub(1),
            Self::FromEnd(count) => frames.saturating_sub(count.max(1)),
        }
    }
}

/// Laid additively: rotation = pose x delta, translation = pose + delta,
/// scale = pose x delta, each delta by the weight, cut to 0..1; 0.0001 or
/// less: skipped (Reach `0x14056FEE0`, Halo 4 `0x1405E3CA0`). A name the
/// object does not have is 0, so the weight is 0 too.
#[derive(Debug, Clone, PartialEq)]
pub struct RestOverlay {
    pub clip: ClipRef,
    pub drive: OverlayDrive,
    /// `blend weight object function`; `NONE`: 1.
    pub weight: FunctionName,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OverlayDrive {
    /// A fixed ratio of the clip: a wheel on the ground. [`rest_animation`]
    /// gives it hanging free, at 0; [`rest_suspension`] has the ratio of an
    /// object that stands somewhere.
    Fixed(f32),
    /// `frame ratio object function` and `object overlays` by frame:
    /// `clamp(value x (frames - 1), 0, frames - 0.0001)`, blended.
    /// `strict_looping`: a value above `(frames - 1) / frames` loses that much
    /// first, so the last and the first frame are never blended. An unknown
    /// name is 0: the first frame.
    Ratio { function: FunctionName, strict_looping: bool },
    /// `playback speed object function`: runs on by `max(value, 0.0001)` clip
    /// seconds a second and loops. With neither name in the tag the function
    /// is `FunctionName::NONE`, which is 1: speed 1. Stands at frame 0 on a
    /// vehicle that sleeps.
    Speed { function: FunctionName, strict_looping: bool },
}

/// What an object of `definition` plays at rest, with nothing in its hands.
/// `chain`: its animation graphs.
pub fn rest_animation(definition: &ObjectDefinition, chain: Option<&AnimationGraphChain>, placed: PlacedState) -> RestAnimation {
    armed_rest_animation(definition, chain, placed, None)
}

/// [`rest_animation`] of a unit that holds `held`: its idle is that of the
/// weapon's class and label (`unit_animation_update`, Halo 2 S `0xA2E070`).
pub fn armed_rest_animation(
    definition: &ObjectDefinition,
    chain: Option<&AnimationGraphChain>,
    placed: PlacedState,
    held: Option<&WeaponDefinition>,
) -> RestAnimation {
    let Some(chain) = chain else {
        return RestAnimation { base: RestBase::Default, overlays: Vec::new() };
    };
    let base = rest_base(definition, chain, placed, held);
    let overlays = rest_overlays(definition, chain, &base);
    RestAnimation { base, overlays }
}

fn rest_base(definition: &ObjectDefinition, chain: &AnimationGraphChain, placed: PlacedState, held: Option<&WeaponDefinition>) -> RestBase {
    let dead = placed.life == Life::PlacedDead;
    match definition.kind {
        ObjectType::Biped if dead => dead_biped(definition, chain),
        ObjectType::Biped => armed_idle(definition, chain, held).map_or(RestBase::Default, RestBase::Idle),
        ObjectType::Vehicle => {
            let death = if dead { death_clip(definition.game, chain) } else { None };
            death.unwrap_or_else(|| vehicle(definition, chain, placed.opening, held))
        }
        ObjectType::Scenery => idle(chain, definition.kind).map_or(RestBase::Default, RestBase::Idle),
        ObjectType::Giant | ObjectType::Creature | ObjectType::Equipment => {
            let clip = if definition.game == GameId::HaloCe { None } else { idle(chain, definition.kind) };
            clip.map_or(RestBase::Default, RestBase::Idle)
        }
        ObjectType::Machine
        | ObjectType::Control
        | ObjectType::Terminal
        | ObjectType::LightFixture
        | ObjectType::ArgDevice
        | ObjectType::Dispenser => device(definition, chain),
        ObjectType::Crate
        | ObjectType::Weapon
        | ObjectType::SoundScenery
        | ObjectType::EffectScenery
        | ObjectType::Spawner
        | ObjectType::Garbage
        | ObjectType::Projectile
        | ObjectType::Placeholder => {
            let clip = if definition.game == GameId::HaloCe { None } else { idle(chain, definition.kind) };
            clip.map_or(RestBase::Default, |clip| RestBase::Held { clip, frame: HeldFrame::First })
        }
    }
}

/// The generator whose next draw is 0, which picks the head of a chain of
/// variations.
const HEAD: Random = Random(0x25D6_0FE5);

/// The head of the idle that an object of `kind` plays.
fn idle(chain: &AnimationGraphChain, kind: ObjectType) -> Option<ClipRef> {
    chain.idle(kind, &mut { HEAD })
}

/// The idle of a unit that holds `held`. Halo CE's unit stands in its first
/// animation whatever it holds.
fn armed_idle(definition: &ObjectDefinition, chain: &AnimationGraphChain, held: Option<&WeaponDefinition>) -> Option<ClipRef> {
    let armed = held.filter(|_| definition.game != GameId::HaloCe).and_then(|weapon| {
        let class = if weapon.class.is_empty() { UNARMED } else { &weapon.class };
        let label = if weapon.label.is_empty() { ANY } else { &weapon.label };
        chain.find_action(COMBAT, class, label, "idle")
    });
    armed.or_else(|| idle(chain, definition.kind))
}

/// A biped placed dead without a stored pose.
fn dead_biped(definition: &ObjectDefinition, chain: &AnimationGraphChain) -> RestBase {
    match definition.game {
        // Without a death clip it keeps the pose it lived in.
        GameId::HaloCe => death_clip(definition.game, chain)
            .or_else(|| idle(chain, definition.kind).map(RestBase::Idle))
            .unwrap_or(RestBase::Default),
        GameId::Halo2 => death_clip(definition.game, chain).unwrap_or(RestBase::Default),
        GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => {
            idle(chain, definition.kind).map_or(RestBase::Default, |clip| RestBase::Held { clip, frame: HeldFrame::First })
        }
    }
}

/// The names of Halo CE's clip for a death by a blow from behind that did not
/// hit the head, the one `unit_place` asks for (`UNIT DAMAGE` slot 121 =
/// region 0 + 11 x (direction 3 + 4 x severity 2)), then what the graphs put
/// in that slot where they have no such clip.
const HALO1_DEATHS: [&str; 4] = ["s-kill back gut", "s-kill front gut", "h-kill back gut", "h-kill front gut"];

/// The clip a dead unit of Halo CE or Halo 2 lies in. Later games freeze it
/// where it stood.
fn death_clip(game: GameId, chain: &AnimationGraphChain) -> Option<RestBase> {
    let clip = match game {
        GameId::HaloCe => halo1_death(chain).or_else(|| HALO1_DEATHS.iter().find_map(|name| named(chain, name))),
        GameId::Halo2 => chain.find_action(COMBAT, UNARMED, ANY, "landing_dead"),
        GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => None,
    }?;
    Some(RestBase::Held { clip, frame: HeldFrame::FromEnd(4) })
}

fn halo1_death(chain: &AnimationGraphChain) -> Option<ClipRef> {
    chain.graphs.iter().enumerate().find_map(|(graph, own)| {
        let mode = own.modes.iter().find(|mode| mode.label == ANY)?;
        let class = mode.weapon_classes.iter().find(|class| class.label == ANY)?;
        let kind = class.weapon_types.iter().find(|kind| kind.label == ANY)?;
        let set = kind.sets.iter().find(|set| set.label == ANY)?;
        let hit = set.damage.iter().find(|hit| hit.label == "s-kill")?;
        chain.resolve(graph, *hit.directions.get(3)?.first()?)
    })
}

/// A parked vehicle, by its game's rule.
fn vehicle(definition: &ObjectDefinition, chain: &AnimationGraphChain, opening: Opening, held: Option<&WeaponDefinition>) -> RestBase {
    let rule = GameRules::of(Some(definition.game)).objects.vehicles;
    if let Some(action) = parked_hatch(rule, opening)
        && let Some(clip) = chain.find_action(COMBAT, UNARMED, ANY, action)
    {
        return RestBase::Held { clip, frame: HeldFrame::Last };
    }
    match armed_idle(definition, chain, held) {
        Some(clip) if rule.idle_sleeps => RestBase::Held { clip, frame: HeldFrame::First },
        Some(clip) => RestBase::Idle(clip),
        None => RestBase::Default,
    }
}

fn parked_hatch(rule: VehicleRestRule, opening: Opening) -> Option<&'static str> {
    let open = match opening {
        Opening::AsDefined => rule.open_by_default,
        Opening::Closed => false,
        Opening::Opened => true,
    };
    if open { rule.opening_clip.then_some("opening") } else { rule.closing_clip.then_some("closing") }
}

/// A device's clips. Halo 4 and H2A look the position up by three ways: the
/// clip called `position`, then the state `position`, then the overlay
/// `position` (Halo 4 `0x1412BE330`, H2A `0x1412BCE00`), both under `any` all
/// the way down; the clips behind the last two may have any name.
fn device(definition: &ObjectDefinition, chain: &AnimationGraphChain) -> RestBase {
    let (position, power) = match definition.game {
        // Slots 0 and 1 of the graph's `devices`, which go by these names.
        GameId::HaloCe => (named(chain, "device position"), named(chain, "device power")),
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved => {
            (chain.find("device:position"), chain.find("device:power"))
        }
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => {
            let position = chain
                .find("position")
                .or_else(|| chain.find_action(ANY, ANY, ANY, "position"))
                .or_else(|| chain.find_overlay([ANY; 3], "position"));
            (position, chain.find("device:power"))
        }
    };
    if position.is_none() && power.is_none() {
        return RestBase::Default;
    }
    let (gear, position_clip) = match &definition.role {
        ObjectRole::Device(device) => (device.gear, device.position_clip),
        ObjectRole::Plain
        | ObjectRole::Unit(_)
        | ObjectRole::Weapon(_)
        | ObjectRole::Equipment(_)
        | ObjectRole::Projectile(_)
        | ObjectRole::Crate(_) => (None, PositionClipRule::default()),
    };
    RestBase::Device { position, power, gear, position_clip }
}

fn rest_overlays(definition: &ObjectDefinition, chain: &AnimationGraphChain, base: &RestBase) -> Vec<RestOverlay> {
    let vehicle = definition.kind == ObjectType::Vehicle;
    let mut overlays = Vec::new();
    match definition.game {
        GameId::HaloCe | GameId::HaloCeSpeartest => {}
        GameId::Halo2 => {
            object_overlays(chain, &mut overlays);
            if vehicle {
                overlays.extend(halo2::vehicle_overlays(chain));
                overlays.extend(halo2::hanging_suspension(chain));
                overlays.extend(halo2::seat_overlays(chain));
            }
        }
        GameId::Halo3 | GameId::Halo3Odst => {
            object_overlays(chain, &mut overlays);
            if vehicle {
                overlays.extend(halo2::hanging_suspension(chain));
            }
        }
        GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 => {
            match base {
                RestBase::Idle(clip) | RestBase::Held { clip, .. } => function_overlays(definition.game, chain, *clip, &mut overlays),
                RestBase::Default | RestBase::Stored | RestBase::Device { .. } => {}
            }
            if vehicle {
                overlays.extend(halo2::hanging_suspension(chain));
            }
        }
    }
    overlays
}

/// The graph's `object overlays`: by frame, or by scale, which runs the clip
/// on and weighs it by the function.
fn object_overlays(chain: &AnimationGraphChain, out: &mut Vec<RestOverlay>) {
    let overlays = resolved_rows(
        chain,
        chain.merged_object_overlays(),
        |graph| graph.object_overlays.as_slice(),
        |overlay| &overlay.label,
        |overlay| overlay.animation,
    );
    for (clip, overlay) in overlays {
        let function = FunctionName::of(&overlay.function);
        let weight = FunctionName::of(&overlay.weight_function);
        out.push(if overlay.by_frame {
            RestOverlay { clip, drive: OverlayDrive::Ratio { function, strict_looping: false }, weight }
        } else {
            RestOverlay {
                clip,
                drive: OverlayDrive::Speed { function: FunctionName::NONE, strict_looping: false },
                weight: if weight.is_none() { function } else { weight },
            }
        });
    }
}

/// The function overlays that the overlay group of `base` names, in the order
/// of a stack (Reach `0x14056FEE0`; Halo 4 `0x1405E3CA0`, `0x1413228E0`):
/// those by speed and those whose clip has events, then those by frame ratio,
/// then replacements, each kind in the group's order. Reach lays one by speed
/// without events in the second round.
fn function_overlays(game: GameId, chain: &AnimationGraphChain, base: ClipRef, out: &mut Vec<RestOverlay>) {
    let Some((at, group)) = chain.overlay_group(base) else { return };
    let at = usize::from(at);
    let Some(graph) = chain.graphs.get(at) else { return };
    let Some(group) = graph.overlay_groups.get(usize::from(group)) else { return };
    let speed_goes_first = match game {
        GameId::HaloReach | GameId::CampaignEvolved => false,
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => true,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => return,
    };
    let mut found: Vec<(u8, RestOverlay)> = Vec::with_capacity(group.functions.len());
    for &index in &group.functions {
        let Some(overlay) = graph.function_overlays.get(usize::from(index)) else { continue };
        let Some(clip) = chain.resolve(at, overlay.animation) else { continue };
        let strict_looping = overlay.strict_looping;
        // With both named the frame ratio wins; with neither it runs at 1.
        let by_ratio = !overlay.frame_ratio.is_empty();
        let drive = if by_ratio {
            OverlayDrive::Ratio { function: FunctionName::of(&overlay.frame_ratio), strict_looping }
        } else {
            OverlayDrive::Speed { function: FunctionName::of(&overlay.playback_speed), strict_looping }
        };
        let played = chain.clip(clip);
        let round = match played.kind {
            AnimationType::Replacement => 2,
            AnimationType::Base | AnimationType::Overlay => {
                u8::from(!(played.has_events || (speed_goes_first && !by_ratio)))
            }
        };
        found.push((round, RestOverlay { clip, drive, weight: FunctionName::of(&overlay.blend_weight) }));
    }
    found.sort_by_key(|(round, _)| *round);
    out.extend(found.into_iter().map(|(_, overlay)| overlay));
}

/// Use the chain's filtered and rebased rows when it merges the graph. Halo
/// 2 searches the original rows, whose IDs are relative to their owner.
pub(super) fn resolved_rows<'a, T>(
    chain: &'a AnimationGraphChain,
    merged: Option<&'a [T]>,
    list: impl Fn(&'a ModelAnimationGraph) -> &'a [T],
    label: impl Fn(&'a T) -> &'a str,
    id: impl Fn(&T) -> AnimationId,
) -> Vec<(ClipRef, &'a T)> {
    if let Some(rows) = merged {
        return rows.iter().filter_map(|row| Some((chain.merged_id(id(row))?, row))).collect();
    }
    let mut found: Vec<(usize, &T)> = Vec::new();
    for (owner, graph) in chain.graphs.iter().enumerate() {
        let before = found.len();
        for element in list(graph) {
            if !found[..before].iter().any(|&(_, known)| label(known) == label(element)) {
                found.push((owner, element));
            }
        }
    }
    found.into_iter().filter_map(|(owner, row)| Some((chain.resolve(owner, id(row))?, row))).collect()
}

/// A Halo CE clip by its name, what follows a `%` aside.
fn named(chain: &AnimationGraphChain, name: &str) -> Option<ClipRef> {
    chain.graphs.iter().enumerate().find_map(|(at, graph)| {
        let clip = graph.clips.iter().position(|clip| clip.name.split('%').next() == Some(name))?;
        Some(ClipRef { graph: u8::try_from(at).ok()?, clip: u16::try_from(clip).ok()? })
    })
}

/// The pose stored with each placement, on the objects that keep it.
///
/// `object_new` loads it for every scenario object without a parent whose
/// placement has one (`object_load_scenario_placement_matrices`, Ares
/// `objects.cpp:8130`, G `0x1807E6E10`; Reach `0x140D4A0E0`, Halo 4
/// `0x140E46FF0`; Halo CE and Halo 2 have none). It stays where nothing works
/// the nodes out again before the object is seen:
///
/// - a dead biped: it dies as it is made and its nodes freeze
///   (`biped_relaxation_finish`; Reach `0x140E797C0`, Halo 4 `0x140FD8B40` →
///   `0x140FA9E40`), while a living one is animated;
/// - a crate or a weapon: only a move works theirs out, and physics then
///   starts from this pose;
/// - scenery, unless its idle has more than one frame (`scenery_update`, Ares
///   `scenery.cpp:238`; Reach `0x140E39A80`);
/// - equipment without an animation graph (`equipment.cpp:270`).
pub(crate) fn stored_poses(
    m: &ScenarioModel,
    objects: &mut [LevelObject],
    definitions: &[Arc<ObjectDefinition>],
    models: &[Arc<ObjectModel>],
    tags: &Tags,
    warnings: &mut Vec<String>,
) {
    match m.game {
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {}
    }
    let clips = ObjectClips::new(tags);
    // By definition: whether nothing animates it.
    let mut still: HashMap<u32, bool> = HashMap::new();
    for object in objects.iter_mut().filter(|object| object.parent.is_none()) {
        let ObjectOrigin::Placed { placement, .. } = object.origin else { continue };
        let Some(placement) = m.placements.get(placement as usize).filter(|placement| placement.parent.is_none()) else { continue };
        let Some(stored) = &placement.stored_pose else { continue };
        let Some(model) = object.model.and_then(|model| models.get(model as usize)) else { continue };
        let keeps = match object.kind {
            ObjectType::Biped => object.placed.life == Life::PlacedDead,
            ObjectType::Crate | ObjectType::Weapon => true,
            ObjectType::Scenery | ObjectType::Equipment => {
                let Some(index) = object.definition else { continue };
                let Some(definition) = definitions.get(index as usize) else { continue };
                *still.entry(index).or_insert_with(|| stands_still(definition, &clips))
            }
            ObjectType::Vehicle
            | ObjectType::Machine
            | ObjectType::Control
            | ObjectType::Terminal
            | ObjectType::SoundScenery
            | ObjectType::Creature
            | ObjectType::Giant
            | ObjectType::EffectScenery
            | ObjectType::LightFixture
            | ObjectType::ArgDevice
            | ObjectType::Dispenser
            | ObjectType::Spawner
            | ObjectType::Garbage
            | ObjectType::Projectile
            | ObjectType::Placeholder => false,
        };
        if !keeps {
            continue;
        }
        object.pose = stored_pose_rows(&model.nodes, stored);
        if object.pose.is_none() {
            warnings.push(format!(
                "stored pose of {:?} {}: it is for {} nodes, the model has {}",
                placement.kind,
                placement.block_index,
                stored.node_count,
                model.nodes.len()
            ));
        }
    }
}

/// Whether scenery or equipment of `definition` is never animated.
fn stands_still(definition: &ObjectDefinition, clips: &ObjectClips) -> bool {
    let Some(chain) = clips.chain(definition) else { return true };
    definition.kind == ObjectType::Scenery && idle(&chain, definition.kind).is_none_or(|clip| chain.clip(clip).frame_count <= 1)
}

/// The skinning rows (object space, three a node) of `nodes` in the pose
/// `stored`: a node it does not name keeps its default rotation or place;
/// scale 1. `None` when it is for another number of nodes; the game loads
/// nothing then.
fn stored_pose_rows(nodes: &[RenderModelPreviewNode], stored: &StoredPose) -> Option<Arc<[[f32; 4]]>> {
    if usize::from(stored.node_count) != nodes.len() {
        return None;
    }
    let mut local: Vec<(RealQuaternion, RealVector3d)> = nodes
        .iter()
        .map(|node| {
            let [i, j, k, w] = node.bind_rotation;
            let [x, y, z] = node.bind_translation;
            (RealQuaternion { i, j, k, w }, RealVector3d { i: x, j: y, k: z })
        })
        .collect();
    for &(node, rotation) in &stored.nodes {
        if let Some(local) = local.get_mut(usize::from(node)) {
            local.0 = rotation;
        }
    }
    for &(node, translation) in &stored.translations {
        if let Some(local) = local.get_mut(usize::from(node)) {
            local.1 = translation;
        }
    }
    // A model lists a parent before its children.
    let mut worlds: Vec<(RealQuaternion, RealVector3d)> = Vec::with_capacity(nodes.len());
    let mut rows = Vec::with_capacity(nodes.len() * 3);
    for (node, (rotation, translation)) in nodes.iter().zip(local) {
        let parent = usize::try_from(node.parent).ok().and_then(|parent| worlds.get(parent)).copied();
        let (rotation, translation) = match parent {
            Some((turn, place)) => ((turn * rotation).normalized(), place + turn * translation),
            None => (rotation, translation),
        };
        worlds.push((rotation, translation));
        let world = Matrix4::from_loc_rot_scale(RealPoint3d { x: translation.i, y: translation.j, z: translation.k }, rotation, 1.0);
        let [a, b, c] = node.inverse_bind;
        let skin = world * Matrix4 { m: [a, b, c, [0.0, 0.0, 0.0, 1.0]] };
        rows.extend([skin.m[0], skin.m[1], skin.m[2]]);
    }
    Some(rows.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_frames_fall_inside_the_clip() {
        assert_eq!(HeldFrame::First.of(30), 0);
        assert_eq!(HeldFrame::Last.of(31), 30);
        assert_eq!(HeldFrame::Last.of(0), 0);
        assert_eq!(HeldFrame::FromEnd(4).of(37), 33);
        assert_eq!(HeldFrame::FromEnd(4).of(3), 0, "a short clip starts at 0");
        assert_eq!(HeldFrame::FromEnd(0).of(10), 9, "never past the last frame");
    }

    #[test]
    fn early_vehicles_choose_hatch_clips_and_later_vehicles_keep_idle() {
        let games = [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        let opening = [Opening::AsDefined, Opening::Closed, Opening::Opened];
        for (index, game) in games.into_iter().enumerate() {
            let rule = GameRules::of(Some(game)).objects.vehicles;
            let later = index >= 3;
            let expected = if later { [None; 3] } else { [Some("opening"), Some("closing"), Some("opening")] };
            assert_eq!(opening.map(|placed| parked_hatch(rule, placed)), expected, "{game:?}");
            assert_eq!(rule.idle_sleeps, later, "{game:?}");
        }
    }

    /// The generator [`HEAD`] draws 0 first.
    #[test]
    fn the_head_of_a_chain_is_drawn() {
        assert_eq!({ HEAD }.unit(), 0.0);
    }

    fn node(name: &str, parent: i16, place: [f32; 3], inverse_place: [f32; 3]) -> RenderModelPreviewNode {
        let [x, y, z] = inverse_place;
        RenderModelPreviewNode {
            name: name.to_owned(),
            parent,
            bind_rotation: [0.0, 0.0, 0.0, 1.0],
            bind_translation: place,
            inverse_bind: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z]],
        }
    }

    /// A node the pose does not name stands in its default place under its
    /// parent; a named one takes its own. A pose for another number of nodes
    /// is none.
    #[test]
    fn a_stored_pose_moves_the_nodes_it_names() {
        let nodes = [node("root", -1, [0.0; 3], [0.0; 3]), node("arm", 0, [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])];
        let stored = StoredPose { nodes: Vec::new(), translations: vec![(0, RealVector3d { i: 0.0, j: 0.0, k: 2.0 })], node_count: 2 };
        let rows = stored_pose_rows(&nodes, &stored).expect("two nodes");
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[5], [0.0, 0.0, 1.0, 2.0], "the arm goes with the root");
        assert_eq!(rows[3], [1.0, 0.0, 0.0, 0.0]);
        assert!(stored_pose_rows(&nodes[..1], &stored).is_none());
    }

    /// With `BLAM_TEST_H3EK`: the head of the idle chain a graph's slots reach,
    /// and its frames: the Forerunner ship's holds (1 frame), so it stands
    /// still and keeps a stored pose; the control: the ghost's chain has none.
    #[test]
    fn the_idle_lookup_finds_each_graphs_idle() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let clips = ObjectClips::new(&tags);
        let definition = |group: &[u8; 4], path: &str| tags.runtime::<ObjectDefinition>((group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let frames = |definition: &ObjectDefinition| {
            let chain = clips.chain(definition)?;
            idle(&chain, definition.kind).map(|clip| chain.clip(clip).frame_count)
        };
        let ship = definition(b"scen", r"objects\cinematics\forerunner\forerunner_ship\forerunner_ship");
        assert_eq!(frames(&ship), Some(1));
        assert!(stands_still(&ship, &clips), "a one-frame idle stands still");
        assert_eq!(frames(&definition(b"vehi", r"objects\vehicles\ghost\ghost")), None, "no idle on the ghost's chain");
    }

    /// With `BLAM_TEST_H3EK` (and `BLAM_TEST_H2EK` for the control): a biped
    /// placed dead without a stored pose rests in the first frame of the idle
    /// its graphs give it, from Halo 3 on; Halo 2's lies
    /// in its `landing_dead` near its end. A live one plays its idle.
    #[test]
    fn the_marine_rests_dead_in_its_idle_first_frame() {
        let dead = PlacedState { life: Life::PlacedDead, ..PlacedState::default() };
        for (game, path, frame) in [
            (GameId::Halo3, r"objects\characters\marine\marine", HeldFrame::First),
            (GameId::Halo2, r"objects\characters\marine\marine", HeldFrame::FromEnd(4)),
        ] {
            let Some(kit) = crate::tag_files::test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let marine = tags.runtime::<ObjectDefinition>((b"bipd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            let chain = ObjectClips::new(&tags).chain(&marine).expect("the marine's graphs");
            let RestBase::Held { clip, frame: held } = rest_animation(&marine, Some(&*chain), dead).base else { panic!("{game:?}: not held") };
            assert_eq!(held, frame, "{game:?}");
            let name = &chain.clip(clip).name;
            if game == GameId::Halo2 {
                // The kit's marine has only variants of it: `combat:landing_dead:var1`
                // and `:var2`.
                assert_eq!(name.split(':').nth(1), Some("landing_dead"), "{game:?}: {name}");
            } else {
                assert!(name.ends_with("idle"), "{game:?}: {name}");
                assert!(matches!(rest_animation(&marine, Some(&*chain), PlacedState::default()).base, RestBase::Idle(_)), "control: alive it plays");
            }
        }
    }
}
