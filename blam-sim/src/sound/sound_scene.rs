//! Preparing a scene's sound (spec §5.1): from a loaded level, or from a
//! standalone object, to an immutable [`SoundPlan`] — the owners that make
//! sound and their producers, every definition they name, the level's
//! environment, and what could not be read.
//!
//! Preparation runs off the UI thread and reads only through the shared tag
//! view ([`BackendTags`]: open documents first, reads recorded). It never
//! decodes audio.
//!
//! Owners come from `Level::objects` (the merged scenario's placements:
//! resources and child scenarios already composed, so H4 Valhalla's and
//! H2AMP Coagulation's audio children are included), including non-drawable
//! owners (sound scenery, meshless objects), then each one's selected model
//! variant's children (Halo 2 on, four levels, `create_variant_children`'s
//! rules). Each object definition's `attachments` block (Halo CE at the
//! root, later games under `object`) gives `lsnd` attachments with their
//! original row ordinal, marker, primary scale function name and the function
//! that switches them to their alternate loop (Reach's `load and cruise
//! sound`), and `effe` attachments whose effects make sound; `snd!` rows are not
//! autoplayed (spec §5.2; native.md §2). Sound scenery's volume and
//! override bounds come from its scenario element
//! ([`crate::sound::sound_scenery`]). Every `sound_looping` and every
//! `sound` is read once. A standalone object is its root at the origin
//! (kept even without a mesh), its selected variant's children (never
//! every preloaded variant), its animation graph's cues, its device
//! sounds. Every owner carries its model's default-pose markers under the
//! regions its variant draws (Halo CE's gbxmodel region permutations, Halo
//! 2 on the render model's: [`crate::objects::object_marker_table`]), in
//! object space, and whether they are known; a host that poses an owner
//! sends posed markers. Each `lsnd` attachment carries its scale functions'
//! rest values and gate from the owner's object functions at rest
//! (producer-state.md, vehicle-inputs.md); a variant child names the parent
//! marker it hangs from.
//! References: `composed-owners.md`, `preview-owners.md`, `host-owners.md`,
//! `producer-inventory.md`, `family-lifetimes.md`, `child-lifetime.md`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, affine_inverse, compose, frame};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_sampling::object_struct;
use crate::objects::object_attachments_halo1::halo1_device_power;
use crate::objects::object_definitions::{Halo3ObjectDefinition, tag_ref};
use crate::objects::object_definitions_reach::object_postprocess_bounding_sphere;
use crate::objects::object_functions::object_functions_halo1::{CeObjectFunctions, OUTPUTS, read_ce_object_functions};
use crate::objects::object_functions::{DeviceRestValues, FunctionRules, FunctionValues, ObjectFunction, ObjectFunctions, ParentValue, RestStep, halo3_rest_inputs, read_object_rest_definition, rest_step, rest_variant};
use crate::objects::object_marker_table::DefinitionMarkers;
use crate::objects::object_placement::{ObjectType, placement_transform};
use crate::objects::object_types::{object_group_tag, object_type_from_group_tag, object_type_of_group};
use crate::scenario::scenario::{Placement, PlacementSource};
use crate::scenario::scenario_edit::{EditTag, edit_tag_of, placement_paths, role_of};
use crate::scenario::scenario_lights::{element_in, elements_of};
use crate::scenario::scenario_zone_state::{Level, halo3_model_object_bounds};
use crate::sound::game_sound::{AnimationSounds, DeviceSounds, EffectSound, FootstepOutcome, FootstepPart, footstep_parts, read_animation_sounds, read_device_sounds, read_effect_sounds};
use crate::sound::looping_sound_definitions::{LoopingSoundDefinition, read_looping_sound};
use crate::sound::looping_sound_manager::SoundLookup;
use crate::sound::sound_classes::{SoundClasses, SoundGlobals};
use crate::sound::sound_commands::{SilenceReason, SoundSettings};
use crate::sound::sound_definitions::{SoundDefinition, SoundReadOptions, read_sound_definition};
use crate::sound::sound_environment_definitions::EnvironmentPlan;
use crate::sound::sound_media::MediaRef;
use crate::sound::sound_object_rtpcs::{ObjectRtpc, ObjectRtpcRows, plan_object_rtpcs, read_object_rtpc_rows};
use crate::sound::sound_object_sweeteners::{ObjectSweetener, ObjectSweetenerRow, plan_object_sweeteners, read_object_sweetener_rows};
use crate::sound::game_sound_spatialization::PlacementOverride;
use crate::sound::sound_scenery::{SoundVolume, element_sound};
use crate::tag_files::BackendTags;

/// Where an owner was found in this composition (spec §3.1 `Locator`):
/// used to match an owner across a rebuilt plan, never as permanent
/// identity on its own.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OwnerLocator {
    /// A scenario placement: the tag that holds it (the scenario, a resource
    /// or a child scenario, by path), its object type and block row.
    Placement { source: String, kind: ObjectTypeKey, block_index: u32 },
    /// A child attached to an owner: the parent and the attachment slot
    /// ordinal path from it.
    Child { parent: Box<OwnerLocator>, slot: u16 },
    /// A standalone object preview's root, by its tag path.
    Standalone { path: String },
    /// The listener's environment (background sound, room).
    Environment,
}

/// [`ObjectType`] as a hashable key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjectTypeKey(pub u8);

impl From<ObjectType> for ObjectTypeKey {
    fn from(kind: ObjectType) -> Self {
        ObjectTypeKey(kind as u8)
    }
}

/// One `lsnd` attachment on an owner.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedAttachment {
    /// The attachment's row in the object's `attachments` block (gaps kept).
    pub ordinal: u16,
    pub looping: String,
    pub marker: Option<String>,
    /// The object function that scales it.
    pub primary_scale: Option<String>,
    /// The object function that switches it to its alternate loop
    /// (`load_and_cruise_functions`). Never the attachment's `secondary
    /// scale`: every title makes a sound attachment's record from the
    /// primary scale alone (Halo 2 tag_test `0x866D20`, Ares
    /// `objects.cpp:10503`, Reach Sapien `0x141070910`).
    pub alternate_function: Option<String>,
    /// The authored rest value of `primary_scale`: the owner's object
    /// functions evaluated at rest (no driver, no script, the placement's
    /// variant, device position and power; `object_get_function_value`),
    /// `Some` only while the function is **active** at rest; `None` when
    /// it is inactive at rest or could not be evaluated (no scale, no
    /// functions read). An idle Warthog's `sound_engine_power` is `(0,
    /// inactive)` in every kit, so its engine loop stays off
    /// (producer-state.md, vehicle-inputs.md "Keep idle vehicles at the
    /// authored rest result").
    pub primary_rest: Option<f32>,
    /// The same for `alternate_function`.
    pub alternate_rest: Option<f32>,
    /// The function whose activity gates `primary_scale`: the scale
    /// function's own `turn off with` (Halo CE: the output it names, `A
    /// out`…), else the first found down its import / `scale by` chain.
    /// The Warthog engine's `driver_seat_occupied` is an enabling condition,
    /// not "off when someone sits down" (producer-state.md).
    ///
    /// For reports only: the scale function's own evaluation asks its gate,
    /// so `primary_rest` and a host's supplied value already carry it, and
    /// no title's sound code reads it beside the scale
    /// (`SoundWorld::activity_unavailable`).
    pub turn_off_with: Option<String>,
}

/// One owner that can make sound.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedOwner {
    pub locator: OwnerLocator,
    /// The object definition's tag path (`None` for the environment).
    pub definition: Option<String>,
    pub kind: Option<ObjectTypeKey>,
    pub name: Option<String>,
    /// `Level::objects` index, for the host to match poses; `None` for a
    /// standalone root (index 0 in its pose list) and children.
    pub level_object: Option<u32>,
    /// The owner's world transform at preparation (3×4, rows are the
    /// forward, left, up axes scaled, then the position).
    pub transform: [f32; 12],
    pub attachments: Vec<PlannedAttachment>,
    /// A sound scenery's volume and its element's distance and cone
    /// overrides ([`PlacementOverride`]: Halo 2 / 3 / ODST `override
    /// distance bounds`, Reach on `override distance parameters`, every
    /// title's `override cone angle bounds` and `override outer cone
    /// gain`).
    pub sound_scenery: Option<(SoundVolume, Option<PlacementOverride>)>,
    /// The animation graph whose cues it plays.
    pub animation_graph: Option<String>,
    /// The effects attached to it that make sound (by effect path).
    pub effects: Vec<String>,
    pub device: Option<DeviceSounds>,
    /// Its markers' frames in object space, by name (3×4), the first of
    /// each name, in the default pose under the regions its variant draws
    /// (Halo CE: its gbxmodel's region permutations; Halo 2 on: its render
    /// model's, [`crate::objects::object_marker_table`]); the sound world
    /// composes them with the owner's transform, and a host overrides them
    /// with posed markers.
    pub markers: Vec<(String, [f32; 12])>,
    /// Its node zero in object space at the default pose (3×4; Halo 2 on:
    /// its render model's first node,
    /// [`crate::objects::object_marker_table::node_zero_frame`]); `None`
    /// without a model or nodes, for Halo CE and for the environment. Where
    /// Halo 2, Halo 3 and ODST place a sound whose named marker the model
    /// cannot supply (family-lifetimes.md, "Native results": H2 "the marker
    /// routine filled the node-zero matrix"; H3 "supplied node zero from the
    /// object's node array"; ODST "as in H3"). A host composes it with the
    /// owner's transform into `OwnerPose::node_zero` (a variant child's,
    /// whose pose the host makes from its mount: Baboon
    /// `scene::child_poses`).
    pub node_zero: Option<[f32; 12]>,
    /// Whether `markers` are all the model has: its model was read, so a
    /// name missing from them is missing from the object
    /// (`SilenceReason::MissingMarker`), not merely unknown.
    pub markers_known: bool,
    /// A model variant child's mount: the parent marker it hangs from
    /// (`create_variant_children`'s `parent marker`; `None` for every other
    /// owner). At preparation `transform` is the parent's transform, then
    /// that marker's default-pose frame, then the inverse of the child's
    /// own `child marker`, so a host that poses the parent re-hangs the
    /// child at the posed parent marker by the same offset
    /// (`inverse(parent transform · parent marker) · transform`).
    pub parent_marker: Option<String>,
    /// The object definition's `model` tag path (Halo CE: its gbxmodel;
    /// Halo 2 on: its `.model`), no extension; `None` when it names none
    /// or for the environment. An animation cue's `model` reference filter
    /// compares with it (H4 / H2AMP, object-cues.md).
    pub model: Option<String>,
    /// The name of the model variant the owner is made as: the placement's
    /// or the preview's selection chosen by the shared rule
    /// ([`crate::models::models::choose_variant_index`]: an empty name its
    /// `default model variant`, else the model's first; Reach, Halo 4 and
    /// H2AMP retry the default for an unknown name), as the drawing and its
    /// rest functions choose it. `Some("")` when its model was read and no
    /// variant is chosen (the game's empty name); `None` when nothing of its
    /// model is known (the filter is then not applied). A cue's `variant`
    /// filter compares with it, as the Halo 4 cue callback compares the
    /// object's variant's name (`halo4_tag_test` `0x140E45920`; H2AMP
    /// `halo2a_tag_test` `0x140E449F0`; `chosen_variant_name`).
    pub variant: Option<String>,
    /// The definition's `material effects` (Halo CE: a biped's
    /// `footsteps`), no extension; `None` when it names none or for the
    /// environment. Beyond footsteps it is the table the game's contact
    /// producers (impacts, scrapes, rolling) read, which need a physics
    /// simulation the preview does not run: the world records that once per
    /// owner as `InputUnavailable` (spec §5.2; audit group 0 coverage #2).
    pub material_effects: Option<String>,
    /// A unit owner's own definition `flags` has `top level for AOE
    /// damage` (Halo 3, ODST, Reach `unit_flags`; Halo 4 / H2AMP
    /// `unit_flags_part1`; Halo CE and Halo 2 name no such option): the
    /// vehicle seat walk's climb stops at it (H4 `0x140E6B550` reads the
    /// climbing object's own `tag_get('unit', [object +8])` flags,
    /// `0x140E6B584`, `+468` mask `0x40000`; H2AMP `0x140E6A6B0`;
    /// `sound_combiners` module note "The vehicle seat walk",
    /// [`crate::sound::sound_combiners::SeatNode::top_level_for_aoe_damage`]).
    /// `false` for every owner that is no unit.
    pub top_level_for_aoe_damage: bool,
    /// A weapon its parent unit holds in a hand ([`HeldHand`]): planned as
    /// a child of the unit ([`OwnerLocator::Child`] at
    /// [`held_weapon_slot`]), mounted at the unit's hand marker by its grip
    /// (`parent_marker` is the hand marker), as the preview draws it
    /// (`units::readied_weapon_markers`, Halo CE `weapon_hold`). The game
    /// creates a held weapon by itself and attaches it to the unit (it is
    /// no model variant child, so it lacks `_object_created_with_parent_bit`:
    /// `sound_combiners` module note), and readies it in the unit's hands
    /// (`weapon_ready` H4 `0x140EA8880`; H2AMP `0x140EA72E0`, either hand:
    /// `SoundWorld::set_weapon_holder`); a host names its holder with
    /// `SoundWorld::set_weapon_holder`. `None` for every other owner.
    pub held: Option<HeldHand>,
}

impl PlannedOwner {
    /// Halo 2's object impulse tracker consults the unit animation state
    /// for bipeds and vehicles (`halo2_tag_test` `0x44C530`).
    pub fn supports_user_animation_location(&self, game: GameId) -> bool {
        game == GameId::Halo2 && (self.kind == Some(ObjectType::Biped.into()) || self.kind == Some(ObjectType::Vehicle.into()))
    }
}

/// Which hand of its unit a held weapon is in (the preview's weapon
/// pickers: the primary in the right hand, Halo 2 on the secondary in the
/// left; `objects::HeldWeapons`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeldHand {
    Primary,
    Secondary,
}

impl HeldHand {
    /// Whether it is the left hand's (`attach_weapon`'s `left_hand`).
    pub fn left_hand(self) -> bool {
        self == HeldHand::Secondary
    }
}

/// Halo 2: a placed root object's bounding sphere, the sphere it connects
/// to the map by (`halo2_tag_test` `0x869DB0`, the node-matrix update's
/// sphere step): the definition's `bounding offset` through the object's
/// node zero, radius `bounding radius` times the object's scale (`+48`,
/// `+60`); with `attach to clusters by dynamic sphere` and a `dynamic
/// light sphere radius` above zero, that centre moved by the `dynamic
/// light sphere offset` in world axes, untransformed, and that radius
/// instead (`+80`, `+92`). The chosen one is the object's `+64` / `+76`,
/// which `object_connect_to_map` (`0x8733E0`) locates.
///
/// A `bounding radius` of zero or less takes the model's `model object
/// data[0]` radius and offset as stored (no node-zero inverse), else zero
/// (the object definition's postprocess, `halo2_tag_test` `0x8DDFF3`).
/// **[traced, not followed: a crate whose physics sets object `+192 &
/// 0x40` takes its Havok body's sphere (`0x59CF10`); the preview runs no
/// physics]**.
///
/// Halo CE and Halo 3 to Reach plan theirs the same way, each from its own
/// postprocessed sphere (`halo1_definition_sphere`, `gen3_definition_sphere`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2RootSphere {
    /// The root's world transform at preparation (its placement's).
    pub transform: [f32; 12],
    /// Its node zero in object space at the default pose
    /// ([`PlannedOwner::node_zero`]'s source); `None`: the object's frame.
    pub node_zero: Option<[f32; 12]>,
    /// The bounding offset, in node-zero space.
    pub offset: [f32; 3],
    /// Added to the transformed offset in world axes: the dynamic light
    /// sphere offset when that sphere is the one used, else zero.
    pub shift: [f32; 3],
    /// The radius before the object's scale.
    pub radius: f32,
}

impl Halo2RootSphere {
    /// The sphere's world centre and radius with the root at `transform`
    /// and its node zero's world frame `node_zero`.
    pub fn world(&self, transform: &[f32; 12], node_zero: &[f32; 12]) -> ([f32; 3], f32) {
        let c = blam_tags::math::matrix_math::transform_point(node_zero, self.offset);
        ([c[0] + self.shift[0], c[1] + self.shift[1], c[2] + self.shift[2]], self.radius * blam_tags::math::matrix_math::max_axis_scale(transform))
    }
}

/// The rest evaluator a held weapon's functions fall back to for a name
/// they do not answer: none. A held weapon's `object_get_function_value`
/// never asks its unit: the parent walk runs only for an object with
/// `_object_created_with_parent_bit` (Ares `object_get_function_value`,
/// `objects.cpp:4076`: `!exists && flags.test(_object_created_with_parent_bit)
/// && parent_object_index != NONE`; H4 `object_get_function_value`
/// `0x140E43910` the same, object flags `+16` bit 24 (`0x1000000`), then
/// the parent at `+36`), which object creation sets only for an
/// `_object_source_parent` object (a model variant child: H4 `0x140E48050`
/// at `0x140E489A7`). The unit's inventory creates a held weapon by itself
/// and attaches it, so it lacks the bit (`sound_combiners` module note).
/// The weapon type's own exports read its owner unit for two names only
/// (Ares `weapon_compute_function_value`, `weapons.cpp:1827`:
/// `active_camouflage` the unit's, `flashlight_intensity` the unit's
/// `integrated_light_power` unless stowed); both rest at 0 in the preview
/// (no camouflage, no light), as the weapon's own type answers them. A
/// model variant child, by contrast, asks its parent ([`OwnerRest`]).
fn held_weapon_parent_rest() -> Option<Arc<OwnerRest>> {
    None
}

/// The exports of its unit that a held weapon's type gives as its own, for
/// a host that evaluates it live: `active_camouflage` (Halo 2
/// `halo2_tag_test` `0x8A0000`: the inventory unit's `+764`; Halo 3 Ares
/// `weapons.cpp:1827`). The later titles' exporters were not followed for
/// it, so there it stays at rest.
pub fn held_weapon_unit_exports(game: GameId) -> &'static [&'static str] {
    match game {
        GameId::Halo2 | GameId::Halo3 => &["active_camouflage"],
        _ => &[],
    }
}

/// The child slot a held weapon has under its unit: past any model variant
/// child's slot (those count up from 0 by the variant's `objects` rows), so
/// a held weapon never shares a locator with a variant child.
pub fn held_weapon_slot(hand: HeldHand) -> u16 {
    match hand {
        HeldHand::Primary => u16::MAX,
        HeldHand::Secondary => u16::MAX - 1,
    }
}

/// A note about the plan.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanDiagnostic {
    pub reason: SilenceReason,
    /// The tag or owner it is about.
    pub subject: String,
    pub detail: String,
}

/// The `material effects` actions a footstep contact can request
/// (`game_sound::footstep_action`, footfalls.md "Gait"): walk 0, run 1,
/// sprint 6.
pub const FOOTSTEP_ACTIONS: [usize; 3] = [0, 1, 6];

/// The actions `game`'s footsteps can request: Halo CE's gait byte picks
/// walk or run, Halo 3's tested path never sprints; H2, ODST and later add
/// sprint.
fn footstep_actions(game: GameId) -> &'static [usize] {
    match game {
        GameId::HaloCe | GameId::Halo3 => &FOOTSTEP_ACTIONS[..2],
        _ => &FOOTSTEP_ACTIONS,
    }
}

/// A footstep action's name, for diagnostics.
fn footstep_gait_name(action: usize) -> &'static str {
    match action {
        0 => "walk",
        1 => "run",
        6 => "sprint",
        _ => "other",
    }
}

/// The action a footstep cue in the animation `animation_name` requests:
/// `game_sound::footstep_action` with the gait the animation stands for.
/// The game decides by the unit's speed (H2 on: above 1.5 runs; footfalls.md
/// "Gait") and, for Halo CE, its gait byte; the preview plays animations in
/// place, so the animation's own mode is the speed it knows **\[inferred\]**
/// \[traced, not followed for Halo 3 and ODST: the foot key handler reads
/// the unit's translational velocity (object `+0x74`; Halo 3 MCC
/// `0x18037F74C`, ODST `0x140B071C0`), which the physics and the unit's
/// control give; an in-place clip has none. For a player's unit the
/// globals' `player information` speeds agree with the stand-in: every
/// `run` speed is above 1.5 (Halo 3 2.25 / 2.0 / 2.0, ODST 1.85 / 1.75 /
/// 1.75) and `walking speed` below it (0.512, 0.35); an AI unit's speed
/// comes from its actor's movement, which no loaded tag fixes\]:
/// an action token naming `sprint` sprints (at the measured sprint speed,
/// 2), one naming `run` or `move` (the titles' full-speed locomotion cycles,
/// e.g. `combat:rifle:move_front`) runs, anything else walks. Halo CE's
/// gait byte is not a speed: it is the unit's base seat
/// ([`halo_ce_base_seat_runs`]).
pub fn animation_footstep_action(game: GameId, animation_name: &str) -> usize {
    let (sprinting, running) = animation_gait(animation_name);
    let speed = if running { 2.0 } else { 0.0 };
    crate::sound::game_sound::footstep_action(game, speed, sprinting, halo_ce_base_seat_runs(animation_name))
}

/// Whether a Halo CE foot contact runs: the unit's base seat is `stand`
/// [traced: haloce_mcc_tag_test `0x8C4D70` requests the material effect
/// `unit +647 == 2` (run) else 0 (walk); `+647` is the base seat
/// (`unit_get_seat_label` `0x8D5BF0`: `asleep`, `alert`, `stand`,
/// `crouch`, `flee`, `flaming` at `0xC72B34`), which
/// `unit_set_or_test_seat_and_weapon_label` (`0x8D9F80`) sets to the index
/// of the unit label the unit animates under (case ignored: `0x508750`),
/// or −1 for a label that is none of them]. That label is the first word
/// of the animation's name (`stand rifle move-front`).
fn halo_ce_base_seat_runs(animation_name: &str) -> bool {
    animation_name.split_whitespace().next().is_some_and(|label| label.eq_ignore_ascii_case("stand"))
}

/// What an animation's action token says of its gait: `(sprinting,
/// running)` (`sprint`; `run` or `move`, or sprinting).
fn animation_gait(animation_name: &str) -> (bool, bool) {
    let action = animation_name.rsplit([':', ' ']).next().unwrap_or("").to_ascii_lowercase();
    let sprinting = action.contains("sprint");
    (sprinting, sprinting || action.contains("run") || action.contains("move"))
}

/// The footstep action a foot contact requests and whether the animation's
/// name stood in for the unit's speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FootstepGait {
    /// The material-effect action (`game_sound::footstep_action`).
    pub action: usize,
    /// No unit speed was supplied: the gait is the animation name's
    /// stand-in ([`animation_footstep_action`]), a preview override of the
    /// game's speed rule, to be labelled as such.
    pub preview_override: bool,
}

/// The gait of a footstep cue (footfalls.md "Gait"; audit recheck group 4
/// producers #15). With the unit's `speed` from the host, the game's rule
/// decides (`game_sound::footstep_action`: H2 on, speed² > 2.25 runs); the
/// animation's name then supplies only what the speed does not: Halo CE's
/// walk/run gait byte and the sprint input. Without a speed (an in-place
/// clip has no root motion), [`animation_footstep_action`] stands in and the
/// result is marked a preview override.
pub fn footstep_gait(game: GameId, animation_name: &str, speed: Option<f32>) -> FootstepGait {
    match speed.filter(|v| v.is_finite()) {
        Some(speed) => {
            let (sprinting, _) = animation_gait(animation_name);
            FootstepGait { action: crate::sound::game_sound::footstep_action(game, speed, sprinting, halo_ce_base_seat_runs(animation_name)), preview_override: false }
        }
        None => FootstepGait { action: animation_footstep_action(game, animation_name), preview_override: true },
    }
}

/// An immutable, shareable plan for one scene.
#[derive(Debug, Clone)]
pub struct SoundPlan {
    pub game: GameId,
    /// The kit's tags folder.
    pub tags_root: std::path::PathBuf,
    /// The host's revision when it asked for this plan.
    pub revision: u64,
    pub settings: SoundSettings,
    pub owners: Vec<PlannedOwner>,
    /// By lowercased path.
    pub sounds: HashMap<String, Arc<SoundDefinition>>,
    /// Wwise `snd!` paths with the cooldown flag, in instance order. A host
    /// with a native index supplies the flagged subsequence of that index
    /// here, including sounds outside `sounds`: those still reserve slots.
    /// A loose scene knows only its own registrations.
    pub wwise_cooldown_order: Vec<String>,
    pub loops: HashMap<String, Arc<LoopingSoundDefinition>>,
    pub animation_sounds: HashMap<String, Arc<AnimationSounds>>,
    pub effect_sounds: HashMap<String, Arc<Vec<EffectSound>>>,
    /// The footstep slots per global material and gait (keys: the
    /// lowercased material name and the `material effects` action,
    /// [`FOOTSTEP_ACTIONS`]; values: every non-`NONE` slot,
    /// `game_sound::footstep_parts`), for the preview's chosen footstep material:
    /// the first owner's own response table's (the standalone root's), else
    /// the global material's (Halo 3 on). Halo CE and Halo 2 have no global
    /// answer: their footsteps live on the biped (footfalls.md; Halo 2:
    /// `game_sound::footstep_outcome`). A gait with no row has no entry: the
    /// game does not fall back to walk.
    pub footsteps: HashMap<(String, usize), Vec<FootstepPart>>,
    /// The footstep slots per owner definition, material and gait (keys:
    /// the lowercased definition path and material name, and the action),
    /// from each biped's or unit's own table: Halo CE's `footsteps`, Halo 2
    /// on its `material effects` with the parent walk (footfalls.md #6/#7).
    pub owner_footsteps: HashMap<(String, String, usize), Vec<FootstepPart>>,
    /// ODST: the footstep material's rain substitute (lowercased names:
    /// the `globals` material's `footsteps in rain material name`), read
    /// into [`Self::footsteps`] / [`Self::owner_footsteps`] beside it. The
    /// world takes it while [`crate::sound::sound_world::SoundStep::raining`]
    /// (footfalls.md "ODST": concrete 104 names wet concrete 247; atmosphere
    /// flag `0x8` selected 247; with the flag clear or the override
    /// unavailable it stays 104). Empty for the other titles.
    pub rain_materials: HashMap<String, String>,
    pub classes: Arc<SoundClasses>,
    /// The global gains added to every class's sends and the `sound
    /// globals` mix and propagation tags ([`SoundGlobals`]; acoustic-dsp.md
    /// #17, #23, #24).
    pub sound_globals: Arc<SoundGlobals>,
    pub environment: Option<Arc<EnvironmentPlan>>,
    /// Every recording any definition names.
    pub media: Vec<Arc<MediaRef>>,
    pub diagnostics: Vec<PlanDiagnostic>,
    /// Every tag read, `group:path`, for invalidation.
    pub dependencies: Vec<String>,
    /// The level's scenario tag path (`None` for a standalone object): the
    /// Wwise session's scenario bank demand (`SoundOp::LoadBanks`).
    pub scenario: Option<String>,
    /// A level's obstruction geometry (structure collision, portals, seams
    /// and doors): the world asks it for each placed voice's obstruction
    /// and occlusion. `None` for a standalone object.
    pub obstruction: Option<Arc<crate::sound::sound_obstruction::ObstructionWorld>>,
    /// The level's active zone set when the load selected one (`None`: a
    /// single BSP or a standalone object): the scenario bank demand's zone
    /// set (`SoundOp::LoadBanks`).
    pub zone_set: Option<u32>,
    /// Halo 2: the one remastered-only sound legacy mode still plays
    /// ([`crate::sound::game_sound::halo2_legacy_exempt_sound`]: globals
    /// `custom references[1]`, `halo2_tag_test` `0x4D1A50`); `None`
    /// elsewhere.
    pub halo2_legacy_exempt: Option<String>,
    /// Halo CE to Reach levels: each placed root object's bounding sphere
    /// ([`Halo2RootSphere`]), by its locator, the sphere its sound sources'
    /// cluster is found from (`SoundWorld`'s root location). Empty for a
    /// standalone object and the Wwise titles.
    pub halo2_root_spheres: HashMap<OwnerLocator, Halo2RootSphere>,
    /// Halo 3, ODST, Reach levels: the active BSPs' water volumes, for the
    /// listener's medium when the host supplies none (Ares
    /// `sound_manager.cpp:3246`: `listener->underwater =
    /// scenario_position_underwater(listener position)`;
    /// [`crate::sound::sound_world::listener_underwater`]). `None` for a
    /// standalone object and the other titles.
    pub water: Option<Arc<crate::physics::water_physics::WaterVolumes>>,
    /// Halo 4 / H2AMP: each owner's `Sound RTPCs` rows with their targets
    /// and rest values ([`crate::sound::sound_object_rtpcs`]), by owner
    /// locator; an owner without rows has no entry.
    pub object_rtpcs: HashMap<OwnerLocator, Arc<Vec<ObjectRtpc>>>,
    /// Halo 4 / H2AMP: each owner's playable `Sound Sweeteners` rows with
    /// their rest values ([`crate::sound::sound_object_sweeteners`]), by
    /// owner locator; an owner without rows has no entry.
    pub object_sweeteners: HashMap<OwnerLocator, Arc<Vec<ObjectSweetener>>>,
    /// The functions a model variant child reads for its sound that its own
    /// definition does not answer, each with the ancestor that does, by the
    /// child's locator: lowercase names, each once ([`function_sources`]).
    /// The world reads such a name's live value from that ancestor
    /// (`SoundWorld`'s function resolution); its rest value is already the
    /// ancestor's ([`PlannedAttachment::primary_rest`]). The ancestor is
    /// the one whose definition answers, whether or not it is an owner: a
    /// silent intermediate variant child is named by its locator, and a
    /// host supplies its values with
    /// `SoundWorld::set_object_functions` ([`Self::nested_functions`]).
    /// An owner that answers everything it reads, a held weapon and every
    /// Halo CE owner have no entry.
    pub function_sources: HashMap<OwnerLocator, Vec<(String, OwnerLocator)>>,
}

impl SoundPlan {
    /// An empty plan (no owners).
    pub fn empty(game: GameId) -> Self {
        SoundPlan {
            game,
            tags_root: std::path::PathBuf::new(),
            revision: 0,
            settings: SoundSettings::default(),
            owners: Vec::new(),
            sounds: HashMap::new(),
            wwise_cooldown_order: Vec::new(),
            loops: HashMap::new(),
            animation_sounds: HashMap::new(),
            effect_sounds: HashMap::new(),
            footsteps: HashMap::new(),
            owner_footsteps: HashMap::new(),
            rain_materials: HashMap::new(),
            classes: Arc::new(SoundClasses::empty(game)),
            sound_globals: Arc::new(SoundGlobals::default()),
            environment: None,
            media: Vec::new(),
            diagnostics: Vec::new(),
            dependencies: Vec::new(),
            scenario: None,
            obstruction: None,
            zone_set: None,
            halo2_legacy_exempt: None,
            halo2_root_spheres: HashMap::new(),
            water: None,
            object_rtpcs: HashMap::new(),
            object_sweeteners: HashMap::new(),
            function_sources: HashMap::new(),
        }
    }

    /// The function names a host supplies on the owner at `locator` for its
    /// model variant children ([`Self::function_sources`]: each name a child
    /// asks this owner for), lowercase, each once, in plan order. A host
    /// asks its simulation for these beside the owner's own attachments'
    /// names, so a turret's loop that reads its vehicle's function hears
    /// the vehicle's live value.
    pub fn functions_answered_for_children(&self, locator: &OwnerLocator) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for owner in &self.owners {
            for (name, source) in self.function_sources.get(&owner.locator).map_or(&[][..], Vec::as_slice) {
                if source == locator && !out.contains(name) {
                    out.push(name.clone());
                }
            }
        }
        out
    }

    /// The function names a host evaluates on `owner` itself for its own
    /// sound: every one it reads (`owner_function_names`) but those an
    /// ancestor answers ([`Self::function_sources`]).
    pub fn functions_read_by(&self, owner: &PlannedOwner) -> Vec<String> {
        let mut names = owner_function_names(owner, self.object_rtpcs.get(&owner.locator).map(|rows| rows.as_slice()), self.object_sweeteners.get(&owner.locator).map(|rows| rows.as_slice()));
        if let Some(answered) = self.function_sources.get(&owner.locator) {
            names.retain(|name| !answered.iter().any(|(known, _)| known == name));
        }
        names
    }

    /// The names a host evaluates on each object it has no pose of its own
    /// for, by locator (`SoundWorld::set_object_functions`), lowercase, each
    /// once: a model variant child's or a held weapon's own
    /// ([`Self::functions_read_by`]), and those any other object than a
    /// planned root answers for its children, owner or not
    /// ([`Self::functions_answered_for_children`]).
    pub fn nested_functions(&self) -> Vec<(OwnerLocator, Vec<String>)> {
        let mut out: Vec<(OwnerLocator, Vec<String>)> = Vec::new();
        let mut rows: HashMap<&OwnerLocator, usize> = HashMap::new();
        let mut roots: HashSet<&OwnerLocator> = HashSet::new();
        for owner in &self.owners {
            if matches!(owner.locator, OwnerLocator::Child { .. }) {
                rows.insert(&owner.locator, out.len());
                out.push((owner.locator.clone(), self.functions_read_by(owner)));
            } else {
                roots.insert(&owner.locator);
            }
        }
        for owner in &self.owners {
            for (name, source) in self.function_sources.get(&owner.locator).map_or(&[][..], Vec::as_slice) {
                if roots.contains(source) {
                    continue;
                }
                let row = *rows.entry(source).or_insert_with(|| {
                    out.push((source.clone(), Vec::new()));
                    out.len() - 1
                });
                if !out[row].1.contains(name) {
                    out[row].1.push(name.clone());
                }
            }
        }
        out.retain(|(_, names)| !names.is_empty());
        out
    }

    /// Every ancestor [`Self::function_sources`] names, each once, in plan
    /// order, owner or not, each asked for
    /// [`Self::functions_answered_for_children`].
    pub fn answering_ancestors(&self) -> Vec<OwnerLocator> {
        let mut out: Vec<OwnerLocator> = Vec::new();
        for owner in &self.owners {
            for (_, source) in self.function_sources.get(&owner.locator).map_or(&[][..], Vec::as_slice) {
                if !out.contains(source) {
                    out.push(source.clone());
                }
            }
        }
        out
    }

    pub fn looping(&self, path: &str) -> Option<Arc<LoopingSoundDefinition>> {
        self.loops.get(&path.to_ascii_lowercase()).cloned()
    }

    /// Add a definition (preparation and tests).
    pub fn insert_sound(&mut self, sound: Arc<SoundDefinition>) {
        for m in &sound.media {
            if !self.media.iter().any(|x| x.id == m.id) {
                self.media.push(Arc::clone(m));
            }
        }
        let key = sound.path.to_ascii_lowercase();
        if matches!(self.game, GameId::Halo4 | GameId::Halo2Amp) {
            let was_flagged = self.sounds.get(&key).is_some_and(|s| s.events.cooldown);
            if !was_flagged && sound.events.cooldown {
                self.wwise_cooldown_order.push(key.clone());
            } else if was_flagged && !sound.events.cooldown {
                self.wwise_cooldown_order.retain(|path| !path.eq_ignore_ascii_case(&key));
            }
        }
        self.sounds.insert(key, sound);
    }

    pub fn insert_looping(&mut self, looping: Arc<LoopingSoundDefinition>) {
        self.loops.insert(looping.path.to_ascii_lowercase(), looping);
    }
}

impl SoundLookup for SoundPlan {
    fn sound(&self, path: &str) -> Option<Arc<SoundDefinition>> {
        self.sounds.get(&path.to_ascii_lowercase()).cloned()
    }

    fn classes(&self) -> &SoundClasses {
        &self.classes
    }

    fn looping(&self, path: &str) -> Option<Arc<LoopingSoundDefinition>> {
        SoundPlan::looping(self, path)
    }
}

/// A standalone object to prepare.
#[derive(Debug, Clone)]
pub struct ObjectSceneInput<'a> {
    /// The object's tag group name and path (`sound_scenery`, `scenery`,
    /// `biped` …).
    pub group: &'a str,
    pub path: &'a str,
    /// The loaded object, when the host loaded it (its attached children,
    /// variants, markers).
    pub loaded: Option<&'a crate::models::models::LoadedObject>,
    /// The selected variant.
    pub variant: Option<&'a str>,
    /// The animation graph the preview plays, if any.
    pub animation_graph: Option<&'a str>,
    /// The weapons the object holds as the preview draws them, by tag path:
    /// `[primary, secondary]` (`objects::HeldWeapons`: Halo 2 on a biped's
    /// picked weapons, `attach_unit_weapons`; Halo CE the weapon
    /// `load_ce_object` hangs in the unit's hand, a biped's picked one or
    /// another unit's first, `CeObjectData::attached`). Each is planned as
    /// a sound owner under the root ([`PlannedOwner::held`]). Only a unit
    /// holds one (Halo 2 on: only a biped, as the drawing attaches them);
    /// any other root's are ignored.
    pub held_weapons: [Option<&'a str>; 2],
}

/// What to prepare.
#[derive(Debug, Clone)]
pub enum SceneInput<'a> {
    /// A loaded level (scenario preview).
    Level(&'a Level),
    /// A standalone object (object preview), at the origin.
    Object(ObjectSceneInput<'a>),
}

#[derive(Debug, Clone, Default)]
pub struct PrepareOptions {
    pub settings: SoundSettings,
    /// The host's revision, carried into every resource stamp.
    pub revision: u64,
}

/// A prepared scene.
#[derive(Debug, Clone)]
pub struct PreparedSoundScene {
    pub plan: Arc<SoundPlan>,
}

/// Why nothing could be prepared at all (a partial failure is a
/// diagnostic in the plan instead).
#[derive(Debug, Clone, PartialEq)]
pub enum SceneLoadError {
    /// The game has no classic sound path and no Wwise path yet.
    UnsupportedGame(GameId),
    /// The root object would not read.
    MissingRoot(String),
}

impl std::fmt::Display for SceneLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SceneLoadError::UnsupportedGame(game) => write!(f, "no sound engine for {game:?}"),
            SceneLoadError::MissingRoot(path) => write!(f, "the object {path} would not read"),
        }
    }
}


/// Whether `game` has a sound path at all: the classic engine (Halo CE
/// through Reach) or the Wwise games (Halo 4, H2AMP), whose loops and
/// sounds the world posts as Wwise events (Baboon `docs/wwise-execution.md`).
pub fn has_sound_engine(game: GameId) -> bool {
    matches!(game, GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
}

/// Prepare `scene`'s sound plan. See the module documentation.
pub fn prepare_sound_scene(tags: &BackendTags, scene: SceneInput<'_>, options: &PrepareOptions) -> Result<PreparedSoundScene, SceneLoadError> {
    let game = tags.game();
    if !has_sound_engine(game) {
        return Err(SceneLoadError::UnsupportedGame(game));
    }
    let first_read = tags.read_count();
    let scenario = match &scene {
        SceneInput::Level(level) => Some(level.scenario.path.as_str()),
        SceneInput::Object(_) => None,
    };
    let mut prep = Preparation::new(tags, game, options, scenario);
    match scene {
        SceneInput::Level(level) => prep.level(level),
        SceneInput::Object(input) => prep.object(&input)?,
    }
    if let Some(material) = options.settings.footstep_material.as_deref() {
        prep.footstep(material);
        // ODST's rain substitute, read beside it (footfalls.md "ODST").
        if let Some(rain) = crate::sound::game_sound::rain_footstep_material(tags, material)
            && !rain.eq_ignore_ascii_case(material)
        {
            prep.footstep(&rain);
            prep.plan.rain_materials.insert(material.to_ascii_lowercase(), rain.to_ascii_lowercase());
        }
    }
    let mut plan = prep.plan;
    plan.diagnostics = dedup_diagnostics(std::mem::take(&mut plan.diagnostics));
    plan.dependencies = plan_dependencies(&tags.reads(), first_read);
    Ok(PreparedSoundScene { plan: Arc::new(plan) })
}

// ---------------------------------------------------------------------------
// Pure helpers

/// Every [`SilenceReason`], for reading a reason label off a note.
const REASONS: [SilenceReason; 32] = [
    SilenceReason::NoTrigger,
    SilenceReason::InputUnavailable,
    SilenceReason::Disabled,
    SilenceReason::InvalidOwner,
    SilenceReason::MissingMarker,
    SilenceReason::MissingTag,
    SilenceReason::BankPending,
    SilenceReason::BankUnavailable,
    SilenceReason::UnsupportedVersion,
    SilenceReason::UnknownEvent,
    SilenceReason::EmptyEvent,
    SilenceReason::MissingTarget,
    SilenceReason::MissingMedia,
    SilenceReason::UnsupportedCodec,
    SilenceReason::CorruptData,
    SilenceReason::Starved,
    SilenceReason::TimedOut,
    SilenceReason::GameLimit,
    SilenceReason::HostBudget,
    SilenceReason::Stale,
    SilenceReason::Cancelled,
    SilenceReason::NaturalEnd,
    SilenceReason::DeviceLost,
    SilenceReason::Retired,
    SilenceReason::Expired,
    SilenceReason::MissingExternalSource,
    SilenceReason::MissingPackageEntry,
    SilenceReason::ShortRead,
    SilenceReason::SeekFailed,
    SilenceReason::LoadRejected,
    SilenceReason::MissingLanguage,
    SilenceReason::EmptyChunks,
];

/// A definition note that starts with a reason label (`MissingTag: …`,
/// `UnsupportedCodec …`): the reason and the rest. A note without one is a
/// trace line, not a diagnostic.
pub fn note_reason(note: &str) -> Option<(SilenceReason, &str)> {
    let note = note.trim_start();
    REASONS.iter().find_map(move |&reason| {
        let rest = note.strip_prefix(reason.label())?;
        let boundary = rest.chars().next().is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
        boundary.then(|| (reason, rest.trim_start_matches([':', '-', ',', ' ']).trim_end()))
    })
}

/// A device reader's notes ([`DeviceSounds::notes`],
/// `game_sound::read_device_sounds`) as plan diagnostics on `device`: a
/// note that leads with a reason label keeps it ([`note_reason`]); the
/// others name a reference the reader left out because the game does not
/// play it as authored (a `sound_combiner` on the emitter post, which reads
/// it as a sound — H4 `0x14020CF80` → `0x140204DF0`; or on the device sound
/// helper `0x140F2BE40`, which posts only `snd!` and `effe`), the same
/// reason [`crate::sound::sound_combiners::resolve_sweetener_combiners`]
/// gives an emitter post of a combiner: `UnsupportedVersion`.
pub fn device_note_diagnostics(device: &str, notes: &[String]) -> Vec<PlanDiagnostic> {
    notes
        .iter()
        .map(|note| {
            let (reason, detail) = note_reason(note).unwrap_or((SilenceReason::UnsupportedVersion, note.trim()));
            PlanDiagnostic { reason, subject: device.to_owned(), detail: detail.to_owned() }
        })
        .collect()
}

/// An attachment's scale function as stored: a string id (Halo 2 on) or
/// Halo CE's function enum option (`A in` …); `None` for empty or `none`.
pub fn scale_function_name(raw: Option<String>) -> Option<String> {
    let raw = raw?;
    let name = raw.trim();
    (!name.is_empty() && !name.eq_ignore_ascii_case("none")).then(|| name.to_owned())
}

/// `path` without a trailing `.extension` when it is one of `extensions`
/// (references normally store none; a host may pass one).
pub fn strip_tag_extension(path: &str, extensions: &[&str]) -> String {
    let path = path.trim();
    match path.rsplit_once('.') {
        Some((stem, ext)) if extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)) => stem.to_owned(),
        _ => path.to_owned(),
    }
}

/// Whether a cue's tag names a `sound_looping` (by its extension) and the
/// path to read.
pub fn cue_target(path: &str) -> (bool, String) {
    let trimmed = path.trim();
    let looping = trimmed.rsplit_once('.').is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("sound_looping"));
    (looping, strip_tag_extension(trimmed, &["sound_looping", "sound"]))
}

/// The reads from `from` on (all of them if the record was taken since),
/// once each, case-insensitively, in first-read order.
pub fn plan_dependencies(reads: &[String], from: usize) -> Vec<String> {
    let reads = reads.get(from..).unwrap_or(reads);
    let mut seen = std::collections::HashSet::new();
    reads.iter().filter(|r| seen.insert(r.to_ascii_lowercase())).cloned().collect()
}

/// Diagnostics once each, in first order.
fn dedup_diagnostics(diagnostics: Vec<PlanDiagnostic>) -> Vec<PlanDiagnostic> {
    let mut seen = std::collections::HashSet::new();
    diagnostics.into_iter().filter(|d| seen.insert((d.reason, d.subject.clone(), d.detail.clone()))).collect()
}

/// A device's effect entry: whichever side is a tag path (the second when
/// both or neither look like one).
fn device_effect_path((a, b): &(String, String)) -> &str {
    let is_path = |s: &str| s.contains('\\') || s.contains('/');
    if !is_path(b) && is_path(a) { a } else { b }
}

/// The device types whose transitions make sound (spec §5.2).
fn is_sound_device(kind: ObjectType) -> bool {
    matches!(kind, ObjectType::Machine | ObjectType::Control | ObjectType::Terminal)
}

/// `create_variant_children`'s depth limit (`object_placement.rs`).
const MAX_CHILD_DEPTH: u8 = 4;

// ---------------------------------------------------------------------------
// Preparation

/// What an object definition gives the sound plan, read once per tag.
#[derive(Default)]
struct OwnerDefinition {
    /// Its `lsnd` attachments, with their original rows.
    attachments: Vec<PlannedAttachment>,
    /// Its `effe` attachments, once each.
    effects: Vec<String>,
    /// Halo CE's `animation graph`, else the model's `animation`.
    animation_graph: Option<String>,
    /// The model's variants and their `objects` (Halo 2 on), with the
    /// object's `default model variant`: the variant lookup rules of
    /// [`Halo3ObjectDefinition::variant_children`].
    lookup: Halo3ObjectDefinition,
    /// The footstep table: Halo CE's biped `footsteps`, Halo 2 on the
    /// object's `material effects` (`.material_effects` path, no extension).
    material_effects: Option<String>,
    /// Halo 2 on: the object's `sweetener size` (0 small, 1 medium, 2
    /// large; `default` medium from Halo 3 on
    /// ([`default_sweetener_is_medium`]), else `None`), the size of its footsteps' sweetener
    /// slot (H4 biped handler `0x140F102E0` passes the definition's size).
    sweetener_size: Option<usize>,
    /// Its object functions, for its attachments' rest values.
    functions: Option<DefinitionFunctions>,
    /// Its `model` reference's path (any model group), no extension.
    model: Option<String>,
    /// Its `.model` (Halo 2 on) was read, so `lookup`'s variant names are
    /// the model's whole `variants` block (an empty one: the model has no
    /// variants), not merely unknown ([`chosen_variant_name`]).
    model_read: bool,
    /// Halo 4 / H2AMP: its `Sound RTPCs` rows and attachment count.
    rtpcs: ObjectRtpcRows,
    /// Halo 4 / H2AMP: its `Sound Sweeteners` rows.
    sweeteners: Vec<ObjectSweetenerRow>,
    /// A unit's `unit` struct `flags` has `top level for AOE damage`
    /// ([`PlannedOwner::top_level_for_aoe_damage`]).
    top_level_for_aoe_damage: bool,
    /// Halo CE to Reach: its bounding sphere as the game connects it to the
    /// map ([`Halo2RootSphere`], placed by `add_owner`); `None` for the
    /// Wwise titles.
    halo2_sphere: Option<Halo2RootSphere>,
}

/// An object definition's functions, read once for their rest values.
enum DefinitionFunctions {
    /// Halo CE: `A out`…`D out` from the `A in`…`D in` the type exports.
    Ce(Arc<CeObjectFunctions>),
    /// Halo 2 on: the named functions with the type's exporters (Halo 2's
    /// `read_object_functions`, the gen3 families' rest exporters), as the
    /// effect clock reads them (`SceneryFunctions::read` / `read_halo2`).
    Named(Arc<ObjectFunctions>),
}

/// Where an owner stands for its functions at rest.
#[derive(Debug, Clone, Copy, Default)]
struct RestPlace {
    /// Its `Level::objects` index: the handle `random_constant` hashes and
    /// Halo CE's 57-ticks-a-datum clock offset stand in for (0 for a
    /// standalone root; a variant child takes its root's).
    object: u32,
    /// Halo 2 on: a placed device's position and power at rest
    /// (`device_rest`, as `SceneryFunctions::inputs` reads them).
    device: Option<DeviceRestValues>,
    /// Halo CE: a placed device's power (`halo1_device_power`) and
    /// position (`CreatedObject::device_position`), as
    /// `object_definitions_halo1::function_state` reads them.
    ce_power: Option<f32>,
    ce_position: Option<f32>,
}

/// One owner's functions evaluated at rest.
enum RestFunctions {
    /// Halo CE: the four outputs and which are on.
    Ce { outputs: [f32; 4], active: [bool; 4], turn_off_with: [Option<usize>; 4] },
    Named { functions: Arc<ObjectFunctions>, inputs: FunctionValues, object: u32 },
}

/// An owner's rest evaluator: its own functions, and a variant child's
/// parent for any name it does not answer itself
/// (`LevelObjects::function_at_rest`: "a model variant's child asks its
/// parent for any other name").
#[derive(Default)]
struct OwnerRest {
    own: Option<RestFunctions>,
    parent: Option<Arc<OwnerRest>>,
}

/// How deep a `turn off with` search follows a function's import and
/// `scale by` (the evaluator's own chain limit is of this order).
const DEEPEST_GATE: usize = 8;

impl OwnerRest {
    /// `variant`: the index of the model variant the object is made as and
    /// the model's variant count (`None`: no variant), chosen by
    /// [`crate::models::models::choose_variant_index`], the one rule the
    /// drawing uses too ([`Halo3ObjectDefinition::variant_index`]).
    fn new(functions: Option<&DefinitionFunctions>, place: RestPlace, variant: Option<(usize, usize)>, parent: Option<Arc<OwnerRest>>) -> Self {
        let own = functions.map(|f| match f {
            DefinitionFunctions::Ce(functions) => {
                // `function_state`: the type's resting inputs, a device's
                // power and position as the scenario places it, the clock
                // 57 ticks a datum on (`object_compute_function_values`).
                let mut inputs = functions.inputs;
                for (slot, name) in functions.input_names.iter().enumerate() {
                    match name.as_deref() {
                        Some("power") => inputs[slot] = place.ce_power.unwrap_or(inputs[slot]),
                        Some("position") => inputs[slot] = place.ce_position.unwrap_or(inputs[slot]),
                        _ => {}
                    }
                }
                let clock = 57.0 * place.object as f32 / crate::game::game_rules::HALO1_TICK_RATE;
                let (outputs, active) = functions.outputs_active(&inputs, clock);
                let mut turn_off_with = [None; 4];
                for (slot, function) in functions.functions.iter().take(4).enumerate() {
                    turn_off_with[slot] = function.turn_off_with.filter(|other| *other < OUTPUTS.len());
                }
                RestFunctions::Ce { outputs, active, turn_off_with }
            }
            DefinitionFunctions::Named(functions) => {
                // `SceneryFunctions::inputs`: the variant the object is made
                // as (the shared variant choice), the device state.
                let inputs = halo3_rest_inputs(place.object, variant, place.device);
                RestFunctions::Named { functions: Arc::clone(functions), inputs, object: place.object }
            }
        });
        Self { own, parent }
    }

    /// `object_get_function_value` of `name` at rest, time 0: its value and
    /// whether it is on; `None` when nothing here can answer it.
    fn value(&self, name: &str) -> Option<(f32, bool)> {
        match &self.own {
            Some(RestFunctions::Ce { outputs, active, .. }) => {
                let slot = OUTPUTS.iter().position(|o| o.eq_ignore_ascii_case(name.trim()))?;
                Some((outputs[slot], active[slot]))
            }
            _ => match self.step(name)? {
                RestStep::Value(value, on) => Some((value, on)),
                RestStep::AskParent => self.parent.as_ref()?.value(name),
            },
        }
    }

    /// The shared rest step (`object_functions::rest_step`) at this owner:
    /// its named functions (or none read) at its place, asking its parent
    /// when it has one; `None` with neither functions nor a parent
    /// (nothing here can answer).
    fn step(&self, name: &str) -> Option<RestStep> {
        let ask = |name: &str| self.parent.as_ref().and_then(|parent| parent.value(name)).unwrap_or((0.0, false));
        let parent: Option<ParentValue<'_>> = if self.parent.is_some() { Some(&ask) } else { None };
        match &self.own {
            Some(RestFunctions::Named { functions, inputs, object }) => Some(rest_step(Some(functions), name, || inputs, 0.0, *object, parent)),
            Some(RestFunctions::Ce { .. }) => None,
            None => parent.is_some().then(|| rest_step(None, name, FunctionValues::new, 0.0, 0, parent)),
        }
    }

    /// How many parents up `object_get_function_value` finds `name`: 0
    /// when this owner answers it itself, 1 its parent, and so on; `None`
    /// when nothing up the chain can answer it (no functions read). The
    /// same walk as [`Self::value`]: a named owner answers a name its
    /// definition makes (`ObjectFunctions::answers`: `""`, `one`, `zero`,
    /// a type export, a function or switch) and asks its parent for any
    /// other only when it has one, i.e. when it is a model variant child
    /// (`_object_created_with_parent_bit`: Ares `object_get_function_value`
    /// `objects.cpp:4076`; Halo 2 `halo2_tag_test` `0x86F2F0`, object
    /// flags `+4` mask `0x4000000` then the parent at `+20`, a bit only
    /// `object_create_children` `0x86D8A0` sets; Reach `reach_tag_test`
    /// `0x140D47160`, `+4` mask `0x2000000`, parent `+20`; Halo 4
    /// `0x140E43910` and H2AMP `halo2a_tag_test` `0x140E429E0`, `+16` bit
    /// 24, parent `+36`). Halo CE answers its four outputs itself and has
    /// no parent walk (`haloce_mcc_tag_test` `0x803500` reads the object's
    /// own output slot at `+240` and its active bits at `+223`).
    fn answering_depth(&self, name: &str) -> Option<usize> {
        match &self.own {
            Some(RestFunctions::Ce { .. }) => Some(0),
            _ => match self.step(name)? {
                RestStep::Value(..) => Some(0),
                RestStep::AskParent => self.parent.as_ref()?.answering_depth(name).map(|depth| depth + 1),
            },
        }
    }

    /// The function whose activity gates `name` (see
    /// [`PlannedAttachment::turn_off_with`]).
    fn gate(&self, name: &str) -> Option<String> {
        match &self.own {
            Some(RestFunctions::Ce { turn_off_with, .. }) => {
                let slot = OUTPUTS.iter().position(|o| o.eq_ignore_ascii_case(name.trim()))?;
                turn_off_with[slot].map(|other| OUTPUTS[other].to_owned())
            }
            Some(RestFunctions::Named { functions, .. }) => match self.step(name)? {
                RestStep::Value(..) => function_gate(functions, name, 0),
                RestStep::AskParent => self.parent.as_ref()?.gate(name),
            },
            None => self.parent.as_ref()?.gate(name),
        }
    }
}

/// The `turn off with` of the function that answers `name`
/// (`object_function_get_function_value`: Halo 2's last of a name, the gen3
/// families' first), else the first down its chain: the gen3 families read
/// another function for its import and `scale by`, whose activity carries
/// into this one's; Halo 2 reads only `scale by` that way (its import is
/// what the type exports).
fn function_gate(functions: &ObjectFunctions, name: &str, depth: usize) -> Option<String> {
    if depth > DEEPEST_GATE || name.is_empty() || name == "one" || name == "zero" || functions.type_exports(name) {
        return None;
    }
    let named = |function: &&ObjectFunction| function.export == name;
    let function = match functions.rules {
        FunctionRules::LastOfNameStands => functions.functions.iter().rev().find(named),
        FunctionRules::FirstOfNameAnswers => functions.functions.iter().find(named),
    }?;
    if !function.turn_off_with.is_empty() {
        return Some(function.turn_off_with.clone());
    }
    let import = match functions.rules {
        FunctionRules::FirstOfNameAnswers => function_gate(functions, &function.import, depth + 1),
        FunctionRules::LastOfNameStands => None,
    };
    import.or_else(|| function_gate(functions, &function.scale_by, depth + 1))
}

/// The object function names `owner`'s sound reads, lowercase, each once:
/// its attachments' `primary scale` (whose value carries its `turn off
/// with`) and alternate function, its `Sound RTPCs` and its `Sound
/// Sweeteners` rows' functions (Halo 4 / H2AMP). Empty names are left out
/// (`""` is the constant one).
fn owner_function_names(owner: &PlannedOwner, rtpcs: Option<&[ObjectRtpc]>, sweeteners: Option<&[ObjectSweetener]>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let attachments = owner.attachments.iter().flat_map(|a| [a.primary_scale.as_deref(), a.alternate_function.as_deref()]).flatten();
    let rows = rtpcs.unwrap_or_default().iter().map(|r| r.function.as_str()).chain(sweeteners.unwrap_or_default().iter().map(|r| r.function.as_str()));
    for name in attachments.chain(rows) {
        let name = name.trim().to_ascii_lowercase();
        if !name.is_empty() && !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// Each of `names` an ancestor of the owner at `locator` answers, with that
/// ancestor ([`SoundPlan::function_sources`]): `depth` is how many parents
/// up `object_get_function_value` finds the name
/// ([`OwnerRest::answering_depth`]; 0, or unanswerable, keeps it on the
/// owner). The ancestor is the locator `depth` parents up; a chain shorter
/// than that keeps it on the owner.
fn function_sources(locator: &OwnerLocator, names: &[String], depth: impl Fn(&str) -> Option<usize>) -> Vec<(String, OwnerLocator)> {
    let mut out = Vec::new();
    for name in names {
        let Some(depth) = depth(name).filter(|d| *d > 0) else { continue };
        let mut ancestor = locator;
        for _ in 0..depth {
            match ancestor {
                OwnerLocator::Child { parent, .. } => ancestor = parent,
                _ => break,
            }
        }
        if ancestor != locator {
            out.push((name.clone(), ancestor.clone()));
        }
    }
    out
}

/// The name of the model variant an owner is made as
/// ([`PlannedOwner::variant`]): the variant [`Halo3ObjectDefinition::variant_index`]
/// picks for `wanted` ([`crate::models::models::choose_variant_index`],
/// the rule the drawing's `object_variant` and the owner's rest functions
/// take), by its name in the model's `variants` block. The Halo 4 animation
/// cue callback compares a cue's `variant` with exactly this: the object's
/// variant index (`object +274`) looked up in its model's `variants` block,
/// the element's `name` string id (`halo4_tag_test` `0x140E45920`, called
/// from the cue callback `0x140E3B3A0` against the event's `+32`/`+36`);
/// an object with no variant (`0xFF`) answers the empty name (0), so a cue
/// naming a variant is suppressed on it. Here: `Some("")` when the model
/// was read and no variant is chosen (none named, or an unknown name on
/// Halo 2 / Halo 3 / ODST); `None` (the filter not applied) when nothing
/// about the model is known (no definition, Halo CE's gbxmodel, a model
/// that would not read): then the asked-for name, if any, stands. H2AMP
/// compares the same way: its cue callback (`halo2a_tag_test`
/// `0x140E3A450`, sound cues) tests the event's variant (`+32`) only when
/// it is neither NONE nor 0, against `0x140E449F0`, which reads the
/// object's variant index (`object +274`; `0xFF` answers 0), answers 0
/// when the object definition names no model (`+112` NONE) or the index
/// is past the model's `variants` count (`+196`), else the element's
/// `name` string id (`variants`, 108-byte elements, name at `+0`).
fn chosen_variant_name(def: Option<&OwnerDefinition>, wanted: &str) -> Option<String> {
    let Some(def) = def.filter(|d| d.model_read) else {
        return Some(wanted.trim().to_owned()).filter(|v| !v.is_empty());
    };
    let lookup = &def.lookup;
    let Some(index) = lookup.variant_index(wanted) else { return Some(String::new()) };
    // `variant_index` counts in `variant_objects` when it was read, else in
    // `variants` (both are the model's `variants` block in tag order).
    let name = if lookup.variant_objects.is_empty() { lookup.variants.get(index).map(|v| v.name.clone()) } else { lookup.variant_objects.get(index).map(|(name, _)| name.clone()) };
    Some(name.unwrap_or_default())
}

/// A loaded preview's markers, the first of each name, object space.
fn loaded_markers(markers: &[crate::models::render_model_markers::RenderModelPreviewMarker]) -> Vec<(String, [f32; 12])> {
    let mut out: Vec<(String, [f32; 12])> = Vec::new();
    for m in markers {
        if !out.iter().any(|(n, _)| n.eq_ignore_ascii_case(&m.name)) {
            out.push((m.name.clone(), frame(m.axes, m.position, 1.0)));
        }
    }
    out
}

/// One owner to add, before its definition is read.
struct OwnerSeed {
    locator: OwnerLocator,
    reference: TagReference,
    /// The definition's group name.
    group: String,
    kind: Option<ObjectType>,
    name: Option<String>,
    level_object: Option<u32>,
    transform: [f32; 12],
    /// The model variant asked for (empty: the default).
    variant: String,
    sound_scenery: Option<(SoundVolume, Option<PlacementOverride>)>,
    markers: Vec<(String, [f32; 12])>,
    /// Whether `markers` came from a model that was read.
    markers_known: bool,
    /// A variant child's `parent marker`.
    parent_marker: Option<String>,
    /// Where it stands for its functions at rest.
    rest: RestPlace,
    /// A variant child's parent's rest evaluator.
    parent_rest: Option<Arc<OwnerRest>>,
    /// The graph the host plays, overriding the definition's.
    animation_graph: Option<String>,
    /// Read animation cues (the standalone root only).
    animated: bool,
    /// Keep the owner even when nothing on it makes sound.
    always: bool,
    /// A weapon its parent unit holds ([`PlannedOwner::held`]).
    held: Option<HeldHand>,
}

struct Preparation<'t> {
    tags: &'t BackendTags,
    game: GameId,
    read_options: SoundReadOptions,
    plan: SoundPlan,
    definitions: HashMap<String, Option<Arc<OwnerDefinition>>>,
    models: HashMap<String, Option<Arc<DefinitionMarkers>>>,
    devices: HashMap<String, DeviceSounds>,
    /// Loops asked for (read or failed), lowercased.
    attempted_loops: std::collections::HashSet<String>,
    /// Placement source tags, by merge index (`None`: the scenario).
    sources: HashMap<Option<u16>, Option<Arc<TagFile>>>,
}

impl<'t> Preparation<'t> {
    /// `scenario`: the level's scenario path (`None` for an object
    /// preview, which the game never loads without one: its cache load's
    /// `scnr` is `NONE`).
    fn new(tags: &'t BackendTags, game: GameId, options: &PrepareOptions, scenario: Option<&str>) -> Self {
        let mut plan = SoundPlan::empty(game);
        plan.tags_root = tags.tags().to_path_buf();
        plan.revision = options.revision;
        plan.settings = options.settings.clone();
        // Halo 3's multiplayer cache load (`Halo3MultiplayerMix`): read
        // before any sound, as the load changes the classes before any
        // plays.
        let halo3_multiplayer = scenario.and_then(|s| crate::sound::sound_classes::Halo3MultiplayerMix::read(tags, s)).map(Arc::new);
        let read_options = SoundReadOptions {
            tags_root: tags.tags().to_path_buf(),
            language: options.settings.language.clone(),
            h2_remastered: options.settings.h2_remastered,
            revision: options.revision,
            halo3_multiplayer: halo3_multiplayer.clone(),
        };
        let mut prep = Preparation {
            tags,
            game,
            read_options,
            plan,
            definitions: HashMap::new(),
            models: HashMap::new(),
            devices: HashMap::new(),
            attempted_loops: std::collections::HashSet::new(),
            sources: HashMap::new(),
        };
        let mut classes = SoundClasses::read(tags);
        if let Some(mix) = &halo3_multiplayer {
            mix.apply_to_classes(&mut classes);
        }
        let subject = if classes.source.is_empty() { "sound classes".to_owned() } else { classes.source.clone() };
        prep.notes(&subject, &classes.notes);
        prep.plan.classes = Arc::new(classes);
        let globals = SoundGlobals::read(tags);
        // Its reads join the plan's dependencies with every other read.
        prep.notes("sound globals", &globals.notes);
        // The underwater propagation's bed and one-shots, where the preview
        // plays them (Halo 3, ODST, Reach): an underwater listener needs
        // them in the plan (`SoundWorld`'s propagation layer).
        let propagation = globals.underwater.clone().filter(|_| crate::sound::sound_classes::underwater_propagation_applies(game));
        prep.plan.sound_globals = Arc::new(globals);
        if let Some(p) = propagation {
            if let Some(bed) = p.background_sound.as_deref().filter(|b| !b.trim().is_empty()) {
                prep.want_looping(bed);
            }
            for one_shot in [p.entry_sound.as_deref(), p.exit_sound.as_deref()].into_iter().flatten() {
                if !one_shot.trim().is_empty() {
                    prep.want_sound(one_shot);
                }
            }
        }
        prep.plan.halo2_legacy_exempt = crate::sound::game_sound::halo2_legacy_exempt_sound(tags);
        prep
    }

    fn diagnose(&mut self, reason: SilenceReason, subject: &str, detail: impl Into<String>) {
        self.plan.diagnostics.push(PlanDiagnostic { reason, subject: subject.to_owned(), detail: detail.into() });
    }

    /// The notes that carry a reason label, as diagnostics.
    fn notes(&mut self, subject: &str, notes: &[String]) {
        for note in notes {
            if let Some((reason, detail)) = note_reason(note) {
                self.diagnose(reason, subject, detail);
            }
        }
    }

    // -- Definitions --------------------------------------------------------

    /// A `sound` once, and its Halo 2 remastered redirect when the
    /// remastered edition is selected (the world swaps to it).
    fn want_sound(&mut self, path: &str) {
        let path = strip_tag_extension(path, &["sound"]);
        if path.is_empty() {
            return;
        }
        let key = path.to_ascii_lowercase();
        if self.plan.sounds.contains_key(&key) {
            return;
        }
        let sound = read_sound_definition(self.tags, &path, &self.read_options);
        let labeled = sound.notes.iter().any(|n| note_reason(n).is_some());
        self.notes(&path, &sound.notes);
        // An empty definition is how a read failure comes back (the
        // contract: "the caller reports MissingTag from the note").
        if !labeled && sound.pitch_ranges.is_empty() && sound.events.event.is_none() && !sound.notes.is_empty() {
            let detail = sound.notes.join("; ");
            self.diagnose(SilenceReason::MissingTag, &path, detail);
        }
        let remastered = sound.remastered.clone();
        let stored = sound.path.to_ascii_lowercase();
        self.plan.insert_sound(Arc::clone(&sound));
        if stored != key {
            self.plan.sounds.insert(key, sound);
        }
        if self.read_options.h2_remastered
            && let Some(remastered) = remastered
        {
            self.want_sound(&remastered);
        }
    }

    /// A `sound_looping` once, then every sound it names.
    fn want_looping(&mut self, path: &str) {
        let path = strip_tag_extension(path, &["sound_looping"]);
        if path.is_empty() {
            return;
        }
        let key = path.to_ascii_lowercase();
        if self.plan.loops.contains_key(&key) || !self.attempted_loops.insert(key.clone()) {
            return;
        }
        match read_looping_sound(self.tags, &path) {
            Ok(looping) => {
                self.notes(&path, &looping.notes);
                let sounds = looping.sounds();
                let remastered = looping.remastered.clone();
                let stored = looping.path.to_ascii_lowercase();
                self.plan.insert_looping(Arc::clone(&looping));
                if stored != key {
                    self.plan.loops.insert(key, looping);
                }
                for sound in &sounds {
                    self.want_sound(sound);
                }
                if self.read_options.h2_remastered
                    && let Some(remastered) = remastered
                {
                    self.want_looping(&remastered);
                }
            }
            Err(why) => self.diagnose(SilenceReason::MissingTag, &path, why),
        }
    }

    /// An effect's sounds once; whether it makes any.
    fn want_effect(&mut self, effect: &str) -> bool {
        let key = effect.to_ascii_lowercase();
        if let Some(sounds) = self.plan.effect_sounds.get(&key) {
            return !sounds.is_empty();
        }
        let (sounds, notes) = read_effect_sounds(self.tags, effect);
        self.notes(effect, &notes);
        for s in &sounds {
            if s.looping { self.want_looping(&s.sound) } else { self.want_sound(&s.sound) }
        }
        let audible = !sounds.is_empty();
        self.plan.effect_sounds.insert(key, Arc::new(sounds));
        audible
    }

    /// An animation graph's cues once, and the sounds they name.
    fn want_animation(&mut self, graph: &str) {
        let key = graph.to_ascii_lowercase();
        if self.plan.animation_sounds.contains_key(&key) {
            return;
        }
        let sounds = read_animation_sounds(self.tags, graph);
        self.notes(graph, &sounds.notes);
        for cue in &sounds.cues {
            // A footstep's sound comes from the ground material.
            if cue.footstep || cue.sound.trim().is_empty() {
                continue;
            }
            match cue_target(&cue.sound) {
                (true, path) => self.want_looping(&path),
                (false, path) => self.want_sound(&path),
            }
        }
        // The animations' effect cues (`effect events`): each effect's
        // sounds, read as an attached effect's are, so a crossing can run
        // it and its sound parts play through the effect path.
        for cue in &sounds.effect_cues {
            if !cue.sound.trim().is_empty() {
                self.want_effect(cue.sound.trim());
            }
        }
        self.plan.animation_sounds.insert(key, Arc::new(sounds));
    }

    /// A device reader's notes ([`DeviceSounds::notes`]) as plan
    /// diagnostics ([`device_note_diagnostics`]).
    fn device_notes(&mut self, path: &str, notes: &[String]) {
        let diagnostics = device_note_diagnostics(path, notes);
        self.plan.diagnostics.extend(diagnostics);
    }

    /// A device's transition sounds once, and what they name.
    fn device(&mut self, path: &str) -> DeviceSounds {
        let key = path.to_ascii_lowercase();
        if let Some(known) = self.devices.get(&key) {
            return known.clone();
        }
        let sounds = read_device_sounds(self.tags, path);
        self.device_notes(path, &sounds.notes);
        for s in [&sounds.open, &sounds.close, &sounds.opening, &sounds.closing, &sounds.deactivated, &sounds.activated].into_iter().flatten() {
            self.want_sound(s);
        }
        for entry in &sounds.effects {
            let effect = device_effect_path(entry);
            // A device field can name an effect (every Halo CE completion
            // reference, H3 `rod`'s open/close): an effect that will not
            // read is reported apart from a missing sound (audit group 0
            // device #10); one that reads but makes no sound is silent.
            if !self.want_effect(effect)
                && !effect.trim().is_empty()
                && let Err(error) = self.tags.read_tag_shared("effect", &strip_tag_extension(effect, &["effect"]))
            {
                self.diagnose(SilenceReason::MissingTag, path, format!("device effect `{}`: {error}", effect.trim()));
            }
        }
        self.devices.insert(key, sounds.clone());
        sounds
    }

    /// The footstep sounds of the preview's chosen material, for every gait
    /// a contact can request ([`FOOTSTEP_ACTIONS`]: walk, run, sprint;
    /// `game_sound::footstep_action` picks one per contact): per owner
    /// definition from its own table (Halo CE's biped `footsteps`, Halo 2
    /// on the object's `material effects`; footfalls.md: "each biped's own
    /// table"), and for the plan the first owner's, else (Halo 3 on) the
    /// global material's own `material effects`. Halo CE and Halo 2 have no
    /// global table: an owner without its own has no footstep sound.
    ///
    /// Each lookup is `game_sound::footstep_parts`: every non-`NONE` slot
    /// of the row (Halo 2 on: the `sounds` block's primary, sweetener and
    /// secondary, the `effects` block's three as effects; Halo CE one
    /// sound), each submitted on its own (audit group 0 footfalls #11). A
    /// lookup with no slot is diagnosed by its primary's
    /// [`FootstepOutcome::silence`] — no row or an empty primary is the
    /// game's own silence (`NoTrigger`), an unread tag `MissingTag` — and
    /// an effect in the `sounds` block, which the sound post does not
    /// reroute, is noted.
    fn footstep(&mut self, material: &str) {
        let material_key = material.to_ascii_lowercase();
        // Each definition once, in first-owner order (the first owner's
        // table answers for the plan).
        let mut owners: Vec<String> = Vec::new();
        for definition in self.plan.owners.iter().filter_map(|o| o.definition.as_ref()) {
            if !owners.iter().any(|d| d.eq_ignore_ascii_case(definition)) {
                owners.push(definition.clone());
            }
        }
        let actions = footstep_actions(self.game);
        for &action in actions {
            let mut first: Option<Vec<FootstepPart>> = None;
            for definition in &owners {
                let key = definition.to_ascii_lowercase();
                if self.plan.owner_footsteps.contains_key(&(key.clone(), material_key.clone(), action)) {
                    continue;
                }
                let Some(effects) = self.owner_material_effects(&key) else { continue };
                let size = self.owner_sweetener_size(&key);
                let (parts, outcome) = footstep_parts(self.tags, Some(effects.as_str()), material, action, self.game, size);
                if parts.is_empty() || matches!(outcome, FootstepOutcome::Effect(_)) {
                    self.diagnose_footstep(&outcome, material, action, Some(definition.as_str()));
                }
                if !parts.is_empty() {
                    self.want_footstep_parts(&parts);
                    first.get_or_insert_with(|| parts.clone());
                    self.plan.owner_footsteps.insert((key, material_key.clone(), action), parts);
                }
            }
            let plan_parts = match first {
                Some(parts) => Some(parts),
                None if matches!(self.game, GameId::HaloCe | GameId::Halo2) => None,
                None => {
                    let (parts, outcome) = footstep_parts(self.tags, None, material, action, self.game, None);
                    if parts.is_empty() || matches!(outcome, FootstepOutcome::Effect(_)) {
                        self.diagnose_footstep(&outcome, material, action, None);
                    }
                    (!parts.is_empty()).then_some(parts)
                }
            };
            if let Some(parts) = plan_parts {
                self.want_footstep_parts(&parts);
                self.plan.footsteps.insert((material_key.clone(), action), parts);
            }
        }
    }

    /// The sounds and effects a footstep's slots name, read into the plan.
    fn want_footstep_parts(&mut self, parts: &[FootstepPart]) {
        for part in parts {
            if part.effect {
                self.want_effect(&part.tag);
            } else {
                self.want_sound(&part.tag);
            }
        }
    }

    /// The `sweetener size` an owner definition read names, by its
    /// lowercased path.
    fn owner_sweetener_size(&self, definition: &str) -> Option<usize> {
        self.definitions.iter().find(|(key, _)| key.rsplit_once(':').is_some_and(|(_, path)| path == definition)).and_then(|(_, d)| d.as_ref()?.sweetener_size)
    }

    /// A footstep lookup that found no sound, diagnosed by its outcome (see
    /// [`Self::footstep`]); `table` is the owner definition whose own table
    /// was read (`None`: the global material's).
    fn diagnose_footstep(&mut self, outcome: &FootstepOutcome, material: &str, action: usize, table: Option<&str>) {
        let gait = footstep_gait_name(action);
        let whose = table.map_or_else(|| "the global material".to_owned(), |t| format!("`{t}`'s table"));
        match outcome.silence() {
            Some(reason) => self.diagnose(reason, material, format!("{gait} footstep ({whose}): {}", outcome.label())),
            // An effect in the `sounds` block: the sound post takes it as is
            // (H4 `0x14050E340`, footfalls.md); only the `effects` block's
            // slots run as effects. The row's other slots still play.
            None => self.diagnose(SilenceReason::NoTrigger, material, format!("{gait} footstep ({whose}): {} in the sounds block; the sound post does not reroute it to the effect path (its other slots still submit)", outcome.label())),
        }
    }

    /// The `material effects` (Halo CE: `footsteps`) an owner definition
    /// read names, by its lowercased path.
    fn owner_material_effects(&self, definition: &str) -> Option<String> {
        self.definitions.iter().find(|(key, _)| key.rsplit_once(':').is_some_and(|(_, path)| path == definition)).and_then(|(_, d)| d.as_ref()?.material_effects.clone())
    }

    /// An object definition's attachments, graph and variants, once.
    fn definition(&mut self, group: &str, path: &str) -> Option<Arc<OwnerDefinition>> {
        let key = format!("{group}:{}", path.to_ascii_lowercase());
        if let Some(known) = self.definitions.get(&key) {
            return known.clone();
        }
        let read = match self.tags.read_tag_shared(group, path) {
            Ok(tag) => {
                let mut diagnostics = Vec::new();
                let mut definition = read_owner_definition(self.tags, &tag, self.game, &mut diagnostics);
                // A sweetener on a `sound_combiner`: the object impulse's
                // pick (`sound_combiners`: H4 `0x14020D230`), or a
                // diagnostic, once per tag.
                let tags = self.tags;
                crate::sound::sound_combiners::resolve_sweetener_combiners(self.game, object_type_of_group(self.game, group), path, &mut definition.sweeteners, |combiner| crate::sound::sound_combiners::read_sound_combiner(tags, combiner), &mut diagnostics);
                self.plan.diagnostics.append(&mut diagnostics);
                Some(Arc::new(definition))
            }
            Err(error) => {
                self.diagnose(SilenceReason::MissingTag, path, error.to_string());
                None
            }
        };
        self.definitions.insert(key, read.clone());
        read
    }

    /// A definition's model markers, once: Halo CE's gbxmodel under its
    /// region permutations, Halo 2 on the render model under its variant's
    /// regions ([`DefinitionMarkers`], the table a scenario host reads too).
    fn model_markers(&mut self, reference: &TagReference) -> Option<Arc<DefinitionMarkers>> {
        if reference.group.is_none() || reference.path.trim().is_empty() {
            return None;
        }
        let key = format!("{}:{}", reference.group.unwrap_or(0), reference.path.to_ascii_lowercase());
        if let Some(known) = self.models.get(&key) {
            return known.clone();
        }
        let mut warnings = Vec::new();
        let read = DefinitionMarkers::read(self.tags, self.game, reference, &mut warnings).map(Arc::new);
        for warning in warnings {
            self.diagnose(SilenceReason::MissingTag, &reference.path, warning);
        }
        self.models.insert(key, read.clone());
        read
    }

    // -- Owners -------------------------------------------------------------

    /// Add `seed`'s owner (when something on it can make sound, or it is
    /// always kept), then its selected variant's children, depth first
    /// (composed-owners.md: the selected variant only, never every
    /// preloaded one).
    fn add_owner(&mut self, seed: OwnerSeed, depth: u8) {
        let definition = self.definition(&seed.group, &seed.reference.path);
        let def = definition.as_deref();
        // The owner's functions at rest, for its attachments' rest values
        // and their gates (producer-state.md, vehicle-inputs.md).
        // The variant it is made as: the one rule the drawing uses too
        // (`Halo3ObjectDefinition::variant_index` →
        // `models::choose_variant_index`).
        let variant_index = def.and_then(|d| rest_variant(&d.lookup, &seed.variant));
        let rest = Arc::new(OwnerRest::new(def.and_then(|d| d.functions.as_ref()), seed.rest, variant_index, seed.parent_rest.clone()));
        let attachments: Vec<PlannedAttachment> = def.map(|d| d.attachments.iter().map(|a| with_rest(a, &rest)).collect()).unwrap_or_default();
        for a in &attachments {
            self.want_looping(&a.looping);
        }
        // A named marker the read model lacks (audit group 0 #7): told apart
        // from a missing loop tag, once per definition and marker.
        if seed.markers_known {
            for a in &attachments {
                let Some(marker) = a.marker.as_deref().filter(|m| !m.is_empty()) else { continue };
                if !seed.markers.iter().any(|(n, _)| n.eq_ignore_ascii_case(marker)) {
                    let variant = if seed.variant.is_empty() { String::new() } else { format!(" (variant `{}`)", seed.variant) };
                    self.diagnose(SilenceReason::MissingMarker, &seed.reference.path, format!("attachment {} ({}): marker `{marker}` is not on its model{variant}", a.ordinal, a.looping));
                }
            }
        }
        let mut effects = Vec::new();
        for effect in def.map(|d| d.effects.clone()).unwrap_or_default() {
            if self.want_effect(&effect) {
                effects.push(effect);
            }
        }
        let rtpc_kind = seed.kind;
        let device = seed.kind.filter(|k| is_sound_device(*k)).map(|_| self.device(&seed.reference.path));
        let device_sounds = device.as_ref().is_some_and(|d| *d != DeviceSounds::default());
        let mut animation_graph = if seed.animated { seed.animation_graph.clone().or_else(|| def.and_then(|d| d.animation_graph.clone())) } else { None };
        if let Some(graph) = &animation_graph {
            self.want_animation(graph);
            // A level object's graph makes it an owner only when the graph
            // has a cue to play (its clips are auditioned from the card); the
            // standalone root keeps its graph whatever it holds.
            let cued = self.plan.animation_sounds.get(&graph.to_ascii_lowercase()).is_some_and(|s| !s.cues.is_empty() || !s.effect_cues.is_empty());
            if seed.level_object.is_some() && !cued {
                animation_graph = None;
            }
        }
        // Its `Sound Sweeteners` (Halo 4 / H2AMP) with their rest values
        // (`sound_object_sweeteners`): a type with a sweetener producer and
        // a playable row can make sound.
        let sweeteners = def.map(|d| plan_object_sweeteners(&d.sweeteners, seed.kind, |name| rest.value(name))).unwrap_or_default();
        let audible = !sweeteners.is_empty() || seed.always || !attachments.is_empty() || !effects.is_empty() || device_sounds || animation_graph.is_some() || seed.kind == Some(ObjectType::SoundScenery);
        let parent_locator = seed.locator.clone();
        let parent_markers = seed.markers.clone();
        // The cue filters' model and variant (contract 2): the definition's
        // model and the name of the variant it is made as, by the shared
        // rule (`chosen_variant_name`, the same index `variant_index` and
        // the drawing take).
        let model = def.and_then(|d| d.model.clone());
        let variant = chosen_variant_name(def, &seed.variant);
        // Halo CE to Reach: a placed root's bounding sphere, whether or not
        // it makes sound itself (its children's sound sources take its
        // location).
        if depth == 0
            && matches!(seed.locator, OwnerLocator::Placement { .. })
            && let Some(sphere) = def.and_then(|d| d.halo2_sphere)
        {
            let node_zero = self.model_markers(&seed.reference).and_then(|m| m.bounding_node_zero());
            self.plan.halo2_root_spheres.insert(seed.locator.clone(), Halo2RootSphere { transform: seed.transform, node_zero, ..sphere });
        }
        if audible {
            // Its node zero at the default pose, from the same model read
            // its markers came from (`model_markers` reads each definition
            // once): a missed marker's place on Halo 2, 3 and ODST
            // (family-lifetimes.md; `PlannedOwner::node_zero`).
            let node_zero = self.model_markers(&seed.reference).and_then(|m| m.node_zero());
            self.plan.owners.push(PlannedOwner {
                locator: seed.locator,
                definition: Some(seed.reference.path.clone()),
                kind: seed.kind.map(ObjectTypeKey::from),
                name: seed.name,
                level_object: seed.level_object,
                transform: seed.transform,
                attachments,
                sound_scenery: seed.sound_scenery,
                animation_graph,
                effects,
                device: device.filter(|_| device_sounds),
                markers: seed.markers,
                markers_known: seed.markers_known,
                node_zero,
                parent_marker: seed.parent_marker,
                model,
                variant,
                material_effects: def.and_then(|d| d.material_effects.clone()),
                top_level_for_aoe_damage: def.is_some_and(|d| d.top_level_for_aoe_damage),
                held: seed.held,
            });
            // Its `Sound RTPCs` (Halo 4 / H2AMP), targets resolved by its
            // type and values at rest (`sound_object_rtpcs`).
            if let Some(rows) = def.map(|d| &d.rtpcs).filter(|r| !r.rows.is_empty()) {
                let planned = plan_object_rtpcs(rows, rtpc_kind, |name| rest.value(name));
                if let (false, Some(owner)) = (planned.is_empty(), self.plan.owners.last()) {
                    self.plan.object_rtpcs.insert(owner.locator.clone(), Arc::new(planned));
                }
            }
            if !sweeteners.is_empty() {
                for row in &sweeteners {
                    self.want_sound(&row.sound);
                }
                if let Some(owner) = self.plan.owners.last() {
                    self.plan.object_sweeteners.insert(owner.locator.clone(), Arc::new(sweeteners));
                }
            }
            // The names it reads that an ancestor answers (a model variant
            // child only: `OwnerRest::answering_depth`), so the world reads
            // their live values there.
            if let Some(owner) = self.plan.owners.last() {
                let names = owner_function_names(owner, self.plan.object_rtpcs.get(&owner.locator).map(|r| r.as_slice()), self.plan.object_sweeteners.get(&owner.locator).map(|r| r.as_slice()));
                let sources = function_sources(&owner.locator, &names, |name| rest.answering_depth(name));
                if !sources.is_empty() {
                    self.plan.function_sources.insert(owner.locator.clone(), sources);
                }
            }
        }
        // Halo CE has no model variant children.
        let Some(def) = def else { return };
        if depth >= MAX_CHILD_DEPTH || self.game == GameId::HaloCe {
            return;
        }
        let children = def.lookup.variant_children(&seed.variant).to_vec();
        for (slot, child) in children.iter().enumerate() {
            let Ok(slot) = u16::try_from(slot) else { break };
            let group = self.tags.group_name(&child.child).to_owned();
            let kind = child.child.group.and_then(|g| object_type_from_group_tag(self.game, g.to_be_bytes()));
            if kind.is_none() {
                self.diagnose(SilenceReason::InvalidOwner, &child.child.path, format!("variant child of {} is no object", seed.reference.path));
                continue;
            }
            // Mounted at the parent's `parent marker` by its own `child
            // marker` (`create_variant_children`; a marker that is not
            // found: the origin).
            let parent_local = match parent_markers.iter().find(|(n, _)| n.eq_ignore_ascii_case(&child.parent_marker)) {
                Some((_, mount)) => Some(*mount),
                None => self.model_markers(&seed.reference).and_then(|m| m.marker(&child.parent_marker, &seed.variant)),
            }
            .unwrap_or(IDENTITY_TRANSFORM);
            let child_model = self.model_markers(&child.child);
            let own = child_model.as_ref().and_then(|m| m.marker(&child.child_marker, &child.child_variant)).unwrap_or(IDENTITY_TRANSFORM);
            let transform = compose(&compose(&seed.transform, &parent_local), &affine_inverse(&own));
            let markers_known = child_model.as_ref().is_some_and(|m| m.known());
            let markers = child_model.map(|m| m.markers(&child.child_variant)).unwrap_or_default();
            self.add_owner(
                OwnerSeed {
                    locator: OwnerLocator::Child { parent: Box::new(parent_locator.clone()), slot },
                    reference: child.child.clone(),
                    group,
                    kind,
                    name: None,
                    level_object: None,
                    transform,
                    variant: child.child_variant.clone(),
                    sound_scenery: (kind == Some(ObjectType::SoundScenery)).then_some((SoundVolume::Sphere, None)),
                    markers,
                    markers_known,
                    parent_marker: Some(child.parent_marker.clone()),
                    // Its root's handle stands in for its own; no device
                    // state of its own (the scenario places none).
                    rest: RestPlace { object: seed.rest.object, ..RestPlace::default() },
                    parent_rest: Some(Arc::clone(&rest)),
                    animation_graph: None,
                    animated: false,
                    always: false,
                    held: None,
                },
                depth + 1,
            );
        }
    }

    /// A level: every created object of the merged scenario (resources and
    /// child scenarios already composed: composed-owners.md), its selected
    /// variant's children, and the listener's environment.
    fn level(&mut self, level: &Level) {
        let scenario = &level.scenario;
        self.plan.scenario = Some(scenario.path.clone());
        // The active zone set, for the Wwise scenario demand (contract 3).
        self.plan.zone_set = match level.selection {
            crate::scenario::scenario_zone_sets::BspSelection::ZoneSet(set) => Some(u32::from(set)),
            crate::scenario::scenario_zone_sets::BspSelection::SingleBsp(_) => None,
        };
        for (index, created) in level.objects.iter().enumerate() {
            let Some(p) = scenario.placements.get(created.placement as usize) else {
                self.diagnose(SilenceReason::InvalidOwner, &scenario.path, format!("created object {index} names placement {} that does not exist", created.placement));
                continue;
            };
            let Some(reference) = p.definition.as_ref().filter(|r| !r.path.trim().is_empty()) else { continue };
            let source = match edit_tag_of(p.source, &scenario.merges) {
                Some(EditTag::Scenario) => scenario.path.clone(),
                Some(EditTag::Merged { path, .. }) => path,
                None => scenario.path.clone(),
            };
            let sound_scenery = (p.kind == ObjectType::SoundScenery).then(|| self.placement_sound(level, p).unwrap_or((SoundVolume::Sphere, None)));
            let name = p.name.and_then(|n| scenario.object_names.get(usize::from(n))).map(|n| n.name.clone()).filter(|n| !n.is_empty());
            let variant = p.variant.clone().unwrap_or_default();
            // Its model's default-pose markers under the regions its
            // variant draws (Halo CE: the gbxmodel's region permutations its
            // `desired permutation` picks), object space; the world composes
            // them with its transform, a host that poses it sends posed ones
            // (audit group 0 #2/#9; `ObjectMarkerTable` reads the same).
            let model = self.model_markers(reference);
            let markers = model.as_ref().map(|m| m.markers(&variant)).unwrap_or_default();
            let markers_known = model.as_ref().is_some_and(|m| m.known());
            let object = u32::try_from(index).unwrap_or(u32::MAX);
            let rest = RestPlace {
                object,
                device: crate::devices::devices::device_rest(scenario, p, created.device_position).map(|d| DeviceRestValues { position: d.position, power: d.power }),
                ce_power: halo1_device_power(scenario, p),
                ce_position: created.device_position,
            };
            let seed = OwnerSeed {
                locator: OwnerLocator::Placement { source, kind: p.kind.into(), block_index: p.block_index },
                reference: reference.clone(),
                group: self.tags.group_name(reference).to_owned(),
                kind: Some(p.kind),
                name,
                level_object: u32::try_from(index).ok(),
                transform: placement_transform(p),
                variant,
                sound_scenery,
                markers,
                markers_known,
                parent_marker: None,
                rest,
                parent_rest: None,
                animation_graph: None,
                // Its graph's cues, for the card's animation audition (a
                // preview override; the level plays no clip by itself): kept
                // only when the graph has a cue (`add_owner`).
                animated: true,
                always: false,
                held: None,
            };
            self.add_owner(seed, 0);
        }
        let mut environment = EnvironmentPlan::read(level, self.tags);
        self.notes(&scenario.path, &environment.notes);
        // Each palette row's loops (its own, its inside layer, Reach's rain
        // layer) and its entry and exit one-shots (the listener history's
        // cues): the world plays them from the plan.
        let loops: Vec<String> = environment.backgrounds.iter().flat_map(|b| [b.looping.clone(), b.inside.clone(), b.weather_sound.clone()]).flatten().collect();
        for looping in &loops {
            self.want_looping(looping);
        }
        let one_shots: Vec<String> = environment.backgrounds.iter().flat_map(|b| [b.entry.clone(), b.exit.clone()]).flatten().filter(|s| !s.trim().is_empty()).collect();
        for one_shot in &one_shots {
            self.want_sound(one_shot);
        }
        // The underwater propagation's room (Halo 3, ODST, Reach) and the
        // water the listener's medium is found in.
        if crate::sound::sound_classes::underwater_propagation_applies(self.game) {
            let path = self.plan.sound_globals.underwater.as_ref().and_then(|u| u.sound_environment.clone()).filter(|p| !p.trim().is_empty());
            if let Some(path) = path {
                let mut notes = Vec::new();
                environment.underwater = Some(EnvironmentPlan::propagation_entry(self.tags, &path, self.game, &mut notes));
                self.notes(&path, &notes);
            }
            let water = if self.game == GameId::HaloReach {
                crate::physics::water_physics_reach::reach_water_volumes_load(self.tags, level)
            } else {
                crate::physics::water_physics::water_volumes_load(self.tags, level)
            };
            for warning in &water.warnings {
                self.diagnose(SilenceReason::InputUnavailable, &scenario.path, format!("listener medium: {warning}"));
            }
            self.plan.water = Some(Arc::new(water));
        }
        if !environment.backgrounds.is_empty() || !environment.environments.is_empty() {
            self.plan.owners.push(PlannedOwner {
                locator: OwnerLocator::Environment,
                definition: None,
                kind: None,
                name: None,
                level_object: None,
                transform: IDENTITY_TRANSFORM,
                attachments: Vec::new(),
                sound_scenery: None,
                animation_graph: None,
                effects: Vec::new(),
                device: None,
                markers: Vec::new(),
                markers_known: false,
                node_zero: None,
                parent_marker: None,
                model: None,
                variant: None,
                material_effects: None,
                top_level_for_aoe_damage: false,
                held: None,
            });
        }
        self.plan.environment = Some(Arc::new(environment));
        let obstruction = crate::sound::sound_obstruction::ObstructionWorld::read(level, self.tags);
        self.notes(&scenario.path, &obstruction.notes);
        self.plan.obstruction = Some(Arc::new(obstruction));
    }

    /// A sound scenery placement's element `sound_scenery` struct (Halo 2
    /// on: volume type, height, distance and cone overrides), read from the
    /// tag that holds the row; Halo CE has only spheres.
    fn placement_sound(&mut self, level: &Level, p: &Placement) -> Option<(SoundVolume, Option<PlacementOverride>)> {
        if self.game == GameId::HaloCe {
            return None;
        }
        let scenario = &level.scenario;
        let tag_of = edit_tag_of(p.source, &scenario.merges)?;
        let role = role_of(&tag_of)?;
        let key = match p.source {
            PlacementSource::Scenario => None,
            PlacementSource::Merged(i) => Some(i),
        };
        let tag = match self.sources.get(&key) {
            Some(known) => known.clone(),
            None => {
                let read = match &tag_of {
                    EditTag::Scenario => self.tags.read_tag_shared("scenario", &scenario.path),
                    EditTag::Merged { group, path } => self.tags.read_tag_shared(group, path),
                };
                let read = match read {
                    Ok(tag) => Some(tag),
                    Err(error) => {
                        self.diagnose(SilenceReason::MissingTag, &scenario.path, format!("placement source: {error}"));
                        None
                    }
                };
                self.sources.insert(key, read.clone());
                read
            }
        }?;
        let root = tag.root();
        let paths = placement_paths(root.definition(), self.game, p.kind, role).ok()?;
        let element = element_in(root, paths.block, p.block_index)?;
        element_sound(&element)
    }

    /// A standalone object at the origin: the root (kept even when it has
    /// no mesh) and its selected variant's children.
    fn object(&mut self, input: &ObjectSceneInput<'_>) -> Result<(), SceneLoadError> {
        if self.definition(input.group, input.path).is_none() {
            return Err(SceneLoadError::MissingRoot(input.path.to_owned()));
        }
        let kind = object_type_of_group(self.game, input.group);
        let reference = TagReference { group: object_group_tag(self.game, input.group).map(u32::from_be_bytes), path: input.path.to_owned() };
        let variant = input.variant.map(str::to_owned).or_else(|| input.loaded.and_then(|l| l.default_variant.clone())).unwrap_or_default();
        let model = self.model_markers(&reference);
        let read_known = model.as_ref().is_some_and(|m| m.known());
        let (markers, markers_known) = match input.loaded {
            // The loaded preview's markers, when it has any (its model read).
            Some(loaded) if !loaded.model.markers.is_empty() => (loaded_markers(&loaded.model.markers), true),
            _ => (model.map(|m| m.markers(&variant)).unwrap_or_default(), read_known),
        };
        let seed = OwnerSeed {
            locator: OwnerLocator::Standalone { path: input.path.to_owned() },
            reference,
            group: input.group.to_owned(),
            kind,
            name: None,
            level_object: None,
            transform: IDENTITY_TRANSFORM,
            variant,
            sound_scenery: (kind == Some(ObjectType::SoundScenery)).then_some((SoundVolume::Sphere, None)),
            markers,
            markers_known,
            parent_marker: None,
            // At the origin, object 0, no device state: the effect clock's
            // `rest_inputs` for a standalone object.
            rest: RestPlace::default(),
            parent_rest: None,
            animation_graph: input.animation_graph.map(str::to_owned),
            animated: true,
            always: true,
            held: None,
        };
        let root_locator = seed.locator.clone();
        let root_markers = held_weapon_hand_markers(self.game, input, &seed.variant).unwrap_or_else(|| seed.markers.clone());
        self.add_owner(seed, 0);
        if held_weapons_apply(self.game, kind) {
            for (hand, path) in [HeldHand::Primary, HeldHand::Secondary].into_iter().zip(input.held_weapons) {
                let Some(path) = path.map(str::trim).filter(|p| !p.is_empty()) else { continue };
                // Halo CE holds one weapon only (`load_ce_object`).
                if self.game == GameId::HaloCe && hand == HeldHand::Secondary {
                    continue;
                }
                self.add_held_weapon(input, &root_locator, &root_markers, hand, path);
            }
        }
        Ok(())
    }

    /// Plan the weapon `path` the standalone root (`input`, planned at
    /// `root_locator` with its object-space `root_markers`) holds in `hand`
    /// as a sound owner under it ([`PlannedOwner::held`]): the game makes a
    /// held weapon an object of its own, attached to the unit, so its
    /// attachments' loops, effects, sweeteners and RTPCs run on it (H4 /
    /// H2AMP: on its own emitter while readied, `weapon_ready`
    /// `0x140EA8880`; `sound_combiners` module note "Weapons"). It hangs
    /// where the drawing hangs it: the unit's hand marker on the weapon's
    /// grip (Halo 2 on `units::readied_weapon_markers`, `sub_88D990`; Halo
    /// CE the graph's hand and grip markers for its label,
    /// `units_halo1::weapon_hold`, `unit_ready_desired_weapon`); a marker
    /// not found is the origin, as the drawing's `MarkerFrame::find`.
    fn add_held_weapon(&mut self, input: &ObjectSceneInput<'_>, root_locator: &OwnerLocator, root_markers: &[(String, [f32; 12])], hand: HeldHand, path: &str) {
        let reference = TagReference { group: object_group_tag(self.game, "weapon").map(u32::from_be_bytes), path: path.to_owned() };
        let weapon_model = self.model_markers(&reference);
        let (hand_marker, grip) = self.held_weapon_mount(input, &weapon_model, hand, path);
        let hand_local = root_markers.iter().find(|(n, _)| !hand_marker.is_empty() && n.eq_ignore_ascii_case(&hand_marker)).map_or(IDENTITY_TRANSFORM, |(_, frame)| *frame);
        let grip_local = weapon_model.as_ref().filter(|_| !grip.is_empty()).and_then(|m| m.marker(&grip, "")).unwrap_or(IDENTITY_TRANSFORM);
        // The root stands at the origin.
        let transform = compose(&compose(&IDENTITY_TRANSFORM, &hand_local), &affine_inverse(&grip_local));
        let markers_known = weapon_model.as_ref().is_some_and(|m| m.known());
        let markers = weapon_model.map(|m| m.markers("")).unwrap_or_default();
        self.add_owner(
            OwnerSeed {
                locator: OwnerLocator::Child { parent: Box::new(root_locator.clone()), slot: held_weapon_slot(hand) },
                reference,
                group: "weapon".to_owned(),
                kind: Some(ObjectType::Weapon),
                name: None,
                level_object: None,
                transform,
                // Its default variant (`attach_weapon`: `object_variant(..,
                // "")`).
                variant: String::new(),
                sound_scenery: None,
                markers,
                markers_known,
                parent_marker: Some(hand_marker).filter(|m| !m.is_empty()),
                // The root's handle stands in for its own, as a variant
                // child's does. Its functions are its own and never ask its
                // unit for a name they lack ([`held_weapon_parent_rest`]).
                rest: RestPlace::default(),
                parent_rest: held_weapon_parent_rest(),
                animation_graph: None,
                // The preview plays no weapon animation.
                animated: false,
                always: false,
                held: Some(hand),
            },
            1,
        );
    }

    /// The unit's hand marker and the weapon's grip marker a held weapon
    /// hangs by ([`Self::add_held_weapon`]); empty names where a tag does
    /// not read.
    fn held_weapon_mount(&mut self, input: &ObjectSceneInput<'_>, weapon_model: &Option<Arc<DefinitionMarkers>>, hand: HeldHand, path: &str) -> (String, String) {
        let unit = match self.tags.read_tag_shared(input.group, input.path) {
            Ok(unit) => unit,
            Err(_) => return (String::new(), String::new()),
        };
        let weapon = match self.tags.read_tag_shared("weapon", path) {
            Ok(weapon) => weapon,
            Err(error) => {
                self.diagnose(SilenceReason::MissingTag, path, format!("held weapon: {error}"));
                return (String::new(), String::new());
            }
        };
        if self.game == GameId::HaloCe {
            // `unit_ready_desired_weapon`: the pair the unit's graph names
            // for the weapon's `label` (`attach_ce_weapon`).
            let label = weapon.root().read_string("label").unwrap_or_default();
            let graph = object_struct(unit.root(), 0).and_then(|o| tag_ref(&o, "animation graph")).filter(|r| !r.path.trim().is_empty());
            let hold = graph.and_then(|g| self.tags.read_reference_shared(&g).ok()).and_then(|g| crate::units::units_halo1::weapon_hold(&g, &label)).unwrap_or_default();
            return (hold.hand, hold.grip);
        }
        let rules = crate::game::game_rules::LoadRules::of_game(Some(self.game));
        // The markers its default variant's regions show (the listed ones:
        // `DefinitionMarkers::marker` answers the origin for a missing name
        // on Halo 3, which is no marker of the weapon's), the set the game
        // looks in (`object_get_local_markers_by_string_id`, Ares
        // `unit_show_weapon_from_inventory`) and the drawing passes too
        // (`units::variant_markers`).
        let markers = weapon_model.as_ref().map(|m| m.markers("")).unwrap_or_default();
        let names: Vec<&str> = markers.iter().map(|(n, _)| n.as_str()).collect();
        crate::units::units::readied_weapon_markers(rules, &unit, &weapon, hand.left_hand(), &names)
    }
}

/// The unit's markers a held weapon's hand marker is found among, Halo 2
/// on, when the root's loaded preview holds every marker of its model: those
/// its model variant shows (`units::unit_hand_markers`, the drawing's rule:
/// `object_attach_to_marker` reads the parent marker through the object's
/// region permutations, Ares `objects.cpp:3029` → `objects.cpp:2911` →
/// `render_models.cpp:184`; Halo 2 `0x867EB0`, Reach `0x140D3B0E0`, Halo 4
/// `0x140E39E10`, H2AMP `0x140E38EC0`), the first of each name. The
/// variant is the root's own (`variant`: the selected one, else its
/// default), chosen by the shared rule
/// ([`crate::models::models::choose_variant_index`]). `None`: the root's
/// planned markers stand (they came from the model table, already its
/// variant's, `DefinitionMarkers::markers`), and always on Halo CE, whose
/// graph names the hand marker (`units_halo1::weapon_hold`).
fn held_weapon_hand_markers(game: GameId, input: &ObjectSceneInput<'_>, variant: &str) -> Option<Vec<(String, [f32; 12])>> {
    if game == GameId::HaloCe {
        return None;
    }
    let loaded = input.loaded.filter(|loaded| !loaded.model.markers.is_empty())?;
    let names = loaded.variants.iter().map(|v| v.name.as_str());
    let default = loaded.default_variant.as_deref().unwrap_or_default();
    let chosen = crate::models::models::choose_variant_index(names, variant, default, crate::models::models::unknown_variant_takes_default(Some(game))).and_then(|index| loaded.variants.get(index));
    let shown: Vec<_> = crate::units::units::variant_markers(&loaded.model, chosen).into_iter().cloned().collect();
    Some(loaded_markers(&shown))
}

/// Whether a standalone root of `kind` holds the preview's weapons as the
/// drawing does: Halo CE any unit (`load_ce_object`: a biped what it is
/// handed, another unit its first weapon), Halo 2 on a biped only
/// (`attach_unit_weapons`: "A vehicle's guns are part of it").
pub fn held_weapons_apply(game: GameId, kind: Option<ObjectType>) -> bool {
    match game {
        GameId::HaloCe => matches!(kind, Some(ObjectType::Biped | ObjectType::Vehicle)),
        _ => kind == Some(ObjectType::Biped),
    }
}

/// The function that switches each attachment's loop to its alternate, by
/// attachment row: a Reach vehicle engine's `load and cruise sound` rows,
/// whose loop plays its alternate ("loaded") while the function is above 0.5
/// and its normal loop ("cruise") otherwise. Every vehicle type with an
/// `engine` runs the same update (Reach Sapien `0x1411A1320`), which sets
/// the rows in order, so the last row of an attachment stands, and does
/// nothing while `engine max angular velocity` is 0.001 or less. A row that
/// names no function reads the constant one.
///
/// Reach alone: Halo 3, ODST and the classic titles have no such block.
/// Halo 4 and H2AMP keep it and still set the record's flag (H4 Sapien
/// `0x14134E820`, H2AMP Sapien `0x14134AEA0`), but the update of their Wwise
/// loops never reads that flag (`0x14062BF60`, `0x140629E90`).
fn load_and_cruise_functions(root: &blam_tags::TagStruct<'_>, game: GameId) -> HashMap<u16, String> {
    /// The engine's update returns early at or below this.
    const LEAST_ANGULAR_VELOCITY: f32 = 0.001;
    let mut out = HashMap::new();
    if game != GameId::HaloReach {
        return out;
    }
    let Some(types) = root.descend("physics types") else { return out };
    for vehicle in types.fields().filter_map(|f| f.as_block()).filter_map(|block| block.element(0)) {
        // A revenant's engine is its tank's.
        let Some(engine) = vehicle.descend("engine").or_else(|| vehicle.descend("tank block/engine")) else { continue };
        if engine.read_real("engine max angular velocity").is_none_or(|v| v.is_nan() || v <= LEAST_ANGULAR_VELOCITY) {
            continue;
        }
        for row in elements_of(&engine, "load and cruise sound") {
            if let Ok(attachment) = u16::try_from(row.read_block_index("attachment index")) {
                out.insert(attachment, row.read_string_id("load cruise function").unwrap_or_else(|| "one".to_owned()));
            }
        }
    }
    out
}

/// Read what the sound plan needs of an object definition: its
/// `attachments` (Halo CE at the root, later games under `object`), every
/// row's ordinal kept, `lsnd` rows as attachments and `effe` rows as
/// effects (`snd!` rows are not autoplayed: spec §5.2); its graph; its
/// model's variants and their child objects (Halo 2 on).
/// Whether `game`'s object postprocess turns a `sweetener size` of
/// `default` into medium: it lowers the stored size by one (`small` 0,
/// `medium` 1, `large` 2, the `e_sweetener_size` the footstep passes on:
/// 360 `sweetener_size_get_string` `0x8334B070`) and sets `default` to 1
/// (Halo 4 360 `object_postprocess` `0x84AF0A48`, MCC `0x140EB1F80`; Reach
/// 360 `0x82CADB08`, MCC `0x140D88C20`; H2AMP MCC `0x140EB0F10`), and the footstep
/// (`biped_make_footstep`, `lbz` of the definition's byte `+0x3E`) hands
/// that to `material_effect_new` [traced].
///
/// Halo 3 and ODST do the same to their byte `+0x1A` \[traced: the `obje`
/// postprocess, Halo 3 MCC `tool` `0x140DAC880`, ODST `atlas_tag_test`
/// `0x140B40030`: `size ? size - 1 : 1`; Ares `bipeds.cpp:2325` hands
/// `object.sweetener_size` to `material_effect_new` as it is\]. Halo 2's
/// `sweetener size` has no `default` (`small`, `medium`, `large`) and its
/// `obje` postprocess (`halo2_tag_test` `0x8DDEA0`) leaves the byte alone
/// \[traced\].
pub(crate) fn default_sweetener_is_medium(game: GameId) -> bool {
    matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
}

fn read_owner_definition(tags: &BackendTags, tag: &TagFile, game: GameId, diagnostics: &mut Vec<PlanDiagnostic>) -> OwnerDefinition {
    let mut out = OwnerDefinition::default();
    let root = tag.root();
    let object = object_struct(root, 0).unwrap_or(root);
    let mut alternates = load_and_cruise_functions(&root, game);
    for (ordinal, e) in elements_of(&object, "attachments").iter().enumerate() {
        let Some((group, path)) = e.read_tag_ref_with_group("type") else { continue };
        if path.trim().is_empty() {
            continue;
        }
        let Ok(ordinal) = u16::try_from(ordinal) else { break };
        match &group.to_be_bytes() {
            b"lsnd" => out.attachments.push(PlannedAttachment {
                ordinal,
                looping: strip_tag_extension(&path, &["sound_looping"]),
                marker: e.read_string_id("marker").or_else(|| e.read_string("marker")).map(|m| m.trim().to_owned()).filter(|m| !m.is_empty()),
                primary_scale: scale_function_name(e.read_string_id("primary scale").or_else(|| e.read_enum_option("primary scale"))),
                alternate_function: alternates.remove(&ordinal),
                // Per owner (its placement's variant and device state):
                // `add_owner`'s `with_rest`.
                primary_rest: None,
                alternate_rest: None,
                turn_off_with: None,
            }),
            b"effe" => {
                let effect = strip_tag_extension(&path, &["effect"]);
                if !out.effects.iter().any(|e| e.eq_ignore_ascii_case(&effect)) {
                    out.effects.push(effect);
                }
            }
            _ => {}
        }
    }
    out.material_effects = footstep_table(root, &object, game);
    out.rtpcs = read_object_rtpc_rows(&root, &object, game);
    out.sweeteners = read_object_sweetener_rows(&root, game);
    out.top_level_for_aoe_damage = unit_top_level_for_aoe_damage(tag);
    // Halo 3 to Halo 4 and H2AMP: `default` is medium
    // ([`default_sweetener_is_medium`]); Halo 2 has no `default` option
    // [traced: `halo2_tag_test` `0x8DDEA0` leaves the byte as stored].
    out.sweetener_size = match object.field("sweetener size") {
        Some(f) if f.enum_is("small") => Some(0),
        Some(f) if f.enum_is("medium") => Some(1),
        Some(f) if f.enum_is("large") => Some(2),
        Some(f) if f.enum_is("default") && default_sweetener_is_medium(game) => Some(1),
        _ => None,
    };
    out.animation_graph = object.read_tag_ref_path("animation graph").map(|p| strip_tag_extension(&p, &["model_animations", "model_animation_graph"])).filter(|p| !p.is_empty());
    out.model = tag_ref(&object, "model").map(|r| strip_tag_extension(&r.path, &["model", "gbxmodel", "render_model"])).filter(|p| !p.is_empty());
    // The variant lookup, the `.model` (Halo 2 on: it names the graph and
    // the variants' children; Halo CE's `gbxmodel` has neither) and the
    // named functions: the one read a host evaluating at rest shares
    // (`object_functions::read_object_rest_definition`).
    let rest = read_object_rest_definition(tags, tag, game);
    out.lookup = rest.lookup;
    if let Some((path, detail)) = rest.model_error {
        diagnostics.push(PlanDiagnostic { reason: SilenceReason::MissingTag, subject: path, detail });
    }
    if let Some(model) = &rest.model {
        out.model_read = true;
        if out.animation_graph.is_none() {
            out.animation_graph = tag_ref(&model.root(), "animation").map(|r| r.path);
        }
    }
    // Its functions, read as the effect clock reads them (`Reads::
    // read_definition`): Halo CE's outputs, Halo 2's functions with its
    // type exports, the gen3 families' with their rest exporters.
    out.functions = match game {
        GameId::HaloCe => read_ce_object_functions(tag).map(|f| DefinitionFunctions::Ce(Arc::new(f))),
        _ => rest.functions.map(|f| DefinitionFunctions::Named(Arc::new(f))),
    };
    out.halo2_sphere = match game {
        GameId::Halo2 => Some(halo2_definition_sphere(object, rest.model.as_deref(), true)),
        GameId::HaloCe => Some(halo1_definition_sphere(object)),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => Some(gen3_definition_sphere(tags, object, game)),
        _ => None,
    };
    out
}

/// Halo 3, ODST and Reach: an object definition's sphere as
/// [`Halo2RootSphere`] describes it (Ares `object_compute_bounding_sphere`):
/// the bounding sphere its postprocess leaves, or, with `attach to clusters
/// by dynamic sphere` (Halo 3 and ODST; Reach's layout has no such flag),
/// the dynamic light sphere beside it.
fn gen3_definition_sphere(tags: &BackendTags, object: blam_tags::TagStruct<'_>, game: GameId) -> Halo2RootSphere {
    let plain = |offset: blam_tags::math::RealPoint3d, radius: f32| Halo2RootSphere {
        transform: IDENTITY_TRANSFORM,
        node_zero: None,
        offset: offset.to_array(),
        shift: [0.0; 3],
        radius: radius.max(0.0),
    };
    if game == GameId::HaloReach {
        let (offset, radius) = object_postprocess_bounding_sphere(tags, &object);
        return plain(offset, radius);
    }
    let stored = (object.read_point3d("bounding offset"), object.read_real("bounding radius").unwrap_or(0.0));
    let (offset, radius) = if stored.1 <= 0.0 { halo3_model_object_bounds(tags, &object).unwrap_or(stored) } else { stored };
    let dynamic_radius = object.read_real("dynamic light sphere radius").unwrap_or(0.0);
    if dynamic_radius > 0.0 && crate::tag_files::tag_fields::has_flag(object, "flags", "attach to clusters by dynamic sphere") {
        return Halo2RootSphere { shift: object.read_point3d("dynamic light sphere offset").to_array(), ..plain(offset, dynamic_radius) };
    }
    plain(offset, radius)
}

/// Halo CE: an object definition's sphere as [`Halo2RootSphere`] describes
/// it (no shift, no transform yet): `bounding offset` in node zero's frame
/// and `bounding radius`, which the definition's postprocess sets to 0 when
/// it is negative (`haloce_mcc_tag_test` `0x7F8880`, the `obje` group's
/// postprocess named at `0xC4FB08`: `if (0 > radius) radius = 0`);
/// `object_compute_node_matrices` places the center (node zero's matrix
/// applied to `+8`) and scales the radius (`+4`) by the object's scale
/// when that is positive.
fn halo1_definition_sphere(object: blam_tags::TagStruct<'_>) -> Halo2RootSphere {
    let offset = object.read_point3d("bounding offset").to_array();
    let radius = object.read_real("bounding radius").unwrap_or(0.0);
    let radius = if radius < 0.0 { 0.0 } else { radius };
    Halo2RootSphere { transform: IDENTITY_TRANSFORM, node_zero: None, offset, shift: [0.0; 3], radius }
}

/// Halo 2: an object definition's sphere as [`Halo2RootSphere`] describes
/// it, with no transform yet (`transform` the identity, no node zero). The
/// flag `attach to clusters by dynamic sphere` is read by option name.
pub(super) fn halo2_definition_sphere(object: blam_tags::TagStruct<'_>, model: Option<&TagFile>, partition: bool) -> Halo2RootSphere {
    let mut offset = object.read_point3d("bounding offset").to_array();
    let mut radius = object.read_real("bounding radius").unwrap_or(0.0);
    // The postprocess (`0x8DDFF3`): `0 < radius` keeps the stored sphere,
    // else the model's first `model object data` element, else zero.
    if radius.is_nan() || radius <= 0.0 {
        if let Some((model_offset, model_radius)) = model.and_then(halo2_model_object_sphere) {
            offset = model_offset;
            radius = model_radius;
        }
        if radius.is_nan() || radius <= 0.0 {
            radius = 0.0;
        }
    }
    let dynamic_radius = object.read_real("dynamic light sphere radius").unwrap_or(0.0);
    let (shift, radius) = if partition && crate::tag_files::tag_fields::has_flag(object, "flags", "attach to clusters by dynamic sphere") && dynamic_radius > 0.0 {
        (object.read_point3d("dynamic light sphere offset").to_array(), dynamic_radius)
    } else {
        ([0.0; 3], radius)
    };
    Halo2RootSphere { transform: IDENTITY_TRANSFORM, node_zero: None, offset, shift, radius }
}

/// A Halo 2 `.model`'s `model object data[0]` offset and radius.
fn halo2_model_object_sphere(model: &TagFile) -> Option<([f32; 3], f32)> {
    let root = model.root();
    let data = root.field("model object data")?.as_block()?.iter().next()?;
    Some((data.read_point3d("offset").to_array(), data.read_real("radius").unwrap_or(0.0)))
}

/// Whether a unit definition's own `unit` struct `flags` (the biped's,
/// vehicle's or giant's opening `unit` struct: Halo 3, ODST, Reach
/// `unit_flags`, Halo 4 / H2AMP `unit_flags_part1`) has `top level for AOE
/// damage`, by its option name; `false` for a tag that is no unit and for
/// a title whose layout names no such option (Halo CE, Halo 2). The seat
/// walk's climb stops at a unit that has it (H4 `0x140E6B584`, `+468` mask
/// `0x40000`; [`PlannedOwner::top_level_for_aoe_damage`]).
pub fn unit_top_level_for_aoe_damage(tag: &TagFile) -> bool {
    tag.root().descend("unit").is_some_and(|unit| crate::tag_files::tag_fields::has_flag(unit, "flags", "top level for AOE damage"))
}

/// `attachment` with its rest values and gate under `rest` (the owner's
/// functions at rest, time 0: the world's start, as the effect clock asks
/// them): a scale's value only while its function is active at rest.
fn with_rest(attachment: &PlannedAttachment, rest: &OwnerRest) -> PlannedAttachment {
    let on = |name: &Option<String>| name.as_deref().and_then(|n| rest.value(n)).and_then(|(value, active)| active.then_some(value.clamp(0.0, 1.0)));
    PlannedAttachment {
        primary_rest: on(&attachment.primary_scale),
        alternate_rest: on(&attachment.alternate_function),
        turn_off_with: attachment.primary_scale.as_deref().and_then(|n| rest.gate(n)),
        ..attachment.clone()
    }
}

/// An object definition's footstep table: Halo CE's biped `footsteps`
/// (on the biped struct, footfalls.md: material type → slot, water slot 28),
/// Halo 2 on the object's `material effects`. `None` when unset.
fn footstep_table(root: blam_tags::TagStruct<'_>, object: &blam_tags::TagStruct<'_>, game: GameId) -> Option<String> {
    let find = |s: blam_tags::TagStruct<'_>, name: &str| -> Option<String> {
        fn holder<'a>(s: blam_tags::TagStruct<'a>, name: &str, depth: usize) -> Option<blam_tags::TagStruct<'a>> {
            if s.field(name).is_some() {
                return Some(s);
            }
            if depth == 0 {
                return None;
            }
            s.fields().filter_map(|f| f.as_struct()).find_map(|inner| holder(inner, name, depth - 1))
        }
        holder(s, name, 3)?.read_tag_ref_path(name).filter(|p| !p.trim().is_empty()).map(|p| strip_tag_extension(&p, &["material_effects"]))
    };
    if game == GameId::HaloCe { find(root, "footsteps") } else { find(*object, "material effects") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_default_sweetener_size_is_medium_from_halo3_on() {
        // object_postprocess (Halo 4 360 0x84AF0A48, Reach MCC 0x140D88C20,
        // H2AMP MCC 0x140EB0F10, Halo 3 MCC tool 0x140DAC880, ODST
        // atlas_tag_test 0x140B40030): `default` becomes 1, medium.
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert!(default_sweetener_is_medium(game), "{game:?}");
        }
        // Halo CE has no sweeteners; Halo 2's enum has no `default`
        // (halo2_tag_test 0x8DDEA0 leaves the byte alone).
        for game in [GameId::HaloCe, GameId::Halo2] {
            assert!(!default_sweetener_is_medium(game), "{game:?}");
        }
    }

    /// Halo 3 to Reach plan a root sphere from the definition's bounding
    /// sphere; with `attach to clusters by dynamic sphere`, which Reach's
    /// layout lacks, from the dynamic light sphere beside it.
    #[test]
    fn a_gen3_root_sphere_is_the_one_the_object_attaches_by() {
        use blam_tags::TagFieldData;
        use blam_tags::math::RealPoint3d;
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join(game.as_str()).join("scenery.json")).expect("scenery definitions");
            let point = |x: f32, y: f32, z: f32| TagFieldData::RealPoint3d(RealPoint3d { x, y, z });
            for (field, value) in [
                ("object/bounding radius", TagFieldData::Real(2.0)),
                ("object/bounding offset", point(0.0, 0.0, 1.0)),
                ("object/dynamic light sphere radius", TagFieldData::Real(5.0)),
                ("object/dynamic light sphere offset", point(3.0, 0.0, 0.0)),
            ] {
                tag.root_mut().field_path_mut(field).unwrap_or_else(|| panic!("{game:?}: {field}")).set(value).expect(field);
            }
            let tags = BackendTags::documents_only(game);
            let sphere = |tag: &TagFile| {
                let sphere = gen3_definition_sphere(&tags, object_struct(tag.root(), 0).expect("an object struct"), game);
                (sphere.offset, sphere.shift, sphere.radius)
            };
            assert_eq!(sphere(&tag), ([0.0, 0.0, 1.0], [0.0; 3], 2.0), "{game:?}");
            let written = {
                let mut root = tag.root_mut();
                let mut field = root.field_mut("object").expect("the object struct");
                field.as_struct_mut().expect("a struct").set_flags("flags", &["attach to clusters by dynamic sphere"], true)
            };
            if game == GameId::HaloReach {
                assert_eq!(written, 0, "Reach has no such flag");
            } else {
                assert_eq!(written, 1);
                assert_eq!(sphere(&tag), ([0.0, 0.0, 1.0], [3.0, 0.0, 0.0], 5.0), "{game:?}");
            }
        }
    }

    fn add_element(tag: &mut TagFile, block: &str) {
        tag.root_mut().field_path_mut(block).expect(block).as_block_mut().expect(block).add_element();
    }

    fn set_field(tag: &mut TagFile, field: &str, value: blam_tags::TagFieldData) {
        tag.root_mut().field_path_mut(field).expect(field).set(value).expect(field);
    }

    /// Only a Reach vehicle engine's `load and cruise sound` rows switch an
    /// attachment's loop (Sapien `0x1411A1320`), and only while the engine
    /// updates at all. No title reads the attachment's `secondary scale`
    /// for it.
    #[test]
    fn only_a_reach_engine_names_a_loops_alternate_function() {
        use blam_tags::{StringIdData, TagFieldData, TagReferenceData};
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join(game.as_str()).join("vehicle.json")).expect("vehicle definitions");
            for row in 0..3 {
                add_element(&mut tag, "unit/object/attachments");
                let looping = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"lsnd"), format!("sound\\loop_{row}"))) };
                set_field(&mut tag, &format!("unit/object/attachments[{row}]/type"), TagFieldData::TagReference(looping));
                set_field(&mut tag, &format!("unit/object/attachments[{row}]/secondary scale"), TagFieldData::StringId(StringIdData { string: "engine_ducker".to_owned() }));
            }
            add_element(&mut tag, "physics types/type-human_jeep");
            // Halo 3 and ODST have no such block.
            if !matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
                let rows = "physics types/type-human_jeep[0]/engine/load and cruise sound";
                for (row, attachment) in [2, 0].into_iter().enumerate() {
                    add_element(&mut tag, rows);
                    set_field(&mut tag, &format!("{rows}[{row}]/attachment index"), TagFieldData::LongBlockIndex(attachment));
                }
                // The second row names no function: the constant one.
                set_field(&mut tag, &format!("{rows}[0]/load cruise function"), TagFieldData::StringId(StringIdData { string: "abs_throttle".to_owned() }));
            }
            let planned = |tag: &TagFile| -> Vec<Option<String>> {
                let definition = read_owner_definition(&BackendTags::documents_only(game), tag, game, &mut Vec::new());
                definition.attachments.iter().map(|a| a.alternate_function.clone()).collect()
            };
            assert_eq!(planned(&tag), vec![None; 3], "{game:?}: an engine with no angular velocity never updates");
            set_field(&mut tag, "physics types/type-human_jeep[0]/engine/engine max angular velocity", TagFieldData::Real(9.5));
            let expected = if game == GameId::HaloReach { vec![Some("one".to_owned()), None, Some("abs_throttle".to_owned())] } else { vec![None; 3] };
            assert_eq!(planned(&tag), expected, "{game:?}");
        }
    }

    /// Every Reach vehicle type with an engine runs that update, a revenant
    /// with its tank's.
    #[test]
    fn every_reach_engine_reads_its_load_and_cruise_rows() {
        use blam_tags::TagFieldData;
        for (kind, engine) in [("human_tank", "engine"), ("human_jeep", "engine"), ("wolverine", "engine"), ("chopper", "engine"), ("boat", "engine"), ("revenant", "tank block/engine")] {
            let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join(GameId::HaloReach.as_str()).join("vehicle.json")).expect("vehicle definitions");
            add_element(&mut tag, &format!("physics types/type-{kind}"));
            let engine = format!("physics types/type-{kind}[0]/{engine}");
            add_element(&mut tag, &format!("{engine}/load and cruise sound"));
            set_field(&mut tag, &format!("{engine}/load and cruise sound[0]/attachment index"), TagFieldData::LongBlockIndex(4));
            for (speed, read) in [(0.001, false), (0.002, true)] {
                set_field(&mut tag, &format!("{engine}/engine max angular velocity"), TagFieldData::Real(speed));
                let functions = load_and_cruise_functions(&tag.root(), GameId::HaloReach);
                assert_eq!(functions.contains_key(&4), read, "{kind} at {speed}");
            }
        }
    }

    /// `PlannedOwner::variant` is the name of the variant the shared rule
    /// (`choose_variant_index`) picks, the name the Halo 4 cue callback
    /// compares (`0x140E45920`): the asked-for one in any letter case as
    /// the model spells it, an empty ask the definition's default, an
    /// empty default the model's first; an unknown name is no variant
    /// (`""`) on Halo 3 and the default on Halo 4; a model with no
    /// variants answers `""`; nothing known of the model keeps the ask.
    #[test]
    fn the_cue_filters_variant_is_the_chosen_variants_name() {
        let model = |default: &str, retry: bool| {
            let mut def = OwnerDefinition { model_read: true, ..OwnerDefinition::default() };
            def.lookup.variant_objects = ["base", "MP", "campaign"].iter().map(|n| ((*n).to_owned(), Vec::new())).collect();
            def.lookup.default_variant = default.to_owned();
            def.lookup.unknown_variant_takes_default = retry;
            def
        };
        let h3 = model("campaign", false);
        assert_eq!(chosen_variant_name(Some(&h3), "mp").as_deref(), Some("MP"), "the model's spelling");
        assert_eq!(chosen_variant_name(Some(&h3), "").as_deref(), Some("campaign"), "its default");
        assert_eq!(chosen_variant_name(Some(&h3), "missing").as_deref(), Some(""), "Halo 3: an unknown name is none");
        let h4 = model("campaign", true);
        assert_eq!(chosen_variant_name(Some(&h4), "missing").as_deref(), Some("campaign"), "Halo 4 retries the default");
        let no_default = model("", false);
        assert_eq!(chosen_variant_name(Some(&no_default), "").as_deref(), Some("base"), "no name at all: the first");
        let bare = OwnerDefinition { model_read: true, ..OwnerDefinition::default() };
        assert_eq!(chosen_variant_name(Some(&bare), "").as_deref(), Some(""), "a model with no variants");
        let unread = OwnerDefinition::default();
        assert_eq!(chosen_variant_name(Some(&unread), "mp").as_deref(), Some("mp"), "the model unknown: the ask stands");
        assert_eq!(chosen_variant_name(None, "").as_deref(), None);
    }

    /// footfalls.md "Gait": walk, run and sprint by the animation's mode;
    /// Halo 3 runs where the others sprint; Halo CE only walks or runs.
    #[test]
    fn footstep_gaits_follow_the_animation() {
        assert_eq!(animation_footstep_action(GameId::Halo3Odst, "combat:rifle:walk_front"), 0);
        assert_eq!(animation_footstep_action(GameId::Halo3Odst, "combat:rifle:move_front"), 1);
        assert_eq!(animation_footstep_action(GameId::HaloReach, "combat:rifle:sprint_front"), 6);
        assert_eq!(animation_footstep_action(GameId::Halo3, "combat:rifle:sprint_front"), 1);
        assert_eq!(animation_footstep_action(GameId::HaloCe, "stand rifle move-front"), 1);
        // Halo CE: the base seat decides (0x8C4D70), not the action.
        assert_eq!(animation_footstep_action(GameId::HaloCe, "stand rifle idle"), 1);
        assert_eq!(animation_footstep_action(GameId::HaloCe, "crouch rifle move-front"), 0);
        assert_eq!(animation_footstep_action(GameId::HaloCe, "alert rifle move-front"), 0);
        assert_eq!(animation_footstep_action(GameId::HaloCe, "Stand pistol move-left"), 1);
        assert_eq!(animation_footstep_action(GameId::HaloCe, "warthog-driver rifle move-front"), 0, "no base seat: -1 walks");
        assert_eq!(footstep_actions(GameId::HaloCe), &[0, 1]);
        assert_eq!(footstep_actions(GameId::Halo2), &FOOTSTEP_ACTIONS);
    }

    /// audit recheck group 4 producers #15: a supplied unit speed decides
    /// the gait by the game's rule (speed² > 2.25 runs, footfalls.md), even
    /// on a clip named `move`; the name keeps only the sprint input and
    /// Halo CE's gait byte; with no speed the name stands in, marked as a
    /// preview override.
    #[test]
    fn a_supplied_speed_decides_the_footstep_gait() {
        let gait = |game, name, speed| footstep_gait(game, name, speed);
        assert_eq!(gait(GameId::Halo3, "combat:rifle:move_front", Some(1.0)), FootstepGait { action: 0, preview_override: false }, "a slow `move` clip walks");
        assert_eq!(gait(GameId::Halo3, "combat:rifle:walk_front", Some(1.6)), FootstepGait { action: 1, preview_override: false }, "a fast walk clip runs");
        assert_eq!(gait(GameId::Halo2, "combat:rifle:sprint_front", Some(2.0)).action, 6);
        assert_eq!(gait(GameId::Halo2, "combat:rifle:walk_front", Some(2.0)).action, 1, "no sprint input: run");
        assert_eq!(gait(GameId::HaloCe, "stand rifle move-front", Some(0.0)).action, 1, "CE: the gait byte, not the speed");
        assert_eq!(gait(GameId::HaloCe, "crouch rifle move-front", Some(3.0)).action, 0, "CE: a crouching unit walks");
        assert_eq!(gait(GameId::Halo3, "combat:rifle:move_front", None), FootstepGait { action: 1, preview_override: true });
        assert!(gait(GameId::Halo3, "combat:rifle:move_front", Some(f32::NAN)).preview_override, "a non-finite speed is no speed");
    }

    #[test]
    fn note_reason_reads_a_leading_label_only() {
        assert_eq!(note_reason("MissingTag: sound\\a did not read"), Some((SilenceReason::MissingTag, "sound\\a did not read")));
        assert_eq!(note_reason("  UnsupportedCodec xma"), Some((SilenceReason::UnsupportedCodec, "xma")));
        assert_eq!(note_reason("MissingMedia"), Some((SilenceReason::MissingMedia, "")));
        assert_eq!(note_reason("MissingTarget: x").map(|r| r.0), Some(SilenceReason::MissingTarget));
        // A longer word is not the label.
        assert_eq!(note_reason("MissingTagged rows"), None);
        assert_eq!(note_reason("permutation 3 has no samples"), None);
    }

    /// The device reader's notes reach the plan: a labeled note keeps its
    /// label, an unlabeled one (a combiner the game does not resolve on a
    /// device edge) is `UnsupportedVersion`, each on the device.
    #[test]
    fn device_notes_become_plan_diagnostics() {
        let notes = vec!["d: `on` is sound_combiner `sound\\c`: the device sound helper (0x140F2BE40) posts only sounds and effects; not played".to_owned(), "MissingTag: sound\\gone".to_owned()];
        let diagnostics = device_note_diagnostics("objects\\d", &notes);
        assert_eq!(diagnostics.len(), 2);
        assert_eq!(diagnostics[0].reason, SilenceReason::UnsupportedVersion);
        assert!(diagnostics[0].detail.contains("0x140F2BE40"));
        assert_eq!((diagnostics[1].reason, diagnostics[1].detail.as_str()), (SilenceReason::MissingTag, "sound\\gone"));
        assert!(diagnostics.iter().all(|d| d.subject == "objects\\d"));
        assert!(device_note_diagnostics("objects\\d", &[]).is_empty());
    }

    #[test]
    fn scale_functions_drop_none_and_empty() {
        assert_eq!(scale_function_name(Some("A in".into())), Some("A in".into()));
        assert_eq!(scale_function_name(Some("none".into())), None);
        assert_eq!(scale_function_name(Some("  ".into())), None);
        assert_eq!(scale_function_name(None), None);
        assert_eq!(scale_function_name(Some("engine_power ".into())), Some("engine_power".into()));
    }

    #[test]
    fn extensions_strip_only_the_named_ones() {
        assert_eq!(strip_tag_extension("sound\\a.sound_looping", &["sound_looping"]), "sound\\a");
        assert_eq!(strip_tag_extension("sound\\v1.0", &["sound"]), "sound\\v1.0");
        assert_eq!(cue_target("sound\\a.sound_looping"), (true, "sound\\a".to_owned()));
        assert_eq!(cue_target("sound\\b.sound"), (false, "sound\\b".to_owned()));
        assert_eq!(cue_target("sound\\c"), (false, "sound\\c".to_owned()));
    }

    #[test]
    fn dependencies_start_at_the_first_read_once_each() {
        let reads: Vec<String> = ["scenario:a", "sound:x", "SOUND:X", "sound_looping:y"].iter().map(|s| s.to_string()).collect();
        assert_eq!(plan_dependencies(&reads, 1), vec!["sound:x".to_owned(), "sound_looping:y".to_owned()]);
        // A record taken since: everything there is.
        assert_eq!(plan_dependencies(&reads[..1], 3), vec!["scenario:a".to_owned()]);
    }

    #[test]
    fn locators_order_by_source_then_row_and_children_follow() {
        let placement = |source: &str, row: u32| OwnerLocator::Placement { source: source.into(), kind: ObjectTypeKey(8), block_index: row };
        let child = OwnerLocator::Child { parent: Box::new(placement("a", 1)), slot: 0 };
        let mut locators = vec![child.clone(), placement("b", 0), placement("a", 2), placement("a", 1)];
        locators.sort();
        assert_eq!(locators, vec![placement("a", 1), placement("a", 2), placement("b", 0), child]);
        // The same slot under two parents is two roles.
        assert_ne!(OwnerLocator::Child { parent: Box::new(placement("a", 1)), slot: 2 }, OwnerLocator::Child { parent: Box::new(placement("a", 2)), slot: 2 });
    }

    #[test]
    fn diagnostics_keep_the_first_of_each() {
        let d = |s: &str| PlanDiagnostic { reason: SilenceReason::MissingTag, subject: s.into(), detail: "x".into() };
        assert_eq!(dedup_diagnostics(vec![d("a"), d("b"), d("a")]), vec![d("a"), d("b")]);
    }

    #[test]
    fn device_effects_take_the_path_side() {
        assert_eq!(device_effect_path(&("open".into(), "fx\\door".into())), "fx\\door");
        assert_eq!(device_effect_path(&("fx\\door".into(), "open".into())), "fx\\door");
    }

    #[test]
    fn only_classic_and_wwise_games_prepare() {
        assert!(has_sound_engine(GameId::HaloCe) && has_sound_engine(GameId::Halo2Amp));
        assert!(!has_sound_engine(GameId::CampaignEvolved) && !has_sound_engine(GameId::Halo5));
    }

    fn engine_attachment() -> PlannedAttachment {
        PlannedAttachment {
            ordinal: 3,
            looping: "sound\\engine".into(),
            marker: None,
            primary_scale: Some("engine".into()),
            alternate_function: Some("idle".into()),
            primary_rest: None,
            alternate_rest: None,
            turn_off_with: None,
        }
    }

    fn named_rest(functions: crate::objects::object_functions::ObjectFunctions, parent: Option<Arc<OwnerRest>>) -> OwnerRest {
        OwnerRest::new(Some(&DefinitionFunctions::Named(Arc::new(functions))), RestPlace::default(), None, parent)
    }

    /// A scale active at rest carries its value; one off at rest (a
    /// constant 0 maps inactive) carries none, as an unsupplied input stays
    /// inactive (producer-state.md: "carry an active bit").
    #[test]
    fn rest_values_are_kept_only_while_active() {
        let functions = crate::objects::object_functions::halo3_test_functions(*b"scen", 0, &[("", "engine", 0.5), ("", "idle", 0.0)]);
        let rest = named_rest(functions, None);
        let a = with_rest(&engine_attachment(), &rest);
        assert_eq!(a.primary_rest, Some(0.5));
        assert_eq!(a.alternate_rest, None);
        assert_eq!(a.turn_off_with, None);
        // Everything else is kept.
        assert_eq!(PlannedAttachment { primary_rest: None, ..a }, engine_attachment());
    }

    /// `turn off with` is an enabling condition: with the gate's function
    /// off at rest the scale is inactive (no rest value) and the gate is
    /// named for the report; with it on, the scale runs at its value.
    #[test]
    fn the_scale_function_gate_is_named_and_applied_at_rest() {
        let mut gated = crate::objects::object_functions::halo3_test_functions(*b"vehi", 1, &[("", "engine", 0.5)]);
        gated.functions[0].turn_off_with = "my_seat_gate".into();
        let rest = named_rest(gated.clone(), None);
        let a = with_rest(&engine_attachment(), &rest);
        assert_eq!(a.turn_off_with.as_deref(), Some("my_seat_gate"));
        assert_eq!(a.primary_rest, None, "no driver at rest");
        // The gate made on by another function: the scale is active.
        gated.functions.push(crate::objects::object_functions::halo3_test_functions(*b"vehi", 1, &[("", "my_seat_gate", 1.0)]).functions.remove(0));
        let a = with_rest(&engine_attachment(), &named_rest(gated, None));
        assert_eq!(a.primary_rest, Some(0.5));
        // Down the import chain: `engine` reads `my_power`, which is gated.
        let mut chain = crate::objects::object_functions::halo3_test_functions(*b"vehi", 1, &[("my_power", "engine", 0.5), ("", "my_power", 1.0)]);
        chain.functions[1].turn_off_with = "driver_seat_occupied".into();
        assert_eq!(function_gate(&chain, "engine", 0).as_deref(), Some("driver_seat_occupied"));
        assert_eq!(function_gate(&chain, "one", 0), None);
    }

    /// A variant child asks its parent for a name it does not answer.
    #[test]
    fn a_child_asks_its_parent_for_other_names() {
        let parent = Arc::new(named_rest(crate::objects::object_functions::halo3_test_functions(*b"vehi", 0, &[("", "engine", 0.75)]), None));
        let child = named_rest(crate::objects::object_functions::halo3_test_functions(*b"scen", 0, &[("", "idle", 0.25)]), Some(parent));
        assert_eq!(child.value("engine"), Some((0.75, true)));
        assert_eq!(child.value("idle"), Some((0.25, true)));
        // No functions of its own: the parent's.
        let bare = OwnerRest { own: None, parent: Some(Arc::new(named_rest(crate::objects::object_functions::halo3_test_functions(*b"scen", 0, &[("", "engine", 0.5)]), None))) };
        assert_eq!(bare.value("engine"), Some((0.5, true)));
        assert_eq!(OwnerRest::default().value("engine"), None);
        assert_eq!(bare.value(""), Some((1.0, true)), "the constant one needs no functions");
    }

    /// A root asked a name it does not answer reads it 0 and off: the
    /// shared step (`object_functions::rest_step`) the level's object table
    /// and a host's `RestObject` take too.
    #[test]
    fn a_root_reads_a_name_it_does_not_answer_as_off() {
        let rest = named_rest(crate::objects::object_functions::halo3_test_functions(*b"scen", 0, &[("", "engine", 0.5)]), None);
        assert_eq!(rest.value("missing"), Some((0.0, false)));
        assert_eq!(rest.value("engine"), Some((0.5, true)));
        assert_eq!(rest.value("zero"), Some((0.0, false)));
    }

    /// A held weapon never asks its unit for a name it does not answer
    /// (`held_weapon_parent_rest`: the parent walk needs
    /// `_object_created_with_parent_bit`, Ares `objects.cpp:4076`, H4
    /// `0x140E43910`), where a variant child of the same unit does.
    #[test]
    fn a_held_weapon_does_not_ask_its_unit() {
        assert!(held_weapon_parent_rest().is_none());
        let unit = Arc::new(named_rest(crate::objects::object_functions::halo3_test_functions(*b"bipd", 0, &[("", "engine", 0.75)]), None));
        let weapon_functions = || crate::objects::object_functions::halo3_test_functions(*b"weap", 0, &[("", "idle", 0.25)]);
        let held = named_rest(weapon_functions(), held_weapon_parent_rest());
        let variant_child = named_rest(weapon_functions(), Some(Arc::clone(&unit)));
        assert_eq!(variant_child.value("engine"), Some((0.75, true)), "a variant child asks its parent");
        assert_ne!(held.value("engine"), Some((0.75, true)), "a held weapon answers from its own functions only");
        assert_eq!(held.value("idle"), Some((0.25, true)), "its own name");
    }

    /// How far up `object_get_function_value` finds a name: the child
    /// itself for its own, its parent (and on up) for any other, never past
    /// an owner with no parent; a held weapon and Halo CE answer
    /// themselves (Ares `objects.cpp:4076`; Halo 2 `0x86F2F0`, Reach
    /// `0x140D47160`, H4 `0x140E43910`, H2AMP `0x140E429E0`; CE
    /// `0x803500`).
    #[test]
    fn the_answering_ancestor_is_found_by_depth() {
        let vehicle = Arc::new(named_rest(crate::objects::object_functions::halo3_test_functions(*b"vehi", 0, &[("", "engine", 0.75)]), None));
        let turret = Arc::new(named_rest(crate::objects::object_functions::halo3_test_functions(*b"vehi", 0, &[("", "spin", 0.5)]), Some(Arc::clone(&vehicle))));
        let light = named_rest(crate::objects::object_functions::halo3_test_functions(*b"scen", 0, &[("", "glow", 0.25)]), Some(Arc::clone(&turret)));
        assert_eq!(light.answering_depth("glow"), Some(0), "its own");
        assert_eq!(light.answering_depth("spin"), Some(1), "its parent's");
        assert_eq!(light.answering_depth("engine"), Some(2), "its grandparent's");
        assert_eq!(light.answering_depth("one"), Some(0), "a constant is answered at once");
        assert_eq!(vehicle.answering_depth("missing"), Some(0), "a root answers (0, off) itself");
        assert_eq!(OwnerRest::default().answering_depth("engine"), None, "nothing to ask");
        let held = named_rest(crate::objects::object_functions::halo3_test_functions(*b"weap", 0, &[("", "idle", 0.25)]), held_weapon_parent_rest());
        assert_eq!(held.answering_depth("engine"), Some(0), "a held weapon never asks its unit");
        let ce = OwnerRest { own: Some(RestFunctions::Ce { outputs: [0.0; 4], active: [false; 4], turn_off_with: [None; 4] }), parent: Some(vehicle) };
        assert_eq!(ce.answering_depth("A out"), Some(0), "Halo CE reads its own outputs");
    }

    /// The plan's function sources: each name a child reads that an
    /// ancestor answers, with that ancestor's locator; its own names and
    /// those of no ancestor stay on it.
    #[test]
    fn function_sources_name_the_answering_ancestor() {
        let root = OwnerLocator::Standalone { path: "objects\\warthog".into() };
        let turret = OwnerLocator::Child { parent: Box::new(root.clone()), slot: 0 };
        let light = OwnerLocator::Child { parent: Box::new(turret.clone()), slot: 1 };
        let names = vec!["glow".to_owned(), "spin".to_owned(), "engine".to_owned(), "nothing".to_owned()];
        let depth = |name: &str| match name {
            "glow" => Some(0),
            "spin" => Some(1),
            "engine" => Some(2),
            _ => None,
        };
        let sources = function_sources(&light, &names, depth);
        assert_eq!(sources, vec![("spin".to_owned(), turret.clone()), ("engine".to_owned(), root.clone())]);
        // A depth past the top of the chain keeps the name on the owner.
        assert!(function_sources(&root, &names, depth).is_empty());
        let mut plan = SoundPlan::empty(GameId::Halo3);
        plan.owners.push(PlannedOwner { locator: light.clone(), ..planned_owner_for_test() });
        plan.function_sources.insert(light, sources);
        assert_eq!(plan.functions_answered_for_children(&root), vec!["engine".to_owned()]);
        assert_eq!(plan.functions_answered_for_children(&turret), vec!["spin".to_owned()]);
        // The turret is no owner (it makes no sound), yet it is named: the
        // host supplies it by locator.
        assert!(!plan.owners.iter().any(|o| o.locator == turret));
        assert_eq!(plan.answering_ancestors(), vec![turret, root]);
    }

    /// What a host evaluates on each object itself: a child's or a held
    /// weapon's own names, those a silent child or a silent root answers,
    /// and never a planned root's (its pose carries them) nor one an
    /// ancestor answers. Control: a child that reads nothing is not asked.
    #[test]
    fn nested_objects_are_asked_for_their_own_names_and_their_childrens() {
        let root = OwnerLocator::Standalone { path: "objects\\warthog".into() };
        let child = |parent: &OwnerLocator, slot: u16| OwnerLocator::Child { parent: Box::new(parent.clone()), slot };
        let (turret, light, quiet, weapon) = (child(&root, 0), child(&child(&root, 0), 1), child(&root, 3), child(&root, held_weapon_slot(HeldHand::Primary)));
        let scaled = |name: &str| PlannedAttachment { primary_scale: Some(name.to_owned()), alternate_function: None, ..engine_attachment() };
        let owner = |locator: &OwnerLocator, names: &[&str]| PlannedOwner { locator: locator.clone(), attachments: names.iter().map(|name| scaled(name)).collect(), ..planned_owner_for_test() };
        let answered = |name: &str, by: &OwnerLocator| (name.to_owned(), by.clone());
        let mut plan = SoundPlan::empty(GameId::Halo3);
        plan.owners = vec![owner(&light, &["Glow", "spin", "engine"]), owner(&quiet, &[]), owner(&weapon, &["heat"])];
        plan.function_sources.insert(light.clone(), vec![answered("spin", &turret), answered("engine", &root)]);
        let asked = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect::<Vec<_>>();
        let nested = vec![(light, asked(&["glow"])), (weapon, asked(&["heat"])), (turret, asked(&["spin"]))];
        let mut silent_root = nested.clone();
        silent_root.push((root.clone(), asked(&["engine"])));
        assert_eq!(plan.nested_functions(), silent_root);
        plan.owners.insert(0, owner(&root, &["engine"]));
        assert_eq!(plan.nested_functions(), nested, "a planned root's go with its pose");
        assert_eq!(plan.functions_read_by(&plan.owners[1]), asked(&["glow"]));
    }

    /// What an owner's sound reads: its attachments' scales (never their
    /// gate, which the scale's own evaluation asks) and its RTPC and
    /// sweetener rows' functions, lowercase, each once.
    #[test]
    fn owner_function_names_cover_every_reader() {
        let a = PlannedAttachment { primary_scale: Some("Engine".into()), alternate_function: Some("engine".into()), turn_off_with: Some("driver_seat_occupied".into()), ..engine_attachment() };
        let loaded = PlannedAttachment { primary_scale: Some("engine".into()), alternate_function: Some("Abs_Throttle".into()), ..engine_attachment() };
        let owner = PlannedOwner { attachments: vec![a, loaded], ..planned_owner_for_test() };
        let names = owner_function_names(&owner, None, None);
        assert_eq!(names, vec!["engine".to_owned(), "abs_throttle".to_owned()]);
    }

    fn planned_owner_for_test() -> PlannedOwner {
        PlannedOwner {
            locator: OwnerLocator::Environment,
            definition: None,
            kind: None,
            name: None,
            level_object: None,
            transform: IDENTITY_TRANSFORM,
            attachments: Vec::new(),
            sound_scenery: None,
            animation_graph: None,
            effects: Vec::new(),
            device: None,
            markers: Vec::new(),
            node_zero: None,
            markers_known: false,
            parent_marker: None,
            model: None,
            variant: None,
            material_effects: None,
            top_level_for_aoe_damage: false,
            held: None,
        }
    }

    /// Halo CE's scales name outputs (`A out`…): the output's value and
    /// active bit, its `turn off with` by output name.
    #[test]
    fn halo_ce_scales_read_outputs() {
        let rest = OwnerRest {
            own: Some(RestFunctions::Ce { outputs: [0.0, 0.0, 0.5, 0.0], active: [false, false, true, false], turn_off_with: [None, None, Some(0), None] }),
            parent: None,
        };
        assert_eq!(rest.value("C out"), Some((0.5, true)));
        assert_eq!(rest.value("a out"), Some((0.0, false)));
        assert_eq!(rest.gate("C out").as_deref(), Some("A out"));
        assert_eq!(rest.gate("B out"), None);
        assert_eq!(rest.value("engine"), None);
        let a = PlannedAttachment { primary_scale: Some("C out".into()), alternate_function: None, ..engine_attachment() };
        let a = with_rest(&a, &rest);
        assert_eq!((a.primary_rest, a.alternate_rest, a.turn_off_with.as_deref()), (Some(0.5), None, Some("A out")));
    }

    /// Halo 3 `bunkerworld`'s variant children (composed-owners.md: two
    /// child loop slots) carry their node zero in object space, read from
    /// the same model as their markers, so a host can place a missed
    /// marker there (family-lifetimes.md: H3 "supplied node zero from the
    /// object's node array"). The level's planned roots carry theirs too.
    #[test]
    #[ignore = "reads the Halo 3 editing kit (BLAM_TEST_H3EK)"]
    fn kit_halo3_variant_children_carry_node_zero() {
        use crate::objects::object_placement::CreationOptions;
        use crate::scenario::scenario_zone_state::level_load;
        use crate::tag_files::test_kits::{definitions_root, kit_source};
        let Some(source) = kit_source(GameId::Halo3) else { return };
        let tags = BackendTags::new(Arc::new(source), GameId::Halo3, &definitions_root());
        let path = "levels\\dlc\\bunkerworld\\bunkerworld";
        if !tags.tags().join(format!("{}.scenario", path.replace('\\', "/"))).is_file() {
            eprintln!("skip: {path} is not in the Halo 3 kit");
            return;
        }
        let level = level_load(&tags, path, None, &CreationOptions::default()).expect("bunkerworld loads");
        let plan = prepare_sound_scene(&tags, SceneInput::Level(&level), &PrepareOptions::default()).expect("Halo 3 has a sound engine").plan;
        let children: Vec<&PlannedOwner> = plan.owners.iter().filter(|o| matches!(o.locator, OwnerLocator::Child { .. })).collect();
        assert!(!children.is_empty(), "bunkerworld plans variant children");
        for owner in plan.owners.iter().filter(|o| o.markers_known) {
            let zero = owner.node_zero.unwrap_or_else(|| panic!("{:?}: its model read, so its node zero is known", owner.locator));
            assert!(zero.iter().all(|v| v.is_finite()), "{:?}", owner.locator);
        }
        assert!(plan.owners.iter().filter(|o| o.locator == OwnerLocator::Environment).all(|o| o.node_zero.is_none()));
    }

    /// `top level for AOE damage` is read by its option name from the
    /// unit's own `unit` struct `flags` (Halo 3 / ODST / Reach
    /// `unit_flags`, Halo 4 / H2AMP `unit_flags_part1`), for every unit
    /// group; a weapon has no `unit` struct, and a layout without the
    /// option (Halo 2) reads it clear.
    #[test]
    fn the_unit_top_level_for_aoe_damage_flag_is_read_by_name() {
        let definitions = blam_tags::test_kits::definitions_root();
        for (title, group) in [("halo4_mcc", "vehicle"), ("halo2amp_mcc", "biped"), ("halo3_mcc", "vehicle"), ("halo3odst_mcc", "giant"), ("haloreach_mcc", "biped")] {
            let path = definitions.join(title).join(format!("{group}.json"));
            let mut tag = TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(!unit_top_level_for_aoe_damage(&tag), "{title} {group}: clear in a new tag");
            {
                let mut root = tag.root_mut();
                let mut flags = root.field_path_mut("unit/flags").unwrap_or_else(|| panic!("{title} {group}: a unit has `unit/flags`"));
                let mut flag = flags.flag_mut("top level for AOE damage").unwrap_or_else(|| panic!("{title} {group}: the option is named"));
                assert!(flag.set(true).is_ok());
            }
            assert!(unit_top_level_for_aoe_damage(&tag), "{title} {group}: set");
        }
        let weapon = TagFile::new(definitions.join("halo4_mcc").join("weapon.json")).expect("the weapon definition loads");
        assert!(!unit_top_level_for_aoe_damage(&weapon), "a weapon is no unit");
        let halo2 = TagFile::new(definitions.join("halo2_mcc").join("vehicle.json")).expect("the Halo 2 vehicle definition loads");
        assert!(!unit_top_level_for_aoe_damage(&halo2), "Halo 2 names no such option");
    }

    /// A held weapon's slot is past every variant child's, one per hand,
    /// and the left hand is the secondary's.
    #[test]
    fn held_weapon_slots_are_their_own() {
        assert_ne!(held_weapon_slot(HeldHand::Primary), held_weapon_slot(HeldHand::Secondary));
        assert!(held_weapon_slot(HeldHand::Secondary) > u16::from(u8::MAX), "past any variant's `objects` rows");
        assert!(!HeldHand::Primary.left_hand() && HeldHand::Secondary.left_hand());
    }

    /// The preview holds weapons where the drawing does: Halo CE any unit
    /// (`load_ce_object`: a biped what it is handed, a vehicle its first
    /// weapon), Halo 2 on a biped only (`attach_unit_weapons`).
    #[test]
    fn held_weapons_apply_where_the_drawing_holds_them() {
        assert!(held_weapons_apply(GameId::HaloCe, Some(ObjectType::Biped)));
        assert!(held_weapons_apply(GameId::HaloCe, Some(ObjectType::Vehicle)));
        assert!(!held_weapons_apply(GameId::HaloCe, Some(ObjectType::Scenery)));
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert!(held_weapons_apply(game, Some(ObjectType::Biped)), "{game:?}");
            assert!(!held_weapons_apply(game, Some(ObjectType::Vehicle)), "{game:?}: a vehicle's guns are part of it");
            assert!(!held_weapons_apply(game, Some(ObjectType::Weapon)), "{game:?}");
            assert!(!held_weapons_apply(game, None), "{game:?}");
        }
    }

    /// Plan `unit` standalone holding `weapons` (`[primary, secondary]`),
    /// and each weapon on its own: the held owners, and the weapons a
    /// standalone plan finds anything audible on (its root's attachments,
    /// effects, sweeteners or RTPCs).
    fn held_plan(game: GameId, unit: (&str, &str), weapons: [Option<&str>; 2]) -> Option<(SoundPlan, Vec<String>)> {
        use crate::tag_files::test_kits::{definitions_root, kit_source};
        let source = kit_source(game)?;
        let tags = BackendTags::new(Arc::new(source), game, &definitions_root());
        let (group, path) = unit;
        if !tags.tags().join(format!("{}.{group}", path.replace('\\', "/"))).is_file() {
            eprintln!("skip: {path} is not in the {game:?} kit");
            return None;
        }
        let input = ObjectSceneInput { group, path, loaded: None, variant: None, animation_graph: None, held_weapons: weapons };
        let plan = prepare_sound_scene(&tags, SceneInput::Object(input), &PrepareOptions::default()).expect("a sound engine").plan;
        let mut audible = Vec::new();
        for weapon in weapons.into_iter().flatten() {
            let input = ObjectSceneInput { group: "weapon", path: weapon, loaded: None, variant: None, animation_graph: None, held_weapons: [None, None] };
            let alone = prepare_sound_scene(&tags, SceneInput::Object(input), &PrepareOptions::default()).expect("a sound engine").plan;
            let root = OwnerLocator::Standalone { path: weapon.to_owned() };
            let makes_sound = alone.owners.iter().find(|o| o.locator == root).is_some_and(|o| !o.attachments.is_empty() || !o.effects.is_empty())
                || alone.object_sweeteners.contains_key(&root)
                || alone.object_rtpcs.contains_key(&root);
            if makes_sound {
                audible.push(weapon.to_ascii_lowercase());
            }
        }
        Some(((*plan).clone(), audible))
    }

    /// The held owners of `plan` under its standalone root `unit`: each a
    /// weapon child at its hand's slot, hung from a marker of the root's
    /// (the hand) when it names one, never also planned elsewhere.
    fn check_held(plan: &SoundPlan, unit: &str, weapons: [Option<&str>; 2], audible: &[String]) {
        let root = OwnerLocator::Standalone { path: unit.to_owned() };
        let root_owner = plan.owners.iter().find(|o| o.locator == root).expect("the root is always planned");
        for (hand, weapon) in [HeldHand::Primary, HeldHand::Secondary].into_iter().zip(weapons) {
            let locator = OwnerLocator::Child { parent: Box::new(root.clone()), slot: held_weapon_slot(hand) };
            let owner = plan.owners.iter().find(|o| o.locator == locator);
            let Some(weapon) = weapon else {
                assert!(owner.is_none(), "{hand:?}: nothing held, nothing planned");
                continue;
            };
            let audible = audible.contains(&weapon.to_ascii_lowercase());
            assert_eq!(owner.is_some(), audible, "{hand:?} {weapon}: held iff the weapon makes sound on its own");
            let Some(owner) = owner else { continue };
            assert_eq!(owner.held, Some(hand));
            assert_eq!(owner.kind, Some(ObjectTypeKey::from(ObjectType::Weapon)));
            assert!(owner.definition.as_deref().is_some_and(|d| d.eq_ignore_ascii_case(weapon)));
            assert!(!owner.top_level_for_aoe_damage, "a weapon is no unit");
            if let Some(hand_marker) = &owner.parent_marker {
                assert!(root_owner.markers.iter().any(|(n, _)| n.eq_ignore_ascii_case(hand_marker)), "{weapon}: hangs from the unit's marker `{hand_marker}`");
            }
            assert!(owner.transform.iter().all(|v| v.is_finite()));
            // Planned once per hand: no owner other than a held one plays
            // this weapon (the unit has no variant child of it).
            assert!(plan.owners.iter().filter(|o| o.definition.as_deref().is_some_and(|d| d.eq_ignore_ascii_case(weapon))).all(|o| o.held.is_some()), "{weapon}: no duplicate owner");
        }
        // Only held weapons carry `held`.
        assert!(plan.owners.iter().filter(|o| o.held.is_some()).all(|o| matches!(&o.locator, OwnerLocator::Child { slot, .. } if *slot >= held_weapon_slot(HeldHand::Secondary))));
    }

    /// Halo 3: the Master Chief holding weapons plans each (when it makes
    /// sound) as its own weapon owner at the right hand; holding none plans
    /// none. At least one of the weapons tried makes sound, so the check
    /// sees a held owner.
    #[test]
    #[ignore = "reads the Halo 3 editing kit (BLAM_TEST_H3EK)"]
    fn kit_halo3_held_weapons_are_owners_in_the_hand() {
        let unit = "objects\\characters\\masterchief\\masterchief";
        let weapons = ["objects\\weapons\\rifle\\smg\\smg", "objects\\weapons\\turret\\flamethrower\\flamethrower", "objects\\weapons\\support_low\\sentinel_gun\\sentinel_gun", "objects\\weapons\\rifle\\assault_rifle\\assault_rifle"];
        let mut any = false;
        for weapon in weapons {
            let held = [Some(weapon), Some(weapon)];
            let Some((plan, audible)) = held_plan(GameId::Halo3, ("biped", unit), held) else { return };
            check_held(&plan, unit, held, &audible);
            any |= !audible.is_empty();
        }
        assert!(any, "one of the weapons tried makes sound on its own");
        let Some((plan, _)) = held_plan(GameId::Halo3, ("biped", unit), [None, None]) else { return };
        assert!(plan.owners.iter().all(|o| o.held.is_none()), "nothing held");
    }

    /// Halo 4: a held weapon is an owner of its own (its sweeteners and
    /// RTPCs keyed by its locator) when it makes sound on its own.
    #[test]
    #[ignore = "reads the Halo 4 editing kit (BLAM_TEST_H4EK)"]
    fn kit_halo4_held_weapon_is_an_owner_in_the_hand() {
        let unit = "objects\\characters\\storm_masterchief\\storm_masterchief";
        let weapon = "objects\\weapons\\rifle\\storm_assault_rifle\\storm_assault_rifle";
        let held = [Some(weapon), None];
        let Some((plan, audible)) = held_plan(GameId::Halo4, ("biped", unit), held) else { return };
        check_held(&plan, unit, held, &audible);
    }

    /// Halo CE: the cyborg holding the assault rifle plans it (one hand
    /// only: a secondary is ignored).
    #[test]
    #[ignore = "reads the Halo CE editing kit (BLAM_TEST_HCEEK)"]
    fn kit_halo_ce_held_weapon_is_an_owner_in_the_hand() {
        let unit = "characters\\cyborg\\cyborg";
        let weapon = "weapons\\assault rifle\\assault rifle";
        let Some((plan, audible)) = held_plan(GameId::HaloCe, ("biped", unit), [Some(weapon), Some(weapon)]) else { return };
        check_held(&plan, unit, [Some(weapon), None], &audible);
    }
}
