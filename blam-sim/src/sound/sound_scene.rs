//! Preparing a scene's sound (spec §5.1): from the objects of a level or of
//! an object opened alone ([`LevelObjects`]) and the runtime forms of the
//! tags they name to an immutable [`SoundPlan`]: the owners that make sound
//! and their producers, every definition they name, the level's surroundings,
//! and what could not be read.
//!
//! A plan is always made whole, on a worker ([`prepare_sound_scene`]). It
//! holds no tag, only forms ([`crate::tag_files::runtime_tag`]): what did not
//! change since the last plan is the same `Arc`, so a world that is given the
//! new plan sees by comparing what did. Nothing is decoded here.
//!
//! The owners are the rows of [`LevelObjects`], in their order: what the
//! scenario places (its resources and child scenarios composed, so H4
//! Valhalla's and H2AMP Coagulation's audio children are among them), the
//! children of each one's model variant, the weapons its units hold; or the
//! one opened object and what it carries. An object nothing on which can
//! sound is no owner, except the opened one and one that carries an owner:
//! the questions a combiner asks of its owner's holder, and the walk up the
//! seats, go from owner to owner. Of its definition
//! ([`crate::objects::object_definitions::ObjectDefinition`]) an owner takes
//! the attachments: a `lsnd` row with its ordinal, marker and primary scale
//! and the function that switches it to its alternate loop (Reach's `load and
//! cruise sound`), an `effe` row when its effect makes sound; `snd!` rows are
//! not autoplayed (spec §5.2; native.md §2). What only sound reads of the
//! definition is [`ObjectSounds`]. A sound scenery's volume and distances are
//! its placement's ([`SoundPlacement`]).
//!
//! An owner's markers and functions are lists ([`PlannedOwner::markers`],
//! [`PlannedOwner::functions`]) and everything else names them by position,
//! so a step sends frames and values and looks nothing up by name. What a
//! function is now, a parent's answers included, the object's state says;
//! the plan keeps no value.
//!
//! References: `composed-owners.md`, `preview-owners.md`, `host-owners.md`,
//! `producer-inventory.md`, `family-lifetimes.md`, `child-lifetime.md`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blam_tags::game::GameId;
use blam_tags::{TagName, TagReadList};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effects::definition::EffectDefinition;
use crate::effects::rain_reach::ReachWeather;
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_lighting_flags::Sweetener;
use crate::objects::object_markers::{MarkerAt, MarkerRule, MarkerUse};
use crate::objects::object_placement::{LevelObject, LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use crate::physics::water_physics::WaterVolumes;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::{Level, LoadedLevel};
use crate::sky_atm::atmosphere::setting_weights;
use crate::sound::game_sound::{AnimationSounds, DeviceSounds, EffectSound, FootstepOutcome, FootstepPart, effect_sounds, footstep_parts};
use crate::sound::looping_sound_definitions::LoopingSoundDefinition;
use crate::sound::looping_sound_manager::SoundLookup;
use crate::sound::object_sounds::ObjectSounds;
use crate::sound::sound_banks::{BankRequest, bank_request};
use crate::sound::sound_classes::{Halo3MultiplayerMix, SoundClass, SoundTables};
use crate::sound::sound_commands::{SilenceReason, SoundSettings};
use crate::sound::sound_definitions::{SoundDefinition, SoundParams};
use crate::sound::sound_environment_definitions::EnvironmentPlan;
use crate::sound::sound_ids::MediaId;
use crate::sound::sound_media::{PlannedMedia, ResourceStamp};
use crate::sound::sound_object_rtpcs::{ObjectRtpc, plan_object_rtpcs};
use crate::sound::sound_object_sweeteners::{ObjectSweetener, plan_object_sweeteners};
use crate::sound::sound_obstruction::ObstructionWorld;
use crate::sound::sound_rules::SoundRules;
use crate::sound::sound_scenery::SoundVolume;
use crate::sound::sound_world::ReachSapienActivation;
use crate::sound::structure_sound::SoundPlacement;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::cluster_palettes;
use crate::tag_files::Tags;

/// Names one plan in this process, counting up from 1; 0 is "no plan".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanId(pub u64);

impl PlanId {
    fn next() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(1);
        PlanId(MADE.fetch_add(1, Ordering::Relaxed))
    }
}

/// Who a sound belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SourceOwner {
    /// A row of [`LevelObjects`].
    Object(ObjectIndex),
    /// A run of an effect that hangs on no object: its position in the list
    /// given to `StartedEffects::new`.
    PlacedEffect(u32),
}

/// A place on an owner by a marker's name.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedMarker {
    pub name: Arc<str>,
    /// The first marker of that name the object draws ([`ObjectModel::find`]
    /// with [`MarkerUse::Sound`]). A name the model lacks: node 0 of the
    /// object that owns the attachment (a variant child's own, never its
    /// parent's) in Halo 2 (Sapien `0x5B4790` -> `0x9CD0F0`, the look-up
    /// `0x9C5970`), Halo 3 (Sapien `0x140944640`) and ODST (Sapien
    /// `0x14056DE70` -> `0x1409E7B30` -> `0x1409DF950`), the object's origin
    /// in Reach, Halo 4 and H2AMP; both have [`MarkerAt::marker`] `None`.
    /// `None` in Halo CE: its loops and footsteps are silent there, its
    /// other one-shots play at the origin. An empty name has no row: it is
    /// the origin in every game.
    pub at: Option<MarkerAt>,
}

/// One `lsnd` attachment on an owner.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedAttachment {
    /// The attachment's row in the object's `attachments` block (gaps kept).
    pub ordinal: u16,
    pub looping: TagReference,
    /// Position in [`PlannedOwner::markers`]; `None`: the origin.
    pub marker: Option<u16>,
    /// Position in [`PlannedOwner::functions`] of the function that scales
    /// it; `None`: always on. The scale's own value asks what it turns off
    /// with, so an idle Warthog's engine loop stays off by `(0, inactive)`
    /// (producer-state.md, vehicle-inputs.md).
    pub primary: Option<u16>,
    /// The function that switches it to its alternate loop, Reach's alone
    /// ([`ObjectSounds::alternates`]). Never the attachment's `secondary
    /// scale`: every title makes a sound attachment's record from the
    /// primary scale alone (Halo 2 tag_test `0x866D20`, Ares
    /// `objects.cpp:10503`, Reach Sapien `0x141070910`).
    pub secondary: Option<u16>,
}

/// One object that can sound, or a placed effect that does. Its lists are
/// what a step sends values for, by position.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedOwner {
    pub owner: SourceOwner,
    /// Who made the object: how a reload finds it again. `None` for a placed
    /// effect.
    pub origin: Option<ObjectOrigin>,
    pub kind: Option<ObjectType>,
    pub definition: Option<TagReference>,
    /// The object it hangs on, owner or not.
    pub parent: Option<ObjectIndex>,
    /// A weapon its unit holds in a hand. The game creates a held weapon by
    /// itself and attaches it to the unit (it is no model variant child, so
    /// it lacks `_object_created_with_parent_bit`: `sound_combiners` module
    /// note), and readies it in the unit's hands (`weapon_ready` H4
    /// `0x140EA8880`; H2AMP `0x140EA72E0`, either hand).
    pub held: Option<HeldHand>,
    pub name: Option<Arc<str>>,
    /// The name of the model variant the object is made as, by the rule that
    /// draws it. `Some("")` when its model was read and no variant is chosen
    /// (the game's empty name); `None` when nothing of its model is known
    /// (the filter is then not applied). An animation cue's `variant` filter
    /// compares with it as the Halo 4 cue callback compares the object's
    /// variant's name (`halo4_tag_test` `0x140E45920`, called from the cue
    /// callback `0x140E3B3A0`; H2AMP `halo2a_tag_test` `0x140E449F0` from
    /// `0x140E3A450`): the variant index of the object (`+274`; `0xFF`
    /// answers the empty name) in its model's `variants` block.
    pub variant: Option<Arc<str>>,
    /// The definition's `model` ([`ObjectSounds::model`]), for the `model`
    /// filter of Halo 4's and H2AMP's cues (object-cues.md).
    pub model: Option<TagReference>,
    /// At rest (3x4: the forward, left and up axes scaled, then the
    /// position).
    pub transform: [f32; 12],
    /// Of two rows with one name the first is the marker, the other a place
    /// that still has a one-shot ([`hold_markers`]).
    pub markers: Vec<PlannedMarker>,
    pub functions: Vec<FunctionName>,
    pub attachments: Vec<PlannedAttachment>,
    pub sounds: Arc<ObjectSounds>,
    /// Halo 4 and H2AMP: its `Sound RTPCs` with their targets.
    pub rtpcs: Vec<ObjectRtpc>,
    /// Halo 4 and H2AMP: its playable `Sound Sweeteners`.
    pub sweeteners: Vec<ObjectSweetener>,
    /// A sound scenery's volume, and the distances and cone its placement
    /// puts over the sound's.
    pub sound_scenery: Option<SoundPlacement>,
    /// The effects it may start that make sound (attached, on a device's
    /// edges, by an animation's cues): rows of [`SoundPlan::effect_sounds`].
    pub effects: Vec<TagReference>,
}

impl PlannedOwner {
    /// Halo 2's object impulse tracker consults the unit animation state
    /// for bipeds and vehicles (`halo2_tag_test` `0x44C530`).
    pub fn supports_user_animation_location(&self, game: GameId) -> bool {
        game == GameId::Halo2 && matches!(self.kind, Some(ObjectType::Biped | ObjectType::Vehicle))
    }
}

/// Which hand of its unit a held weapon is in: the primary in the right
/// hand, from Halo 2 on the secondary in the left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeldHand {
    Primary,
    Secondary,
}

impl HeldHand {
    /// Whether it is the left hand's.
    pub fn left_hand(self) -> bool {
        self == HeldHand::Secondary
    }

    /// The hand a weapon is held in; `None` for every other object.
    fn of(object: &LevelObject) -> Option<HeldHand> {
        match object.origin {
            ObjectOrigin::Held { hand } if object.kind == ObjectType::Weapon => Some(if hand == 0 { HeldHand::Primary } else { HeldHand::Secondary }),
            ObjectOrigin::Held { .. }
            | ObjectOrigin::Placed { .. }
            | ObjectOrigin::VariantChild { .. }
            | ObjectOrigin::Sky { .. }
            | ObjectOrigin::Made
            | ObjectOrigin::Opened => None,
        }
    }
}

/// The child slot a held weapon has under its unit: past any model variant
/// child's slot (those count up from 0 by the variant's `objects` rows), so
/// a held weapon never shares a slot with a variant child.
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
/// (`halo_ce_base_seat_runs`).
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
    pub id: PlanId,
    /// The world its object indices are of. With another value owners are
    /// matched by `origin`, `kind` and `definition`.
    pub lineage: u64,
    pub game: GameId,
    pub rules: &'static SoundRules,
    /// The store its tags are read from ([`ResourceStamp::source`]).
    pub source: Arc<str>,
    pub settings: SoundSettings,
    /// Sorted by [`PlannedOwner::owner`].
    pub owners: Vec<Arc<PlannedOwner>>,
    pub sounds: PlanTable<SoundDefinition>,
    pub loops: PlanTable<LoopingSoundDefinition>,
    pub animation_sounds: PlanTable<AnimationSounds>,
    pub effect_sounds: PlanTable<[EffectSound]>,
    /// The effects of [`Self::effect_sounds`] that make sound: the world
    /// times by them the runs it starts itself (an animation's effect cue, an
    /// auditioned device's edge) and asks them which parts run.
    pub effects: PlanTable<EffectDefinition>,
    /// The footstep slots per global material and gait (keys: the
    /// lowercased material name and the `material effects` action,
    /// [`FOOTSTEP_ACTIONS`]; values: every non-`NONE` slot,
    /// `game_sound::footstep_parts`), for the preview's chosen footstep material:
    /// the first owner's own response table's (the opened object's), else
    /// the global material's (Halo 3 on). Halo CE and Halo 2 have no global
    /// answer: their footsteps live on the biped (footfalls.md; Halo 2:
    /// `game_sound::footstep_parts`). A gait with no row has no entry: the
    /// game does not fall back to walk.
    pub footsteps: HashMap<(String, usize), Vec<FootstepPart>>,
    /// The footstep slots per owner definition, material and gait, from each
    /// biped's or unit's own table: Halo CE's `footsteps`, Halo 2 on its
    /// `material effects` with the parent walk (footfalls.md #6/#7).
    pub owner_footsteps: HashMap<(TagName, String, usize), Vec<FootstepPart>>,
    /// ODST: the footstep material's rain substitute (lowercased names:
    /// the `globals` material's `footsteps in rain material name`), read
    /// into [`Self::footsteps`] / [`Self::owner_footsteps`] beside it. The
    /// world takes it while it rains where the owner is (footfalls.md "ODST":
    /// concrete 104 names wet concrete 247; atmosphere flag `0x8` selected
    /// 247; with the flag clear or the override unavailable it stays 104).
    /// Empty for the other titles.
    pub rain_materials: HashMap<String, String>,
    /// Wwise `snd!` names with the cooldown flag, in instance order. A scene
    /// knows only its own registrations; the sounds of the game's index
    /// outside it would still reserve slots.
    pub wwise_cooldown_order: Vec<TagName>,
    /// The classes, the global gains and what else the globals say. Halo 3
    /// multiplayer: after its cache load's moves ([`Halo3MultiplayerMix`]).
    pub tables: Arc<SoundTables>,
    /// `None` for an object opened alone, as the next four.
    pub environment: Option<Arc<EnvironmentPlan>>,
    /// The level's obstruction geometry (structure collision, portals, seams
    /// and doors): the world asks it for each placed voice's obstruction and
    /// occlusion.
    pub obstruction: Option<Arc<ObstructionWorld>>,
    /// The active BSPs' water, for the listener's medium when the host
    /// supplies none (Ares `sound_manager.cpp:3246`: `listener->underwater =
    /// scenario_position_underwater(listener position)`) and for the effect
    /// parts that run in one medium only.
    pub water: Option<Arc<WaterVolumes>>,
    pub weather: PlanWeather,
    /// Reach: whose loops its Sapien refreshes for a camera.
    pub reach_activation: Option<Arc<ReachSapienActivation>>,
    /// Halo 4 and H2AMP: the banks the scene has to have.
    pub banks: Option<Arc<BankRequest>>,
    /// Every recording any definition names, once.
    pub media: Vec<PlannedMedia>,
    pub diagnostics: Vec<PlanDiagnostic>,
    /// Every tag the plan was made from, missing ones too.
    pub reads: TagReadList,
}

// A plan is made on a worker and read by the runtime and the page.
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<SoundPlan>();
};

/// Where it rains.
#[derive(Debug, Clone, Default)]
pub enum PlanWeather {
    #[default]
    None,
    /// The BSP's weather, which the picture steps too.
    Halo2,
    /// The clusters whose atmosphere setting has `Raining` set.
    Odst(Arc<[ClusterReference]>),
    /// The rain of each row of the weather palette, for
    /// [`reach_rain_amount`].
    Reach(Arc<[Option<Arc<ReachWeather>>]>),
}

/// Reach: the amount of rain the game's sound reads (`0x144D8D7D4`), at `at`:
/// the sum of weight times amount over the weather weights of
/// [`setting_weights`], the ones the picture's rain uses, already divided by
/// their total. A row without a tag or past the palette adds nothing.
pub fn reach_rain_amount(level: &LoadedLevel, rows: &[Option<Arc<ReachWeather>>], at: [f32; 3], cluster: Option<ClusterReference>) -> f32 {
    weighted_amount(&setting_weights(level, at, cluster).weather, |row| rows.get(row)?.as_ref().map(|rain| rain.definition.amount))
}

/// The sum of `weights` times what `amount` says of their rows.
fn weighted_amount(weights: &[(u16, f32)], amount: impl Fn(usize) -> Option<f32>) -> f32 {
    weights.iter().filter_map(|&(row, weight)| Some(weight * amount(usize::from(row))?)).sum()
}

/// A small map that keeps its order: that of first mention.
#[derive(Debug)]
pub struct PlanTable<T: ?Sized> {
    entries: Vec<(TagName, Arc<T>)>,
    index: HashMap<TagName, usize>,
}

impl<T: ?Sized> Clone for PlanTable<T> {
    fn clone(&self) -> Self {
        PlanTable { entries: self.entries.clone(), index: self.index.clone() }
    }
}

impl<T: ?Sized> Default for PlanTable<T> {
    fn default() -> Self {
        PlanTable { entries: Vec::new(), index: HashMap::new() }
    }
}

impl<T: ?Sized> PlanTable<T> {
    pub fn get(&self, name: &TagName) -> Option<&Arc<T>> {
        self.index.get(name).and_then(|&at| self.entries.get(at)).map(|(_, value)| value)
    }

    /// The entry of the tag a reference names.
    pub fn of(&self, tag: &TagReference) -> Option<&Arc<T>> {
        self.get(&TagName::new(&tag.path))
    }

    /// A name the table has keeps its place.
    pub fn insert(&mut self, name: TagName, value: Arc<T>) {
        match self.index.get(&name) {
            Some(&at) => self.entries[at].1 = value,
            None => {
                self.index.insert(name.clone(), self.entries.len());
                self.entries.push((name, value));
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&TagName, &Arc<T>)> {
        self.entries.iter().map(|(name, value)| (name, value))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl SoundPlan {
    /// An empty plan (no owners).
    pub fn empty(game: GameId) -> Self {
        SoundPlan {
            id: PlanId::default(),
            lineage: 0,
            game,
            rules: SoundRules::of(game),
            source: Arc::from(""),
            settings: SoundSettings::default(),
            owners: Vec::new(),
            sounds: PlanTable::default(),
            loops: PlanTable::default(),
            animation_sounds: PlanTable::default(),
            effect_sounds: PlanTable::default(),
            effects: PlanTable::default(),
            footsteps: HashMap::new(),
            owner_footsteps: HashMap::new(),
            rain_materials: HashMap::new(),
            wwise_cooldown_order: Vec::new(),
            tables: Arc::new(SoundTables::empty(game)),
            environment: None,
            obstruction: None,
            water: None,
            weather: PlanWeather::None,
            reach_activation: None,
            banks: None,
            media: Vec::new(),
            diagnostics: Vec::new(),
            reads: TagReadList::default(),
        }
    }

    /// The owner and its position in [`Self::owners`].
    pub fn owner(&self, owner: SourceOwner) -> Option<(usize, &Arc<PlannedOwner>)> {
        let at = self.owners.binary_search_by(|planned| planned.owner.cmp(&owner)).ok()?;
        Some((at, &self.owners[at]))
    }

    /// The sound's class after Halo 3's move, as its definition has it.
    pub fn class_of(&self, sound: &SoundDefinition) -> Option<&SoundClass> {
        self.tables.classes.class(sound.class)
    }
}

impl SoundLookup for SoundPlan {
    fn sound(&self, path: &str) -> Option<Arc<SoundDefinition>> {
        self.sounds.get(&TagName::new(path)).cloned()
    }

    fn tables(&self) -> &SoundTables {
        &self.tables
    }

    fn looping(&self, path: &str) -> Option<Arc<LoopingSoundDefinition>> {
        self.loops.get(&TagName::new(path)).cloned()
    }
}

/// A run of an effect that hangs on no object: scenario weather, Halo 4's
/// flags, an effect opened alone.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedSource {
    /// [`SourceOwner::PlacedEffect`].
    pub place: u32,
    pub effect: TagReference,
    pub frame: [f32; 12],
    pub cluster: Option<ClusterReference>,
}

/// What to prepare.
pub struct SceneInput<'a> {
    pub lineage: u64,
    pub objects: &'a LevelObjects,
    /// Sorted by `place`.
    pub placed: &'a [PlacedSource],
    /// `None` for an object opened alone: no environment, no obstruction, no
    /// weather.
    pub level: Option<&'a Level>,
    pub water: Option<Arc<WaterVolumes>>,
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

/// Makes the whole plan from forms; see the module documentation. Worker
/// only. `previous`: the last plan of the same page. What came out equal is
/// taken over from it as the same `Arc`.
pub fn prepare_sound_scene(tags: &Tags, input: &SceneInput<'_>, settings: &SoundSettings, previous: Option<&Arc<SoundPlan>>) -> Result<Arc<SoundPlan>, SceneLoadError> {
    let game = input.objects.game;
    if !SoundRules::of(game).scene_sound {
        return Err(SceneLoadError::UnsupportedGame(game));
    }
    if input.level.is_none() && input.placed.is_empty() && input.objects.definition_of(ObjectIndex(0)).is_none() {
        let root = input.objects.get(ObjectIndex(0)).and_then(|root| root.name.clone());
        return Err(SceneLoadError::MissingRoot(root.unwrap_or_else(|| "opened here".to_owned())));
    }
    let mut prep = Preparation::new(tags, input, settings, previous.map(Arc::as_ref));
    let mut made = Vec::new();
    for (index, object) in input.objects.iter() {
        // A plan nobody waits for any more is thrown away whole.
        if tags.is_cancelled() {
            break;
        }
        made.extend(prep.object(index, object));
    }
    prep.keep_owners(made);
    for placed in input.placed {
        prep.placed_effect(placed);
    }
    if let Some(level) = input.level {
        prep.level(level);
    }
    if let Some(material) = settings.footstep_material.as_deref() {
        prep.footsteps(material);
    }
    prep.banks(input.level);
    let mut plan = prep.plan;
    plan.diagnostics = dedup_diagnostics(plan.diagnostics);
    plan.reads = tags.finish();
    Ok(Arc::new(plan))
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

/// A note [`note_reason`] reads back: the reason's label, then the detail.
pub(crate) fn labeled_note(reason: SilenceReason, detail: &str) -> String {
    format!("{}: {detail}", reason.label())
}

/// The notes of a device's reader ([`DeviceSounds::notes`]) as plan
/// diagnostics on `device`: a note that leads with a reason label keeps it
/// ([`note_reason`]); the others name a reference the reader left out because
/// the game does not play it as authored (a `sound_combiner` on the emitter
/// post, which reads it as a sound: H4 `0x14020CF80` -> `0x140204DF0`; or on
/// the device sound helper `0x140F2BE40`, which posts only `snd!` and
/// `effe`), the same reason
/// [`crate::sound::sound_combiners::resolve_sweetener_combiners`] gives an
/// emitter post of a combiner: `UnsupportedVersion`.
fn device_note_diagnostics(device: &str, notes: &[String]) -> Vec<PlanDiagnostic> {
    notes
        .iter()
        .map(|note| {
            let (reason, detail) = note_reason(note).unwrap_or((SilenceReason::UnsupportedVersion, note.trim()));
            PlanDiagnostic { reason, subject: device.to_owned(), detail: detail.to_owned() }
        })
        .collect()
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
fn cue_target(path: &str) -> (bool, String) {
    let trimmed = path.trim();
    let looping = trimmed.rsplit_once('.').is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("sound_looping"));
    (looping, strip_tag_extension(trimmed, &["sound_looping", "sound"]))
}

/// Diagnostics once each, in first order.
fn dedup_diagnostics(diagnostics: Vec<PlanDiagnostic>) -> Vec<PlanDiagnostic> {
    let mut seen = HashSet::new();
    diagnostics.into_iter().filter(|d| seen.insert((d.reason, d.subject.clone(), d.detail.clone()))).collect()
}

/// The clusters of a level it rains in, for one BSP's `atmosphere index` per
/// cluster (NONE = `None`): a cluster's atmosphere setting is setting 0 when
/// its index is NONE ("global_default") and the palette entry's otherwise,
/// and none for an entry or a setting that does not exist
/// (`get_atmosphere_setting`: halo3.dll `0x1801C4DE0`). `raining`: per
/// setting, its `Raining` flag.
fn rainy_clusters(clusters: impl Iterator<Item = Option<u8>>, palette: &[Option<u16>], raining: &[bool]) -> Vec<u16> {
    clusters
        .enumerate()
        .filter(|(_, atmosphere)| {
            let setting = match atmosphere {
                None => Some(0),
                Some(entry) => palette.get(usize::from(*entry)).copied().flatten(),
            };
            setting.and_then(|setting| raining.get(usize::from(setting))).copied().unwrap_or(false)
        })
        .filter_map(|(cluster, _)| u16::try_from(cluster).ok())
        .collect()
}

// ---------------------------------------------------------------------------
// Owners

/// The lists of an owner while it is planned: each name once, in the order
/// it is first asked for.
struct OwnerLists<'a> {
    object: ObjectIndex,
    /// What the object draws; `None`: it has no model.
    model: Option<&'a ObjectModel>,
    permutations: &'a [Option<u16>],
    rule: &'static MarkerRule,
    markers: Vec<PlannedMarker>,
    functions: Vec<FunctionName>,
}

impl<'a> OwnerLists<'a> {
    fn new(game: GameId, object: ObjectIndex, model: Option<&'a ObjectModel>, permutations: &'a [Option<u16>]) -> Self {
        OwnerLists { object, model, permutations, rule: MarkerRule::of(game, MarkerUse::Sound), markers: Vec::new(), functions: Vec::new() }
    }

    /// The position of the marker `name`; `None` for an empty name, the
    /// origin.
    fn marker(&mut self, name: &str) -> Option<u16> {
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        let at = match self.markers.iter().position(|known| known.name.eq_ignore_ascii_case(name)) {
            Some(at) => at,
            None => {
                let at = match self.model {
                    Some(model) => model.find(self.object, name, self.permutations, self.rule),
                    None => ObjectModel::default().find(self.object, name, self.permutations, self.rule),
                };
                self.markers.push(PlannedMarker { name: Arc::from(name), at: at.into_iter().next() });
                self.markers.len() - 1
            }
        };
        u16::try_from(at).ok()
    }

    /// Whether the object's model lacks the marker at `position`. False
    /// without a model: nothing is known then.
    fn lacks(&self, position: u16) -> bool {
        self.model.is_some() && self.markers.get(usize::from(position)).is_some_and(|marker| marker.at.is_none_or(|at| at.marker.is_none()))
    }

    /// The position of the function `name`; `None` for no name, the constant
    /// one.
    fn function(&mut self, name: FunctionName) -> Option<u16> {
        if name.is_none() {
            return None;
        }
        let at = match self.functions.iter().position(|known| *known == name) {
            Some(at) => at,
            None => {
                self.functions.push(name);
                self.functions.len() - 1
            }
        };
        u16::try_from(at).ok()
    }
}

/// Halo 3: the places `old` had for its markers and `owner` has no more
/// (another permutation is drawn, with a marker of the name on another node),
/// after `owner`'s own, for the one-shots that play at them. A one-shot looks
/// its marker up once, as it starts, and keeps the node and the point on it
/// (Sapien 0x14050DE40; its tracker 0x1405051A0 poses that node, 0x1405052B0,
/// and never asks for the marker again). A loop looks the name up at each
/// refresh (0x14050E6D0 → 0x140506570 → 0x14094C540 at 0x1405068AC, the name
/// of the attachment's row, 0x14094BCB0), so it takes the first of the name,
/// `owner`'s own. Nothing is held for another object or another model.
fn hold_markers(owner: &mut PlannedOwner, old: &PlannedOwner) {
    if (owner.origin, &owner.definition, &owner.model) != (old.origin, &old.definition, &old.model) {
        return;
    }
    for marker in &old.markers {
        if marker.at.is_some() && !owner.markers.contains(marker) {
            owner.markers.push(marker.clone());
        }
    }
}

/// What an owner definition's footsteps are looked up in.
#[derive(Clone)]
struct Stepper {
    definition: TagName,
    table: TagReference,
    size: Sweetener,
}

const SOUND: &[u8; 4] = b"snd!";
const SOUND_LOOPING: &[u8; 4] = b"lsnd";
const EFFECT: &[u8; 4] = b"effe";

/// The four letters of a reference's group.
fn group_of(tag: &TagReference) -> Option<[u8; 4]> {
    tag.group.map(u32::to_be_bytes)
}

/// An object as an owner, before it is known which objects are one.
struct MadeOwner {
    index: ObjectIndex,
    /// Something on it can make sound, or it is the opened object.
    sounds: bool,
    owner: PlannedOwner,
}

struct Preparation<'a> {
    tags: &'a Tags,
    objects: &'a LevelObjects,
    level: Option<&'a Level>,
    previous: Option<&'a SoundPlan>,
    /// Halo 3 multiplayer.
    mix: Option<Arc<Halo3MultiplayerMix>>,
    /// What every sound is read with, before what is one sound's own.
    params: SoundParams,
    plan: SoundPlan,
    /// By position in `LevelObjects::definitions`.
    definitions: HashMap<u32, Arc<ObjectSounds>>,
    steppers: Vec<Stepper>,
    media: HashSet<MediaId>,
    /// Loops asked for, read or not.
    loops_asked: HashSet<TagName>,
    graphs_asked: HashSet<TagName>,
}

impl<'a> Preparation<'a> {
    fn new(tags: &'a Tags, input: &SceneInput<'a>, settings: &SoundSettings, previous: Option<&'a SoundPlan>) -> Self {
        let game = input.objects.game;
        let mut plan = SoundPlan::empty(game);
        plan.id = PlanId::next();
        plan.lineage = input.lineage;
        plan.source = ResourceStamp::source_of(tags.kit().store().id());
        plan.settings = settings.clone();
        plan.water.clone_from(&input.water);
        // Halo 3's multiplayer cache load (`Halo3MultiplayerMix`) changes the
        // classes before any sound plays. An object opened alone has no
        // scenario: that load's `scnr` is `NONE`.
        let mix = input.level.and_then(|level| level.scenario.acoustics.multiplayer_mix.clone());
        let h2_remastered = game == GameId::Halo2 && settings.h2_remastered;
        let mut prep = Preparation {
            tags,
            objects: input.objects,
            level: input.level,
            previous,
            mix,
            params: SoundParams { language: settings.language.as_deref().map(Arc::from), h2_remastered, class: None, exempt: false },
            plan,
            definitions: HashMap::new(),
            steppers: Vec::new(),
            media: HashSet::new(),
            loops_asked: HashSet::new(),
            graphs_asked: HashSet::new(),
        };
        prep.tables(h2_remastered);
        prep
    }

    /// The classes and globals, and what the underwater propagation plays.
    fn tables(&mut self, h2_remastered: bool) {
        match self.tags.runtime::<SoundTables>(("globals", "globals\\globals"), &h2_remastered) {
            Ok(tables) => self.plan.tables = tables,
            Err(error) => self.diagnose(SilenceReason::MissingTag, "sound globals", error.to_string()),
        }
        if let Some(mix) = &self.mix {
            let mut classes = (*self.plan.tables.classes).clone();
            mix.apply_to_classes(&mut classes);
            let moved = Arc::new(SoundTables { classes: Arc::new(classes), ..(*self.plan.tables).clone() });
            self.plan.tables = match self.previous {
                Some(previous) if previous.tables == moved => Arc::clone(&previous.tables),
                _ => moved,
            };
        }
        let tables = Arc::clone(&self.plan.tables);
        let subject = if tables.classes.source.is_empty() { "sound classes" } else { tables.classes.source.as_str() };
        self.notes(subject, &tables.classes.notes);
        self.notes("sound globals", &tables.globals.notes);
        // The underwater propagation's bed and one-shots, where the preview
        // plays them (Halo 3, ODST, Reach): an underwater listener needs
        // them in the plan (`SoundWorld`'s propagation layer).
        if self.plan.rules.underwater_propagation
            && let Some(propagation) = &tables.globals.underwater
        {
            if let Some(bed) = &propagation.background_sound {
                self.want_looping(bed);
            }
            for one_shot in [&propagation.entry_sound, &propagation.exit_sound].into_iter().flatten() {
                self.want_sound(one_shot);
            }
        }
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
        let name = TagName::new(&path);
        if name.as_str().is_empty() || self.plan.sounds.get(&name).is_some() {
            return;
        }
        let reference = TagReference { group: Some(u32::from_be_bytes(*SOUND)), path };
        let params = SoundParams {
            class: self.mix.as_ref().and_then(|mix| mix.moved_class(&reference)),
            exempt: self.plan.tables.halo2_legacy_exempt.as_ref().is_some_and(|exempt| TagName::new(&exempt.path) == name),
            ..self.params.clone()
        };
        let sound = self.tags.runtime::<SoundDefinition>(&reference, &params).unwrap_or_else(|error| {
            let mut unread = SoundDefinition::empty(name.as_str(), self.plan.game);
            unread.notes.push(labeled_note(SilenceReason::MissingTag, &error.to_string()));
            Arc::new(unread)
        });
        self.notes(name.as_str(), &sound.notes);
        // An empty definition is how a tag that did not read comes back.
        let labeled = sound.notes.iter().any(|note| note_reason(note).is_some());
        if !labeled && sound.pitch_ranges.is_empty() && sound.events.event.is_none() && !sound.notes.is_empty() {
            self.diagnose(SilenceReason::MissingTag, name.as_str(), sound.notes.join("; "));
        }
        let remastered = sound.remastered.clone().filter(|_| self.params.h2_remastered);
        self.add_sound(name, sound);
        if let Some(remastered) = remastered {
            self.want_sound(&remastered);
        }
    }

    /// A definition's place in the plan: its recordings, each once, and in
    /// the Wwise titles its cooldown slot.
    fn add_sound(&mut self, name: TagName, sound: Arc<SoundDefinition>) {
        let localized = self.plan.class_of(&sound).and_then(SoundClass::multilingual);
        for media in &sound.media {
            if self.media.insert(media.id) {
                self.plan.media.push(PlannedMedia { media: Arc::clone(media), localized });
            }
        }
        if self.plan.rules.wwise && sound.events.cooldown {
            self.plan.wwise_cooldown_order.push(name.clone());
        }
        self.plan.sounds.insert(name, sound);
    }

    /// A `sound_looping` once, then every sound it names.
    fn want_looping(&mut self, path: &str) {
        let path = strip_tag_extension(path, &["sound_looping"]);
        let name = TagName::new(&path);
        if name.as_str().is_empty() || !self.loops_asked.insert(name.clone()) {
            return;
        }
        match self.tags.runtime::<LoopingSoundDefinition>((SOUND_LOOPING, path.as_str()), &()) {
            Ok(looping) => {
                self.notes(name.as_str(), &looping.notes);
                self.plan.loops.insert(name, Arc::clone(&looping));
                for sound in &looping.sounds() {
                    self.want_sound(sound);
                }
                if self.params.h2_remastered
                    && let Some(remastered) = &looping.remastered
                {
                    self.want_looping(remastered);
                }
            }
            Err(error) => self.diagnose(SilenceReason::MissingTag, name.as_str(), error.to_string()),
        }
    }

    /// An effect's sounds once; whether it makes any.
    fn want_effect(&mut self, path: &str) -> bool {
        let effect = effect_reference(path);
        let name = TagName::new(&effect.path);
        if name.as_str().is_empty() {
            return false;
        }
        if let Some(sounds) = self.plan.effect_sounds.get(&name) {
            return !sounds.is_empty();
        }
        let (sounds, notes) = effect_sounds(&effect, self.tags);
        self.notes(name.as_str(), &notes);
        if !sounds.is_empty()
            && let Ok(definition) = self.tags.runtime::<EffectDefinition>(&effect, &())
        {
            self.plan.effects.insert(name.clone(), definition);
        }
        let sounds = match self.previous.and_then(|previous| previous.effect_sounds.get(&name)) {
            Some(old) if old[..] == sounds[..] => Arc::clone(old),
            _ => sounds,
        };
        for sound in sounds.iter() {
            if sound.looping { self.want_looping(&sound.sound.path) } else { self.want_sound(&sound.sound.path) }
        }
        let audible = !sounds.is_empty();
        self.plan.effect_sounds.insert(name, sounds);
        audible
    }

    /// An animation graph's cues once, and the sounds and effects they name.
    fn want_animation(&mut self, graph: &TagReference) -> Option<Arc<AnimationSounds>> {
        let name = TagName::new(&graph.path);
        if !self.graphs_asked.insert(name.clone()) {
            return self.plan.animation_sounds.get(&name).cloned();
        }
        let sounds = match self.tags.runtime::<AnimationSounds>(graph, &()) {
            Ok(sounds) => sounds,
            Err(error) => {
                self.diagnose(SilenceReason::MissingTag, name.as_str(), error.to_string());
                return None;
            }
        };
        self.notes(name.as_str(), &sounds.notes);
        for cue in &sounds.cues {
            // A footstep's sound comes from the ground material.
            if cue.footstep {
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
            self.want_effect(&cue.sound);
        }
        self.plan.animation_sounds.insert(name, Arc::clone(&sounds));
        Some(sounds)
    }

    /// What only sound reads of the object definition at `position`, once,
    /// with what its device names.
    fn object_sounds(&mut self, position: u32, definition: &ObjectDefinition) -> Arc<ObjectSounds> {
        if let Some(known) = self.definitions.get(&position) {
            return Arc::clone(known);
        }
        let subject = &definition.tag.path;
        let sounds = self.tags.runtime::<ObjectSounds>(&definition.tag, &()).unwrap_or_else(|error| {
            self.diagnose(SilenceReason::MissingTag, subject, error.to_string());
            Arc::default()
        });
        self.notes(subject, &sounds.notes);
        if let Some(device) = &sounds.device {
            self.device(subject, device);
        }
        if let Some(table) = &sounds.material_effects {
            self.steppers.push(Stepper { definition: TagName::new(subject), table: table.clone(), size: definition.lighting.sweetener });
        }
        self.definitions.insert(position, Arc::clone(&sounds));
        sounds
    }

    /// What a device's transitions name.
    fn device(&mut self, subject: &str, device: &DeviceSounds) {
        self.plan.diagnostics.extend(device_note_diagnostics(subject, &device.notes));
        for sound in [&device.open, &device.close, &device.opening, &device.closing, &device.deactivated, &device.activated].into_iter().flatten() {
            self.want_sound(sound);
        }
        for (_, effect) in &device.effects {
            // A device field can name an effect (every Halo CE completion
            // reference, H3 `rod`'s open and close): one that is not there is
            // reported apart from a missing sound (audit group 0 device #10);
            // one that makes no sound is silent.
            let path = strip_tag_extension(effect, &["effect"]);
            if !self.want_effect(&path) && !path.is_empty() && !self.tags.exists((EFFECT, path.as_str())) {
                self.diagnose(SilenceReason::MissingTag, subject, format!("device effect `{path}`: no such tag"));
            }
        }
    }

    // -- Owners -------------------------------------------------------------

    /// The object at `index` as an owner, and everything it names read.
    /// `None`: its definition did not load.
    fn object(&mut self, index: ObjectIndex, object: &LevelObject) -> Option<MadeOwner> {
        let objects = self.objects;
        let position = object.definition?;
        let definition = objects.definition_of(index)?;
        let sounds = self.object_sounds(position, definition);
        let subject = &definition.tag.path;
        let model = objects.model_of(index).map(Arc::as_ref);
        let mut lists = OwnerLists::new(self.plan.game, index, model, &object.permutations);

        let mut attachments = Vec::new();
        let mut effects: Vec<TagReference> = Vec::new();
        for attachment in &definition.attachments {
            match group_of(&attachment.tag).as_ref() {
                Some(SOUND_LOOPING) => {
                    self.want_looping(&attachment.tag.path);
                    let marker = lists.marker(&attachment.marker);
                    // Told apart from a missing loop tag, once per
                    // definition and marker.
                    if marker.is_some_and(|marker| lists.lacks(marker)) {
                        let variant = if object.variant.is_empty() { String::new() } else { format!(" (variant `{}`)", object.variant) };
                        let detail = format!("attachment {} ({}): marker `{}` is not on its model{variant}", attachment.index, attachment.tag.path, attachment.marker);
                        self.diagnose(SilenceReason::MissingMarker, subject, detail);
                    }
                    let alternate = sounds.alternates.iter().find(|(row, _)| *row == attachment.index).map(|(_, name)| *name);
                    attachments.push(PlannedAttachment {
                        ordinal: attachment.index,
                        looping: attachment.tag.clone(),
                        marker,
                        primary: lists.function(attachment.primary_scale),
                        secondary: alternate.and_then(|name| lists.function(name)),
                    });
                }
                Some(EFFECT) => self.effect_of(&mut lists, &mut effects, &attachment.tag.path),
                _ => {}
            }
        }
        for (_, effect) in sounds.device.iter().flat_map(|device| &device.effects) {
            self.effect_of(&mut lists, &mut effects, effect);
        }

        // Cues are read for what a clip can be played on: a placed object
        // (the card's audition) and the opened one.
        let opened = object.origin == ObjectOrigin::Opened;
        let animated = opened || matches!(object.origin, ObjectOrigin::Placed { .. });
        let cues = sounds.animation_graph.as_ref().filter(|_| animated).and_then(|graph| self.want_animation(graph));
        let cued = cues.as_ref().is_some_and(|cues| !cues.cues.is_empty() || !cues.effect_cues.is_empty());
        if let Some(cues) = &cues {
            for cue in cues.cues.iter().chain(&cues.effect_cues) {
                lists.marker(cue.marker.as_deref().unwrap_or_default());
            }
            for cue in &cues.effect_cues {
                self.effect_of(&mut lists, &mut effects, &cue.sound);
            }
        }

        let kind = Some(object.kind);
        let sweeteners = plan_object_sweeteners(&sounds.sweeteners, kind, |name| lists.function(FunctionName::of(name)));
        for row in &sweeteners {
            self.want_sound(row.sound.as_str());
        }
        let device = sounds.device.as_deref().is_some_and(|device| *device != DeviceSounds::default());
        let sound_scenery = (object.kind == ObjectType::SoundScenery).then(|| self.scenery_placement(object));
        let audible = opened || cued || device || sound_scenery.is_some() || !attachments.is_empty() || !effects.is_empty() || !sweeteners.is_empty();
        let rtpcs = plan_object_rtpcs(&sounds.rtpcs, kind, |name| lists.function(FunctionName::of(name)));
        let owner = PlannedOwner {
            owner: SourceOwner::Object(index),
            origin: Some(object.origin),
            kind,
            definition: Some(definition.tag.clone()),
            parent: object.parent,
            held: HeldHand::of(object),
            name: object.name.as_deref().filter(|name| !name.is_empty()).map(Arc::from),
            variant: variant_name(definition, &object.variant),
            model: sounds.model.clone(),
            transform: object.transform,
            markers: lists.markers,
            functions: lists.functions,
            attachments,
            sounds,
            rtpcs,
            sweeteners,
            sound_scenery,
            effects,
        };
        Some(MadeOwner { index, sounds: audible, owner })
    }

    /// Takes the objects that sound and those that carry one, however far
    /// up, in the order of the objects.
    fn keep_owners(&mut self, made: Vec<MadeOwner>) {
        let mut kept: HashSet<ObjectIndex> = HashSet::new();
        for object in made.iter().filter(|object| object.sounds) {
            let mut next = Some(object.index);
            while let Some(index) = next.filter(|index| kept.insert(*index)) {
                next = self.objects.get(index).and_then(|object| object.parent);
            }
        }
        for object in made {
            if kept.contains(&object.index) {
                self.add_owner(object.owner);
            }
        }
    }

    /// Adds the effect at `path` to an owner's when it makes sound, with the
    /// markers its sounds are placed at.
    fn effect_of(&mut self, lists: &mut OwnerLists<'_>, effects: &mut Vec<TagReference>, path: &str) {
        if !self.want_effect(path) {
            return;
        }
        let effect = effect_reference(path);
        let name = TagName::new(&effect.path);
        if effects.iter().any(|known| TagName::new(&known.path) == name) {
            return;
        }
        for sound in self.plan.effect_sounds.get(&name).into_iter().flat_map(|sounds| sounds.iter()) {
            lists.marker(sound.location.as_deref().unwrap_or_default());
        }
        effects.push(effect);
    }

    /// The volume and distances of a sound scenery: its placement's. One the
    /// scenario does not place, and Halo CE's, is a sphere with the sound's
    /// own distances.
    fn scenery_placement(&self, object: &LevelObject) -> SoundPlacement {
        let placed = match (object.origin, self.level) {
            (ObjectOrigin::Placed { placement, .. }, Some(level)) => level.scenario.placements.get(placement as usize).and_then(|placement| placement.sound),
            _ => None,
        };
        placed.unwrap_or(SoundPlacement { volume: SoundVolume::Sphere, distances: None })
    }

    /// The owner of a run that hangs on no object, when its effect makes
    /// sound. Its sounds play where the run stands, whatever location they
    /// name: there is no model to look a marker up on.
    fn placed_effect(&mut self, placed: &PlacedSource) {
        if !self.want_effect(&placed.effect.path) {
            return;
        }
        self.add_owner(PlannedOwner {
            owner: SourceOwner::PlacedEffect(placed.place),
            origin: None,
            kind: None,
            definition: None,
            parent: None,
            held: None,
            name: None,
            variant: None,
            model: None,
            transform: placed.frame,
            markers: Vec::new(),
            functions: Vec::new(),
            attachments: Vec::new(),
            sounds: Arc::default(),
            rtpcs: Vec::new(),
            sweeteners: Vec::new(),
            sound_scenery: None,
            effects: vec![placed.effect.clone()],
        });
    }

    fn add_owner(&mut self, mut owner: PlannedOwner) {
        let old = self.previous.filter(|previous| previous.lineage == self.plan.lineage).and_then(|previous| previous.owner(owner.owner)).map(|(_, old)| old);
        if self.plan.game == GameId::Halo3
            && let Some(old) = old
        {
            hold_markers(&mut owner, old);
        }
        self.plan.owners.push(match old {
            Some(old) if **old == owner => Arc::clone(old),
            _ => Arc::new(owner),
        });
    }

    // -- Surroundings -------------------------------------------------------

    /// What a level has around its objects: the listener's environment, what
    /// stands between ear and sound, the weather.
    fn level(&mut self, level: &Level) {
        let subject = &level.scenario.path;
        let previous = self.previous;
        let environment = EnvironmentPlan::read(level, self.tags, previous.and_then(|previous| previous.environment.as_ref()));
        self.notes(subject, &environment.notes);
        // Each palette row's loops (its own, its inside layer, Reach's rain
        // layer) and its entry and exit one-shots (the listener history's
        // cues): the world plays them from the plan.
        for looping in environment.backgrounds.iter().flat_map(|row| [&row.looping, &row.inside, &row.weather_sound]).flatten() {
            self.want_looping(looping);
        }
        for one_shot in environment.backgrounds.iter().flat_map(|row| [&row.entry, &row.exit]).flatten() {
            self.want_sound(one_shot);
        }
        self.plan.environment = Some(environment);

        if self.plan.rules.underwater_propagation
            && let Some(water) = self.plan.water.clone()
        {
            for warning in &water.warnings {
                self.diagnose(SilenceReason::InputUnavailable, subject, format!("listener medium: {warning}"));
            }
        }
        let obstruction = ObstructionWorld::read(level, self.objects, self.tags, previous.and_then(|previous| previous.obstruction.as_ref()));
        self.notes(subject, &obstruction.notes);
        self.plan.obstruction = Some(obstruction);
        self.plan.weather = self.weather(level);
        if self.plan.game == GameId::HaloReach {
            self.plan.reach_activation = Some(Arc::new(ReachSapienActivation::build(level, self.objects)));
        }
    }

    fn weather(&mut self, level: &Level) -> PlanWeather {
        match self.plan.game {
            GameId::Halo2 => PlanWeather::Halo2,
            GameId::Halo3Odst => PlanWeather::Odst(self.odst_rain(level).into()),
            GameId::HaloReach => {
                let rows = level.scenario.acoustics.rain.iter().map(|rain| {
                    let rain = rain.as_ref()?;
                    match self.tags.runtime::<ReachWeather>(rain, &()) {
                        Ok(rain) => Some(rain),
                        Err(error) => {
                            self.diagnose(SilenceReason::MissingTag, &rain.path, error.to_string());
                            None
                        }
                    }
                });
                PlanWeather::Reach(rows.collect::<Vec<_>>().into())
            }
            GameId::HaloCe | GameId::Halo3 | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => PlanWeather::None,
        }
    }

    /// ODST: the active clusters whose atmosphere setting has `Raining` set
    /// (`atmosphere_flags` mask `0x8`), the flag that swaps concrete 104 for
    /// wet concrete 247 under a foot (footfalls.md).
    fn odst_rain(&mut self, level: &Level) -> Vec<ClusterReference> {
        let Some(atmosphere) = &level.scenario.settings.atmosphere else { return Vec::new() };
        let tag = match self.tags.tag(atmosphere) {
            Ok(tag) => tag,
            Err(error) => {
                self.diagnose(SilenceReason::MissingTag, &atmosphere.path, error.to_string());
                return Vec::new();
            }
        };
        // An explanation of the same name stands before the flags.
        let raining = |setting: &blam_tags::TagStruct<'_>| setting.fields().filter(|field| field.clean_name().eq_ignore_ascii_case("flags")).filter_map(|field| field.flag("Raining")).any(|flag| flag.is_set());
        let raining: Vec<bool> = tag.root().elements("atmosphere settings").iter().map(raining).collect();
        let palette: Vec<Option<u16>> = level.scenario.cluster_palettes.atmosphere.iter().map(|entry| entry.setting).collect();
        let mut out = Vec::new();
        for bsp in &level.bsps {
            let clusters = cluster_palettes(&level.scenario, bsp.index, &bsp.structure.parts.palettes).clusters;
            let rainy = rainy_clusters(clusters.iter().map(|cluster| cluster.atmosphere), &palette, &raining);
            out.extend(rainy.into_iter().map(|cluster| ClusterReference { bsp: bsp.index, cluster }));
        }
        out
    }

    /// The Wwise banks of the scenario and of every sound of the plan.
    fn banks(&mut self, level: Option<&Level>) {
        let zone_set = level.and_then(|level| match level.selection {
            BspSelection::ZoneSet(set) => Some(u32::from(set)),
            BspSelection::SingleBsp(_) => None,
        });
        let acoustics = level.map(|level| &*level.scenario.acoustics);
        let mut sounds = self.plan.sounds.iter().map(|(_, sound)| &**sound);
        let banks = bank_request(self.tags, self.params.language.clone(), acoustics, zone_set, &mut sounds);
        self.plan.banks = banks.map(|banks| match self.previous.and_then(|previous| previous.banks.as_ref()) {
            Some(old) if **old == banks => Arc::clone(old),
            _ => Arc::new(banks),
        });
    }

    // -- Footsteps ----------------------------------------------------------

    /// The footstep sounds of the preview's chosen material, and of ODST's
    /// substitute for it in the rain (footfalls.md "ODST").
    fn footsteps(&mut self, material: &str) {
        let material = material.to_ascii_lowercase();
        self.footstep(&material);
        let in_rain = self.plan.tables.materials.iter().find(|known| known.name == material).and_then(|known| known.in_rain.as_deref());
        let Some(rain) = in_rain.map(str::to_ascii_lowercase).filter(|rain| *rain != material) else { return };
        self.footstep(&rain);
        self.plan.rain_materials.insert(material, rain);
    }

    /// The footstep sounds of `material` (lower case), for every gait a
    /// contact can request ([`FOOTSTEP_ACTIONS`]: walk, run, sprint;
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
    /// [`FootstepOutcome::silence`]: no row or an empty primary is the
    /// game's own silence (`NoTrigger`), an unread tag `MissingTag`; and
    /// an effect in the `sounds` block, which the sound post does not
    /// reroute, is noted.
    fn footstep(&mut self, material: &str) {
        let tables = Arc::clone(&self.plan.tables);
        let global = !matches!(self.plan.game, GameId::HaloCe | GameId::Halo2);
        for &action in self.plan.rules.footstep_actions {
            let mut first: Option<Vec<FootstepPart>> = None;
            for stepper in self.steppers.clone() {
                let key = (stepper.definition.clone(), material.to_owned(), action);
                if self.plan.owner_footsteps.contains_key(&key) {
                    continue;
                }
                let (parts, outcome) = footstep_parts(self.tags, Some(&stepper.table), material, action, &tables, stepper.size);
                if parts.is_empty() || matches!(outcome, FootstepOutcome::Effect(_)) {
                    self.diagnose_footstep(&outcome, material, action, Some(stepper.definition.as_str()));
                }
                if !parts.is_empty() {
                    self.want_footstep_parts(&parts);
                    if first.is_none() {
                        first = Some(parts.clone());
                    }
                    self.plan.owner_footsteps.insert(key, parts);
                }
            }
            if first.is_none() && global {
                let (parts, outcome) = footstep_parts(self.tags, None, material, action, &tables, Sweetener::Default);
                if parts.is_empty() || matches!(outcome, FootstepOutcome::Effect(_)) {
                    self.diagnose_footstep(&outcome, material, action, None);
                }
                self.want_footstep_parts(&parts);
                first = (!parts.is_empty()).then_some(parts);
            }
            if let Some(parts) = first {
                self.plan.footsteps.insert((material.to_owned(), action), parts);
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
}

/// An effect's reference by its name.
fn effect_reference(path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*EFFECT)), path: strip_tag_extension(path, &["effect"]) }
}

/// [`PlannedOwner::variant`] of an object made as `variant`. Halo CE's model
/// has no variants, so there only a name somebody asked for stands.
fn variant_name(definition: &ObjectDefinition, variant: &str) -> Option<Arc<str>> {
    let known = definition.game != GameId::HaloCe && (definition.model.is_some() || !definition.variants.is_empty());
    let name = if known { definition.variant_name(variant) } else { variant.trim() };
    (known || !name.is_empty()).then(|| Arc::from(name))
}

#[cfg(test)]
mod tests {
    use blam_tags::{OpenTags, StringIdData, TagFieldData, TagFile, TagReferenceData};

    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    use super::*;
    use crate::objects::object_markers::Follow;
    use crate::objects::object_placement::{ObjectPicks, opened_object};
    use crate::tag_files::test_kits::{definitions_root, documents, documents_in, kit, open_document};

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
    }

    /// A supplied unit speed decides the gait by the game's rule (speed² >
    /// 2.25 runs, footfalls.md), even on a clip named `move`; the name keeps
    /// only the sprint input and Halo CE's gait byte; with no speed the name
    /// stands in, marked as a preview override.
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
        for reason in REASONS {
            assert_eq!(note_reason(&labeled_note(reason, "sound\\a")), Some((reason, "sound\\a")));
        }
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
    fn extensions_strip_only_the_named_ones() {
        assert_eq!(strip_tag_extension("sound\\a.sound_looping", &["sound_looping"]), "sound\\a");
        assert_eq!(strip_tag_extension("sound\\v1.0", &["sound"]), "sound\\v1.0");
        assert_eq!(cue_target("sound\\a.sound_looping"), (true, "sound\\a".to_owned()));
        assert_eq!(cue_target("sound\\b.sound"), (false, "sound\\b".to_owned()));
        assert_eq!(cue_target("sound\\c"), (false, "sound\\c".to_owned()));
    }

    #[test]
    fn diagnostics_keep_the_first_of_each() {
        let d = |s: &str| PlanDiagnostic { reason: SilenceReason::MissingTag, subject: s.into(), detail: "x".into() };
        assert_eq!(dedup_diagnostics(vec![d("a"), d("b"), d("a")]), vec![d("a"), d("b")]);
    }

    /// A held weapon's slot is past every variant child's, one per hand,
    /// and the left hand is the secondary's.
    #[test]
    fn held_weapon_slots_are_their_own() {
        assert_ne!(held_weapon_slot(HeldHand::Primary), held_weapon_slot(HeldHand::Secondary));
        assert!(held_weapon_slot(HeldHand::Secondary) > u16::from(u8::MAX), "past any variant's `objects` rows");
        assert!(!HeldHand::Primary.left_hand() && HeldHand::Secondary.left_hand());
    }

    #[test]
    fn a_table_keeps_the_order_of_first_mention() {
        let mut table: PlanTable<u32> = PlanTable::default();
        for (name, value) in [("sound\\b", 1), ("sound\\a", 2), ("Sound/B", 3)] {
            table.insert(TagName::new(name), Arc::new(value));
        }
        let rows: Vec<(&str, u32)> = table.iter().map(|(name, value)| (name.as_str(), **value)).collect();
        assert_eq!(rows, [("sound\\b", 3), ("sound\\a", 2)]);
        assert_eq!(table.len(), 2);
        let named = |path: &str| TagReference { group: None, path: path.to_owned() };
        assert_eq!(table.of(&named("SOUND\\A")).map(|value| **value), Some(2));
        assert!(table.of(&named("sound\\c")).is_none());
    }

    /// ODST's `get_atmosphere_setting` (halo3.dll `0x1801C4DE0`): NONE is
    /// setting 0, a palette entry its own setting, and what does not exist
    /// is no setting.
    #[test]
    fn it_rains_where_the_clusters_setting_says_so() {
        let clusters = [None, Some(0), Some(1), Some(2), Some(9)];
        let palette = [Some(1), Some(0), None];
        assert_eq!(rainy_clusters(clusters.into_iter(), &palette, &[true, false]), [0, 2]);
        assert_eq!(rainy_clusters(clusters.into_iter(), &palette, &[false, true]), [1]);
        assert!(rainy_clusters(clusters.into_iter(), &palette, &[]).is_empty());
    }

    /// Reach `0x144D8D7D4`: weight times amount, a row without a tag adding
    /// nothing.
    #[test]
    fn rain_adds_up_by_weight() {
        let amounts = [Some(0.5), None, Some(1.0)];
        let amount = |row: usize| amounts.get(row).copied().flatten();
        assert_eq!(weighted_amount(&[(0, 0.5), (1, 0.25), (2, 0.25), (7, 1.0)], amount), 0.5);
        assert_eq!(weighted_amount(&[], amount), 0.0);
    }

    /// A marker the model lacks: node 0 of the object itself in Halo 2, Halo
    /// 3 and ODST, the object's origin from Reach on, nowhere in Halo CE.
    #[test]
    fn a_marker_the_model_lacks_is_a_place_of_its_owner_but_in_halo_ce() {
        let model = ObjectModel::default();
        let object = ObjectIndex(4);
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let mut lists = OwnerLists::new(game, object, Some(&model), &[]);
            assert_eq!(lists.marker("engine"), Some(0), "{game:?}");
            let at = lists.markers[0].at.unwrap_or_else(|| panic!("{game:?}: a place"));
            assert_eq!((at.object, at.marker, at.node), (object, None, 0), "{game:?}");
            assert!(lists.lacks(0), "{game:?}");
        }
        let mut lists = OwnerLists::new(GameId::HaloCe, object, Some(&model), &[]);
        assert_eq!(lists.marker("engine"), Some(0));
        assert!(lists.markers[0].at.is_none() && lists.lacks(0));
        // Without a model nothing is known of its markers.
        let mut lists = OwnerLists::new(GameId::Halo3, object, None, &[]);
        assert_eq!(lists.marker("engine"), Some(0));
        assert!(!lists.lacks(0));
    }

    /// Everything of an owner names markers and functions by position: a
    /// name is listed once, an empty marker is the origin and the function
    /// without a name is the constant one.
    #[test]
    fn an_owners_lists_hold_each_name_once() {
        let mut lists = OwnerLists::new(GameId::Halo3, ObjectIndex(0), None, &[]);
        let markers: Vec<Option<u16>> = ["engine", "", "exhaust", "Engine"].into_iter().map(|name| lists.marker(name)).collect();
        assert_eq!(markers, [Some(0), None, Some(1), Some(0)]);
        let (power, spin) = (FunctionName::of("engine_power"), FunctionName::of("barrel_spin"));
        let functions: Vec<Option<u16>> = [spin, FunctionName::NONE, power, spin].into_iter().map(|name| lists.function(name)).collect();
        assert_eq!(functions, [Some(0), None, Some(1), Some(0)]);
        assert_eq!(lists.functions, [spin, power]);
    }

    /// A plan made after another permutation was picked keeps, behind the
    /// marker the name finds now, the place it had before, for the one-shots
    /// still playing there; the plan after that is the same again, and
    /// another model holds nothing.
    #[test]
    fn a_marker_that_moved_to_another_node_holds_its_old_place() {
        let at = |node| PlannedMarker { name: Arc::from("muzzle"), at: Some(MarkerAt { object: ObjectIndex(0), marker: Some(node), node, local: IDENTITY_TRANSFORM, follow: Follow::Node }) };
        let owner = |markers| PlannedOwner {
            owner: SourceOwner::Object(ObjectIndex(0)),
            origin: Some(ObjectOrigin::Opened),
            kind: Some(ObjectType::Biped),
            definition: None,
            parent: None,
            held: None,
            name: None,
            variant: None,
            model: None,
            transform: IDENTITY_TRANSFORM,
            markers,
            functions: Vec::new(),
            attachments: Vec::new(),
            sounds: Arc::default(),
            rtpcs: Vec::new(),
            sweeteners: Vec::new(),
            sound_scenery: None,
            effects: Vec::new(),
        };
        let before = owner(vec![at(1)]);
        let mut picked = owner(vec![at(2)]);
        hold_markers(&mut picked, &before);
        assert_eq!(picked.markers, [at(2), at(1)]);
        let mut again = owner(vec![at(2)]);
        hold_markers(&mut again, &picked);
        assert_eq!(again, picked);
        let mut other = PlannedOwner { model: Some(TagReference { group: None, path: "other".to_owned() }), ..owner(vec![at(2)]) };
        hold_markers(&mut other, &before);
        assert_eq!(other.markers, [at(2)]);
    }

    /// A game without a sound path has no plan.
    #[test]
    fn a_game_without_a_sound_path_does_not_prepare() {
        for game in [GameId::CampaignEvolved, GameId::Halo5] {
            let objects = LevelObjects { game, ..LevelObjects::default() };
            let input = SceneInput { lineage: 1, objects: &objects, placed: &[], level: None, water: None };
            let tags = documents(game, Vec::new()).tags();
            assert_eq!(prepare_sound_scene(&tags, &input, &SoundSettings::default(), None).err(), Some(SceneLoadError::UnsupportedGame(game)));
        }
    }

    /// Halo 3 scenery with one `lsnd` attachment on a marker, whose loop
    /// is not there.
    fn humming_scenery() -> TagFile {
        let mut tag = TagFile::new(definitions_root().join(GameId::Halo3.as_str()).join("scenery.json")).expect("the scenery definition");
        let mut root = tag.root_mut();
        root.field_path_mut("object/attachments").expect("attachments").as_block_mut().expect("a block").add_element();
        let looping = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"lsnd"), "sound\\hum".to_owned())) };
        root.field_path_mut("object/attachments[0]/type").expect("type").set(TagFieldData::TagReference(looping)).expect("a reference");
        root.field_path_mut("object/attachments[0]/marker").expect("marker").set(TagFieldData::OldStringId(StringIdData { string: "speaker".to_owned() })).expect("an old string id");
        tag
    }

    /// An object opened alone is one owner with its attachment; what is
    /// missing is a diagnostic and is among the plan's reads; and what did
    /// not change is the same `Arc` in the next plan.
    #[test]
    fn an_opened_object_is_planned_and_taken_over() {
        let open = OpenTags::default();
        let kit = documents_in(GameId::Halo3, &open);
        open_document(&kit, &open, *b"scen", "objects\\radio", humming_scenery());
        let definition = TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "objects\\radio".to_owned() };
        let plan = |previous: Option<&Arc<SoundPlan>>| {
            let tags = kit.tags();
            let objects = opened_object(&definition, &ObjectPicks::default(), &tags).expect("the scenery opens");
            let input = SceneInput { lineage: 3, objects: &objects, placed: &[], level: None, water: None };
            prepare_sound_scene(&tags, &input, &SoundSettings::default(), previous).expect("Halo 3 has a sound path")
        };
        let first = plan(None);
        assert_eq!(first.owners.len(), 1);
        let (at, owner) = first.owner(SourceOwner::Object(ObjectIndex(0))).expect("the opened object");
        assert_eq!((at, owner.origin, owner.kind), (0, Some(ObjectOrigin::Opened), Some(ObjectType::Scenery)));
        assert_eq!(owner.attachments.len(), 1);
        assert_eq!((owner.attachments[0].ordinal, owner.attachments[0].marker, owner.attachments[0].primary), (0, Some(0), None));
        assert_eq!(&*owner.markers[0].name, "speaker");
        assert!(first.loops.is_empty() && first.environment.is_none() && first.banks.is_none());
        assert!(first.diagnostics.iter().any(|d| d.reason == SilenceReason::MissingTag && d.subject == "sound\\hum"), "{:?}", first.diagnostics);
        let missing = kit.tags().key((b"lsnd", "sound\\hum")).expect("the loop's tag key");
        assert!(matches!(first.reads.get(&missing), Some(blam_tags::TagVersion::Missing)), "a missing tag is a read");

        let second = plan(Some(&first));
        assert!(second.id > first.id, "every plan has its own number");
        assert!(Arc::ptr_eq(&second.owners[0], owner));

        let looping = TagFile::new(definitions_root().join(GameId::Halo3.as_str()).join("sound_looping.json")).expect("the looping sound definition");
        open_document(&kit, &open, *b"lsnd", "sound\\hum", looping);
        let repaired = plan(Some(&second));
        assert!(repaired.loops.get(&missing.name).is_some());
        assert!(matches!(repaired.reads.get(&missing), Some(blam_tags::TagVersion::Document { .. })));
        assert!(Arc::ptr_eq(&repaired.owners[0], owner), "fixing the loop doesn't replace its owner");
    }

    /// Halo 3's Master Chief holding a weapon plans it, when it makes sound,
    /// as an owner of its own that hangs on the unit.
    #[test]
    #[ignore = "reads the Halo 3 editing kit (BLAM_TEST_H3EK)"]
    fn kit_halo3_held_weapons_are_owners_in_the_hand() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let named = |group: &[u8; 4], path: &str| TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
        let weapon = named(b"weap", "objects\\weapons\\turret\\flamethrower\\flamethrower");
        let picks = ObjectPicks { primary: Some(weapon.clone()), ..ObjectPicks::default() };
        let objects = opened_object(&named(b"bipd", "objects\\characters\\masterchief\\masterchief"), &picks, &tags).expect("the Master Chief opens");
        let input = SceneInput { lineage: 1, objects: &objects, placed: &[], level: None, water: None };
        let plan = prepare_sound_scene(&tags, &input, &SoundSettings::default(), None).expect("Halo 3 has a sound path");
        let held = plan.owners.iter().find(|owner| owner.held == Some(HeldHand::Primary)).expect("the flamethrower sounds");
        assert_eq!((held.kind, held.parent), (Some(ObjectType::Weapon), Some(ObjectIndex(0))));
        assert_eq!(held.definition.as_ref().map(|d| TagName::new(&d.path)), Some(TagName::new(&weapon.path)));
        assert!(!held.sounds.top_level_for_aoe_damage, "a weapon is no unit");
    }
}
