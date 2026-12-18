//! When the effects a world runs at rest begin their events, step by step
//! (unified sound engine spec §4.1, "The clock is shared"): one evaluation
//! of each effect's onsets that the picture and the sound both read.
//!
//! The picture evaluates an attached effect as a function of time: its
//! [`EffectTimes`] built once per attachment (`for_each_attached_effect`,
//! `effects/effects/parts.rs`) and asked where each event is at the frame's
//! time. [`EffectClock`] builds the same times, from the same seed and with
//! the same rolls, for the same attachments the picture starts
//! ([`EffectScenery`](crate::effects::effect_scenery::EffectScenery)'s
//! decision for a level, the opened object's attachments for an object
//! preview), and turns each [`Step`] of the world clock into the onsets that
//! fell inside it ([`EffectTimes::begins_within`]), so a sound starts on the
//! tick the picture's event does, at any redraw rate (gate 2).
//!
//! Times: the picture's effect time is seconds since the world started
//! (tick 0); a looping attachment's run was made before it (`PRE_ROLL`) and
//! has been running all along. A step `[from, to)` asks for the onsets in
//! `(from, to]` seconds, so consecutive steps partition the timeline and no
//! onset is reported twice or skipped, however the host splits it. A seek or
//! reload asks only for its own range: what lay between is never replayed.
//!
//! An event's exit (its duration over: the picture's `EffectTimes::age`
//! stops answering it) is reported the same way, at the end of its
//! duration, unless the event runs straight on into its next pass (a
//! looping event with no delay never leaves its duration). A jump reports,
//! at its start, the exit of each event that was in duration before it and
//! is not after it: one edge per event, never the exits that lay between.
//! A host that stops an effect early ([`EffectClock::cancel_owner`],
//! [`EffectClock::cancel_instance`]) gets the exits of its running events
//! and `EffectEnded { cancelled: true }` on the next step, and nothing of
//! that run after (effect-producers.md: "stopping during duration prevented
//! further generation calls").
//!
//! # An owner deleted while its attached effects run
//!
//! What a title does is [`OwnerRemoval::of`]; a host calls
//! [`EffectClock::remove_owner`] / [`EffectClock::remove_instance`].
//!
//! **Halo 4 / H2AMP** (traced 2026-12-17, `halo4_tag_test`; `halo2a_tag_test`
//! the same at the addresses in brackets). The object's teardown hands each
//! attached effect to `0x140370D10` \[`0x14036DED0`\]:
//!
//! - an effect already **stopped** (runtime bit `0x2`, the stopped bit:
//!   set only by the effect stop `0x140375AC0`, which also sent its loop
//!   slots message 32 then, `0x140375BE0`) is marked deleted (runtime
//!   `0x20`) with its definition's `death_delay` (definition `+16`) as the
//!   time left; its events no longer run (`0x140376D70`
//!   \[`0x140373F30`\] returns at once for a stopped effect). Here: a run the
//!   host already stopped ([`EffectClock::cancel_instance`]) stays stopped;
//!   nothing more is reported.
//! - any other is marked **object deleted** (runtime `0x40`), its locations
//!   frozen in world space and its object `NONE`.
//! - with runtime bit `0x40000000` the effect is destroyed at once
//!   (`0x14036F930` \[`0x14036CAF0`\], which sends its loop slots message 32
//!   through `0x140375BE0`): here a cancel
//!   ([`EffectClock::mark_deleted_with_owner`]). None of the eleven
//!   callers of the runtime-flags bit setter `0x14037D4E0` sets bit 30
//!   (they set bits 0, 3, 10, 14, 15, 16, 19, 22, 23, 24 and 29); an inline
//!   write of it was not searched for, so no preview run is marked.
//!
//! The effects update (`0x140376D70` \[`0x140373F30`\]) then runs an
//! object-deleted effect's events **once more** and deletes it
//! (`0x14036F6B0` \[`0x14036C870`\]: runtime `0x20`, the time left its
//! definition's `death_delay`, the object being `NONE`; that delete does
//! not stop its loops). Each later update takes the update's time off; the
//! first update that finds none left destroys it (`0x14036F930`): its loop
//! slots get message 32 (stop intent: their `out` posts and drains). So a
//! detached run reports the onsets of the step's first tick, then nothing
//! until `death_delay` has run out, and ends (`EffectEnded { cancelled:
//! true }`, with the exits of the events it was in) at tick `N + ceil(
//! death_delay × rate) + 1`, `N` the tick of the update that deleted it.
//! A host's jump back (seek, reload) while a run is detached ends it at the
//! jump the same way (a host rule, `[inferred]`: the game's clock never
//! runs backwards). [`EffectClock::will_end`] answers whether a run's end
//! is still to come; [`EffectClock::forget_instance`] silences a run whose
//! sound the host's world already ended.
//!
//! **Halo 3, ODST, Reach** ([`OwnerRemoval::LastUpdate`]). Halo 3 (Ares
//! `effects.cpp`): `effect_handle_deleted_object` (`0x1802FDAF0`, from
//! the object's `attachments_delete` `0x1807E3260`) is the same rule (an
//! effect not stopped gets `_effect_object_deleted_bit` `0x40`, its
//! locations frozen in world space and its object `NONE`), but
//! `effect_update_time` (`0x180309870`), after running the effect's events
//! that update, deletes it through `effect_delete_internal`
//! (`0x180307650`), which stops the effect's looping sound at once. So the
//! run's events run one more update (its onsets in it sound) and it ends
//! in that update, its loops stopped. Reach (traced 2026-12-17,
//! `reach_tag_test`): `0x14036B010` is `effect_handle_deleted_object`
//! line for line (stopped `0x2` → deleted `0x20` with definition `+16`;
//! else `0x40`; locations frozen; object `+60 = NONE`); `effect_update`
//! `0x14036F080` runs the events and, `0x40` set, calls `0x1403698E0`,
//! which stops the effect's four looping sounds (`0x14036EFF0`) and marks
//! it deleted with its death delay. ODST (`atlas_tag_test`): the effect
//! update `0x140494160` the same (`0x40` → `0x14048ECE0`, which stops the
//! looping sound at `+0xC` through `0x1404B1C70`, then `0x20` and the
//! death delay). Its `effect_handle_deleted_object` is `0x140490290`
//! (traced 2026-12-17, by xrefs: `0x1404B2280`, the looping-sound delete
//! that asserts `sound->object_attachment_index==object_attachment_index`,
//! is called from the object delete `0x140ABA6B0`, whose inlined
//! attachment teardown hands type 0 to the light delete, type 1 to
//! `0x1404B2280` and type 2, an effect, to `0x140490290`): the same rule
//! line for line (effect flags `+4`: stopped `0x2` → deleted `0x20` with
//! the definition's `death_delay` (`+16`) as the time left (`+128`); else
//! object deleted `0x40`; each location's node matrix folded in and its
//! node `NONE`; the location from the first valid one; potentially first
//! person `0x80` and the first-person user mask (`+65`) cleared; object
//! `+48 = NONE`). Its loop stop `0x1404B1C70` sets the looping sound's
//! unattached stop bit (`+4 |= 0x2`), as Ares `effect_looping_sound_stop`
//! (`0x18030E5F0`): the loop goes inactive and takes its ordinary stop,
//! the same as `effect_stop`'s. The sound world keeps such a run's loops
//! playing where the owner last was until this update's `EffectEnded`
//! (`SoundWorld::remove_owner`).
//!
//! **Halo 2 and Halo CE** ([`OwnerRemoval::Cancel`], traced 2026-12-17).
//! Halo 2 (`halo2_tag_test`): the object's attachment teardown
//! `0x86E010` hands an effect attachment (type 2) to `0x514920`, which
//! stops the effect's looping sound (`+8` → `0x44F820`) and either
//! destroys it at once (`0x514C60`) or marks it stopped (`+2 |= 0x84`)
//! with its events' running bit cleared: no onset after. Halo CE
//! (`haloce_mcc_tag_test`): the object delete `0x8023B0` hands an effect
//! attachment (type 2) to `0x524CC0`, which frees its locations and the
//! effect datum at once.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::game::GameId;

use crate::effects::effect_scenery::{SceneryFunctions, SceneryObjects, runs_at_rest};
use crate::effects::effects::times::{EffectTimes, ONE_TICK, Scrub, effect_seed};
use crate::game::game_rules::SimRules;
use crate::game::world_clock::{Discontinuity, Step, StepEvent, StepEventKind, StepEvents, Tick, TickTime};
use crate::geometry::geometry_sampling::object_struct;
use crate::objects::object_definitions::{Halo3ObjectDefinition, VariantObject, tag_ref};
use crate::scenario::scenario_lights::elements_of;
use crate::scenario::scenario_zone_state::Level;
use crate::sound::sound_scene::strip_tag_extension;
use crate::tag_files::BackendTags;
use crate::tag_files::tag_fields::{elements, object_block, object_reference};

/// How deep a standalone object's variant children go: the sound plan's
/// `MAX_CHILD_DEPTH` (`sound_scene.rs`), so both name the same owners.
const MOST_CHILD_DEPTH: u8 = 4;

/// The most onsets of one event reported in one step: a step capped by the
/// host's hitch limit holds a few dozen at most; this only stops a degenerate
/// tag (a zero-length rolled pass) from spinning.
const MOST_ONSETS_PER_STEP: usize = 4096;

/// How far before a fresh entry's first step its range opens: an event that
/// begins exactly at the step's start (a parallel effect's events, a first
/// event with no delay) is inside the first step, not before it.
const FIRST_STEP_LEAD: f32 = ONE_TICK * 0.25;

/// The attachment row ([`EffectClock::attachments`]) of a run the host
/// started at a moment ([`EffectClock::start_effect`]: a device edge's
/// effect), which no definition's `attachments` row names: a host comparing
/// two clocks' attachment runs leaves these out.
pub const EDGE_RUN_ORDINAL: u16 = u16::MAX;

/// The host's current A scale of an attachment run: `(owner, child,
/// ordinal, primary scale)` → `Some(value)` (the owner's function named by
/// attachment row `ordinal`'s `primary scale`, as the host evaluates it;
/// `None` for the name when the row leaves it unset), or `None` to keep the
/// value at rest ([`EffectClock::for_level_scaled`],
/// [`EffectClock::for_object_scaled`]).
pub type ScaleOf<'a> = dyn Fn(u32, &[u16], u16, Option<&str>) -> Option<f32> + 'a;

/// Keeps every attachment's A scale at rest.
fn no_scale_override(_owner: u32, _child: &[u16], _ordinal: u16, _primary_scale: Option<&str>) -> Option<f32> {
    None
}

/// The inputs a host gives a run it starts at a moment
/// ([`EffectClock::start_effect_powered`],
/// [`EffectClock::start_effect_in_step_with`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EffectInputs {
    /// The A scale (a device edge's current position), clamped to `0..=1`;
    /// `None`: unknown.
    pub scale: Option<f32>,
    /// The power (a device edge's current power), clamped to `0..=1`;
    /// `None`: not given.
    pub power: Option<f32>,
    /// The marker the run stands at on its owner (`None` or empty: the
    /// owner's origin).
    pub marker: Option<String>,
}

/// What a title does to the effects attached to an object it deletes
/// (module documentation, "An owner deleted while its attached effects
/// run").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerRemoval {
    /// The run stops: the next step reports the exits of its events in
    /// duration and `EffectEnded { cancelled: true }`
    /// ([`EffectClock::cancel_owner`]).
    Cancel,
    /// The run is detached (Halo 4 `0x140370D10`, H2AMP `0x14036DED0`): its
    /// events run one more update, then it waits out its definition's
    /// `death_delay` and ends ([`EffectClock::remove_owner`]).
    Detach,
    /// The run is detached for one update (Halo 3 `0x1802FDAF0`, Reach
    /// `0x14036B010`, ODST `0x140490290`): its events run that update,
    /// then it is deleted with its looping sounds stopped
    /// (`effect_delete_internal` `0x180307650`, Reach `0x1403698E0`, ODST
    /// `0x14048ECE0`): it ends in that update, after its onsets.
    LastUpdate,
}

impl OwnerRemoval {
    /// The rule of `game` (module documentation): Halo 4 and H2AMP
    /// detach; Halo 3, ODST and Reach run one more update; Halo 2 and Halo
    /// CE cancel. A title not traced (Halo 5 and later) cancels.
    pub fn of(game: GameId) -> Self {
        match game {
            GameId::Halo4 | GameId::Halo2Amp => Self::Detach,
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => Self::LastUpdate,
            _ => Self::Cancel,
        }
    }
}

/// A detached run's state ([`OwnerRemoval::Detach`],
/// [`OwnerRemoval::LastUpdate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Detached {
    /// Its owner was removed: the next step with a tick runs its first
    /// tick (the update that deletes it, `0x140376D70`; Halo 3
    /// `0x180309870`). `last`: the delete stops its loops in that update
    /// ([`OwnerRemoval::LastUpdate`]).
    Asked { last: bool },
    /// Deleted at `at` (seconds): no more onsets; ends at tick `end` (its
    /// `death_delay` run out, `0x14036F930`).
    Frozen { at: f32, end: Tick },
}

/// The ticks a deleted effect's `death_delay` (seconds) lasts at `rate`
/// ticks a second: the updates that find time left (`0x140376D70`: `if
/// (death_delay > 0) death_delay -= dt`), a hair under a whole tick
/// counting as one.
fn death_delay_ticks(death_delay: f32, rate: f64) -> u64 {
    let ticks = f64::from(death_delay.max(0.0)) * rate;
    if !ticks.is_finite() {
        return 0;
    }
    (ticks - 1e-3).ceil().max(0.0) as u64
}

/// A host's scale or power: clamped to `0..=1`, `None` when not finite.
fn clamp_input(value: Option<f32>) -> Option<f32> {
    value.filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0))
}

/// One effect attachment the world runs, and how far it has been reported.
#[derive(Debug, Clone)]
struct ClockEntry {
    /// The host's owner index: a level object's `Level::objects` index, `0`
    /// for a standalone root.
    owner: u32,
    /// Variant-child slot ordinals from the owner; empty for the owner.
    child: Vec<u16>,
    /// The effect's A scale where known: the attachment's primary scale
    /// value at rest (`SceneryFunctions::scale`), a device edge's position
    /// ([`EffectClock::start_effect_scaled`]); reported on `EffectStarted`.
    scale: Option<f32>,
    /// The effect's power (its B input) where known: a device edge's
    /// current power (device-edges.md "H4 and H2AMP: sound, effect and
    /// power selection": effects get the owner, the **current** position
    /// and the power; H4 `0x140f2c790`, H2AMP `0x140f2bcb0`), clamped to
    /// `0..=1`; `None`: not given. Read by [`EffectClock::run_power`].
    power: Option<f32>,
    /// The marker the run stands at on its owner (an animation effect
    /// cue's; `None`: the owner's origin); reported on `EffectStarted`.
    marker: Option<String>,
    /// An attachment row's `primary scale` function, lower case (`None`:
    /// unset, or not an attachment row): the name [`EffectClock::set_scales`]
    /// answers the run's A from.
    primary_scale: Option<String>,
    /// The A scale at rest, what an inactive primary scale function gives
    /// back ([`EffectClock::set_scales`]).
    rest_scale: Option<f32>,
    /// The A scale changed after the run started: the next step reports
    /// `EffectScaled`.
    rescaled: bool,
    /// The effect tag's path (no extension), as the sound plan keys it.
    effect: String,
    /// The attachment's row in the definition's `attachments` block.
    ordinal: u16,
    times: EffectTimes,
    /// `EffectStarted` was reported.
    started: bool,
    /// `EffectEnded` was reported.
    ended: bool,
    /// Where the last step reported up to (seconds), for a jump's exits.
    reported: Option<f32>,
    /// The host stopped it: `Some(false)` asked, `Some(true)` reported.
    cancelled: Option<bool>,
    /// Started by the host at a moment already stepped past
    /// ([`EffectClock::start_effect`]: a device edge, reported with the
    /// step it fell in): its first step opens at its `offset`, so its
    /// onsets since then are reported (at that step's start), and it runs
    /// once: a jump back before it does not run it again (the edge that
    /// started it is the device's to make again).
    catch_up: bool,
    /// The effect definition's `death_delay` (seconds) where it was read
    /// (an attachment run, [`EffectClock::start_effect`],
    /// [`EffectClock::set_death_delay`]); `None`: not read, taken as 0
    /// when the run is detached.
    death_delay: Option<f32>,
    /// Detached from its removed owner ([`OwnerRemoval::Detach`]).
    detached: Option<Detached>,
    /// Destroyed with its owner (Halo 4 runtime bit `0x40000000`,
    /// `0x140370D10` → `0x14036F930`): its owner's removal cancels it even
    /// under [`OwnerRemoval::Detach`] ([`EffectClock::mark_deleted_with_owner`]).
    deleted_with_owner: bool,
}

/// The effect attachments of a world and the onsets each step brings (module
/// documentation).
#[derive(Debug, Clone, Default)]
pub struct EffectClock {
    entries: Vec<ClockEntry>,
}

impl EffectClock {
    /// The level's effect attachments that start at rest (same decision as
    /// EffectScenery per placement).
    ///
    /// Groups are compared by equality for the scrub's "must be
    /// deterministic" test; [`Self::for_level_with`] takes the game's group
    /// hierarchy where the host has it.
    pub fn for_level(level: &Level, tags: &BackendTags) -> (Self, Vec<String>) {
        Self::for_level_with(level, tags, &|group, ancestor| group == ancestor)
    }

    /// [`Self::for_level`], asking `is_a` whether a part's group descends
    /// from another (the picture asks Reach's hierarchy for every game:
    /// `for_each_attached_effect`'s `reader.group_is_a(HaloReach, …)`; a host
    /// builds it with `TagGroupTable::for_definitions(root, GameId::HaloReach)`).
    ///
    /// Mirrors `EffectScenery::load` and `EffectScenery::placed`: a created
    /// object whose placement runs at rest ([`runs_at_rest`]) and whose type
    /// the game reads ([`SceneryObjects::of_game`]); then for Halo 3 and ODST
    /// every effect attachment of an effect scenery; for the gen3 games and
    /// Halo 2 the attachments whose primary scale is on at rest
    /// ([`SceneryFunctions`], at the world's start); otherwise (Halo CE) the
    /// attachments with no primary scale (`starts_effects_at_rest`'s rule).
    pub fn for_level_with(level: &Level, tags: &BackendTags, is_a: &dyn Fn(u32, u32) -> bool) -> (Self, Vec<String>) {
        Self::for_level_scaled(level, tags, is_a, &no_scale_override)
    }

    /// [`Self::for_level_with`] with the owners' A scales from the host:
    /// `scale_of(owner, child, ordinal)` answers an attachment's current
    /// primary scale value (the owner's function as the host evaluates it,
    /// its overrides included) for the run of attachment row `ordinal` on
    /// level object `owner` (`child`: empty for a level object); `None`
    /// keeps the value at rest. The scale is reported on the run's
    /// `EffectStarted`, and the sound world's event-bound loop slots take
    /// it as their fixed A scale (effect-producers.md #8: bound loop rows
    /// use the effect's A scale, unbound ones 1). Whether an attachment
    /// starts is still decided at rest.
    pub fn for_level_scaled(level: &Level, tags: &BackendTags, is_a: &dyn Fn(u32, u32) -> bool, scale_of: &ScaleOf<'_>) -> (Self, Vec<String>) {
        let game = tags.game();
        let objects = SceneryObjects::of_game(game);
        let mut reads = Reads::new(tags, is_a);
        let mut clock = Self::default();
        for (index, created) in level.objects.iter().enumerate() {
            let Ok(owner) = u32::try_from(index) else { break };
            let Some(placement) = level.scenario.placements.get(created.placement as usize) else { continue };
            if !objects.takes(placement.kind) || !runs_at_rest(game, placement) {
                continue;
            }
            let Some(definition) = placement.definition.as_ref().filter(|d| !d.path.trim().is_empty()) else { continue };
            let group = tags.group_name(definition).to_owned();
            let Some(def) = reads.definition(&group, &definition.path, objects) else { continue };
            // Each attachment: its A scale at rest and whether it starts.
            let started: Vec<(f32, bool)> = match &def.rule {
                StartRule::Every => vec![(1.0, true); def.effects.len()],
                StartRule::Unset => def.effects.iter().map(|e| (1.0, e.unset)).collect(),
                StartRule::Functions(functions) => {
                    // `EffectScenery::placed`: none of this placement's
                    // attachments starts, so it is not read.
                    if !functions.may_start() || functions.values_if_started(level, index, placement, 0.0).is_none() {
                        continue;
                    }
                    let inputs = functions.inputs(level, index, placement);
                    // `SceneryFunctions::scales` holds the effect
                    // attachments in block order, as `def.effects` does.
                    functions.scales.iter().map(|name| functions.scale(name, &inputs, 0.0, index)).collect()
                }
            };
            clock.push_started(&mut reads, owner, &[], &def, &started, scale_of);
        }
        (clock, reads.notes)
    }

    /// A standalone object's effect attachments (root owner 0; children by
    /// attachment path).
    pub fn for_object(tags: &BackendTags, group: &str, path: &str, loaded: Option<&crate::models::models::LoadedObject>) -> (Self, Vec<String>) {
        Self::for_object_with(tags, group, path, loaded, &|group, ancestor| group == ancestor)
    }

    /// [`Self::for_object`] with the group hierarchy `is_a`
    /// ([`Self::for_level_with`]).
    ///
    /// The object preview runs every effect attachment of the opened object
    /// (`for_each_attached_effect` over `object_effects`' attachments), an
    /// attachment with a primary scale while its function is on
    /// (`EffectOnsets::of`). The clock starts those with no scale, and those
    /// whose scale the object's functions answer on at rest (the host's
    /// function overrides are not seen here). Children are the selected
    /// variant's `objects`, slot by slot, as the sound plan composes them
    /// (`sound_scene.rs` `add_owner`); Halo CE has none.
    pub fn for_object_with(tags: &BackendTags, group: &str, path: &str, loaded: Option<&crate::models::models::LoadedObject>, is_a: &dyn Fn(u32, u32) -> bool) -> (Self, Vec<String>) {
        Self::for_object_scaled(tags, group, path, loaded, is_a, &no_scale_override)
    }

    /// [`Self::for_object_with`] with the A scales from the host
    /// (`scale_of`, as [`Self::for_level_scaled`]; the owner is the root,
    /// 0, and `child` the variant-child slot path).
    pub fn for_object_scaled(tags: &BackendTags, group: &str, path: &str, loaded: Option<&crate::models::models::LoadedObject>, is_a: &dyn Fn(u32, u32) -> bool, scale_of: &ScaleOf<'_>) -> (Self, Vec<String>) {
        let mut reads = Reads::new(tags, is_a);
        let mut clock = Self::default();
        let variant = loaded.and_then(|l| l.default_variant.clone()).unwrap_or_default();
        clock.add_object(&mut reads, (group, path, &variant), &mut Vec::new(), 0, scale_of);
        (clock, reads.notes)
    }

    /// Add the effect attachments of an object the standalone root holds
    /// (a held weapon: `sound_scene::PlannedOwner::held`, planned at child
    /// slot `slot` under the root, `sound_scene::held_weapon_slot`), and
    /// its own variant children's, as [`Self::for_object_scaled`] adds the
    /// root's: on root owner 0 with the child path `[slot, ..]`, in its
    /// default variant (`attach_weapon` draws it so). The game makes a held
    /// weapon an object of its own, so its attachments run on it. Returns
    /// the read notes.
    pub fn add_held_object(&mut self, tags: &BackendTags, group: &str, path: &str, slot: u16, is_a: &dyn Fn(u32, u32) -> bool, scale_of: &ScaleOf<'_>) -> Vec<String> {
        let mut reads = Reads::new(tags, is_a);
        self.add_object(&mut reads, (group, path, ""), &mut vec![slot], 1, scale_of);
        reads.notes
    }

    /// Add one effect run by hand: `times` for `effect` on `owner` (and its
    /// `child` path), attachment row `ordinal`. For a host that times an
    /// effect of its own (an audition), and for tests. Its A scale is not
    /// known ([`Self::push_scaled`] gives one).
    pub fn push(&mut self, owner: u32, child: Vec<u16>, effect: &str, ordinal: u16, times: EffectTimes) {
        self.push_scaled(owner, child, effect, ordinal, times, None);
    }

    /// [`Self::push`] with the run's A scale (`scale`, the owner's primary
    /// scale value for this attachment, clamped to `0..=1`; `None` or not
    /// finite: unknown), reported on its `EffectStarted` (see
    /// [`Self::for_level_scaled`]).
    pub fn push_scaled(&mut self, owner: u32, child: Vec<u16>, effect: &str, ordinal: u16, times: EffectTimes, scale: Option<f32>) {
        let scale = clamp_input(scale);
        self.entries.push(ClockEntry { owner, child, scale, power: None, marker: None, primary_scale: None, rest_scale: scale, rescaled: false, effect: strip_tag_extension(effect, &["effect"]), ordinal, times, started: false, ended: false, reported: None, cancelled: None, catch_up: false, death_delay: None, detached: None, deleted_with_owner: false });
    }

    /// [`Self::push_scaled`] for an attachment row whose A scale its
    /// `primary scale` function gives (`function`, any case): `scale` is
    /// the value at rest, and [`Self::set_scales`] moves it with the host's
    /// values of that function.
    #[allow(clippy::too_many_arguments)]
    pub fn push_scaled_by(&mut self, owner: u32, child: Vec<u16>, effect: &str, ordinal: u16, times: EffectTimes, scale: Option<f32>, function: &str) {
        self.push_scaled(owner, child, effect, ordinal, times, scale);
        if let Some(entry) = self.entries.last_mut() {
            entry.primary_scale = Some(function.trim().to_ascii_lowercase()).filter(|n| !n.is_empty());
        }
    }

    /// Start `effect` once on `owner` (and its `child` path) at `at`, a
    /// moment of the step just taken: a device edge's effect
    /// (`SoundWorld::take_device_effects`; device-edges.md #5: "Device
    /// fields can name effects. Run the effect, then let it emit audio").
    /// Its times are read as [`Self::for_level`] and [`Self::for_object`]
    /// read an attachment's (the game's postprocess, seed and rolls,
    /// [`Self::once_times`]) but run once from `at` (`offset`, seconds at
    /// `tick_rate`), as the game makes an effect at an event's onset
    /// (`effect_new`, not `effect_new_looping`: no pre-roll). The next
    /// [`Self::events`] reports its start and the onsets since `at`
    /// (`catch_up`). Err when the effect tag does not read.
    pub fn start_effect(&mut self, tags: &BackendTags, owner: u32, child: Vec<u16>, effect: &str, at: TickTime, tick_rate: f32) -> Result<(), String> {
        let is_a = |group: u32, ancestor: u32| group == ancestor;
        let (times, death_delay) = Reads::new(tags, &is_a).read_times_and_death_delay(effect, true)?;
        self.start_effect_with(owner, child, effect, times, at, tick_rate);
        if let Some(entry) = self.entries.last_mut() {
            entry.death_delay = death_delay;
        }
        Ok(())
    }

    /// `effect`'s definition `death_delay` (seconds): how long a run of it
    /// waits, once deleted, before its loops stop
    /// ([`OwnerRemoval::Detach`]), for a host that reads it with
    /// [`Self::once_times`] and gives it to a run it starts later
    /// ([`Self::set_death_delay`]). Err when the effect tag does not read;
    /// `Ok(None)` when the field does not.
    pub fn once_death_delay(tags: &BackendTags, effect: &str) -> Result<Option<f32>, String> {
        let is_a = |group: u32, ancestor: u32| group == ancestor;
        Reads::new(tags, &is_a).read_times_and_death_delay(effect, true).map(|(_, death_delay)| death_delay)
    }

    /// Give run `instance` its definition's `death_delay` (seconds;
    /// [`Self::once_death_delay`]), for a run started with times only.
    pub fn set_death_delay(&mut self, instance: u32, seconds: f32) {
        if let Some(entry) = usize::try_from(instance).ok().and_then(|i| self.entries.get_mut(i))
            && seconds.is_finite()
        {
            entry.death_delay = Some(seconds.max(0.0));
        }
    }

    /// `effect`'s times for a run that does not loop and begins at 0
    /// (`once`, no offset): the times [`Self::start_effect`] reads, for a
    /// host that reads them ahead (on a worker) and starts runs later with
    /// [`Self::start_effect_with`]. The roll does not depend on the offset
    /// (`EffectTimes::rolled_by`: a run that is once rolls from 0), so one
    /// read serves every start.
    pub fn once_times(tags: &BackendTags, effect: &str) -> Result<EffectTimes, String> {
        let is_a = |group: u32, ancestor: u32| group == ancestor;
        let reads = Reads::new(tags, &is_a);
        reads.read_times(effect, true)
    }

    /// [`Self::start_effect`] with times already read
    /// ([`Self::once_times`]): `times` runs once from `at`.
    pub fn start_effect_with(&mut self, owner: u32, child: Vec<u16>, effect: &str, times: EffectTimes, at: TickTime, tick_rate: f32) {
        self.start_effect_scaled(owner, child, effect, times, at, tick_rate, None, None);
    }

    /// [`Self::start_effect_with`] with the run's A scale (`scale`, clamped
    /// to `0..=1`; `None`: unknown), reported on its `EffectStarted`: a
    /// device edge's effect takes the device's current position
    /// (device-edges.md #6: the device's position is the effect's A
    /// input). `marker` places the run at a marker of its owner (an
    /// animation effect cue's), reported with its start.
    #[allow(clippy::too_many_arguments)]
    pub fn start_effect_scaled(&mut self, owner: u32, child: Vec<u16>, effect: &str, times: EffectTimes, at: TickTime, tick_rate: f32, scale: Option<f32>, marker: Option<String>) {
        self.start_effect_powered(owner, child, effect, times, at, tick_rate, EffectInputs { scale, power: None, marker });
    }

    /// [`Self::start_effect_scaled`] with every input of the run
    /// ([`EffectInputs`]): a device edge's effect takes the device's
    /// current position as its A scale and its current power
    /// (device-edges.md: H4 `0x140f2c790` and H2AMP `0x140f2bcb0` pass the
    /// owner, the current position and the power, test values 0.625 and
    /// 0.375, not the desired group value). The power is kept per run
    /// ([`Self::run_power`]).
    #[allow(clippy::too_many_arguments)]
    pub fn start_effect_powered(&mut self, owner: u32, child: Vec<u16>, effect: &str, mut times: EffectTimes, at: TickTime, tick_rate: f32, inputs: EffectInputs) {
        times.once = true;
        times.offset = seconds_of(at, tick_rate);
        // Not an attachment row: no definition names it.
        let ordinal = EDGE_RUN_ORDINAL;
        let EffectInputs { scale, power, marker } = inputs;
        let (scale, power) = (clamp_input(scale), clamp_input(power));
        let marker = marker.filter(|m| !m.is_empty());
        self.entries.push(ClockEntry { owner, child, scale, power, marker, primary_scale: None, rest_scale: scale, rescaled: false, effect: strip_tag_extension(effect, &["effect"]), ordinal, times, started: false, ended: false, reported: None, cancelled: None, catch_up: true, death_delay: None, detached: None, deleted_with_owner: false });
    }

    /// The attachment rows of the entries, in order: `(owner, child, effect,
    /// ordinal)`.
    pub fn attachments(&self) -> impl Iterator<Item = (u32, &[u16], &str, u16)> {
        self.entries.iter().map(|e| (e.owner, e.child.as_slice(), e.effect.as_str(), e.ordinal))
    }

    /// Stop every run on `owner` (a level object's `Level::objects` index,
    /// `0` for a standalone root), its children's too: the next step reports
    /// the exits of their events in duration and `EffectEnded { cancelled:
    /// true }` at its start, and nothing of them after (not even after a
    /// jump back; the host builds a new clock to run them again).
    pub fn cancel_owner(&mut self, owner: u32) {
        for entry in self.entries.iter_mut().filter(|e| e.owner == owner && e.cancelled.is_none()) {
            entry.cancelled = Some(false);
        }
    }

    /// [`Self::cancel_owner`] for one run, by the `instance` its events
    /// carry.
    pub fn cancel_instance(&mut self, instance: u32) {
        if let Some(entry) = usize::try_from(instance).ok().and_then(|i| self.entries.get_mut(i))
            && entry.cancelled.is_none()
        {
            entry.cancelled = Some(false);
        }
    }

    /// The host deleted `owner` (as [`Self::cancel_owner`] names it, its
    /// children with it): its runs end as the title's `removal` rule says
    /// ([`OwnerRemoval::of`]; module documentation, "An owner deleted while
    /// its attached effects run").
    pub fn remove_owner(&mut self, owner: u32, removal: OwnerRemoval) {
        let instances: Vec<u32> = self.entries.iter().enumerate().filter(|(_, e)| e.owner == owner).filter_map(|(i, _)| u32::try_from(i).ok()).collect();
        for instance in instances {
            self.remove_instance(instance, removal);
        }
    }

    /// [`Self::remove_owner`] for one run, by its `instance`.
    ///
    /// Under [`OwnerRemoval::Detach`]: a run the host already stopped (the
    /// game's stopped bit `0x2`: `0x140370D10` only marks it deleted with
    /// its `death_delay`, its loops having been stopped with it) and a run
    /// that has ended are left alone; a run marked
    /// [`Self::mark_deleted_with_owner`] (`0x40000000`) is cancelled (the
    /// game destroys it at once, `0x14036F930`, stopping its loops); any
    /// other is detached (object deleted, runtime `0x40`).
    pub fn remove_instance(&mut self, instance: u32, removal: OwnerRemoval) {
        let Some(entry) = usize::try_from(instance).ok().and_then(|i| self.entries.get_mut(i)) else { return };
        if entry.cancelled.is_some() || entry.detached.is_some() {
            return;
        }
        match removal {
            OwnerRemoval::Cancel => entry.cancelled = Some(false),
            OwnerRemoval::Detach if entry.deleted_with_owner => entry.cancelled = Some(false),
            OwnerRemoval::Detach | OwnerRemoval::LastUpdate => {
                // An entry the clock has not started yet (no step since
                // it was made) is no effect in the world: it never starts.
                if !entry.started || entry.ended {
                    entry.cancelled = Some(true);
                    entry.started = true;
                    entry.ended = true;
                    return;
                }
                entry.detached = Some(Detached::Asked { last: removal == OwnerRemoval::LastUpdate });
            }
        }
    }

    /// Mark run `instance` destroyed with its owner (Halo 4 / H2AMP runtime
    /// bit `0x40000000`: `0x140370D10` destroys such an effect at once,
    /// `0x14036F930`): [`Self::remove_owner`] cancels it under
    /// [`OwnerRemoval::Detach`] too. What sets the bit in the game was not
    /// traced (module documentation); no preview path marks a run.
    pub fn mark_deleted_with_owner(&mut self, instance: u32) {
        if let Some(entry) = usize::try_from(instance).ok().and_then(|i| self.entries.get_mut(i)) {
            entry.deleted_with_owner = true;
        }
    }

    /// Whether run `instance` is detached from its removed owner and has
    /// not ended yet.
    pub fn is_detached(&self, instance: u32) -> bool {
        usize::try_from(instance).ok().and_then(|i| self.entries.get(i)).is_some_and(|e| e.detached.is_some())
    }

    /// Whether the clock will still report run `instance`'s `EffectEnded`
    /// with nothing more asked of it: a started run not yet ended that is
    /// detached from its removed owner (its last update or its
    /// `death_delay` still to come, [`Self::is_detached`]) or whose cancel
    /// ([`Self::cancel_owner`], [`Self::cancel_instance`], a removal under
    /// [`OwnerRemoval::Cancel`]) has not been reported yet (it ends on the
    /// next step). A run never started reports no end (it was never
    /// started either); a live run ends only when its times run out, which
    /// a host that lost its owner cannot wait for. The one rule a host asks
    /// before it ends a run's sound elsewhere (Baboon's
    /// `SoundWorld::forget_effect_runs` caller).
    pub fn will_end(&self, instance: u32) -> bool {
        let Some(entry) = usize::try_from(instance).ok().and_then(|i| self.entries.get(i)) else { return false };
        if !entry.started || entry.ended {
            return false;
        }
        match entry.cancelled {
            // Reported already: nothing more of it.
            Some(true) => false,
            Some(false) => true,
            None => entry.detached.is_some(),
        }
    }

    /// Stop run `instance` with nothing reported: the host's sound world
    /// already ended it (`SoundWorld::forget_effect_runs` ends a run whose
    /// removed owner the clock was never told of, as if its `EffectEnded {
    /// cancelled: true }` had come), so its onsets, exits and end would
    /// only name an owner the world no longer holds. Unlike
    /// [`Self::cancel_instance`] (whose exits and end the next step
    /// reports) the run just goes silent; like it, it never runs again in
    /// this clock (a host restarts the attachment with a new clock if its
    /// owner comes back). An editor policy, not a game rule: the game's
    /// effect never loses its clock.
    pub fn forget_instance(&mut self, instance: u32) {
        if let Some(entry) = usize::try_from(instance).ok().and_then(|i| self.entries.get_mut(i)) {
            entry.cancelled = Some(true);
            entry.detached = None;
            entry.started = true;
            entry.ended = true;
        }
    }

    /// Report what happened during `step` (seconds = ticks / step.tick_rate):
    /// on the first step after creation an `EffectStarted { effect, event: 0,
    /// part: 0 }` at the step's start; each event onset in (from, to] as
    /// `EffectEventEntered { effect, event }` with its TickTime; each end of
    /// an event's duration in (from, to] as `EffectEventExited` (module
    /// documentation); `EffectEnded { cancelled: false }` when `is_over`. A
    /// `Discontinuity::Seek`/`Reload` restarts nothing retroactively. Events
    /// in time order (appended to `out`; equal times keep entry, then event
    /// order, an event's exit before the next one's onset).
    pub fn events(&mut self, step: &Step, out: &mut StepEvents) {
        let rate = f64::from(step.tick_rate.max(1.0));
        let from = (step.from.0 as f64 / rate) as f32;
        let to = (step.to.0 as f64 / rate) as f32;
        let jumped = matches!(step.discontinuity, Some(Discontinuity::Seek | Discontinuity::Reload));
        let mut found: Vec<StepEvent> = Vec::new();
        for (instance, entry) in self.entries.iter_mut().enumerate() {
            // The entry's index names this run among the clock's effects
            // (entries are only ever appended, so it is stable).
            let instance = u32::try_from(instance).unwrap_or(u32::MAX);
            report_entry(entry, instance, step, (from, to), jumped, rate, &mut found);
        }
        // Stable: equal times keep the order they were found in.
        found.sort_by(|a, b| a.at.partial_cmp(&b.at).unwrap_or(std::cmp::Ordering::Equal));
        out.events.extend(found);
    }

    /// Start `effect` once at `at`, a moment **inside** `step`, and report
    /// at once what it does in the rest of that step (appended to `out`, in
    /// time order): `EffectStarted` at `at`, each onset at its own time.
    /// The next [`Self::events`] continues from the step's end, so nothing
    /// is reported twice.
    ///
    /// For an animation effect cue (and a device edge, a footstep's effect
    /// slot): the game makes the effect in the update that crosses the cue
    /// (`effect_new` from the animation callback, animation-sync.md), so an
    /// event with no delay sounds at the cue's tick, not a step later.
    /// [`Self::start_effect_scaled`] started from the host after the step
    /// reports the same onsets at the next step's start (one step late).
    /// Returns the run's instance.
    #[allow(clippy::too_many_arguments)]
    pub fn start_effect_in_step(&mut self, owner: u32, child: Vec<u16>, effect: &str, times: EffectTimes, at: TickTime, step: &Step, scale: Option<f32>, marker: Option<String>, out: &mut StepEvents) -> u32 {
        self.start_effect_in_step_with(owner, child, effect, times, at, step, EffectInputs { scale, power: None, marker }, out)
    }

    /// [`Self::start_effect_in_step`] with every input of the run
    /// ([`EffectInputs`]: a device edge's power too,
    /// [`Self::start_effect_powered`]). Returns the run's instance.
    #[allow(clippy::too_many_arguments)]
    pub fn start_effect_in_step_with(&mut self, owner: u32, child: Vec<u16>, effect: &str, times: EffectTimes, at: TickTime, step: &Step, inputs: EffectInputs, out: &mut StepEvents) -> u32 {
        self.start_effect_powered(owner, child, effect, times, at, step.tick_rate, inputs);
        let index = self.entries.len() - 1;
        let instance = u32::try_from(index).unwrap_or(u32::MAX);
        let rate = f64::from(step.tick_rate.max(1.0));
        let from = (step.from.0 as f64 / rate) as f32;
        let to = (step.to.0 as f64 / rate) as f32;
        let mut found = Vec::new();
        if let Some(entry) = self.entries.get_mut(index) {
            // Inside the step: after any jump the step began with.
            report_entry(entry, instance, step, (from, to), false, rate, &mut found);
        }
        found.sort_by(|a, b| a.at.partial_cmp(&b.at).unwrap_or(std::cmp::Ordering::Equal));
        out.events.extend(found);
        instance
    }

    /// The primary scale functions the attachment runs on `owner` (and
    /// its `child` path) read, lower case, each once: what a host supplies
    /// to [`Self::set_scales`].
    pub fn scale_functions(&self) -> Vec<(u32, Vec<u16>, String)> {
        let mut out: Vec<(u32, Vec<u16>, String)> = Vec::new();
        for entry in &self.entries {
            let Some(name) = &entry.primary_scale else { continue };
            if !out.iter().any(|(o, c, n)| *o == entry.owner && *c == entry.child && n == name) {
                out.push((entry.owner, entry.child.clone(), name.clone()));
            }
        }
        out
    }

    /// The host's current function values for `owner` (and its `child`
    /// path), by name (`OwnerPose::functions`: a non-finite value is an
    /// inactive function): each attachment run there whose primary scale
    /// function is among them takes it as its A scale (clamped to `0..=1`;
    /// inactive: its value at rest). A run not yet started reports it on
    /// its `EffectStarted`; a running one reports `EffectScaled` at the
    /// next step's start (the game reads the effect's A each update: Ares
    /// `effect_update_attached_sound`, effect-producers.md #8). Returns how
    /// many runs changed.
    pub fn set_scales(&mut self, owner: u32, child: &[u16], functions: &[(String, f32)]) -> usize {
        let mut changed = 0;
        for entry in self.entries.iter_mut().filter(|e| e.owner == owner && e.child == child && e.cancelled.is_none()) {
            let Some(name) = &entry.primary_scale else { continue };
            let Some(&(_, value)) = functions.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) else { continue };
            let scale = if value.is_finite() { Some(value.clamp(0.0, 1.0)) } else { entry.rest_scale };
            let same = match (scale, entry.scale) {
                (Some(a), Some(b)) => (a - b).abs() <= 1e-6,
                (a, b) => a.is_none() && b.is_none(),
            };
            if same {
                continue;
            }
            entry.scale = scale;
            entry.rescaled = entry.started && !entry.ended;
            changed += 1;
        }
        changed
    }

    /// The power run `instance` was started with ([`EffectInputs::power`],
    /// clamped to `0..=1`; `None`: not given, or no such run).
    pub fn run_power(&self, instance: u32) -> Option<f32> {
        self.entries.get(usize::try_from(instance).ok()?)?.power
    }

    /// The A scale run `instance` reports on its `EffectStarted` (`None`:
    /// unknown, or no such run).
    pub fn run_scale(&self, instance: u32) -> Option<f32> {
        self.entries.get(usize::try_from(instance).ok()?)?.scale
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Add the entries of `def`'s effect attachments that `started` marks,
    /// each with its A scale at rest (an unset primary scale: 1).
    /// `scale_of` may answer the host's current value instead
    /// ([`Self::for_level_scaled`]).
    fn push_started(&mut self, reads: &mut Reads<'_>, owner: u32, child: &[u16], def: &Definition, started: &[(f32, bool)], scale_of: &ScaleOf<'_>) {
        for (attachment, (scale, on)) in def.effects.iter().zip(started.iter().copied().chain(std::iter::repeat((0.0, false)))) {
            if !on {
                continue;
            }
            let Some((times, death_delay)) = reads.times(&attachment.path) else { continue };
            let rest = scale.is_finite().then(|| scale.clamp(0.0, 1.0));
            let scale = scale_of(owner, child, attachment.ordinal, attachment.primary_scale.as_deref()).filter(|v| v.is_finite()).unwrap_or(scale);
            self.entries.push(ClockEntry {
                owner,
                child: child.to_vec(),
                scale: scale.is_finite().then(|| scale.clamp(0.0, 1.0)),
                power: None,
                marker: None,
                primary_scale: attachment.primary_scale.as_deref().map(str::trim).filter(|n| !n.is_empty()).map(str::to_ascii_lowercase),
                rest_scale: rest,
                rescaled: false,
                effect: strip_tag_extension(&attachment.path, &["effect"]),
                ordinal: attachment.ordinal,
                times,
                started: false,
                ended: false,
                reported: None,
                cancelled: None,
                catch_up: false,
                death_delay,
                detached: None,
                deleted_with_owner: false,
            });
        }
    }

    /// A standalone object (or one of its variant children at `child`): its
    /// attachments that start, then its selected variant's children.
    fn add_object(&mut self, reads: &mut Reads<'_>, (group, path, variant): (&str, &str, &str), child: &mut Vec<u16>, depth: u8, scale_of: &ScaleOf<'_>) {
        let game = reads.tags.game();
        let Some(def) = reads.definition(group, path, SceneryObjects::Attached) else { return };
        let started: Vec<(f32, bool)> = match &def.rule {
            StartRule::Every => vec![(1.0, true); def.effects.len()],
            StartRule::Unset => def.effects.iter().map(|e| (1.0, e.unset)).collect(),
            StartRule::Functions(functions) => {
                let inputs = rest_inputs(functions, variant);
                def.effects.iter().zip(&functions.scales).map(|(e, name)| if e.unset { (1.0, true) } else { functions.scale(name, &inputs, 0.0, 0) }).collect()
            }
        };
        self.push_started(reads, 0, child, &def, &started, scale_of);
        if depth >= MOST_CHILD_DEPTH || game == GameId::HaloCe {
            return;
        }
        for (slot, object) in def.lookup.variant_children(variant).iter().enumerate() {
            let Ok(slot) = u16::try_from(slot) else { break };
            let is_object = object.child.group.and_then(|g| crate::objects::object_types::object_type_from_group_tag(game, g.to_be_bytes())).is_some();
            if !is_object {
                continue;
            }
            let group = reads.tags.group_name(&object.child).to_owned();
            child.push(slot);
            self.add_object(reads, (&group, &object.child.path, &object.child_variant), child, depth + 1, scale_of);
            child.pop();
        }
    }
}

/// How far past an exit the event is asked whether it runs on (a quarter
/// tick: below any delay a tag holds, above rounding).
const EXIT_SLACK: f32 = ONE_TICK * 0.25;

/// One entry's report for `step` (`range`: its seconds), appended to
/// `found` ([`EffectClock::events`]): a detached run's
/// ([`OwnerRemoval::Detach`]; module documentation) or a live one's
/// ([`report_live`]).
#[allow(clippy::too_many_arguments)]
fn report_entry(entry: &mut ClockEntry, instance: u32, step: &Step, range: (f32, f32), jumped: bool, rate: f64, found: &mut Vec<StepEvent>) {
    // Cancelled by the host after it was detached: the cancel's path.
    if entry.cancelled.is_some() {
        entry.detached = None;
    }
    // A jump back (a seek or reload to before where the run was last
    // reported) while detached: the deleted effect has no time to wait
    // out there (it was deleted after that moment), so it ends now, at the
    // jump, cancelled, with the exits of the events it was in when last
    // reported, rather than lingering until the clock comes back past its
    // end tick. A host rule [inferred]: the game's clock never runs
    // backwards, so no native path was traced for it; it keeps the
    // detached rule's own end (`report_frozen_at`) and its "never runs
    // again" (as `0x14036F930`'s destroy).
    if entry.detached.is_some()
        && let Some(previous) = entry.reported
        && range.0 < previous
    {
        let at = match entry.detached {
            Some(Detached::Frozen { at, .. }) => at.min(previous),
            _ => previous,
        };
        entry.detached = Some(Detached::Frozen { at, end: step.from });
        entry.reported = Some(range.1);
        report_frozen_at(entry, instance, TickTime::at(step.from), found);
        return;
    }
    match entry.detached {
        None => report_live(entry, instance, step, range, jumped, rate, found),
        Some(Detached::Asked { last }) => {
            // The update that deletes it (`0x140376D70` → `0x14036F6B0`)
            // is the step's first tick; a step with no tick has none.
            if step.to.0 <= step.from.0 {
                return;
            }
            let deleted = step.from.0;
            let first = Step { to: Tick(deleted + 1), fraction: 0.0, ..*step };
            let cut = ((deleted + 1) as f64 / rate) as f32;
            // Its events run that one update (onsets and exits in it).
            let before = found.len();
            report_live(entry, instance, &first, (range.0, cut.min(range.1)), jumped, rate, found);
            if entry.ended || entry.cancelled.is_some() {
                // Ended on its own in that update: as destroyed (the
                // effect is gone; a jump back does not run it again).
                entry.detached = None;
                entry.cancelled = Some(true);
                return;
            }
            entry.reported = Some(range.1);
            if last {
                // Halo 3 / ODST / Reach: deleted after that update's events,
                // its looping sounds stopped then (`effect_delete_internal`
                // `0x180307650`): it ends in that update, after its onsets
                // (their latest time, the update's tick when none).
                let after = found[before..].iter().map(|e| e.at).fold(TickTime::at(Tick(deleted)), |a, b| if b.partial_cmp(&a) == Some(std::cmp::Ordering::Greater) { b } else { a });
                entry.detached = Some(Detached::Frozen { at: cut, end: Tick(deleted) });
                report_frozen_at(entry, instance, after, found);
                return;
            }
            let end = Tick(deleted + death_delay_ticks(entry.death_delay.unwrap_or(0.0), rate) + 1);
            entry.detached = Some(Detached::Frozen { at: cut, end });
            // The rest of this step may already hold its end.
            report_frozen(entry, instance, step, found);
        }
        Some(Detached::Frozen { .. }) => {
            entry.reported = Some(range.1);
            report_frozen(entry, instance, step, found);
        }
    }
}

/// A deleted detached run in `step`: nothing until its `death_delay` has run
/// out (tick `end`, `0x14036F930`: its loops' stop intent), then the exits
/// of the events it was in when deleted and `EffectEnded { cancelled: true
/// }`, once.
fn report_frozen(entry: &mut ClockEntry, instance: u32, step: &Step, found: &mut Vec<StepEvent>) {
    let Some(Detached::Frozen { end, .. }) = entry.detached else { return };
    if end >= step.to {
        return;
    }
    report_frozen_at(entry, instance, TickTime::at(end.max(step.from)), found);
}

/// A deleted detached run's end at `when` ([`report_frozen`]): the exits of
/// the events it was in when deleted and `EffectEnded { cancelled: true }`,
/// once.
fn report_frozen_at(entry: &mut ClockEntry, instance: u32, when: TickTime, found: &mut Vec<StepEvent>) {
    let Some(Detached::Frozen { at, .. }) = entry.detached else { return };
    for index in 0..entry.times.events.len() {
        let Ok(event) = u16::try_from(index) else { break };
        if entry.times.age(index, at).is_some() {
            found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: when, kind: StepEventKind::EffectEventExited { effect: entry.effect.clone(), event, instance } });
        }
    }
    found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: when, kind: StepEventKind::EffectEnded { effect: entry.effect.clone(), cancelled: true, instance } });
    entry.detached = None;
    entry.ended = true;
    // Never run again, not even after a jump back (as a cancel).
    entry.cancelled = Some(true);
}

/// A running entry's report for `step` ([`report_entry`]).
#[allow(clippy::too_many_arguments)]
fn report_live(entry: &mut ClockEntry, instance: u32, step: &Step, range: (f32, f32), jumped: bool, rate: f64, found: &mut Vec<StepEvent>) {
    let (from, to) = range;
    let previous = entry.reported.replace(to);
    let exited = |entry: &ClockEntry, event: u16, at: TickTime| StepEvent { owner: entry.owner, child: entry.child.clone(), at, kind: StepEventKind::EffectEventExited { effect: entry.effect.clone(), event, instance } };
    // Stopped by the host: the events in duration leave, the run
    // ends cancelled, once.
    if entry.cancelled == Some(false) {
        entry.cancelled = Some(true);
        if entry.started && !entry.ended {
            let now = previous.unwrap_or(from);
            for index in 0..entry.times.events.len() {
                let Ok(event) = u16::try_from(index) else { break };
                if entry.times.age(index, now).is_some() {
                    found.push(exited(&*entry, event, TickTime::at(step.from)));
                }
            }
            found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: TickTime::at(step.from), kind: StepEventKind::EffectEnded { effect: entry.effect.clone(), cancelled: true, instance } });
        }
        entry.started = true;
        entry.ended = true;
    }
    if entry.cancelled.is_some() {
        return;
    }
    // A jump leaves the events that were in duration before it and
    // are not after it: one exit each at the jump, never the exits
    // that lay between.
    if jumped
        && entry.started
        && !entry.ended
        && let Some(previous) = previous
    {
        for index in 0..entry.times.events.len() {
            let Ok(event) = u16::try_from(index) else { break };
            if entry.times.age(index, previous).is_some() && entry.times.age(index, from).is_none() {
                found.push(exited(&*entry, event, TickTime::at(step.from)));
            }
        }
    }
    // A jump back before a run's end runs it again from where the
    // picture now is (a looping attachment never ends).
    if jumped && entry.ended && !entry.catch_up && !entry.times.is_over(from) {
        entry.ended = false;
        entry.started = false;
    }
    if entry.ended {
        return;
    }
    let first = !entry.started;
    // A run started at a moment already stepped past opens there
    // (`catch_up`), unless this step jumped away from it.
    let open = if first && entry.catch_up && !jumped { from.min(entry.times.offset) } else { from };
    if first {
        entry.started = true;
        // Made after its run was over (a late clock, a seek past it):
        // nothing of it is in the world.
        if entry.times.is_over(open) {
            entry.ended = true;
            return;
        }
        // A run the host started at a moment (`catch_up`) starts there
        // when that moment is in this step (`start_effect_in_step`),
        // else at the step's start.
        let started_at = if entry.catch_up { time_at(entry.times.offset.max(from).min(to), rate) } else { TickTime::at(step.from) };
        found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: started_at, kind: StepEventKind::EffectStarted { effect: entry.effect.clone(), event: 0, part: 0, instance, scale: entry.scale, power: entry.power, marker: entry.marker.clone() } });
        entry.rescaled = false;
    } else if std::mem::take(&mut entry.rescaled)
        && let Some(scale) = entry.scale
    {
        // A running run's A moved since the last step.
        found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: TickTime::at(step.from), kind: StepEventKind::EffectScaled { effect: entry.effect.clone(), instance, scale } });
    }
    let lower = if first { open - FIRST_STEP_LEAD } else { from };
    for index in 0..entry.times.events.len() {
        let Ok(event) = u16::try_from(index) else { break };
        let mut cursor = lower;
        for _ in 0..MOST_ONSETS_PER_STEP {
            // Half a tick into the event's begin (`begins_within`).
            let Some(at) = entry.times.begins_within(index, cursor, to) else { break };
            // Every onset is reported, event 0's at the start too:
            // `EffectStarted` marks only the effect's creation (its
            // lifetime loop slots), never an event's sounds, so a
            // delayed event 0 plays once.
            found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: time_at(at.max(from), rate), kind: StepEventKind::EffectEventEntered { effect: entry.effect.clone(), event, instance } });
            if at <= cursor {
                break;
            }
            // Past this onset: its begin is half a tick before `at`,
            // and the next one at least a tick after its begin.
            cursor = at;
        }
    }
    // Exits: the end of each pass's duration, unless the event runs
    // straight on into its next pass. A run that ends this step
    // takes its last exits at its end (rounding can put the last
    // event's end a hair past the run's).
    let over = entry.times.is_over(to);
    let run_end = entry.times.offset + entry.times.once();
    // The exits' range runs a slack past the step's: an exit is begin plus
    // duration, which rounding can put a hair past the step whose end it
    // falls on, after the onset at that moment (reported in this step,
    // half a tick in), so it would come out of order in the next step.
    // Each later step opens its exits a slack past its start, so the steps
    // still partition them; the first opens with its onsets.
    let exit_from = if first { lower } else { from + EXIT_SLACK };
    let exit_to = if over { to.max(run_end) } else { to } + EXIT_SLACK;
    for index in 0..entry.times.events.len() {
        let Ok(event) = u16::try_from(index) else { break };
        let mut ends = Vec::new();
        exits_within(&entry.times, index, exit_from, exit_to, &mut ends);
        for at in ends {
            if entry.times.age(index, at + EXIT_SLACK).is_some() {
                continue;
            }
            let at = if over { at.min(run_end) } else { at };
            found.push(exited(&*entry, event, time_at(at.max(from), rate)));
        }
    }
    if over {
        entry.ended = true;
        let end = run_end.max(from);
        found.push(StepEvent { owner: entry.owner, child: entry.child.clone(), at: time_at(end, rate), kind: StepEventKind::EffectEnded { effect: entry.effect.clone(), cancelled: false, instance } });
    }
}

/// Event `index`'s duration ends in `(from, to]` (seconds, the run's offset
/// included), in time order: where the passes are rolled, each rolled
/// pass's end (`RolledPass::ends`, as `EffectTimes::age` ends it);
/// otherwise each onset's begin plus the event's duration
/// ([`EffectTimes::begins_within`] over the range moved back by it, so
/// consecutive steps partition the exits as they do the onsets).
fn exits_within(times: &EffectTimes, index: usize, from: f32, to: f32, out: &mut Vec<f32>) {
    if let Some(rolls) = times.rolls.as_deref().filter(|rolls| rolls.varies()) {
        let (low, high) = (from - times.offset, to - times.offset);
        rolls.with_passes_to(high, |passes| {
            out.extend(passes.iter().filter(|pass| pass.event == index).map(|pass| pass.ends()).filter(|&end| low < end && end <= high).map(|end| end + times.offset));
        });
        out.sort_by(f32::total_cmp);
        return;
    }
    let Some(duration) = times.events.get(index).map(|event| event.duration) else { return };
    let upper = to - duration;
    let mut cursor = from - duration;
    for _ in 0..MOST_ONSETS_PER_STEP {
        // Half a tick into the begin, the offset included.
        let Some(at) = times.begins_within(index, cursor, upper) else { break };
        out.push(at - ONE_TICK * 0.5 + duration);
        if at <= cursor {
            break;
        }
        cursor = at;
    }
}

/// `at` in seconds since tick zero at `tick_rate` ticks a second.
fn seconds_of(at: TickTime, tick_rate: f32) -> f32 {
    let rate = f64::from(tick_rate.max(1.0));
    ((at.tick.0 as f64 + f64::from(at.fraction)) / rate) as f32
}

/// `seconds` since tick zero as a tick and a fraction into it.
fn time_at(seconds: f32, rate: f64) -> TickTime {
    let ticks = (f64::from(seconds) * rate).max(0.0);
    let whole = ticks.floor();
    TickTime::new(Tick(whole as u64), (ticks - whole) as f32)
}

/// `SceneryFunctions::inputs` for an object with no placement: object index
/// 0 (`halo3_rest_inputs`), the variant `name` picks (empty: the default,
/// still empty the first), no device state.
fn rest_inputs(functions: &SceneryFunctions, name: &str) -> crate::objects::object_functions::FunctionValues {
    let name = if name.is_empty() { functions.default_variant.as_str() } else { name };
    let variant = if name.is_empty() { (!functions.variants.is_empty()).then_some(0) } else { functions.variants.iter().position(|v| v == name) };
    crate::objects::object_functions::halo3_rest_inputs(0, variant.map(|v| (v, functions.variants.len())), None)
}

/// Which of a definition's effect attachments start at rest.
enum StartRule {
    /// Every one (Halo 3 / ODST effect scenery: FX's rule).
    Every,
    /// Those with no primary scale (`starts_effects_at_rest`).
    Unset,
    /// Those whose primary scale its functions answer on.
    Functions(SceneryFunctions),
}

/// One effect attachment row of a definition.
struct Attachment {
    /// The reference's path as the tag holds it: the seed's key
    /// (`effect_seed`), as the picture's `ObjectEffect::path`.
    path: String,
    ordinal: u16,
    /// Its primary scale is unset (`""`, `one`, Halo CE's `none`).
    unset: bool,
    /// The function its `primary scale` names, when set.
    primary_scale: Option<String>,
}

/// What a definition gives the clock, read once.
struct Definition {
    effects: Vec<Attachment>,
    rule: StartRule,
    /// Its model's variants and their child objects (Halo 2 on).
    lookup: Halo3ObjectDefinition,
}

/// The reads one build makes, each once: definitions by group and path,
/// effect times by path.
struct Reads<'t> {
    tags: &'t BackendTags,
    rules: &'static SimRules,
    is_a: &'t dyn Fn(u32, u32) -> bool,
    definitions: HashMap<(String, String, bool), Option<Arc<Definition>>>,
    /// Effect times and `death_delay` by path.
    times: HashMap<String, Option<(EffectTimes, Option<f32>)>>,
    notes: Vec<String>,
}

impl<'t> Reads<'t> {
    fn new(tags: &'t BackendTags, is_a: &'t dyn Fn(u32, u32) -> bool) -> Self {
        Self { tags, rules: SimRules::of_game(Some(tags.game())), is_a, definitions: HashMap::new(), times: HashMap::new(), notes: Vec::new() }
    }

    /// `group:path` read for its effect attachments under `objects`' rule.
    fn definition(&mut self, group: &str, path: &str, objects: SceneryObjects) -> Option<Arc<Definition>> {
        let key = (group.to_owned(), path.to_ascii_lowercase(), objects == SceneryObjects::EffectScenery);
        if let Some(known) = self.definitions.get(&key) {
            return known.clone();
        }
        let read = match self.tags.read_tag_shared(group, path) {
            Ok(tag) => Some(Arc::new(self.read_definition(&tag, objects))),
            Err(error) => {
                self.notes.push(format!("{group} {path}: {error}"));
                None
            }
        };
        self.definitions.insert(key, read.clone());
        read
    }

    /// `EffectScenery::load`'s decision, read through [`BackendTags`].
    fn read_definition(&mut self, tag: &TagFile, objects: SceneryObjects) -> Definition {
        let game = self.tags.game();
        let effect_group = u32::from_be_bytes(*b"effe");
        // `attachment_refs`' rows (`object_block`), each with its row index.
        let effects: Vec<Attachment> = object_block(tag, "attachments")
            .map(|block| elements(block, "attachments"))
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .filter_map(|(row, attachment)| {
                let (group, path) = attachment.read_tag_ref_with_group("type")?;
                if group != effect_group || path.is_empty() {
                    return None;
                }
                let ordinal = u16::try_from(row).ok()?;
                let scale = attachment.read_string_id("primary scale").or_else(|| attachment.read_enum_option("primary scale"));
                let unset = scale.as_deref().is_none_or(|name| name.is_empty() || name == "one" || name.eq_ignore_ascii_case("none"));
                let primary_scale = if unset { None } else { scale };
                Some(Attachment { path, ordinal, unset, primary_scale })
            })
            .collect();
        // Halo 3 / ODST read effect scenery whatever it attaches; the gen3
        // games and Halo 2 by their functions; the rest (Halo CE) while a
        // scale is unset (`EffectScenery::load`).
        let rest_game = game.family().filter(|family| !family.is_dx9());
        let halo2 = game == GameId::Halo2;
        let model = object_reference(tag, "model").filter(|path| !path.is_empty()).and_then(|path| self.tags.read_tag_shared("model", &path).ok());
        let rule = if objects == SceneryObjects::Attached && (rest_game.is_some() || halo2) {
            match rest_game {
                Some(rest_game) => StartRule::Functions(SceneryFunctions::read(rest_game, tag, model.as_deref())),
                None => StartRule::Functions(SceneryFunctions::read_halo2(tag, model.as_deref())),
            }
        } else if objects == SceneryObjects::EffectScenery {
            StartRule::Every
        } else {
            StartRule::Unset
        };
        Definition { effects, rule, lookup: self.variant_lookup(tag) }
    }

    /// The model's variants and their `objects`, with the object's `default
    /// model variant`: the sound plan's `read_owner_definition`, so a child
    /// slot names the same owner in both.
    fn variant_lookup(&mut self, tag: &TagFile) -> Halo3ObjectDefinition {
        let game = self.tags.game();
        let root = tag.root();
        let object = object_struct(root, 0).unwrap_or(root);
        let mut lookup = Halo3ObjectDefinition {
            default_variant: object.read_string_id("default model variant").unwrap_or_default(),
            unknown_variant_takes_default: matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp),
            ..Halo3ObjectDefinition::default()
        };
        if game == GameId::HaloCe {
            return lookup;
        }
        let Some(model) = tag_ref(&object, "model").filter(|r| r.group == Some(u32::from_be_bytes(*b"hlmt"))) else { return lookup };
        match self.tags.read_reference_shared(&model) {
            Ok(model_tag) => {
                let m = model_tag.root();
                lookup.variant_objects = elements_of(&m, "variants")
                    .iter()
                    .map(|v| {
                        let objects = elements_of(v, "objects")
                            .iter()
                            .filter_map(|o| {
                                Some(VariantObject {
                                    parent_marker: o.read_string_id("parent marker").unwrap_or_default(),
                                    child_marker: o.read_string_id("child marker").unwrap_or_default(),
                                    child_variant: o.read_string_id("child variant name").unwrap_or_default(),
                                    child: tag_ref(o, "child object")?,
                                })
                            })
                            .collect();
                        (v.read_string_id("name").unwrap_or_default(), objects)
                    })
                    .collect();
            }
            Err(error) => self.notes.push(format!("model {}: {error}", model.path)),
        }
        lookup
    }

    /// The attachment's effect timed as the picture times it
    /// (`for_each_attached_effect`, `effects/effects/parts.rs`): its events
    /// as the game's postprocess leaves them (`bakes_event_durations`,
    /// `scrubs_disabled`), looping (`ObjectEffect::times_of`, `once` false,
    /// no offset), rolled from `effect_seed` of the reference's path where
    /// the game rolls them (`rolls_event_times`, `Scrub::of`).
    ///
    /// With the effect definition's `death_delay` (seconds; `None` when the
    /// field does not read): how long a detached run waits once deleted
    /// ([`OwnerRemoval::Detach`]).
    fn times(&mut self, path: &str) -> Option<(EffectTimes, Option<f32>)> {
        let key = path.to_ascii_lowercase();
        if let Some(known) = self.times.get(&key) {
            return known.clone();
        }
        let read = match self.read_times_and_death_delay(path, false) {
            Ok(read) => Some(read),
            Err(error) => {
                self.notes.push(error);
                None
            }
        };
        self.times.insert(key, read.clone());
        read
    }

    /// The effect at `path` timed under the game's rules ([`Self::times`]),
    /// looping or, `once`, run once from 0 (rolled from 0, no pre-roll:
    /// `EffectTimes::rolled_by`). Err names the effect and the error.
    fn read_times(&self, path: &str, once: bool) -> Result<EffectTimes, String> {
        self.read_times_and_death_delay(path, once).map(|(times, _)| times)
    }

    /// [`Self::read_times`] with the definition's `death_delay` (H4 effect
    /// definition `+16`, the time `0x140370D10` / `0x14036F6B0` leave a
    /// deleted effect with no object; `None` when it does not read).
    fn read_times_and_death_delay(&self, path: &str, once: bool) -> Result<(EffectTimes, Option<f32>), String> {
        let effect = self.tags.read_tag_shared("effect", &strip_tag_extension(path, &["effect"])).map_err(|error| format!("effect {path}: {error}"))?;
        let root = effect.root();
        let death_delay = root.read_real("death_delay").filter(|v| v.is_finite());
        let rules = &self.rules.particles;
        let baked = rules.bakes_event_durations;
        let mut times = EffectTimes::read_scrubbed(root, baked, rules.scrubs_disabled);
        // Set before the roll: a run that is once rolls from 0.
        times.once = once;
        if rules.rolls_event_times {
            let seed = effect_seed(root, path);
            times = times.rolled_by(root, seed, baked, Scrub::of(rules), self.is_a);
        }
        Ok((times, death_delay))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::world_clock::WorldClock;

    /// Everything one effect run by `times` reports over a host's first
    /// frame (no tick) and then `steps` steps of `ticks` each, at 60 Hz.
    fn run(times: EffectTimes, ticks: u64, steps: usize) -> Vec<StepEvent> {
        let mut effects = EffectClock::default();
        effects.push(0, Vec::new(), "fx\\a.effect", 3, times);
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        // The host's first frame advances nothing.
        let step = clock.accept(0.0, 0.25);
        effects.events(&step, &mut out);
        for _ in 0..steps {
            let step = clock.advance_ticks(ticks);
            effects.events(&step, &mut out);
        }
        out.events
    }

    fn entered(events: &[StepEvent], wanted: u16) -> Vec<TickTime> {
        events
            .iter()
            .filter_map(|e| match &e.kind {
                StepEventKind::EffectEventEntered { event, .. } if *event == wanted => Some(e.at),
                _ => None,
            })
            .collect()
    }

    fn two_events() -> EffectTimes {
        // Event 0 runs 0.5 s; event 1 waits 0.1 s and runs 0.2 s: a 0.8 s
        // cycle, event 1 beginning 0.6 s in.
        EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5]), ([0.1, 0.1], [0.2, 0.2])], false)
    }

    /// effect-producers.md #8 with the host's live function values: an
    /// attachment run not yet started reports the host's A on its
    /// `EffectStarted`; a running one reports `EffectScaled` once at the
    /// next step's start; an inactive function (NaN) gives back the rest
    /// value; a value unchanged, another owner's, or a function the run
    /// does not read reports nothing.
    #[test]
    fn set_scales_reach_the_runs_a_live() {
        let mut effects = EffectClock::default();
        effects.push_scaled_by(3, Vec::new(), "fx\\hum", 0, two_events(), Some(0.25), "Engine_Hum");
        effects.push_scaled(3, Vec::new(), "fx\\plain", 1, two_events(), None);
        assert_eq!(effects.scale_functions(), vec![(3, Vec::new(), "engine_hum".to_owned())]);
        let scales = |out: &StepEvents| {
            out.events
                .iter()
                .filter_map(|e| match &e.kind {
                    StepEventKind::EffectStarted { instance, scale, .. } => Some(("started", *instance, *scale)),
                    StepEventKind::EffectScaled { instance, scale, .. } => Some(("scaled", *instance, Some(*scale))),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        // Before the first step: the start carries the host's value.
        assert_eq!(effects.set_scales(3, &[], &[("Engine_Hum".to_owned(), 0.75)]), 1);
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(2), &mut out);
        assert_eq!(scales(&out), vec![("started", 0, Some(0.75)), ("started", 1, None)]);
        // Running: one `EffectScaled` at the next step's start.
        assert_eq!(effects.set_scales(3, &[], &[("engine_hum".to_owned(), 2.0)]), 1);
        let step = clock.advance_ticks(2);
        let mut out = StepEvents::default();
        effects.events(&step, &mut out);
        assert_eq!(scales(&out), vec![("scaled", 0, Some(1.0))]);
        assert!(out.events.iter().any(|e| matches!(e.kind, StepEventKind::EffectScaled { .. }) && e.at == TickTime::at(step.from)));
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(2), &mut out);
        assert!(scales(&out).is_empty(), "reported once");
        // Unchanged, another owner, another function: nothing.
        assert_eq!(effects.set_scales(3, &[], &[("engine_hum".to_owned(), 1.0)]), 0);
        assert_eq!(effects.set_scales(4, &[], &[("engine_hum".to_owned(), 0.5)]), 0);
        assert_eq!(effects.set_scales(3, &[], &[("other".to_owned(), 0.5)]), 0);
        // Inactive: back to the value at rest.
        assert_eq!(effects.set_scales(3, &[], &[("engine_hum".to_owned(), f32::NAN)]), 1);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(2), &mut out);
        assert_eq!(scales(&out), vec![("scaled", 0, Some(0.25))]);
        assert_eq!(effects.run_scale(0), Some(0.25));
    }

    #[test]
    fn host_rates_report_the_same_onsets_in_order() {
        // 120 ticks at 60 Hz: a 20 Hz host takes 3 a frame, a 60 Hz host 1.
        let slow = run(two_events(), 3, 40);
        let fast = run(two_events(), 1, 120);
        assert_eq!(slow, fast);
        assert!(matches!(slow.first().map(|e| &e.kind), Some(StepEventKind::EffectStarted { event: 0, part: 0, .. })));
        assert_eq!(slow.first().map(|e| e.at), Some(TickTime::at(Tick(0))));
        // The effect name loses its extension, as the sound plan keys it.
        assert!(matches!(&slow[0].kind, StepEventKind::EffectStarted { effect, .. } if effect == "fx\\a"));
        // In time order.
        assert!(slow.windows(2).all(|w| w[0].at <= w[1].at), "{slow:?}");
        // Event 0 at the start and again at 0.8 s and 1.6 s (its onset at
        // the start is reported too), event 1 at 0.6 s and 1.4 s.
        let ticks = |at: Vec<TickTime>| at.iter().map(|t| t.tick.0).collect::<Vec<_>>();
        assert_eq!(ticks(entered(&slow, 0)), vec![0, 48, 96]);
        assert_eq!(ticks(entered(&slow, 1)), vec![36, 84]);
    }

    #[test]
    fn effect_started_carries_the_a_scale_when_known() {
        let started_scale = |effects: &mut EffectClock| -> Vec<Option<f32>> {
            let mut clock = WorldClock::new(60.0);
            let mut out = StepEvents::default();
            effects.events(&clock.advance_ticks(10), &mut out);
            out.events.iter().filter_map(|e| if let StepEventKind::EffectStarted { scale, .. } = e.kind { Some(scale) } else { None }).collect()
        };
        // An attachment pushed without a known scale reports none.
        let mut effects = EffectClock::default();
        effects.push(0, Vec::new(), "fx\\a", 0, two_events());
        assert_eq!(started_scale(&mut effects), vec![None]);
        // A device edge's run carries the device's position, clamped.
        let mut effects = EffectClock::default();
        effects.start_effect_scaled(0, Vec::new(), "fx\\door", two_events(), TickTime::at(Tick(2)), 60.0, Some(0.375), Some("muzzle".to_owned()));
        effects.start_effect_scaled(0, Vec::new(), "fx\\door", two_events(), TickTime::at(Tick(2)), 60.0, Some(4.0), None);
        effects.start_effect_scaled(0, Vec::new(), "fx\\door", two_events(), TickTime::at(Tick(2)), 60.0, Some(f32::NAN), Some(String::new()));
        assert_eq!(started_scale(&mut effects), vec![Some(0.375), Some(1.0), None]);
        // An animation effect cue's run reports its marker (an empty name is none).
        let mut effects = EffectClock::default();
        effects.start_effect_scaled(0, Vec::new(), "fx\\gun", two_events(), TickTime::at(Tick(2)), 60.0, None, Some("muzzle".to_owned()));
        effects.start_effect_scaled(0, Vec::new(), "fx\\gun", two_events(), TickTime::at(Tick(2)), 60.0, None, Some(String::new()));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        let markers: Vec<Option<String>> = out.events.iter().filter_map(|e| if let StepEventKind::EffectStarted { marker, .. } = &e.kind { Some(marker.clone()) } else { None }).collect();
        assert_eq!(markers, vec![Some("muzzle".to_owned()), None]);
    }

    /// effect-producers.md #8: an attachment run the host pushes with the
    /// owner's scale reports it (clamped; not finite: unknown), so the
    /// world's event-bound loops take it as their A scale.
    #[test]
    fn pushed_runs_carry_the_owners_scale() {
        let mut effects = EffectClock::default();
        effects.push_scaled(3, vec![1], "fx\\a", 0, two_events(), Some(0.25));
        effects.push_scaled(3, Vec::new(), "fx\\b", 1, two_events(), Some(-2.0));
        effects.push_scaled(3, Vec::new(), "fx\\c", 2, two_events(), Some(f32::INFINITY));
        effects.push(3, Vec::new(), "fx\\d", 3, two_events());
        assert_eq!((0..4).map(|i| effects.run_scale(i)).collect::<Vec<_>>(), vec![Some(0.25), Some(0.0), None, None]);
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        let scales: Vec<Option<f32>> = out.events.iter().filter_map(|e| if let StepEventKind::EffectStarted { scale, .. } = e.kind { Some(scale) } else { None }).collect();
        assert_eq!(scales, vec![Some(0.25), Some(0.0), None, None]);
        // The attachment rows are unchanged by the scale.
        assert_eq!(effects.attachments().map(|(owner, _, _, ordinal)| (owner, ordinal)).collect::<Vec<_>>(), vec![(3, 0), (3, 1), (3, 2), (3, 3)]);
    }

    /// device-edges.md (H4 `0x140f2c790`, H2AMP `0x140f2bcb0`): a device
    /// edge's effect gets the current position as its A scale and the
    /// current power; both kept per run, clamped, and the old entry points
    /// give no power.
    #[test]
    fn device_edge_runs_keep_their_power() {
        let mut effects = EffectClock::default();
        effects.start_effect_powered(0, Vec::new(), "fx\\tower", two_events(), TickTime::at(Tick(2)), 60.0, EffectInputs { scale: Some(0.625), power: Some(0.375), marker: None });
        effects.start_effect_powered(0, Vec::new(), "fx\\tower", two_events(), TickTime::at(Tick(2)), 60.0, EffectInputs { scale: None, power: Some(3.0), marker: None });
        effects.start_effect_powered(0, Vec::new(), "fx\\tower", two_events(), TickTime::at(Tick(2)), 60.0, EffectInputs { power: Some(f32::NAN), ..EffectInputs::default() });
        effects.start_effect_scaled(0, Vec::new(), "fx\\tower", two_events(), TickTime::at(Tick(2)), 60.0, Some(0.5), None);
        assert_eq!((0..4).map(|i| effects.run_power(i)).collect::<Vec<_>>(), vec![Some(0.375), Some(1.0), None, None]);
        assert_eq!(effects.run_scale(0), Some(0.625));
        assert_eq!(effects.run_power(99), None, "no such run");
        // In a step: the same inputs, and the instance names the run.
        let mut clock = WorldClock::new(60.0);
        let step = clock.advance_ticks(10);
        let mut out = StepEvents::default();
        let instance = effects.start_effect_in_step_with(4, Vec::new(), "fx\\tower", two_events(), TickTime::at(Tick(5)), &step, EffectInputs { scale: Some(0.5), power: Some(0.25), marker: Some("hinge".to_owned()) }, &mut out);
        assert_eq!((effects.run_scale(instance), effects.run_power(instance)), (Some(0.5), Some(0.25)));
        let plain = effects.start_effect_in_step(4, Vec::new(), "fx\\tower", two_events(), TickTime::at(Tick(5)), &step, Some(0.5), None, &mut out);
        assert_eq!(effects.run_power(plain), None);
        let started: Vec<(Option<f32>, Option<f32>, Option<String>)> = out.events.iter().filter_map(|e| if let StepEventKind::EffectStarted { scale, power, marker, .. } = &e.kind { Some((*scale, *power, marker.clone())) } else { None }).collect();
        // The power rides on the run's `EffectStarted` (its B input).
        assert_eq!(started, vec![(Some(0.5), Some(0.25), Some("hinge".to_owned())), (Some(0.5), None, None)]);
    }

    #[test]
    fn a_looping_effect_reports_one_onset_a_cycle() {
        // One 0.5 s event: begun at the start, then at 0.5, 1.0, 1.5, 2.0 s.
        let times = EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        let events = run(times, 1, 120);
        let started = events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectStarted { .. })).count();
        assert_eq!(started, 1);
        assert_eq!(entered(&events, 0).iter().map(|t| t.tick.0).collect::<Vec<_>>(), vec![0, 30, 60, 90, 120]);
        // A looping run never ends.
        assert!(!events.iter().any(|e| matches!(e.kind, StepEventKind::EffectEnded { .. })));
    }

    #[test]
    fn parallel_events_beginning_with_the_effect_are_in_its_first_step() {
        let mut times = EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5]), ([0.0, 0.0], [0.25, 0.25])], false);
        times.parallel = true;
        let events = run(times, 1, 1);
        // Both enter with the start.
        assert_eq!(entered(&events, 0).len(), 1);
        assert_eq!(entered(&events, 1).len(), 1);
    }

    #[test]
    fn a_seek_does_not_burst() {
        let mut effects = EffectClock::default();
        effects.push(0, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        out.clear();
        // Ten seconds on: twenty cycles lie between, none replayed.
        clock.seek(Tick(610));
        let step = clock.advance_ticks(1);
        assert_eq!(step.discontinuity, Some(Discontinuity::Seek));
        effects.events(&step, &mut out);
        assert!(out.is_empty(), "{out:?}");
        // The next onset after the seek, at 10.5 s, comes once.
        for _ in 0..40 {
            effects.events(&clock.advance_ticks(1), &mut out);
        }
        assert_eq!(entered(&out.events, 0).iter().map(|t| t.tick.0).collect::<Vec<_>>(), vec![630]);
    }

    #[test]
    fn a_run_that_does_not_loop_ends_once() {
        let mut times = EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        times.once = true;
        let events = run(times, 3, 40);
        let ended: Vec<_> = events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEnded { cancelled: false, .. })).collect();
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].at.tick, Tick(30));
        // Its one onset, at the start.
        assert_eq!(entered(&events, 0).iter().map(|t| t.tick.0).collect::<Vec<_>>(), vec![0]);
    }

    /// Two attachments of one effect on one owner are two instances: every
    /// event of a run carries its entry's instance, so the sound world can
    /// stop one run's loops without touching the other's
    /// (effect-producers.md, "Persistent loop ownership").
    #[test]
    fn each_entry_reports_its_own_instance() {
        let mut effects = EffectClock::default();
        let times = || EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        effects.push(0, Vec::new(), "fx\\a", 0, times());
        effects.push(0, Vec::new(), "fx\\a", 1, times());
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(1), &mut out);
        let instances = |want: fn(&StepEventKind) -> Option<u32>| out.events.iter().filter_map(|e| want(&e.kind)).collect::<Vec<_>>();
        assert_eq!(instances(|k| if let StepEventKind::EffectStarted { instance, .. } = k { Some(*instance) } else { None }), vec![0, 1]);
        assert_eq!(instances(|k| if let StepEventKind::EffectEventEntered { instance, .. } = k { Some(*instance) } else { None }), vec![0, 1]);
    }

    /// The tick an event falls in, a rounding error under the tick counted
    /// to it (an exit computed as begin plus duration can land a hair
    /// either side of the tick it ends on).
    fn tick_of(e: &StepEvent) -> u64 {
        (e.at.as_ticks() + 0.01).floor() as u64
    }

    fn exited(events: &[StepEvent], wanted: u16) -> Vec<u64> {
        events
            .iter()
            .filter_map(|e| match &e.kind {
                StepEventKind::EffectEventExited { event, .. } if *event == wanted => Some(tick_of(e)),
                _ => None,
            })
            .collect()
    }

    /// Each event's exit comes at the end of its duration, as the picture's
    /// `age` stops answering it, in time order, at every host rate: event 0
    /// leaves at 0.5 s and 1.3 s, event 1 at 0.8 s and 1.6 s (contract 7).
    #[test]
    fn event_exits_come_at_the_end_of_each_duration() {
        let slow = run(two_events(), 3, 40);
        let fast = run(two_events(), 1, 120);
        assert_eq!(slow, fast);
        assert!(slow.windows(2).all(|w| w[0].at <= w[1].at));
        assert_eq!(exited(&slow, 0), vec![30, 78]);
        assert_eq!(exited(&slow, 1), vec![48, 96]);
        // Event 1's exit at 0.8 s comes before event 0's onset there.
        let at_48: Vec<_> = slow.iter().filter(|e| tick_of(e) == 48).map(|e| &e.kind).collect();
        assert!(matches!(at_48.as_slice(), [StepEventKind::EffectEventExited { event: 1, .. }, StepEventKind::EffectEventEntered { event: 0, .. }]), "{at_48:?}");
    }

    /// An event that runs straight on into its next pass (one looping
    /// event, no delay) never leaves its duration; one with a delay leaves
    /// it each cycle.
    #[test]
    fn an_event_that_runs_straight_on_never_exits() {
        let straight = run(EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false), 1, 120);
        assert!(exited(&straight, 0).is_empty(), "{straight:?}");
        // A 0.25 s delay, then 0.5 s: in duration 0.25..0.75, 1.0..1.5.
        let delayed = run(EffectTimes::of_events(&[([0.25, 0.25], [0.5, 0.5])], false), 1, 120);
        assert_eq!(exited(&delayed, 0), vec![45, 90]);
    }

    /// A run that does not loop reports its last exit with its end.
    #[test]
    fn a_run_that_ends_exits_its_last_event_first() {
        let mut times = EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        times.once = true;
        let events = run(times, 3, 40);
        assert_eq!(exited(&events, 0), vec![30]);
        let at_end: Vec<_> = events.iter().filter(|e| tick_of(e) == 30).map(|e| &e.kind).collect();
        assert!(matches!(at_end.as_slice(), [StepEventKind::EffectEventExited { .. }, StepEventKind::EffectEnded { cancelled: false, .. }]), "{at_end:?}");
    }

    /// A seek reports no exits from the range it jumped over: one exit at
    /// the jump for an event that was in duration and is not after it.
    #[test]
    fn a_seek_exits_once_and_never_bursts() {
        let mut effects = EffectClock::default();
        // In duration 0.25..0.75 of each second.
        effects.push(0, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.25, 0.25], [0.5, 0.5]), ([0.0, 0.0], [0.25, 0.25])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        // To 0.5 s: event 0 in duration.
        effects.events(&clock.advance_ticks(30), &mut out);
        out.clear();
        // Ten seconds on, to 10.9 s: event 0 out of duration (its delay
        // slot is 0..0.25, duration to 0.75, event 1 to 1.0).
        clock.seek(Tick(654));
        let step = clock.advance_ticks(1);
        effects.events(&step, &mut out);
        let exits: Vec<_> = out.events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEventExited { .. })).collect();
        assert_eq!(exits.len(), 1, "{out:?}");
        assert_eq!(exits[0].at, TickTime::at(Tick(654)));
        assert!(matches!(exits[0].kind, StepEventKind::EffectEventExited { event: 0, .. }));
        assert!(!out.events.iter().any(|e| matches!(e.kind, StepEventKind::EffectEventEntered { .. })));
    }

    /// The host stopping an effect: its events in duration exit, the run
    /// ends cancelled once, and nothing of it follows, even after a jump
    /// back (effect-producers.md, audit group 0 #3).
    #[test]
    fn a_cancelled_run_exits_ends_and_stays_stopped() {
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false));
        effects.push(5, Vec::new(), "fx\\b", 0, EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        out.clear();
        effects.cancel_owner(4);
        effects.events(&clock.advance_ticks(1), &mut out);
        let mine: Vec<_> = out.events.iter().filter(|e| e.owner == 4).map(|e| &e.kind).collect();
        assert!(matches!(mine.as_slice(), [StepEventKind::EffectEventExited { event: 0, .. }, StepEventKind::EffectEnded { cancelled: true, .. }]), "{mine:?}");
        out.clear();
        for _ in 0..60 {
            effects.events(&clock.advance_ticks(1), &mut out);
        }
        clock.seek(Tick(0));
        effects.events(&clock.advance_ticks(1), &mut out);
        assert!(!out.events.iter().any(|e| e.owner == 4), "{out:?}");
        // The other owner runs on.
        assert!(out.events.iter().any(|e| e.owner == 5));
        // By instance: once.
        effects.cancel_instance(1);
        effects.cancel_instance(1);
        out.clear();
        effects.events(&clock.advance_ticks(1), &mut out);
        assert_eq!(out.events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEnded { cancelled: true, .. })).count(), 1);
    }

    /// Each title's rule (module documentation): Halo 4 `0x140370D10` /
    /// H2AMP `0x14036DED0` detach; Halo 3 `0x1802FDAF0`, Reach
    /// `0x14036B010` and ODST (`0x140494160` → `0x14048ECE0`) run one more
    /// update; Halo 2 (`0x86E010` → `0x514920`) and Halo CE (`0x8023B0` →
    /// `0x524CC0`) stop the effect with its object.
    #[test]
    fn owner_removal_follows_each_titles_teardown() {
        assert_eq!(OwnerRemoval::of(GameId::Halo4), OwnerRemoval::Detach);
        assert_eq!(OwnerRemoval::of(GameId::Halo2Amp), OwnerRemoval::Detach);
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            assert_eq!(OwnerRemoval::of(game), OwnerRemoval::LastUpdate, "{game:?}");
        }
        for game in [GameId::HaloCe, GameId::Halo2] {
            assert_eq!(OwnerRemoval::of(game), OwnerRemoval::Cancel, "{game:?}");
        }
    }

    /// Halo 3 / ODST / Reach (`effect_update_time` `0x180309870` →
    /// `effect_delete_internal` `0x180307650`): a removed owner's run plays
    /// the onsets of the removal step's first tick as a run left alone
    /// does, then ends in that tick, after them (its loops stopped), and
    /// never runs again; its `death_delay` does not hold it.
    #[test]
    fn a_last_update_run_plays_that_updates_onsets_then_ends_in_it() {
        // Event 1 begins at 0.6 s + a third of a tick (inside tick 36).
        let onset = 0.6 + ONE_TICK / 3.0;
        let times = || EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5]), ([onset - 0.5, onset - 0.5], [1.0, 1.0])], false);
        let mut removed = EffectClock::default();
        let mut alone = EffectClock::default();
        removed.push(4, Vec::new(), "fx\\a", 0, times());
        alone.push(4, Vec::new(), "fx\\a", 0, times());
        let (mut a, mut b) = (WorldClock::new(60.0), WorldClock::new(60.0));
        let mut out = StepEvents::default();
        let mut reference = StepEvents::default();
        removed.events(&a.advance_ticks(36), &mut out);
        alone.events(&b.advance_ticks(36), &mut reference);
        out.clear();
        reference.clear();
        removed.set_death_delay(0, 1.0);
        removed.remove_owner(4, OwnerRemoval::LastUpdate);
        assert!(removed.is_detached(0));
        removed.events(&a.advance_ticks(4), &mut out);
        alone.events(&b.advance_ticks(4), &mut reference);
        let entered = |events: &StepEvents| events.events.iter().filter(|e| e.at < TickTime::at(Tick(37)) && matches!(e.kind, StepEventKind::EffectEventEntered { .. })).map(|e| (e.at, e.kind.clone())).collect::<Vec<_>>();
        let onsets = entered(&out);
        assert_eq!(onsets, entered(&reference));
        assert_eq!(onsets.len(), 1, "{out:?}");
        // Ended in tick 36, after the onset: the exit of event 1 (in its
        // duration), then the end, both at the onset's time.
        let tail: Vec<(TickTime, &StepEventKind)> = out.events.iter().skip_while(|e| !matches!(e.kind, StepEventKind::EffectEventEntered { .. })).skip(1).map(|e| (e.at, &e.kind)).collect();
        assert!(matches!(tail.as_slice(), [(_, StepEventKind::EffectEventExited { event: 1, .. }), (_, StepEventKind::EffectEnded { cancelled: true, .. })]), "{tail:?}");
        assert!(tail.iter().all(|(at, _)| *at == onsets[0].0), "{tail:?}");
        assert!(!removed.is_detached(0));
        // Nothing after, not even after a jump back.
        out.clear();
        removed.events(&a.advance_ticks(120), &mut out);
        a.seek(Tick(0));
        removed.events(&a.advance_ticks(1), &mut out);
        assert!(out.events.is_empty(), "{out:?}");
    }

    /// `death_delay` in whole updates (`0x140376D70` counts it down by
    /// the update's time while it is above 0).
    #[test]
    fn death_delay_counts_whole_updates() {
        assert_eq!(death_delay_ticks(0.0, 60.0), 0);
        assert_eq!(death_delay_ticks(-1.0, 60.0), 0);
        assert_eq!(death_delay_ticks(1.0 / 60.0, 60.0), 1);
        assert_eq!(death_delay_ticks(0.05, 60.0), 3);
        assert_eq!(death_delay_ticks(0.051, 60.0), 4);
        assert_eq!(death_delay_ticks(f32::NAN, 60.0), 0);
    }

    /// A detached run (Halo 4 `0x140370D10` → `0x140376D70` →
    /// `0x14036F6B0` → `0x14036F930`): its events run the removal step's
    /// first tick as they would have (the same onsets as a run left
    /// alone), then nothing; it ends `death_delay` later (tick `N +
    /// ceil(death_delay × rate) + 1`, `N` the deleting update), cancelled,
    /// with the exits of the events it was in; and never runs again, not
    /// even after a jump back.
    #[test]
    fn a_detached_run_runs_one_update_then_waits_out_its_death_delay() {
        // Event 1 begins at 0.605 s, inside tick 36 (0.6..0.617 s): an
        // onset is reported in the step whose (from, to] holds its begin
        // ([`EffectClock::events`]), so a begin of exactly 0.6 s would fall
        // in the 36-tick step before the deletion.
        let times = || EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5]), ([0.105, 0.105], [0.2, 0.2])], false);
        let mut detached = EffectClock::default();
        let mut alone = EffectClock::default();
        detached.push(4, Vec::new(), "fx\\a", 0, times());
        alone.push(4, Vec::new(), "fx\\a", 0, times());
        let (mut a, mut b) = (WorldClock::new(60.0), WorldClock::new(60.0));
        let mut out = StepEvents::default();
        let mut reference = StepEvents::default();
        // To tick 36, just before event 1's begin (event 0 over at 0.5 s).
        detached.events(&a.advance_ticks(36), &mut out);
        alone.events(&b.advance_ticks(36), &mut reference);
        out.clear();
        reference.clear();
        // 0.05 s at 60 Hz: three updates of delay.
        detached.set_death_delay(0, 0.05);
        detached.remove_owner(4, OwnerRemoval::Detach);
        assert!(detached.is_detached(0));
        // Deleted at tick 36 (the step's first); it ends at 36 + 3 + 1.
        detached.events(&a.advance_ticks(4), &mut out);
        alone.events(&b.advance_ticks(4), &mut reference);
        let first_tick = |events: &[StepEvent]| events.iter().filter(|e| e.at < TickTime::at(Tick(37)) && matches!(e.kind, StepEventKind::EffectEventEntered { .. } | StepEventKind::EffectEventExited { .. })).map(|e| (e.at, e.kind.clone())).collect::<Vec<_>>();
        assert_eq!(first_tick(&out.events), first_tick(&reference.events));
        assert!(out.events.iter().any(|e| matches!(e.kind, StepEventKind::EffectEventEntered { event: 1, .. })), "event 1's onset in the deleting update: {out:?}");
        assert!(!out.events.iter().any(|e| e.at >= TickTime::at(Tick(37))), "nothing after the deleting update: {out:?}");
        assert!(!out.events.iter().any(|e| matches!(e.kind, StepEventKind::EffectEnded { .. })), "{out:?}");
        out.clear();
        // Ticks 40..42: the end falls at 40.
        detached.events(&a.advance_ticks(2), &mut out);
        let ended: Vec<_> = out.events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEnded { cancelled: true, instance: 0, .. })).map(|e| e.at).collect();
        assert_eq!(ended, vec![TickTime::at(Tick(40))]);
        // Event 1 (0.605..0.805 s) was in duration when deleted (37/60 s):
        // its exit comes with the end, before it; event 0 was over.
        let kinds: Vec<_> = out.events.iter().map(|e| (e.at, &e.kind)).collect();
        assert!(matches!(kinds.as_slice(), [(_, StepEventKind::EffectEventExited { event: 1, .. }), (_, StepEventKind::EffectEnded { .. })]), "{kinds:?}");
        assert!(!detached.is_detached(0));
        out.clear();
        for _ in 0..60 {
            detached.events(&a.advance_ticks(1), &mut out);
        }
        a.seek(Tick(0));
        detached.events(&a.advance_ticks(1), &mut out);
        assert!(out.events.is_empty(), "{out:?}");
    }

    /// A detached run with no `death_delay` read ends at the update after
    /// the deleting one, the exits of the events it was in first; a step
    /// that advances no tick deletes nothing.
    #[test]
    fn a_detached_run_without_death_delay_ends_the_next_update() {
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        out.clear();
        effects.remove_owner(4, OwnerRemoval::Detach);
        effects.events(&clock.advance_ticks(0), &mut out);
        assert!(out.events.is_empty() && effects.is_detached(0), "{out:?}");
        effects.events(&clock.advance_ticks(3), &mut out);
        let kinds: Vec<_> = out.events.iter().filter(|e| !matches!(e.kind, StepEventKind::EffectEventEntered { .. })).map(|e| (e.at, &e.kind)).collect();
        assert!(matches!(kinds.as_slice(), [(at, StepEventKind::EffectEventExited { event: 0, .. }), (end, StepEventKind::EffectEnded { cancelled: true, .. })] if *at == TickTime::at(Tick(11)) && *end == TickTime::at(Tick(11))), "{kinds:?}");
    }

    /// A jump back while a detached run waits out its `death_delay`
    /// (frozen, its end tick ahead): it ends at the jump, cancelled, with
    /// the exits of the events it was in, instead of lingering until the
    /// clock passes its end tick again; and it never runs again.
    #[test]
    fn a_jump_back_ends_a_frozen_detached_run_at_the_jump() {
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.0, 0.0], [10.0, 10.0])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(36), &mut out);
        // One second of delay: the end would be at 36 + 60 + 1.
        effects.set_death_delay(0, 1.0);
        effects.remove_owner(4, OwnerRemoval::Detach);
        effects.events(&clock.advance_ticks(4), &mut out);
        assert!(effects.is_detached(0) && effects.will_end(0));
        out.clear();
        clock.seek(Tick(10));
        let step = clock.advance_ticks(1);
        effects.events(&step, &mut out);
        let kinds: Vec<_> = out.events.iter().map(|e| (e.at, &e.kind)).collect();
        assert!(matches!(kinds.as_slice(), [(at, StepEventKind::EffectEventExited { event: 0, instance: 0, .. }), (end, StepEventKind::EffectEnded { cancelled: true, instance: 0, .. })] if *at == TickTime::at(step.from) && *end == TickTime::at(step.from)), "{kinds:?}");
        assert!(!effects.is_detached(0) && !effects.will_end(0));
        out.clear();
        for _ in 0..200 {
            effects.events(&clock.advance_ticks(1), &mut out);
        }
        assert!(out.events.is_empty(), "{out:?}");
    }

    /// A jump back before a detached run's deleting update has run (its
    /// owner removed, no step since): it ends at the jump the same way.
    #[test]
    fn a_jump_back_ends_a_run_detached_but_not_yet_deleted() {
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.0, 0.0], [10.0, 10.0])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(30), &mut out);
        effects.remove_owner(4, OwnerRemoval::Detach);
        out.clear();
        clock.seek(Tick(5));
        let step = clock.advance_ticks(2);
        effects.events(&step, &mut out);
        let ended: Vec<_> = out.events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEnded { cancelled: true, instance: 0, .. })).map(|e| e.at).collect();
        assert_eq!(ended, vec![TickTime::at(step.from)], "{out:?}");
        assert!(!out.events.iter().any(|e| matches!(e.kind, StepEventKind::EffectEventEntered { .. } | StepEventKind::EffectStarted { .. })), "{out:?}");
        assert!(!effects.is_detached(0));
    }

    /// A detached run that steps forward (no jump) still waits out its
    /// `death_delay`: only a jump back ends it early.
    #[test]
    fn a_forward_seek_leaves_a_frozen_run_waiting() {
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, EffectTimes::of_events(&[([0.0, 0.0], [10.0, 10.0])], false));
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(36), &mut out);
        effects.set_death_delay(0, 1.0);
        effects.remove_owner(4, OwnerRemoval::Detach);
        effects.events(&clock.advance_ticks(4), &mut out);
        out.clear();
        // To tick 50, short of the end at 97.
        clock.seek(Tick(50));
        effects.events(&clock.advance_ticks(1), &mut out);
        assert!(out.events.is_empty() && effects.is_detached(0), "{out:?}");
    }

    /// `will_end`: true only for a started, unended run whose end the
    /// clock still owes (detached, or a cancel not yet reported); false
    /// for a live run, a run never started, one whose end was reported and
    /// one forgotten (`forget_instance`).
    #[test]
    fn will_end_answers_only_for_the_ends_still_owed() {
        let long = || EffectTimes::of_events(&[([0.0, 0.0], [10.0, 10.0])], false);
        let mut effects = EffectClock::default();
        for owner in 0..5 {
            effects.push(owner, Vec::new(), "fx\\a", 0, long());
        }
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        // Run 3's cancel is reported on this step.
        effects.cancel_instance(3);
        effects.events(&clock.advance_ticks(1), &mut out);
        // Never started: pushed after the last step.
        effects.push(9, Vec::new(), "fx\\a", 0, long());
        effects.remove_owner(1, OwnerRemoval::Detach);
        effects.cancel_instance(2);
        effects.forget_instance(4);
        assert!(!effects.will_end(0), "live: no end owed");
        assert!(effects.will_end(1), "detached: its end is to come");
        assert!(effects.will_end(2), "cancel asked: ends next step");
        assert!(!effects.will_end(3), "its end was reported");
        assert!(!effects.will_end(4), "forgotten");
        assert!(!effects.will_end(5), "never started");
        assert!(!effects.will_end(99), "no such run");
        out.clear();
        effects.events(&clock.advance_ticks(1), &mut out);
        assert!(!effects.will_end(2));
    }

    /// A forgotten run (`forget_instance`: its world already ended it) goes
    /// silent at once: no exits, no end, no onsets, not even after a jump
    /// back; another run is untouched.
    #[test]
    fn a_forgotten_run_reports_nothing_more() {
        let looping = || EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, looping());
        effects.push(5, Vec::new(), "fx\\b", 0, looping());
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        effects.forget_instance(0);
        out.clear();
        effects.events(&clock.advance_ticks(60), &mut out);
        clock.seek(Tick(0));
        effects.events(&clock.advance_ticks(60), &mut out);
        assert!(!out.events.iter().any(|e| e.owner == 4), "{out:?}");
        assert!(out.events.iter().any(|e| e.owner == 5), "{out:?}");
    }

    /// Under the detach rule a run marked destroyed with its owner
    /// (`0x40000000` → `0x14036F930`) and every run under the cancel rule
    /// end on the next step's start; a run the host already stopped (the
    /// stopped bit `0x2`) or that has ended reports nothing more; another
    /// owner's run is untouched.
    #[test]
    fn removal_cancels_marked_runs_and_leaves_stopped_ones() {
        let one = || EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        let mut effects = EffectClock::default();
        effects.push(4, Vec::new(), "fx\\a", 0, one());
        effects.push(4, Vec::new(), "fx\\b", 1, one());
        effects.push(5, Vec::new(), "fx\\c", 0, one());
        effects.push(6, Vec::new(), "fx\\d", 0, one());
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        effects.cancel_instance(1);
        effects.events(&clock.advance_ticks(1), &mut out);
        out.clear();
        effects.mark_deleted_with_owner(0);
        effects.remove_owner(4, OwnerRemoval::Detach);
        effects.remove_owner(5, OwnerRemoval::Cancel);
        assert!(!effects.is_detached(0) && !effects.is_detached(1) && !effects.is_detached(2));
        let step = clock.advance_ticks(1);
        effects.events(&step, &mut out);
        let ended: Vec<(u32, TickTime)> = out.events.iter().filter_map(|e| match e.kind { StepEventKind::EffectEnded { cancelled: true, instance, .. } => Some((instance, e.at)), _ => None }).collect();
        assert_eq!(ended, vec![(0, TickTime::at(step.from)), (2, TickTime::at(step.from))]);
        assert!(!out.events.iter().any(|e| e.owner == 6 && matches!(e.kind, StepEventKind::EffectEnded { .. })), "{out:?}");
        assert!(!effects.is_detached(3));
    }

    /// An effect started at a moment inside the step being reported
    /// (`start_effect_in_step`: an animation effect cue): its start and its
    /// undelayed onset come at that tick in the same step, and the next
    /// step does not report them again.
    #[test]
    fn an_effect_started_inside_a_step_sounds_at_its_tick() {
        let mut effects = EffectClock::default();
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        out.clear();
        let step = clock.advance_ticks(10);
        effects.events(&step, &mut out);
        let times = EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false);
        let instance = effects.start_effect_in_step(3, Vec::new(), "fx\\cue", times, TickTime::at(Tick(14)), &step, None, Some("hand".into()), &mut out);
        assert_eq!(instance, 0);
        let started: Vec<u64> = out.events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectStarted { .. })).map(tick_of).collect();
        assert_eq!(started, vec![14]);
        assert_eq!(entered(&out.events, 0).iter().map(|t| t.tick.0).collect::<Vec<_>>(), vec![14]);
        out.clear();
        effects.events(&clock.advance_ticks(10), &mut out);
        assert!(entered(&out.events, 0).is_empty(), "reported once: {out:?}");
        assert!(!out.events.iter().any(|e| matches!(e.kind, StepEventKind::EffectStarted { .. })));
    }

    /// A device edge's effect (`start_effect_with`, device-edges.md #5),
    /// started after the step its edge fell in: the next step reports its
    /// start and the onset at the edge (at the step's start), a delayed
    /// event at the edge plus its delay, its end once, and a jump back
    /// before the edge does not run it again.
    #[test]
    fn an_edge_effect_catches_up_runs_once_and_is_not_replayed() {
        let mut effects = EffectClock::default();
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        // The edge at tick 5 of the step just taken.
        let times = EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5]), ([0.25, 0.25], [0.25, 0.25])], false);
        effects.start_effect_with(7, vec![1], "fx\\door.effect", times, TickTime::at(Tick(5)), 60.0);
        assert_eq!(effects.attachments().collect::<Vec<_>>(), vec![(7, &[1u16][..], "fx\\door", EDGE_RUN_ORDINAL)]);
        effects.events(&clock.advance_ticks(1), &mut out);
        assert!(matches!(out.events.first().map(|e| &e.kind), Some(StepEventKind::EffectStarted { .. })), "{out:?}");
        assert_eq!(entered(&out.events, 0).iter().map(|t| t.tick.0).collect::<Vec<_>>(), vec![10]);
        for _ in 0..80 {
            effects.events(&clock.advance_ticks(1), &mut out);
        }
        // Event 1 begins after event 0's 0.5 s and its own 0.25 s delay:
        // tick 5 + 30 + 15; it runs once, so event 0 never comes again.
        assert_eq!(entered(&out.events, 0).len(), 1);
        assert_eq!(entered(&out.events, 1).iter().map(|t| t.tick.0).collect::<Vec<_>>(), vec![50]);
        let ended: Vec<_> = out.events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEnded { cancelled: false, .. })).map(tick_of).collect();
        assert_eq!(ended, vec![65]);
        out.clear();
        clock.seek(Tick(0));
        for _ in 0..90 {
            effects.events(&clock.advance_ticks(1), &mut out);
        }
        assert!(out.is_empty(), "{out:?}");
    }

    /// An edge effect whose first step jumps (a seek) does not catch up.
    #[test]
    fn an_edge_effect_does_not_catch_up_across_a_jump() {
        let mut effects = EffectClock::default();
        let mut clock = WorldClock::new(60.0);
        let mut out = StepEvents::default();
        effects.events(&clock.advance_ticks(10), &mut out);
        effects.start_effect_with(0, Vec::new(), "fx\\a", EffectTimes::of_events(&[([0.0, 0.0], [0.1, 0.1])], false), TickTime::at(Tick(5)), 60.0);
        clock.seek(Tick(600));
        effects.events(&clock.advance_ticks(1), &mut out);
        assert!(out.is_empty(), "{out:?}");
    }

    #[test]
    fn seconds_of_counts_the_fraction() {
        assert_eq!(seconds_of(TickTime::new(Tick(30), 0.5), 30.0), 30.5 / 30.0);
        // A zero rate is read as one tick a second, never a division by 0.
        assert_eq!(seconds_of(TickTime::at(Tick(2)), 0.0), 2.0);
    }
}
