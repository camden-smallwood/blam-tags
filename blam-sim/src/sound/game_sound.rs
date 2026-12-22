//! Ares `sound/game_sound`: the sounds objects make that are not their
//! `lsnd` attachments (animation cues, effect sound parts and loops,
//! device transitions, unit and vehicle sounds, footsteps), read from tags
//! into producer tables, and turned into impulses when their trigger fires
//! (spec §5.2, §5.3).
//!
//! **Animation cues** ([`AnimationSounds`]). Each graph of the
//! `parent animation graph` chain supplies the clips whose names no nearer
//! graph holds (`inherited-audio.md`); a cue keeps the supplying graph and
//! its graph-local clip index, and resolves its reference slot in the table
//! that owns its row. Halo CE reads its `model_animations` (one `sound` and
//! `sound frame index` per animation, the two foot frame bytes); Halo 2 to
//! ODST the animation's `sound events` / `effect events` / `frame events`;
//! Reach, Halo 4 and H2AMP the embedded rows (under `shared animation data`)
//! with the graph's `imported events` (`frms`) applied in a derived copy as
//! Reach MCC `reach_tag_test 0x140186BB0` / Reach 360
//! `c_model_animation_graph::post_process_imported_animation_events
//! 0x831CD0E0` do (`native.md` §4): the list replaces the reference tables,
//! and an animation of the same name has its sound and effect rows rebuilt
//! from the imported rows, each at `anchor.frame + anchor.frame_offset +
//! sound.frame_offset` (sound offset alone for a `NONE` or out-of-range
//! anchor). Identical rows stay distinct (`authored-timing.md`). Footstep
//! keys (`left foot` / `right foot` frame events, Halo CE's foot bytes)
//! become cues marked `footstep` with no sound: the ground material supplies
//! it ([`footstep_parts`]: every slot of the row, sounds and effects,
//! `footfalls.md`). Halo CE plays animation sounds
//! for units only (`producers.md`); [`cue_permitted`] is that check, with
//! the later games' permission flags and the H4 reference filters.
//!
//! **Crossings** ([`cue_occurrences`]). Halo CE checks the discrete frame
//! before advancing (Sapien `0x58d000`); Halo 2 on take the half-open
//! interval `[from, to)` (`animation-sync.md`).
//!
//! **Effects** ([`effect_sounds`]). An event's `snd!` parts are
//! one-shots at the event's delay; `lsnd` loop slots (Halo 2 / 3 / ODST:
//! the root `looping sound`, Reach on: the `looping sounds` block) are held
//! for the effect's life (`effect-producers.md`). Nested `effe` parts are
//! followed for preparation with cycle, depth and count guards; a nested
//! row carries the chain of effects above it in [`EffectSound::via`] and
//! plays only when the simulation creates that child (from Halo 2 to Reach
//! the part switch spawns none,
//! [`EffectRules::parts_play_effects`](crate::effects::effect_rules::EffectRules::parts_play_effects)).
//! Which parts run is the simulation's to say; a row names its part by the
//! effect's own numbers.
//!
//! **Devices** ([`DeviceSounds`]): the `device` struct's seven transition
//! references, each a sound or an effect (`device-edges.md`).
//!
//! Producers without a simulation behind them (solver contacts, seats, AI)
//! report `InputUnavailable` (spec §5.2). Nothing here edits a tag.

use std::collections::HashSet;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{TagLoadError, TagName, TagSkim, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effects::definition::{EffectDefinition, EffectPartKind};
use crate::game::world_clock::{TickTime, cue_crossings};
use crate::objects::object_lighting_flags::Sweetener;
use crate::sound::sound_classes::SoundTables;
use crate::sound::sound_combiners::{CombinerPick, combiner_impulse_pick, read_sound_combiner};
use crate::sound::sound_commands::{Piece, PieceKind, SilenceReason};
use crate::sound::sound_definitions::{SoundDefinition, missing_tag};
use crate::sound::sound_permutations::{DrawStage, PermutationHistory, PromotionChoice, PromotionState, SelectionRequest, SoundRandom, choose_permutation, sound_skip_fraction, sound_skipped};
use crate::sound::sound_rules::SoundRules;
use crate::sound::sound_scene::labeled_note;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

const SOUND: [u8; 4] = *b"snd!";
const SOUND_LOOPING: [u8; 4] = *b"lsnd";
const EFFECT: [u8; 4] = *b"effe";

/// The most graphs a `parent animation graph` chain is followed through.
const MAX_GRAPH_CHAIN: usize = 32;

/// One sound cue in an animation (`sound events` / imported `frms` rows).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationSoundCue {
    /// The graph that supplies the clip (the nearest graph can shadow a
    /// name), as a [`TagName`] spells it.
    pub graph: String,
    /// The clip's index in that graph, and its name.
    pub animation: u16,
    pub animation_name: String,
    /// The cue's frame (anchors resolved).
    pub frame: u16,
    /// The `sound` tag (or `sound_looping` for a loop cue). For an effect
    /// cue ([`AnimationSounds::effect_cues`]) the `effect` tag. Empty for a
    /// footstep key.
    pub sound: String,
    /// The marker it plays at; `None` at the object origin.
    pub marker: Option<String>,
    /// The row's position in its table (repeated rows at one frame stay
    /// distinct). A footstep key's position in the animation's frame events
    /// (Halo CE: 0 left, 1 right).
    pub ordinal: u16,
    /// Where the row came from: `graph`, `imported`.
    pub source: &'static str,
    /// Reach / H4 flags read by name (`allow on player`, `left arm only`,
    /// `first person only`, …), kept as names for the permission checks.
    /// Halo 4 / H2AMP reference filters are added as `model <path>` and
    /// `variant <name>`; a footstep key carries `left foot` or `right foot`.
    pub flags: Vec<String>,
    /// A footstep key (the sound comes from the ground material).
    pub footstep: bool,
}

/// Every sound cue of a graph and its inherited graphs, per animation name,
/// with Reach's and Halo 4's imported events applied in a derived copy. Asked
/// for on the nearest graph (Halo CE: its `model_animations`). Made without
/// the clips' data. Halo CE to H2AMP.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimationSounds {
    pub cues: Vec<AnimationSoundCue>,
    pub notes: Vec<String>,
    /// The animations' effect cues (`effect events`), shaped as sound cues
    /// with the `effect` tag in `sound`; their sounds come from the effect
    /// producer ([`effect_sounds`]).
    pub effect_cues: Vec<AnimationSoundCue>,
    /// Every named clip of the chain a nearer graph does not shadow, with
    /// its length: what a host needs to play one through its cues (the
    /// scenario's "Audition animation" preview override).
    pub clips: Vec<AnimationClip>,
}

/// One clip of an animation graph: the graph that supplies it, its name,
/// its `frame count` (Halo 2 – ODST on the animation, Reach on under its
/// first `shared animation data`; Halo CE on the animation) and its `loop
/// frame index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimationClip {
    pub graph: String,
    pub animation: u16,
    pub name: String,
    pub frame_count: u16,
    pub loop_frame: u16,
}

impl AnimationSounds {
    /// The clips that have a cue (a sound, an effect or a foot key), in
    /// storage order: the ones an audition can make a sound with.
    pub fn cued_clips(&self) -> impl Iterator<Item = &AnimationClip> {
        self.clips.iter().filter(move |clip| {
            self.cues.iter().chain(&self.effect_cues).any(|c| c.animation == clip.animation && c.graph.eq_ignore_ascii_case(&clip.graph) && c.animation_name.eq_ignore_ascii_case(&clip.name))
        })
    }

    /// The cues of the animation `name` supplied by `graph`.
    pub fn of(&self, graph: &str, animation: u16) -> impl Iterator<Item = &AnimationSoundCue> {
        let graph = graph.to_owned();
        self.cues.iter().filter(move |c| c.animation == animation && c.graph.eq_ignore_ascii_case(&graph))
    }
}

// ---- cue permissions ----

/// What a cue's permission checks read about its owner and the view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CueContext<'a> {
    pub game: GameId,
    /// The owner is a unit (biped, vehicle, giant).
    pub is_unit: bool,
    /// The owner unit is the player's.
    pub player_controlled: bool,
    /// The view is the owner's first-person camera.
    pub first_person: bool,
    /// The playing channel's `left arm sounds allowed` and `right arm
    /// sounds allowed` playback bits: set only on a first-person `dual`
    /// weapon's channel, for its own side (Ares `first_person_weapons.cpp:
    /// 2205-2215`, `weapons.cpp:7285-7289`); clear on every other channel.
    pub left_arm_sounds: bool,
    pub right_arm_sounds: bool,
    /// The clip plays backward.
    pub reverse: bool,
    /// The owner's `model` tag and selected variant, where the host knows
    /// them (`None`: not supplied; the filter is not applied).
    pub model: Option<&'a str>,
    pub variant: Option<&'a str>,
    /// Halo 4 / H2AMP: whether the owner has its own emitter (object
    /// `+604`) when the cue fires; `None` only for an owner with no object
    /// type ([`crate::sound::sound_combiners::object_has_emitter`]).
    /// Read only for a [`COMBINER_CUE_PREFIX`] cue.
    pub has_emitter: Option<bool>,
}

/// Whether `cue` may play for its owner, and if not, why (object-cues.md,
/// producers.md):
///
/// - **Halo CE** plays animation sounds for units only (the unit wrapper
///   Sapien `0x557080` asks the animation step; other objects never do).
/// - **Halo 2 on**, a player-controlled unit needs the reference's `allow on
///   player` (bit 0: with it clear the callback does not even query the
///   marker; non-player units and other objects pass).
/// - `first-person only` / `third-person only` follow the camera (H4: flags
///   `0x11` and the camera predicate independently suppress); `forward
///   only` / `reverse only` the clip's direction.
/// - **Halo 4 / H2AMP** reference filters: a `model` other than the owner's
///   or a `variant` other than its selected one suppresses the cue (event
///   `+28` unless −1, `+32` unless 0 or −1, compared with the object's;
///   object-cues.md: mismatching either alone suppressed lookup and
///   submission).
///
/// - `left arm only` / `right arm only` (Halo 2 on) need the channel's
///   matching arm bit ([`CueContext::left_arm_sounds`] /
///   [`CueContext::right_arm_sounds`]): Ares `animation_definitions.cpp:
///   2249-2250` drops the row before dispatch unless the channel allows
///   that arm, and only a dual-wielded first-person weapon's channel sets
///   one, so on an ordinary object channel both are suppressed.
///
/// `fp no aged weapons` suppresses only for an age-based weapon whose age
/// has reached 1 (`first_person_weapons.cpp:2336`, `weapons.cpp:4587`); the
/// preview's weapon is fresh (age 0), so it never suppresses here.
///
/// - **Halo 4 / H2AMP `sound_combiner` cues** ([`COMBINER_CUE_PREFIX`]):
///   the cue callback (H4 `0x140E3B3A0`) posts on the object's own emitter
///   when it has one and the sound's `flags` byte has no `has lipsync
///   data` (a combiner's entry count never sets it), else through the
///   object impulse `0x14020D230`, the only path that resolves a combiner.
///   The cue's sound is the impulse's pick, so it plays only on an owner
///   without an emitter ([`CueContext::has_emitter`] `Some(false)`).
pub fn cue_permission(cue: &AnimationSoundCue, context: &CueContext<'_>) -> Result<(), &'static str> {
    let has = |name: &str| cue.flags.iter().any(|f| flag_is(f, name));
    if context.game == GameId::HaloCe {
        return if context.is_unit { Ok(()) } else { Err("Halo CE plays animation sounds for units only") };
    }
    if cue.flags.iter().any(|f| f == MODEL_NOT_LOADED) {
        return Err("the reference requires its model, whose tag index is NONE");
    }
    if context.is_unit && context.player_controlled && !has("allow on player") {
        return Err("not `allow on player`, and the unit is the player's");
    }
    if has("first-person only") && !context.first_person {
        return Err("first-person only");
    }
    if has("third-person only") && context.first_person {
        return Err("third-person only");
    }
    if has("left arm only") && !context.left_arm_sounds {
        return Err("left arm only, and the channel does not allow the left arm's sounds");
    }
    if has("right arm only") && !context.right_arm_sounds {
        return Err("right arm only, and the channel does not allow the right arm's sounds");
    }
    if has("forward only") && context.reverse {
        return Err("forward only");
    }
    if has("reverse only") && !context.reverse {
        return Err("reverse only");
    }
    if cue.flags.iter().any(|f| f.starts_with(COMBINER_CUE_PREFIX)) {
        match context.has_emitter {
            Some(false) => {}
            Some(true) => return Err("a sound_combiner cue on an object with its own emitter: the emitter post (0x1402047D0 → 0x140204DF0) reads a combiner as a sound definition, no rule to play"),
            None => return Err("a sound_combiner cue on an owner with no object type (no +604 to read): the impulse resolves the combiner only when there is none"),
        }
    }
    for flag in &cue.flags {
        if let Some(model) = flag.strip_prefix("model ")
            && let Some(owner) = context.model
            && !same_path(&strip_extension(model, "model"), &strip_extension(owner, "model"))
        {
            return Err("another model's cue");
        }
        if let Some(variant) = flag.strip_prefix("variant ")
            && let Some(owner) = context.variant
            && !variant.trim().eq_ignore_ascii_case(owner.trim())
        {
            return Err("another variant's cue");
        }
    }
    Ok(())
}

/// Halo 4 / H2AMP: which post the animation cue callback makes for a
/// permitted cue (H4 `0x140E3B3A0`, H2AMP `0x140E3A450`, decompiled):
///
/// ```text
/// if (*(char *)tag_get('snd!', sound) >= 0 && (emitter = object[+604]) != 0)
///     emitter_post(emitter, sound, 0);          // H4 0x1402047D0, H2AMP 0x140200410
/// else
///     object_impulse(object, sound, marker, …); // H4 0x14020D230, H2AMP 0x140208ED0
/// ```
///
/// The byte's sign bit is the definition's `flags` option `has lipsync
/// data` (`SoundEventDefinitionFlags` option 7, the low byte's high bit),
/// so a sound with it takes the impulse whatever the emitter
/// ([`crate::sound::sound_definitions::SoundFlags::has_lipsync_data`]).
/// For a combiner the byte read is the combiner's own root (its `entries`
/// count, at most 32), whose high bit is never set: `combiner` cues ignore
/// `has_lipsync_data` (the pick's flags are not what the callback reads).
///
/// `has_emitter` is [`CueContext::has_emitter`]; `None` (an owner with no
/// object type, without the lipsync bit) and every other title
/// answer `None`: the post's path is not decided here.
pub fn cue_post(game: GameId, combiner: bool, has_emitter: Option<bool>, has_lipsync_data: bool) -> Option<CuePost> {
    if !matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
        return None;
    }
    if has_lipsync_data && !combiner {
        return Some(CuePost::ObjectImpulse);
    }
    has_emitter.map(|emitter| if emitter { CuePost::Emitter } else { CuePost::ObjectImpulse })
}

/// The post [`cue_post`] chooses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CuePost {
    /// The object's own emitter (object `+604`).
    Emitter,
    /// The object impulse (H4 `0x14020D230`, H2AMP `0x140208ED0`).
    ObjectImpulse,
}

/// Halo 4 / H2AMP: whether the cue callback's object impulse gets the
/// producer point `(0, 0, 0)` and forward `(1, 0, 0)` (H4 `off_1421E5978` /
/// `off_1421E5998`, H2AMP `off_1421E69E8` / `off_1421E6A08`) and node 0:
/// the callback takes them when the cue's marker is `NONE` (or the string
/// id 279) or the marker lookup (H4 `0x140E39E10`, H2AMP `0x140E38EC0`)
/// fails; otherwise the marker's node and its node-local point. The
/// preview resolves a named marker in world space, so a marker-less cue is
/// the case it knows to be the origin point.
pub fn cue_impulse_origin_point(marker: Option<&str>) -> bool {
    marker.is_none_or(|m| m.trim().is_empty())
}

/// [`cue_permission`] as a yes or no.
pub fn cue_permitted(cue: &AnimationSoundCue, context: &CueContext<'_>) -> bool {
    cue_permission(cue, context).is_ok()
}

/// A flag's display name equals `name`, letter case and the hyphen of
/// `first-person` aside.
fn flag_is(flag: &str, name: &str) -> bool {
    let norm = |s: &str| s.trim().to_ascii_lowercase().replace('-', " ");
    norm(flag) == norm(name)
}

// ---- small tag readers ----

/// A string id (Halo 2 on) or a fixed string (Halo CE), empty read as none.
fn read_name(s: &TagStruct<'_>, field: &str) -> Option<String> {
    Some(s.string_id(field)).filter(|name| !name.is_empty()).map(str::to_owned)
}

/// An integer field as `i32` (a block index reads `-1` when absent).
fn read_i32(s: &TagStruct<'_>, field: &str) -> Option<i32> {
    s.read_int_any(field).and_then(|v| i32::try_from(v).ok())
}

/// Whether `option` of the flags field `field` is set. An explanation of the
/// same name can stand before the flags.
fn flag_set(s: &TagStruct<'_>, field: &str, option: &str) -> bool {
    s.fields().filter(|f| f.clean_name() == field).filter_map(|f| f.flag(option)).any(|flag| flag.is_set())
}

/// The set flags' names as editors show them (markup stripped).
fn flag_names(s: &TagStruct<'_>, field: &str) -> Vec<String> {
    s.field(field).map(|f| f.flag_names().map(|(_, n)| blam_tags::option_display_name(n).into_owned()).collect()).unwrap_or_default()
}

/// `path` without a trailing `.extension`.
fn strip_extension(path: &str, extension: &str) -> String {
    match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case(extension) => stem.to_owned(),
        _ => path.to_owned(),
    }
}

/// The reference `field` of `s` when it names a tag of `group`.
fn reference_of(s: &TagStruct<'_>, field: &str, group: [u8; 4], extension: &str) -> Option<String> {
    s.reference(field).filter(|tag| tag.group.to_be_bytes() == group).map(|tag| strip_extension(tag.name, extension))
}

fn same_path(a: &str, b: &str) -> bool {
    TagName::new(a) == TagName::new(b)
}

// ---- animation cues ----

/// A row of a graph's or an import's `sound references` / `effect
/// references`.
#[derive(Debug, Clone, Default, PartialEq)]
struct ReferenceRow {
    /// The referenced tag; `None` when empty or of another group (Reach's
    /// `scmb` sound references).
    path: Option<String>,
    flags: Vec<String>,
    /// Halo 4 / H2AMP `internal_flags` `model_index_required` (reference
    /// `+0x12` bit 0) and the `model` reference it requires (`+0x14`, its
    /// tag index at `+0x20`); see [`MODEL_NOT_LOADED`].
    model_required: Option<Option<String>>,
    /// The `sound_combiner` (`scmb`) a `sound` reference names, path
    /// without extension; `path` stays `None` until
    /// [`resolve_reference_combiners`] fills in the object impulse's pick.
    combiner: Option<String>,
}

/// The cue flag a Halo 4 / H2AMP sound reference to a `sound_combiner`
/// carries, followed by the combiner's path: the cue's `sound` is the
/// combiner's pick (its last non-`NONE` entry,
/// [`crate::sound::sound_combiners::combiner_impulse_pick`]), which only
/// the object impulse posts ([`cue_permission`]).
pub const COMBINER_CUE_PREFIX: &str = "sound_combiner ";

/// The cue flag a Halo 4 / H2AMP reference row takes when it requires its
/// `model` (`internal_flags` `model_index_required`) and that model is not a
/// loaded tag: the game reads the reference's model tag index (`+0x20`)
/// and suppresses the cue when it is `NONE` (animation-sync.md: H4
/// `0x1403dd9f0`, H2AMP `0x1403da200` with `+0x12` bit 0 set and `+0x20 ==
/// -1` delivered nothing; index 55 restored delivery). In a tag set the
/// index is `NONE` exactly when the reference is empty or names no tag the
/// store holds.
pub const MODEL_NOT_LOADED: &str = "model index required, model not loaded";

fn reference_rows(table: &TagStruct<'_>, block: &str, field: &str, group: [u8; 4], extension: &str) -> Vec<ReferenceRow> {
    table
        .elements(block)
        .iter()
        .map(|row| {
            let mut flags = flag_names(row, "flags");
            let model = row.reference("model").map(|model| model.name);
            if let Some(model) = model {
                flags.push(format!("model {model}"));
            }
            if let Some(variant) = read_name(row, "variant") {
                flags.push(format!("variant {variant}"));
            }
            let required = row.field("internal_flags").is_some_and(|f| f.flag_names().any(|(_, n)| blam_tags::option_display_name(n).trim().eq_ignore_ascii_case("model_index_required")));
            let model_required = required.then(|| model.map(|path| strip_extension(path, "model")));
            let combiner = (group == SOUND).then(|| reference_of(row, field, *b"scmb", "sound_combiner")).flatten();
            ReferenceRow { path: reference_of(row, field, group, extension), flags, model_required, combiner }
        })
        .collect()
}

/// Halo 4 / H2AMP: resolve each `sound` reference row that names a
/// `sound_combiner` to the object impulse's pick (H4 `0x14020D230`), the
/// row carrying [`COMBINER_CUE_PREFIX`] and the combiner. A combiner that
/// posts nothing, does not read, or whose entry 0 sound has `ignore node
/// transform` (the impulse would take the marker's node-local point as a
/// world point, `0x14020D140`, a place the preview cannot reproduce from a
/// marker it resolves in world space) stays unresolved, with a note on
/// `graph`. Other titles keep their `scmb` rows unresolved (Reach's kit has
/// the group; its path was not traced).
fn resolve_reference_combiners(tags: &Tags, graph: &str, rows: &mut [ReferenceRow], notes: &mut Vec<String>) -> Result<(), TagLoadError> {
    if !tags.rules().sound.combiners {
        return Ok(());
    }
    for (slot, row) in rows.iter_mut().enumerate() {
        let Some(combiner) = row.combiner.clone() else { continue };
        if row.path.is_some() {
            continue;
        }
        let what = format!("{graph}: sound references row {slot}: sound_combiner `{combiner}`");
        match read_sound_combiner(tags, &combiner) {
            Ok(read) => match combiner_impulse_pick(&read.entries) {
                CombinerPick::Post { .. } if read.first_ignores_node_transform => notes.push(format!(
                    "{what}: its entry 0 sound ignores the node transform, so the impulse takes the cue marker's node-local point as a world point (0x14020D140); the preview cannot place that, and its cues are left out"
                )),
                CombinerPick::Post { sound, .. } => {
                    row.path = Some(sound);
                    row.flags.push(format!("{COMBINER_CUE_PREFIX}{combiner}"));
                }
                CombinerPick::NoEntries => notes.push(format!("{what} has no entries; the object impulse (0x14020D230) posts nothing")),
                CombinerPick::FirstEntryNone => notes.push(format!("{what}: its first entry names no loaded sound; the object impulse (0x14020D230) posts nothing")),
            },
            Err(error) => notes.push(format!("{}; {what} posts nothing", missing_tag("sound_combiner", &combiner, error)?)),
        }
    }
    Ok(())
}

/// Give [`MODEL_NOT_LOADED`] to each row that requires its model when the
/// model is not a tag of the store (Halo 4 / H2AMP; the flag exists in no
/// other title's layout).
fn mark_unloaded_models(tags: &Tags, rows: &mut [ReferenceRow]) {
    for row in rows {
        let Some(model) = &row.model_required else { continue };
        let loaded = model.as_deref().is_some_and(|path| tags.exists((b"hlmt", path)));
        if !loaded && !row.flags.iter().any(|f| f == MODEL_NOT_LOADED) {
            row.flags.push(MODEL_NOT_LOADED.to_owned());
        }
    }
}

/// One sound or effect event row of an animation, its frame resolved and
/// its reference not yet: an index into the table that owns the row.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationEventRow {
    pub frame: i32,
    /// The reference slot (`-1`: none).
    pub reference: i32,
    pub marker: Option<String>,
}

/// An animation's foot key: its frame and `left foot` / `right foot`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootKey {
    pub frame: i32,
    pub foot: &'static str,
}

/// An imported animation event (`frms` `frame events/animation events`):
/// the anchor a sound or effect row can be relative to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImportedAnchor {
    pub frame: i32,
    pub frame_offset: i32,
    /// `left foot` / `right foot` for a foot key.
    pub foot: Option<&'static str>,
}

/// An imported sound or effect row (`frms` `frame events/sound events`).
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedEventRow {
    /// The anchor (`frame event`, an index into the animation's anchors;
    /// `-1`: none).
    pub frame_event: i32,
    /// The slot in the import's reference table.
    pub reference: i32,
    pub frame_offset: i32,
    pub marker: Option<String>,
}

/// An imported row's frame: `anchor.frame + anchor.frame_offset +
/// row.frame_offset` for a valid anchor, else the row's offset alone (Reach
/// MCC `reach_tag_test 0x140186BB0`, `native.md` §4). A negative anchor
/// other than `NONE` (−1) is never used as an index: it takes the offset
/// alone too, and [`invalid_negative_anchor`] says so for the diagnostic.
pub fn imported_event_frame(anchors: &[ImportedAnchor], row: &ImportedEventRow) -> i32 {
    match usize::try_from(row.frame_event).ok().and_then(|i| anchors.get(i)) {
        Some(anchor) => anchor.frame.saturating_add(anchor.frame_offset).saturating_add(row.frame_offset),
        None => row.frame_offset,
    }
}

/// Whether an imported row's `frame event` is negative and not `NONE`
/// (−1): an invalid value the game must diagnose rather than index
/// (`producers.md` "MCC import verified": "Invalid negative values other
/// than `NONE` should be diagnosed, not indexed").
pub fn invalid_negative_anchor(row: &ImportedEventRow) -> bool {
    row.frame_event < -1
}

/// Imported rows with their frames resolved, in storage order (duplicates
/// kept).
pub fn resolve_imported_rows(anchors: &[ImportedAnchor], rows: &[ImportedEventRow]) -> Vec<AnimationEventRow> {
    rows.iter().map(|row| AnimationEventRow { frame: imported_event_frame(anchors, row), reference: row.reference, marker: row.marker.clone() }).collect()
}

/// The foot keys among imported anchors, at `frame + frame_offset`.
pub fn imported_foot_keys(anchors: &[ImportedAnchor]) -> Vec<FootKey> {
    anchors.iter().filter_map(|a| a.foot.map(|foot| FootKey { frame: a.frame.saturating_add(a.frame_offset), foot })).collect()
}

/// An animation's event rows, from the graph or an import.
#[derive(Debug, Clone, Default, PartialEq)]
struct AnimationEvents {
    sounds: Vec<AnimationEventRow>,
    effects: Vec<AnimationEventRow>,
    feet: Vec<FootKey>,
}

/// The foot a frame event's `type` names, by option name (Halo 2 – ODST
/// store `left_foot`, Reach on `left foot{left_foot}`).
fn foot_of(event: &TagStruct<'_>) -> Option<&'static str> {
    let field = event.field("type")?;
    if field.enum_is("left_foot") || field.enum_is("left foot") {
        Some("left foot")
    } else if field.enum_is("right_foot") || field.enum_is("right foot") {
        Some("right foot")
    } else {
        None
    }
}

fn graph_event_rows(holder: &TagStruct<'_>, block: &str, reference: &str) -> Vec<AnimationEventRow> {
    holder
        .elements(block)
        .iter()
        .map(|row| AnimationEventRow { frame: read_i32(row, "frame").unwrap_or(0), reference: read_i32(row, reference).unwrap_or(-1), marker: read_name(row, "marker name") })
        .collect()
}

/// An animation's embedded rows: on the animation (Halo 2 – ODST) or its
/// first `shared animation data` element (Reach on).
fn graph_events(animation: &TagStruct<'_>) -> Option<AnimationEvents> {
    let holder = if animation.field("sound events").is_some() {
        *animation
    } else {
        animation.field("shared animation data").and_then(|f| f.as_block()).and_then(|b| b.element(0))?
    };
    let feet = holder.elements("frame events").iter().filter_map(|e| foot_of(e).map(|foot| FootKey { frame: read_i32(e, "frame").unwrap_or(0), foot })).collect();
    Some(AnimationEvents { sounds: graph_event_rows(&holder, "sound events", "sound"), effects: graph_event_rows(&holder, "effect events", "effect"), feet })
}

/// A named animation's [`AnimationClip`]: its `frame count` on the
/// animation (Halo CE – ODST) or its first `shared animation data` element
/// (Reach on), and its `loop frame index` (clamped below the count). `None`
/// when no positive frame count reads.
fn animation_clip(graph: &str, animation: u16, name: &str, element: &TagStruct<'_>) -> Option<AnimationClip> {
    let shared = element.field("shared animation data").and_then(|f| f.as_block()).and_then(|b| b.element(0));
    let frames = read_i32(element, "frame count").or_else(|| shared.as_ref().and_then(|s| read_i32(s, "frame count")))?;
    let frame_count = u16::try_from(frames).ok().filter(|&n| n > 0)?;
    let loop_frame = read_i32(element, "loop frame index").and_then(|f| u16::try_from(f).ok()).unwrap_or(0).min(frame_count - 1);
    Some(AnimationClip { graph: graph.to_owned(), animation, name: name.to_owned(), frame_count, loop_frame })
}

/// One `frms` `frame events` element.
#[derive(Debug, Clone, Default, PartialEq)]
struct ImportedAnimation {
    name: String,
    anchors: Vec<ImportedAnchor>,
    sounds: Vec<ImportedEventRow>,
    effects: Vec<ImportedEventRow>,
}

impl ImportedAnimation {
    fn events(&self) -> AnimationEvents {
        AnimationEvents { sounds: resolve_imported_rows(&self.anchors, &self.sounds), effects: resolve_imported_rows(&self.anchors, &self.effects), feet: imported_foot_keys(&self.anchors) }
    }
}

/// An imported animation's `sound events` / `effect events` rows.
fn imported_event_rows(animation: &TagStruct<'_>, block: &str, reference: &str) -> Vec<ImportedEventRow> {
    animation
        .elements(block)
        .iter()
        .map(|row| ImportedEventRow {
            frame_event: read_i32(row, "frame event").unwrap_or(-1),
            reference: read_i32(row, reference).unwrap_or(-1),
            frame_offset: read_i32(row, "frame offset").unwrap_or(0),
            marker: read_name(row, "marker name"),
        })
        .collect()
}

/// A `frame_event_list`: its reference tables and its animations.
#[derive(Debug, Clone, Default, PartialEq)]
struct ImportedEvents {
    sounds: Vec<ReferenceRow>,
    effects: Vec<ReferenceRow>,
    animations: Vec<ImportedAnimation>,
}

impl ImportedEvents {
    fn read(root: &TagStruct<'_>) -> Self {
        let animations = root
            .elements("frame events")
            .iter()
            .map(|e| ImportedAnimation {
                name: read_name(e, "animation name").unwrap_or_default(),
                anchors: e
                    .elements("animation events")
                    .iter()
                    .map(|a| ImportedAnchor { frame: read_i32(a, "frame").unwrap_or(0), frame_offset: read_i32(a, "frame offset").unwrap_or(0), foot: foot_of(a) })
                    .collect(),
                sounds: imported_event_rows(e, "sound events", "sound"),
                effects: imported_event_rows(e, "effect events", "effect"),
            })
            .collect();
        ImportedEvents {
            sounds: reference_rows(root, "sound references", "sound", SOUND, "sound"),
            effects: reference_rows(root, "effect references", "effect", EFFECT, "effect"),
            animations,
        }
    }

    /// The first imported animation named `name` (a later duplicate is
    /// reported, not used).
    fn find(&self, name: &str) -> Option<&ImportedAnimation> {
        if name.is_empty() {
            return None;
        }
        self.animations.iter().find(|a| a.name == name)
    }
}

/// What a graph's rows could not resolve, reported once per graph.
#[derive(Debug, Default)]
struct RowProblems {
    bad_frame: usize,
    bad_reference: usize,
    other_group: usize,
    /// Rows naming a `sound_combiner` left unresolved
    /// ([`resolve_reference_combiners`]).
    combiner: usize,
    /// Imported rows whose `frame event` is negative and not `NONE`
    /// ([`invalid_negative_anchor`]): played at their offset alone.
    bad_anchor: usize,
}

impl RowProblems {
    fn report(&self, graph: &str, notes: &mut Vec<String>) {
        if self.bad_frame > 0 {
            notes.push(format!("{graph}: {} event rows have a frame outside 0..=65535 and were left out", self.bad_frame));
        }
        if self.bad_reference > 0 {
            notes.push(format!("{graph}: {} event rows name no valid reference slot and were left out", self.bad_reference));
        }
        if self.bad_anchor > 0 {
            notes.push(format!("{graph}: {} imported event rows name a negative frame event other than NONE; it is not used as an index (the row plays at its own offset)", self.bad_anchor));
        }
        if self.other_group > 0 {
            notes.push(format!("{graph}: {} event rows reference an empty slot or a tag this reader does not play", self.other_group));
        }
        if self.combiner > 0 {
            notes.push(format!(
                "{graph}: {} event rows name a sound_combiner left unresolved (Halo 4 / H2AMP: see the row notes; the cue callback 0x140E3B3A0 resolves one only through the object impulse 0x14020D230. Other titles: their path was not traced)",
                self.combiner
            ));
        }
    }
}

/// One animation's identity, for the cues it emits.
struct ClipKey<'s> {
    graph: &'s str,
    animation: u16,
    name: &'s str,
    source: &'static str,
}

/// Resolve `rows` against `table` into cues.
fn emit_rows(key: &ClipKey<'_>, rows: &[AnimationEventRow], table: &[ReferenceRow], problems: &mut RowProblems, out: &mut Vec<AnimationSoundCue>) {
    for (ordinal, row) in rows.iter().enumerate() {
        let Ok(ordinal) = u16::try_from(ordinal) else { break };
        let Ok(frame) = u16::try_from(row.frame) else {
            problems.bad_frame += 1;
            continue;
        };
        let Some(reference) = usize::try_from(row.reference).ok().and_then(|i| table.get(i)) else {
            problems.bad_reference += 1;
            continue;
        };
        let Some(path) = &reference.path else {
            if reference.combiner.is_some() {
                problems.combiner += 1;
            } else {
                problems.other_group += 1;
            }
            continue;
        };
        out.push(AnimationSoundCue {
            graph: key.graph.to_owned(),
            animation: key.animation,
            animation_name: key.name.to_owned(),
            frame,
            sound: path.clone(),
            marker: row.marker.clone(),
            ordinal,
            source: key.source,
            flags: reference.flags.clone(),
            footstep: false,
        });
    }
}

fn emit_feet(key: &ClipKey<'_>, feet: &[FootKey], problems: &mut RowProblems, out: &mut Vec<AnimationSoundCue>) {
    for (ordinal, foot) in feet.iter().enumerate() {
        let Ok(ordinal) = u16::try_from(ordinal) else { break };
        let Ok(frame) = u16::try_from(foot.frame) else {
            problems.bad_frame += 1;
            continue;
        };
        out.push(AnimationSoundCue {
            graph: key.graph.to_owned(),
            animation: key.animation,
            animation_name: key.name.to_owned(),
            frame,
            sound: String::new(),
            marker: None,
            ordinal,
            source: key.source,
            flags: vec![foot.foot.to_owned()],
            footstep: true,
        });
    }
}

/// The `parent animation graph` a graph names.
fn parent_graph(root: &TagStruct<'_>) -> Option<String> {
    reference_of(&root.holder_of("parent animation graph")?, "parent animation graph", *b"jmad", "model_animation_graph")
}

impl RuntimeTag for AnimationSounds {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let own = cx.own_skim()?;
        let path = cx.key().name.as_str();
        let mut out = AnimationSounds::default();
        if cx.game() == Some(GameId::HaloCe) {
            read_halo1_animation_sounds(path, &own.root(), &mut out);
            return Ok(out);
        }
        // A clip name a nearer graph holds shadows the same name above it.
        let mut shadowed: HashSet<String> = HashSet::new();
        for (path, graph) in graph_chain(cx, path, own, &mut out.notes)? {
            let names = read_graph_cues(cx, &path, &graph.root(), &shadowed, &mut out)?;
            shadowed.extend(names);
        }
        Ok(out)
    }

    fn heap_bytes(&self) -> usize {
        let cues = |cues: &Vec<AnimationSoundCue>| cues.capacity() * size_of::<AnimationSoundCue>() + cues.iter().map(|cue| cue.graph.capacity() + cue.animation_name.capacity() + cue.sound.capacity()).sum::<usize>();
        cues(&self.cues) + cues(&self.effect_cues) + self.clips.capacity() * size_of::<AnimationClip>() + self.clips.iter().map(|clip| clip.graph.capacity() + clip.name.capacity()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The graph `own` at `path` and the graphs it inherits from, nearest first,
/// with their names. A parent that does not read ends the chain.
fn graph_chain(tags: &Tags, path: &str, own: TagSkim, notes: &mut Vec<String>) -> Result<Vec<(String, TagSkim)>, TagLoadError> {
    let mut seen: HashSet<TagName> = HashSet::from([TagName::new(path)]);
    let mut next = parent_graph(&own.root());
    let mut chain = vec![(path.to_owned(), own)];
    while let Some(parent) = next.take() {
        let name = TagName::new(&parent);
        if !seen.insert(name.clone()) {
            notes.push(format!("{parent}: the parent animation graph chain loops; stopped there"));
            break;
        }
        if chain.len() >= MAX_GRAPH_CHAIN {
            notes.push(format!("{parent}: more than {MAX_GRAPH_CHAIN} graphs in the parent chain; stopped there"));
            break;
        }
        match tags.skim((b"jmad", parent.as_str())) {
            Ok(graph) => {
                next = parent_graph(&graph.root());
                chain.push((name.as_str().to_owned(), graph));
            }
            Err(error) => notes.push(missing_tag("model_animation_graph", &parent, error)?),
        }
    }
    Ok(chain)
}

/// One graph's cues for the clips `shadowed` does not hide; returns the
/// clip names it holds.
///
/// A graph keeps its tables at the root (Halo CE), under `resources` (Halo 2)
/// or under `definitions` (Halo 3 on).
fn read_graph_cues(tags: &Tags, path: &str, root: &TagStruct<'_>, shadowed: &HashSet<String>, out: &mut AnimationSounds) -> Result<Vec<String>, TagLoadError> {
    let Some(animations) = root.holder_of("animations").map(|h| h.elements("animations")) else {
        out.notes.push(format!("{path}: no animations block"));
        return Ok(Vec::new());
    };
    let tables = root.holder_of("sound references");
    let mut sound_table = tables.map(|t| reference_rows(&t, "sound references", "sound", SOUND, "sound")).unwrap_or_default();
    let mut effect_table = tables.map(|t| reference_rows(&t, "effect references", "effect", EFFECT, "effect")).unwrap_or_default();

    // Reach on: the imported list replaces the tables and the matching
    // animations' rows (`native.md` §4).
    let import_ref = root.holder_of("imported events").and_then(|h| reference_of(&h, "imported events", *b"frms", "frame_event_list"));
    let import = match import_ref {
        Some(frms) => match tags.skim((b"frms", frms.as_str())) {
            Ok(tag) => Some(ImportedEvents::read(&tag.root())),
            Err(error) => {
                out.notes.push(format!("{}; {path} keeps its own event rows", missing_tag("frame_event_list", &frms, error)?));
                None
            }
        },
        None => None,
    };
    if let Some(import) = &import {
        sound_table.clone_from(&import.sounds);
        effect_table.clone_from(&import.effects);
        let mut names: HashSet<&str> = HashSet::new();
        let duplicates = import.animations.iter().filter(|a| !a.name.is_empty() && !names.insert(a.name.as_str())).count();
        if duplicates > 0 {
            out.notes.push(format!("{path}: the imported events name {duplicates} animations twice; the first of each is used"));
        }
    }

    mark_unloaded_models(tags, &mut sound_table);
    mark_unloaded_models(tags, &mut effect_table);
    resolve_reference_combiners(tags, path, &mut sound_table, &mut out.notes)?;
    let mut problems = RowProblems::default();
    let mut legacy_under_import = 0usize;
    let mut names = Vec::new();
    for (index, animation) in animations.iter().enumerate() {
        let Ok(index) = u16::try_from(index) else { break };
        let name = read_name(animation, "name").unwrap_or_default();
        if !name.is_empty() {
            if shadowed.contains(&name) {
                continue;
            }
            names.push(name.clone());
        }
        let imported = import.as_ref().and_then(|i| i.find(&name));
        let (events, source) = match imported {
            Some(imported) => {
                problems.bad_anchor += imported.sounds.iter().chain(&imported.effects).filter(|row| invalid_negative_anchor(row)).count();
                (imported.events(), "imported")
            }
            None => {
                let events = graph_events(animation).unwrap_or_default();
                if import.is_some() && !(events.sounds.is_empty() && events.effects.is_empty()) {
                    legacy_under_import += 1;
                }
                (events, "graph")
            }
        };
        if !name.is_empty() {
            out.clips.extend(animation_clip(path, index, &name, animation));
        }
        let key = ClipKey { graph: path, animation: index, name: &name, source };
        emit_rows(&key, &events.sounds, &sound_table, &mut problems, &mut out.cues);
        emit_feet(&key, &events.feet, &mut problems, &mut out.cues);
        emit_rows(&key, &events.effects, &effect_table, &mut problems, &mut out.effect_cues);
    }
    if legacy_under_import > 0 {
        out.notes.push(format!(
            "{path}: {legacy_under_import} animations have no imported entry; their own rows index the imported reference tables, as the traced import leaves them (native.md §4)"
        ));
    }
    problems.report(path, &mut out.notes);
    Ok(names)
}

/// Halo CE: `model_animations`' `sound references`, each animation's
/// `sound` at `sound frame index`, and its two foot frame bytes (both zero:
/// none; equal: the left one, `footfalls.md`).
fn read_halo1_animation_sounds(path: &str, root: &TagStruct<'_>, out: &mut AnimationSounds) {
    let table = reference_rows(root, "sound references", "sound", SOUND, "sound");
    let mut problems = RowProblems::default();
    for (index, animation) in root.elements("animations").iter().enumerate() {
        let Ok(index) = u16::try_from(index) else { break };
        let name = read_name(animation, "name").unwrap_or_default();
        if !name.is_empty() {
            out.clips.extend(animation_clip(path, index, &name, animation));
        }
        let key = ClipKey { graph: path, animation: index, name: &name, source: "graph" };
        let reference = read_i32(animation, "sound").unwrap_or(-1);
        if reference >= 0 {
            let row = AnimationEventRow { frame: read_i32(animation, "sound frame index").unwrap_or(0), reference, marker: None };
            emit_rows(&key, std::slice::from_ref(&row), &table, &mut problems, &mut out.cues);
        }
        // The foot indices are bytes (`char_integer` in the definition).
        let byte = |field: &str| animation.read_int_any(field).map(|v| (v & 0xff) as i32).unwrap_or(0);
        emit_feet(&key, &halo1_foot_keys(byte("left foot frame index"), byte("right foot frame index")), &mut problems, &mut out.cues);
    }
    problems.report(path, &mut out.notes);
}

/// Halo CE's foot keys from the two bytes: both zero disables the pair,
/// equal frames give the left foot only (`footfalls.md`, CE `8C4D70`).
pub fn halo1_foot_keys(left: i32, right: i32) -> Vec<FootKey> {
    if left == 0 && right == 0 {
        return Vec::new();
    }
    if left == right {
        return vec![FootKey { frame: left, foot: "left foot" }];
    }
    vec![FootKey { frame: left, foot: "left foot" }, FootKey { frame: right, foot: "right foot" }]
}

/// Which of `cues` an animation crosses advancing from `from_frame` to
/// `to_frame` (unwrapped, `to ≥ from`) in a clip of `frame_count` frames
/// that loops to `loop_frame`: each occurrence as (index into `cues`,
/// unwrapped frame), ordered by frame, storage order kept on ties (identical
/// rows both fire, `authored-timing.md`).
///
/// Halo 2 on test the half-open interval `[from, to)` (Reach / H4
/// `check_animation_frame_range_for_events`). Halo CE checks the discrete
/// frame before advancing (Sapien `0x58d000`): a cue at frame `f` fires on
/// the step whose `floor(from)` is `f`, so the interval is taken as
/// `[floor(from), floor(to))` (`animation-sync.md`).
pub fn cue_occurrences(cues: &[&AnimationSoundCue], from_frame: f32, to_frame: f32, frame_count: f32, loop_frame: f32, game: GameId) -> Vec<(usize, f32)> {
    let (from, to) = if game == GameId::HaloCe { (from_frame.floor(), to_frame.floor()) } else { (from_frame, to_frame) };
    let mut out = Vec::new();
    for (index, cue) in cues.iter().enumerate() {
        out.extend(cue_crossings(f32::from(cue.frame), from, to, frame_count, loop_frame).into_iter().map(|at| (index, at)));
    }
    // Stable: equal frames keep the cues' storage order.
    out.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

// ---- footsteps ----

/// A `globals` `materials` row, for the sweeteners a footstep takes from it.
/// Its footstep table is [`SoundTables::materials`]'s.
#[derive(Debug, Clone, PartialEq)]
struct GlobalMaterial {
    name: String,
    parent: Option<String>,
    /// Its `sweeteners`: `sound sweetener (small|medium|large)` and
    /// `effect sweetener (small|medium|large)` (Halo 2 on), by size.
    sound_sweeteners: [Option<String>; 3],
    effect_sweeteners: [Option<String>; 3],
    /// Its `sweetener inheritance flags` `sound_small|medium|large` and
    /// `effect_small|medium|large`, by size: a set flag keeps the parent's
    /// sweetener of that kind and size from being inherited
    /// ([`material_sweetener`]). The `globals` load step walks from the root
    /// materials down (Halo 2 `halo2_tag_test` `0x4BFB00`, 14 slots, flags
    /// `+296`; Halo 3 MCC `tool` `0x1407FC700`, 17 slots, flags `+0x150`;
    /// ODST `0x1403D5790`; Reach 360 `0x830B9DB8`; Halo 4 360 `0x82E93A70`;
    /// H2AMP `0x14010B840`, flags `+392`). Before that it copies a
    /// material's own sweeteners into its empty melee slots, which no
    /// footstep reads.
    sound_sweeteners_not_inherited: [bool; 3],
    effect_sweeteners_not_inherited: [bool; 3],
}

/// The globals' `materials`, in tag order. Asked for on the `globals` tag.
#[derive(Debug, Default, PartialEq)]
struct GlobalMaterials(Vec<GlobalMaterial>);

impl RuntimeTag for GlobalMaterials {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        const SIZES: [&str; 3] = ["small", "medium", "large"];
        let globals = cx.own()?;
        let read = |material: &TagStruct<'_>| {
            let sweeteners = material.field("sweeteners").and_then(|f| f.as_struct());
            let sweetener = |kind: &str, size: &str| -> Option<String> {
                let tag = sweeteners.as_ref()?.reference(&format!("{kind} sweetener ({size})"))?;
                Some(match tag.group.to_be_bytes() {
                    SOUND => strip_extension(tag.name, "sound"),
                    EFFECT => strip_extension(tag.name, "effect"),
                    _ => tag.name.to_owned(),
                })
            };
            let not_inherited = |kind: &str, size: &str| sweeteners.as_ref().is_some_and(|s| flag_set(s, "sweetener inheritance flags", &format!("{kind}_{size}")));
            Some(GlobalMaterial {
                name: read_name(material, "name")?,
                parent: read_name(material, "parent name"),
                sound_sweeteners: SIZES.map(|size| sweetener("sound", size)),
                effect_sweeteners: SIZES.map(|size| sweetener("effect", size)),
                sound_sweeteners_not_inherited: SIZES.map(|size| not_inherited("sound", size)),
                effect_sweeteners_not_inherited: SIZES.map(|size| not_inherited("effect", size)),
            })
        };
        Ok(GlobalMaterials(globals.root().elements("materials").iter().filter_map(read).collect()))
    }

    fn heap_bytes(&self) -> usize {
        self.0.capacity() * size_of::<GlobalMaterial>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// What a footstep lookup found (`footfalls.md` #10). A missing row or an
/// empty primary is the game's normal silent outcome; an unread tag is a
/// fault; an effect-typed primary plays through the effect path rather
/// than as a sound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FootstepOutcome {
    /// The row's primary is a sound (tag path, no extension).
    Sound(String),
    /// The row's primary is an effect (H2 onward `tag (effect or sound)`):
    /// the game runs the effect, which makes the sound.
    Effect(String),
    /// No row answers the material (nor, H2 onward, any parent), the action
    /// has no `effects` element, or the material is not a material type
    /// (Halo CE): normal silence.
    NoRow,
    /// The matched row names nothing: normal silence, and no search
    /// elsewhere (`footfalls.md` #9).
    EmptyPrimary,
    /// A tag on the way did not read (the material effects, the globals) or
    /// none was named: the path that is missing.
    MissingTag(String),
}

impl FootstepOutcome {
    /// The sound to play, when the outcome is one.
    pub fn sound(&self) -> Option<&str> {
        match self {
            FootstepOutcome::Sound(s) => Some(s),
            _ => None,
        }
    }

    /// Why nothing plays, when nothing does: the normal silent outcomes
    /// are `NoTrigger` (the game's own silence, not a fault), an unread
    /// tag `MissingTag`. A sound or an effect plays: `None`.
    pub fn silence(&self) -> Option<SilenceReason> {
        match self {
            FootstepOutcome::Sound(_) | FootstepOutcome::Effect(_) => None,
            FootstepOutcome::NoRow | FootstepOutcome::EmptyPrimary => Some(SilenceReason::NoTrigger),
            FootstepOutcome::MissingTag(_) => Some(SilenceReason::MissingTag),
        }
    }

    /// A one-line explanation for the inspector.
    pub fn label(&self) -> String {
        match self {
            FootstepOutcome::Sound(s) => format!("sound {s}"),
            FootstepOutcome::Effect(e) => format!("effect {e}"),
            FootstepOutcome::NoRow => "no footstep row for this material".to_owned(),
            FootstepOutcome::EmptyPrimary => "the footstep row names nothing".to_owned(),
            FootstepOutcome::MissingTag(t) => format!("{t} did not read"),
        }
    }
}

/// The material-effect action a foot contact requests (`footfalls.md`
/// "Gait"; the `effects` block's element index): 0 walk, 1 run, 6 sprint.
///
/// - **Halo CE** has no speed rule here: its gait byte picks walk or run
///   (`ce_run`), and `speed`/`sprinting` are ignored.
/// - **Halo 2 on**: speed 1.5 walks and 1.501 runs (the native compares
///   speed² with 2.25). With the sprint input at run speed, H2 and ODST on
///   request action 6; Halo 3's tested path stays on run. Sprint was
///   measured only at speed 2. Below run speed Halo 2 walks whatever the
///   sprint input **\[traced: `halo2_tag_test` `0x8B0B60`: `speed² <= 2.25`
///   selects action 0; the biped's sprint bit (`+912 & 0x10`) picks 6
///   over 1 only above it\]**. Halo 3 and ODST the same **\[traced: Halo 3
///   MCC `0x18037F74C` picks walk or run by speed² ≤ 2.25 and has no
///   sprint branch; ODST `0x140B071C0` walks at speed² ≤ 2.25 and only
///   above it asks `0x140ADEF90` (sprint) for 6\]**. H2AMP the same
///   **\[traced: `halo2a_tag_test` foot key handler `0x140F0E3C0` (contact
///   `0x140F0F1F0`) walks at speed² ≤ 2.25 and only above it asks
///   `0x140E81370` (the unit's player's sprint state, `0x1401C33F0`) for
///   6\]**. Reach and Halo 4 the same **\[traced: Reach 360
///   `biped_handle_footfall_events` `0x82C0D0A8` (MCC `0x140DC6F20`) and
///   Halo 4 MCC `0x140F0F4C0`: the unit's translational velocity squared
///   ≤ 2.25 is action 0, and only above it does the sprint test
///   (`unit_is_sprinting`; Reach MCC `0x140D79750`, Halo 4 `0x140E82260`)
///   turn 1 into 6; the foot events 4 and 5 pass that action to
///   `biped_make_footstep`\]**.
///
/// A missing action row is silent ([`FootstepOutcome::NoRow`]); the game
/// does not fall back to walk.
pub fn footstep_action(game: GameId, speed: f32, sprinting: bool, ce_run: bool) -> usize {
    const WALK: usize = 0;
    const RUN: usize = 1;
    const SPRINT: usize = 6;
    if game == GameId::HaloCe {
        return if ce_run { RUN } else { WALK };
    }
    if !(speed.is_finite() && speed * speed > 2.25) {
        return WALK;
    }
    if sprinting && game != GameId::Halo3 { SPRINT } else { RUN }
}

/// Halo CE's footstep: the biped's `footsteps` table, its `materials` row
/// by material type.
fn halo1_footstep_outcome(tags: &Tags, material_effects: Option<&TagReference>, material: &str, action: usize, tables: &SoundTables) -> FootstepOutcome {
    let Some(foot) = material_effects else { return FootstepOutcome::MissingTag("the biped's footsteps".to_owned()) };
    let Some(index) = tables.materials.iter().position(|m| m.name.eq_ignore_ascii_case(material)) else { return FootstepOutcome::NoRow };
    let Ok(tag) = tags.tag(foot) else { return FootstepOutcome::MissingTag(foot.path.clone()) };
    let effects = tag.root().elements("effects");
    let Some(row) = effects.get(action).and_then(|effect| effect.elements("materials").into_iter().nth(index)) else { return FootstepOutcome::NoRow };
    primary_outcome(&row, "sound")
}

/// The first row of `rows` that one of `names` names, the names nearest
/// first.
fn named_row<'r, 'a>(rows: &'r [TagStruct<'a>], names: &[&str]) -> Option<&'r TagStruct<'a>> {
    names.iter().find_map(|name| rows.iter().find(|row| row.string_id("material name").eq_ignore_ascii_case(name)))
}

/// A matched footstep row's primary reference, typed.
fn primary_outcome(row: &TagStruct<'_>, field: &str) -> FootstepOutcome {
    row.reference(field).map_or(FootstepOutcome::EmptyPrimary, |tag| primary_kind(tag.group.to_be_bytes(), tag.name))
}

/// A non-empty primary by its group: a sound plays, an effect runs, and
/// anything else (no group this lookup can play) is the empty primary's
/// silence.
fn primary_kind(group: [u8; 4], path: &str) -> FootstepOutcome {
    match group {
        SOUND => FootstepOutcome::Sound(strip_extension(path, "sound")),
        EFFECT => FootstepOutcome::Effect(strip_extension(path, "effect")),
        _ => FootstepOutcome::EmptyPrimary,
    }
}

/// One slot a footstep submits (footfalls.md; `halo4_tag_test` selector
/// `0x14050D920`, submission `0x14050E340`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FootstepPart {
    /// Its slot within its block's three: 0 the row's primary `tag (effect
    /// or sound)`, 1 the global material's sweetener, 2 the row's
    /// `secondary tag (effect or sound)` (Halo 4 / H2AMP: the movement
    /// foley that fires with the foot contact as a second message).
    pub slot: u8,
    /// From the `effects` block: an effect the game creates (the effect
    /// path runs it and it makes its sounds); else a sound from the
    /// `sounds` block, posted directly.
    pub effect: bool,
    /// The tag path, no extension.
    pub tag: String,
}

/// Every slot a foot contact submits for `material` and `action` (0 walk, 1
/// run, ...: the `effects` block's element order), and the typed outcome of
/// the sound block's primary (for diagnostics).
///
/// **The table.** `material_effects` is the walker's own: the object's
/// `material effects`, Halo CE's biped `footsteps`. Halo 2 searches it alone,
/// and without one makes no footstep **\[traced: a foot contact
/// (`halo2_tag_test` `0x8B0B60` → `0x8B22F0`) runs only for a biped whose
/// `material effects` is set, and goes through `0x61E280`, which hands
/// `0x61DA20` the object material `NONE` (`word_E82AB4` = `0xFFFF`), so
/// the object-material fallback after an explicit miss (`0x61D7D0`,
/// h2-world.md "Surface and object lookup") finds no material
/// (`0x5E87D0` answers `NONE` with none) and no row\]**. The later titles
/// search the explicit table alone too; without one, the global material's
/// ([`SoundTables::materials`]).
///
/// **The row.** Halo CE indexes the `materials` rows by material type and has
/// one slot, the row's sound. Halo 2 on find the row named `material`, then
/// each `parent name` above it (`footfalls.md`'s parent walk); a matched row
/// with an empty primary is silent, not a reason to look further
/// (`footfalls.md` #9). The action fallbacks (`13 → 14`, `20 → 19 → 16 →
/// 15`, `17 → 15`) are contact-only and not applied.
///
/// **The slots, Halo 2 on** (footfalls.md; H4 `0x14050D920` / `0x14050E340`;
/// H2 to H2AMP share the layout): the `effects[action]` row of the material
/// effects holds a `sounds` and an `effects` block; the row of each that
/// matches gives three sound slots (primary, sweetener, secondary) and three
/// effect slots likewise. The sweetener slot is filled only when the
/// row's `sweetener mode` is `sweetener enabled` and the object has a
/// sweetener size: the global material's `sound sweetener` / `effect
/// sweetener` of that size, after the `globals` load step's inheritance
/// ([`SoundRules::sweetener_inheritance`]). Each slot is submitted on its
/// own: a `NONE` slot is skipped and the others still play (no early exit).
/// A sound slot that names an effect or a looping sound is not played by the
/// sound post (H4 hands it over as a tag index unrerouted; whether the post
/// rejects it was not confirmed): it is left out here. An effect slot naming
/// a non-effect is left out likewise.
///
/// `sweetener`: the object's `sweetener size`. `Default` is medium where the
/// object load step makes it so ([`SoundRules::default_sweetener_medium`]),
/// else no sweetener.
pub fn footstep_parts(tags: &Tags, material_effects: Option<&TagReference>, material: &str, action: usize, tables: &SoundTables, sweetener: Sweetener) -> (Vec<FootstepPart>, FootstepOutcome) {
    let game = tables.classes.game;
    if game == GameId::HaloCe {
        let outcome = halo1_footstep_outcome(tags, material_effects, material, action, tables);
        let parts = outcome.sound().map(|s| vec![FootstepPart { slot: 0, effect: false, tag: s.to_owned() }]).unwrap_or_default();
        return (parts, outcome);
    }
    let materials = tags.runtime::<GlobalMaterials>(("globals", "globals\\globals"), &()).unwrap_or_default();
    let of_material = || tables.materials.iter().find(|m| m.name.eq_ignore_ascii_case(material)).and_then(|m| m.effects.as_ref());
    let table = material_effects.or_else(|| if game == GameId::Halo2 { None } else { of_material() });
    let Some(table) = table else {
        let outcome = if materials.0.is_empty() { FootstepOutcome::MissingTag("globals\\globals".to_owned()) } else { FootstepOutcome::NoRow };
        return (Vec::new(), outcome);
    };
    let Ok(tag) = tags.tag(table) else { return (Vec::new(), FootstepOutcome::MissingTag(table.path.clone())) };
    let effects = tag.root().elements("effects");
    let Some(row) = effects.get(action) else { return (Vec::new(), FootstepOutcome::NoRow) };

    let rules = SoundRules::of(game);
    let size = match sweetener {
        Sweetener::Small => Some(0),
        Sweetener::Medium => Some(1),
        Sweetener::Large => Some(2),
        Sweetener::Default => rules.default_sweetener_medium.then_some(1),
    };
    // The material, then its parents.
    let chain = material_chain(&materials.0, material);
    let names: Vec<&str> = if chain.is_empty() { vec![material] } else { chain.iter().map(|m| m.name.as_str()).collect() };
    let mut outcome = FootstepOutcome::NoRow;
    let mut parts = Vec::new();
    for (block, effect) in [("sounds", false), ("effects", true)] {
        let rows = row.elements(block);
        let Some(matched) = named_row(&rows, &names) else { continue };
        if !effect {
            outcome = primary_outcome(matched, "tag (effect or sound)");
        }
        let (group, extension) = if effect { (EFFECT, "effect") } else { (SOUND, "sound") };
        let sweetener = if sweetener_enabled(matched) { size.and_then(|size| material_sweetener(&chain, effect, size, rules.sweetener_inheritance)) } else { None };
        let slots = [
            (0u8, reference_of(matched, "tag (effect or sound)", group, extension)),
            (1, sweetener),
            (2, reference_of(matched, "secondary tag (effect or sound)", group, extension)),
        ];
        parts.extend(slots.into_iter().filter_map(|(slot, tag)| Some(FootstepPart { slot, effect, tag: tag? })));
    }
    (parts, outcome)
}

/// A row's `sweetener mode` is `sweetener enabled` (by option name).
fn sweetener_enabled(row: &TagStruct<'_>) -> bool {
    row.field("sweetener mode").is_some_and(|f| f.enum_is("sweetener enabled"))
}

/// The sweetener of kind `effect` (else sound) and size `size` that the
/// first material of `chain` (`material` and its parents, nearest first)
/// ends up with.
///
/// With `flags` (Halo 2 to Halo 4, H2AMP): `recursive_material_inherit` runs
/// from the root materials down, and a child takes its parent's sweetener
/// of a slot only when its own slot is empty (`inherit_tag_reference`
/// `0x82E93EF8` copies only into an empty reference) and its `sweetener
/// inheritance flags` bit for that slot is clear (Halo 4 360 `0x82E93A70`,
/// the loop over the 17 slots: `if (!flags.test(k))
/// inherit_tag_reference(parent[k], child[k])`). So the walk takes the
/// nearest material that names one and stops at the first material whose
/// flag for the slot is set (the tag's explanation: "If you leave the
/// sweetener blank and set the flag than no effect\sound will play"). The
/// footstep reads the surface material's slot after that
/// (`material_effect_find_effects` 360 `0x829D37D8`: slot `size` for
/// sounds, `8 + size` for effects) [traced].
///
/// Without `flags`: the first material of the chain that names one.
fn material_sweetener(chain: &[&GlobalMaterial], effect: bool, size: usize, flags: bool) -> Option<String> {
    for m in chain {
        let own = if effect { m.effect_sweeteners.get(size) } else { m.sound_sweeteners.get(size) };
        if let Some(Some(tag)) = own {
            return Some(tag.clone());
        }
        let blocked = if effect { m.effect_sweeteners_not_inherited.get(size) } else { m.sound_sweeteners_not_inherited.get(size) };
        if flags && blocked.copied().unwrap_or(false) {
            return None;
        }
    }
    None
}

/// `material` and its parents among `materials` (guarded against a loop).
fn material_chain<'m>(materials: &'m [GlobalMaterial], material: &str) -> Vec<&'m GlobalMaterial> {
    let mut chain: Vec<&GlobalMaterial> = Vec::new();
    let mut next = Some(material.to_owned());
    while let Some(name) = next.take() {
        if chain.len() >= 32 || chain.iter().any(|m| m.name.eq_ignore_ascii_case(&name)) {
            break;
        }
        let Some(row) = materials.iter().find(|m| m.name.eq_ignore_ascii_case(&name)) else { break };
        chain.push(row);
        next.clone_from(&row.parent);
    }
    chain
}

// ---- effects ----

/// One sound an effect can make: an event's sound part (`snd!`) or a looping
/// sound (`lsnd`) it holds while alive.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectSound {
    /// The effect that holds the part (a nested effect's own).
    pub effect: TagReference,
    /// The event's number in the tag, as
    /// [`StepEventKind::EffectStarted`](crate::game::world_clock::StepEventKind::EffectStarted)
    /// names it; for a loop slot the event it is bound to (`bind scale to
    /// event`), `u16::MAX` when unbound.
    pub event: u16,
    /// The part's number in the event's `parts`; for a loop slot its
    /// ordinal.
    pub part: u16,
    pub sound: TagReference,
    /// `sound_looping` held for the effect's life (a loop slot), rather than
    /// a one-shot `sound`.
    pub looping: bool,
    /// The marker or location it plays at.
    pub location: Option<Arc<str>>,
    /// Seconds after the event starts (for a nested effect's sound, plus the
    /// delays of the events above it that create the child).
    pub delay_s: (f32, f32),
    /// The effects above this one, root first; empty for the root effect's
    /// own sounds. A nested row plays only when the simulation creates that
    /// child.
    pub via: Arc<[TagReference]>,
    /// A one-shot part dispatched detached, in world space: it plays where
    /// its location was when it fired and stays there while the owner moves.
    /// The definition's `EffectPart::detached`: `never attached to object`,
    /// and from Halo 3 on `offset origin away from geometry (lights)`.
    ///
    /// - Halo 4: the effect part loop `0x14037BCC0` passes
    ///   `event_generate_part` (`0x14037A7B0`) a "detached" argument that is
    ///   the part's `never attached to object` (`0x14037C27F`) and is set
    ///   after the lights offset (`0x14037C308`); with it, or with no
    ///   object, the `snd!` part takes the world post (`0x14037BC04`), else
    ///   the object's emitter or the object impulse (`0x14037BB3E` to
    ///   `0x14037BBFD`). H2AMP `0x140377950` has the same branch
    ///   (`0x140378CCF` to `0x140378D9D`; h2amp-emp.md #3: the world path
    ///   `0x14020D460` instead of the attached `0x140208ED0`, and flipping
    ///   only that bit reversed the routing).
    /// - Reach: `event_generate_parts` (360 `0x82EB4108`; MCC
    ///   `0x140375B30`) and `event_generate_part` (360 `0x82EB4FB8`; MCC
    ///   `0x140374BC0`), which sends the part to
    ///   `unattached_impulse_sound_new` (`0x1401FAD40`), else to
    ///   `object_impulse_sound_new` (`0x1401F5BC0`).
    /// - Halo 3 and ODST: Halo 3 360 `0x829F4460` to `0x829F4E18`, MCC
    ///   `0x180153E34` to `0x180154288`; ODST `0x140499AF0` to
    ///   `0x140498D90` (`0x1404BB8F0` unattached, else `0x1404B7840`).
    pub world_space: bool,
    /// Whether the part's `A scales values` and `B scales values` take
    /// `type-specific scale`: a one-shot part's request scale is then the
    /// effect's A and/or B input (Ares `effects.cpp` `effect_update`, the
    /// `type_scale` handed to `event_generate_part` and on to
    /// `object_impulse_sound_new` / `unattached_impulse_sound_new`; a device
    /// edge's effect takes the position as A and the power as B,
    /// device-edges.md "H4 and H2AMP"). Loop slots never read it.
    pub type_scales: [bool; 2],
}

/// The most effects on one chain from the root.
const EFFECT_MAX_DEPTH: usize = 8;
/// The most nested effects one walk enters.
const EFFECT_MAX_EXPANSIONS: usize = 256;

/// What one effect holds by itself.
#[derive(Debug, Clone, Default, PartialEq)]
struct OwnSounds {
    /// With no effects above them.
    sounds: Vec<EffectSound>,
    nested: Vec<NestedEffect>,
    notes: Vec<String>,
}

/// An effect that a part of another one names.
#[derive(Debug, Clone, PartialEq)]
struct NestedEffect {
    event: u16,
    part: u16,
    effect: TagReference,
    /// The creating event's delay.
    delay_s: (f32, f32),
}

/// `tag` without the extension some old tags write behind the name.
fn bare_reference(tag: &TagReference, extension: &str) -> TagReference {
    TagReference { group: tag.group, path: strip_extension(&tag.path, extension) }
}

/// The sound parts, loop slots and nested effects of `definition`. A part
/// `disabled for debugging`, or in an event that is, has no row: the game's
/// load step deletes them (Halo 3 / ODST MCC tool.exe `effect_validate_events`
/// `0x140A82D60`, `effect_validate_event_parts` `0x140A82B20`; Reach's
/// scrubber `scrub_event_parts` `0x830824A0`; the flag exists from Halo 3
/// on): ODST `lightning_bolts_constant` parts 1 and 2, H4
/// `storm_hologram_spawn` parts 1 and 4 make no sound. Every other condition
/// is the running effect's to judge.
fn own_sounds(effect: &TagReference, definition: &EffectDefinition) -> OwnSounds {
    let mut own = OwnSounds::default();
    for (event_index, event) in (0u16..).zip(&definition.events) {
        let event_delay = (event.delay[0], event.delay[1]);
        for part in event.parts.iter().filter(|part| !part.conditions.never) {
            let tag = match &part.kind {
                EffectPartKind::Sound(tag) => tag,
                EffectPartKind::Effect(tag) => {
                    own.nested.push(NestedEffect { event: event_index, part: part.index, effect: bare_reference(tag, "effect"), delay_s: event_delay });
                    continue;
                }
                EffectPartKind::Particles(_)
                | EffectPartKind::Trail(_)
                | EffectPartKind::Volume(_)
                | EffectPartKind::Tracer(_)
                | EffectPartKind::Light(_)
                | EffectPartKind::CheapLight(_)
                | EffectPartKind::Flare(_)
                | EffectPartKind::CheapEmitter(_)
                | EffectPartKind::Ripple(_)
                | EffectPartKind::ScreenEffect(_)
                | EffectPartKind::Liquid(_)
                | EffectPartKind::CeSystem(_)
                | EffectPartKind::Shield(_)
                | EffectPartKind::Camo(_)
                | EffectPartKind::Decal(_)
                | EffectPartKind::Projectile(_)
                | EffectPartKind::Object(_)
                | EffectPartKind::Other(_) => continue,
            };
            let looping = tag.group == Some(u32::from_be_bytes(SOUND_LOOPING));
            let sound = bare_reference(tag, if looping { "sound_looping" } else { "sound" });
            let place = definition.locations.get(usize::from(part.location));
            let slot = part.loop_slot();
            if let Some(slot) = slot
                && place.is_none()
            {
                // Location NONE fails the source resolution: no loop plays
                // (effect-producers.md #9).
                let detail = format!("loop slot {slot} ({}) has no valid location; the game fails its source resolution and plays no loop (effect-producers.md)", sound.path);
                own.notes.push(labeled_note(SilenceReason::MissingMarker, &detail));
                continue;
            }
            own.sounds.push(EffectSound {
                effect: effect.clone(),
                event: if slot.is_some() && !part.bind_scale_to_event { u16::MAX } else { event_index },
                part: slot.unwrap_or(part.index),
                sound,
                looping,
                location: place.filter(|place| !place.marker.is_empty()).map(|place| Arc::<str>::from(place.marker.as_str())),
                delay_s: if slot.is_some() { (0.0, 0.0) } else { event_delay },
                via: Arc::default(),
                world_space: !looping && part.detached,
                type_scales: part.type_specific.map(|scaled| !looping && scaled),
            });
        }
    }
    own
}

/// `root`'s sounds and those of the effects its parts name, depth first in
/// authored order. An effect already on its own chain is a cycle and is not
/// entered; a chain is at most `max_depth` effects long; at most
/// `max_expansions` nested effects are entered in all. The same effect named
/// by two parts is entered twice (two parts create two instances). Each guard
/// that stops the walk leaves a note.
fn walk_effects(root: &TagReference, own: &mut dyn FnMut(&TagReference) -> OwnSounds, max_depth: usize, max_expansions: usize) -> (Vec<EffectSound>, Vec<String>) {
    /// An effect to enter, the effects above it, and the delay its creating
    /// events add.
    struct Entered {
        effect: TagReference,
        via: Arc<[TagReference]>,
        delay_s: (f32, f32),
    }
    let mut sounds = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut expansions = 0usize;
    let mut stack = vec![Entered { effect: root.clone(), via: Arc::default(), delay_s: (0.0, 0.0) }];
    while let Some(Entered { effect, via, delay_s: above }) = stack.pop() {
        let held = own(&effect);
        notes.extend(held.notes);
        let later = |delay: (f32, f32)| (delay.0 + above.0, delay.1 + above.1);
        sounds.extend(held.sounds.into_iter().map(|sound| EffectSound { delay_s: later(sound.delay_s), via: Arc::clone(&via), ..sound }));
        let chain: Arc<[TagReference]> = via.iter().chain([&effect]).cloned().collect();
        let mut children = Vec::new();
        for nested in held.nested {
            let named = format!("effect {}: event {} part {} names {}", effect.path, nested.event, nested.part, nested.effect.path);
            if chain.iter().any(|above| same_path(&above.path, &nested.effect.path)) {
                notes.push(format!("{named}, already above it; the cycle is not followed"));
            } else if chain.len() >= max_depth {
                notes.push(format!("{named} past the nesting limit of {max_depth}; not followed"));
            } else if expansions >= max_expansions {
                notes.push(format!("effect {}: more than {max_expansions} nested effects; the rest are not followed", root.path));
            } else {
                expansions += 1;
                children.push(Entered { effect: nested.effect, via: Arc::clone(&chain), delay_s: later(nested.delay_s) });
            }
        }
        // Reversed onto the stack so the first child is entered first.
        stack.extend(children.into_iter().rev());
    }
    let mut seen = HashSet::new();
    notes.retain(|n| seen.insert(n.clone()));
    (sounds, notes)
}

/// Every sound an effect can make: the rows of its sound parts and loop
/// slots, also of the effects its parts name. A part that never runs has no
/// row; which of the others run (first person, violence, medium) is judged
/// while the effect plays. The notes say what did not read or was not
/// followed.
///
/// The effect datum's runtime bit `0x80000` (Ares `effects.h`
/// `_effect_do_not_make_sounds_bit`, tested in the sound part arm,
/// `effects.cpp:6470` / loops `:3566`; H4 `0x14037bb33`) blocks these
/// sounds. It is not a tag flag: it is set at creation from the caller's
/// `overload_behavior_flags` bit 0 (`effects.cpp:1326`), and the only
/// caller passing it is `damage_spawn_effect_from_marker_name` (H3
/// `0x180815860`, `damage.cpp:4698`), for a damage-section transition's
/// `transition effect (generic)` with the model's `skip sounds on generic
/// effect`. The preview simulates no damage, so no effect it runs has the
/// bit, and nothing here reads it.
pub fn effect_sounds(effect: &TagReference, tags: &Tags) -> (Arc<[EffectSound]>, Vec<String>) {
    let mut own = |effect: &TagReference| match tags.runtime::<EffectDefinition>(effect, &()) {
        Ok(definition) => own_sounds(effect, &definition),
        Err(error) => OwnSounds { notes: vec![labeled_note(SilenceReason::MissingTag, &format!("effect {}: {error}", effect.path))], ..OwnSounds::default() },
    };
    let root = bare_reference(effect, "effect");
    let (sounds, mut notes) = walk_effects(&root, &mut own, EFFECT_MAX_DEPTH, EFFECT_MAX_EXPANSIONS);
    if !tags.rules().effects.parts_play_effects && sounds.iter().any(|s| !s.via.is_empty()) {
        notes.push(format!("effect {}: nested effect parts are listed for preparation only; the game's part switch does not create the child (effect-producers.md)", root.path));
    }
    (sounds.into(), notes)
}

// ---- devices ----

/// A device's transition sounds (machines, controls, terminals). Each of
/// the `device` struct's seven references names a sound or an effect: the
/// sounds fill the fields, the effects go to `effects` under the field's
/// name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeviceSounds {
    /// `opened`: the device reached open.
    pub open: Option<String>,
    /// `closed`: the device reached closed.
    pub close: Option<String>,
    /// `open (up)`: the device starts opening.
    pub opening: Option<String>,
    /// `close (down)`: the device starts closing.
    pub closing: Option<String>,
    /// `depowered`.
    pub deactivated: Option<String>,
    /// `repowered`.
    pub activated: Option<String>,
    /// Effects the device names for the same edges (played through the
    /// effect producer).
    pub effects: Vec<(String, String)>,
    /// `delay effect`: the cue fired on the first waiting tick before
    /// motion (`device-edges.md`).
    pub delay: Option<String>,
    /// `delay time` in seconds: how long the device waits at rest before it
    /// moves. The game counts elapsed ticks × tick length and waits while
    /// that is strictly below the delay, firing `delay` only on the first
    /// waiting tick; 0 never enters the wait (`device-edges.md`, ODST
    /// `0x140394970`; a50 `small door` 0.5 s → 15 ticks). `None` when the
    /// tag does not read.
    pub delay_s: Option<f32>,
    /// `position transition time` in seconds (the powered one): how fast
    /// the device moves ([`device_motion_rates`]). `None` when the tag does
    /// not read.
    pub transition_s: Option<f32>,
    /// `position acceleration time` in seconds (the powered one): how fast
    /// the device gets up to speed ([`device_motion_rates`]). `None` when
    /// the tag does not read.
    pub acceleration_s: Option<f32>,
    /// The control's and terminal's own sounds, by edge (`on`, `off`,
    /// `deny`, `hold start`, `action denied`, `activation`, …).
    pub other: Vec<(String, String)>,
    /// What the reader left out and why (a `sound_combiner` where the game
    /// does not resolve one).
    pub notes: Vec<String>,
}

/// The note for a device reference naming a `sound_combiner`. Halo 4
/// (traced): a control's `action denied sound` is posted by the interaction
/// handler (`0x1401C6C60`, interaction 2, control `+720`) through
/// `0x14020CF80` on the denied player's unit: on its emitter when it has
/// one (the emitter post reads a combiner as a sound; no rule to play),
/// nothing when it has none; only an object of `NONE` reaches the object
/// impulse. The device sound helper (`0x140F2BE40`: `hold start`, the
/// machine and control edges) posts `effe` and `snd!` only, anything else
/// reaching `halt()`. H2AMP (re-traced, `halo2a_tag_test`): the
/// interaction handler `0x1401C1EC0`, case 2, posts the control's `+720`
/// (`action denied sound`) through `0x140208C10(player's unit, sound,
/// NONE, (0, 0, 0), (1, 0, 0), 1.0, 0)`, the unit being the interacting
/// player's (`players[a1] +44`); `0x140208C10` posts message `0x27` on the
/// object's emitter (`+604`) when it has one, nothing when it has none,
/// and calls the impulse `0x140208ED0` only for object `NONE`: H4's
/// `0x14020CF80`. The device sound helper `0x140F2B350` is H4's
/// `0x140F2BE40` line for line (`effe` → the effect, `snd!` → the impulse
/// `0x140208ED0` with marker `NONE`, point `(0, 0, 0)`; else `halt()`).
/// The notes name the H4 addresses.
fn device_combiner_note(device: &str, field: &str, combiner: &str) -> String {
    if field == "action denied sound" {
        format!(
            "{device}: `{field}` is sound_combiner `{combiner}`: the game posts it on the denied player's unit through 0x14020CF80 (0x1401C6C60), whose emitter post reads a combiner as a sound and does not resolve it; not played (the preview also has no control interaction)"
        )
    } else {
        format!("{device}: `{field}` is sound_combiner `{combiner}`: the device sound helper (0x140F2BE40) posts only sounds and effects; not played")
    }
}

/// The `device` struct's references: field, edge name.
const DEVICE_EDGES: [(&str, &str); 7] = [
    ("open (up)", "opening"),
    ("close (down)", "closing"),
    ("opened", "open"),
    ("closed", "close"),
    ("depowered", "deactivated"),
    ("repowered", "activated"),
    ("delay effect", "delay"),
];

/// A control's and a terminal's references: field, edge name.
const DEVICE_OTHER_EDGES: [(&str, &str); 10] = [
    ("on", "on"),
    ("off", "off"),
    ("deny", "deny"),
    ("hold start", "hold start"),
    ("action denied sound", "action denied"),
    ("activation sound", "activation"),
    ("deactivation sound", "deactivation"),
    ("translation sound", "translation"),
    ("untranslation sound", "untranslation"),
    ("error_sound", "error"),
];

impl DeviceSounds {
    /// What the machine, control or terminal at `root` names; `device` is
    /// its path, for the notes. An object of another kind names nothing.
    pub(crate) fn read(root: &TagStruct<'_>, device: &str) -> DeviceSounds {
        let mut out = DeviceSounds::default();
        if let Some(motion) = root.holder_of("delay time") {
            let seconds = |field: &str| motion.read_real(field).map(|s| if s.is_finite() { s.max(0.0) } else { 0.0 });
            out.delay_s = seconds("delay time");
            out.transition_s = seconds("position transition time");
            out.acceleration_s = seconds("position acceleration time");
        }
        if let Some(edges) = root.holder_of("open (up)") {
            for (field, edge) in DEVICE_EDGES {
                let Some(tag) = edges.reference(field) else { continue };
                match tag.group.to_be_bytes() {
                    SOUND => {
                        let sound = Some(strip_extension(tag.name, "sound"));
                        match edge {
                            "opening" => out.opening = sound,
                            "closing" => out.closing = sound,
                            "open" => out.open = sound,
                            "close" => out.close = sound,
                            "deactivated" => out.deactivated = sound,
                            "activated" => out.activated = sound,
                            _ => out.delay = sound,
                        }
                    }
                    EFFECT => out.effects.push((edge.to_owned(), strip_extension(tag.name, "effect"))),
                    _ => {}
                }
            }
        }
        for (field, edge) in DEVICE_OTHER_EDGES {
            let Some(tag) = root.holder_of(field).and_then(|holder| holder.reference(field)) else { continue };
            match &tag.group.to_be_bytes() {
                &SOUND => out.other.push((edge.to_owned(), strip_extension(tag.name, "sound"))),
                &EFFECT => out.effects.push((edge.to_owned(), strip_extension(tag.name, "effect"))),
                b"scmb" => out.notes.push(device_combiner_note(device, field, &strip_extension(tag.name, "sound_combiner"))),
                _ => {}
            }
        }
        out
    }
}

// ---- device motion ----

/// A device's position rates as its update uses them: the largest speed,
/// the largest change of speed, and the update's time step, all in the
/// title's units ([`device_motion_rates`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceMotionRates {
    /// Position per time unit (the full travel is 1).
    pub velocity_max: f32,
    /// Velocity change per time unit.
    pub acceleration_max: f32,
    /// One update's time step in those units.
    pub dt: f32,
}

/// A device's authored `position transition time` and `position
/// acceleration time` (seconds) as the title converts them, at `tick_rate`
/// updates a second.
///
/// - Halo CE: per-tick rates, `1 / (t × 30)` for each time and 0 for a time
///   of 0 (Sapien's postprocess `0x5a57a1`–`0x5a58b9`: the five rates
///   divide 1.0 by the time × 30.0; a50 `small door`, 1 s / 1 s → 1/30 and
///   1/30, device-edges.md), integrated with a step of one tick (the
///   update `0x63c7cc` calls the step `0x4e2e30` with no time step; the
///   Xbox 360 build's `device_update` passes the same two rates). The
///   constant is 30, the game's tick rate; `tick_rate` stands in for it.
/// - Halo 2 on: per-second rates, `1 / max(t, 1/30)` (0 for a time of 0) and
///   `1 / max(a, 1/900)` (a time of 0 included), integrated with the tick
///   length (ODST tag test `0x140b488e0`, device-edges.md; H3
///   `device_update` → `0x1800a2fc0` with `game_tick_length`, Ares
///   `devices.cpp:332–362`). Halo 2 and Reach are traced the same:
///   - Halo 2 tag test: the device postprocess at `0x8e0c58` replaces
///     `power acceleration time`, `position acceleration time` and
///     `depowered position acceleration time` with `1 / max(a, 1/900)`
///     unconditionally, and `power transition time`, `position transition
///     time` and `depowered position transition time` with
///     `1 / max(t, 1/30)` only when non-zero (a zero stays 0).
///     `device_update` (`0x8aa4f0`) blends the powered and depowered rates
///     by power and calls `accelerate_to_position` (`0x41b550`,
///     `real_math.cpp:3128`, asserting `dt>0`) with `dt` from
///     `0x4ceef0`, `game_time_globals` tick length.
///   - Reach tag test: the postprocess `0x140d915c0` does the same six
///     conversions (accelerations `1 / max(a, 1/900)`, non-zero transitions
///     `1 / max(t, 1/30)`). The position update (`0x140e0c790`) blends
///     them by power and calls `accelerate_to_position` (`0x140094fe0`)
///     with `dt` from `0x1400bd2a0`, the `game_time_globals` tick length
///     (the same value divides the position change into the velocity).
///     Its powered maximum velocity is read from the device instance, which
///     is set from the converted `position transition time`
///     (device-edges.md, "H2 and Reach").
///
/// Full power: the powered times only (the depowered ones blend in by
/// power, Ares `devices.cpp:332–337`, which the preview does not model).
pub fn device_motion_rates(game: GameId, transition_s: f32, acceleration_s: f32, tick_rate: f32) -> DeviceMotionRates {
    let tick_rate = if tick_rate.is_finite() && tick_rate > 0.0 { tick_rate } else { 30.0 };
    let clean = |t: f32| if t.is_finite() { t.max(0.0) } else { 0.0 };
    let (t, a) = (clean(transition_s), clean(acceleration_s));
    if game == GameId::HaloCe {
        let per_tick = |t: f32| if t == 0.0 { 0.0 } else { 1.0 / (t * tick_rate) };
        DeviceMotionRates { velocity_max: per_tick(t), acceleration_max: per_tick(a), dt: 1.0 }
    } else {
        DeviceMotionRates {
            velocity_max: if t == 0.0 { 0.0 } else { 1.0 / t.max(1.0 / 30.0) },
            acceleration_max: 1.0 / a.max(1.0 / 900.0),
            dt: 1.0 / tick_rate,
        }
    }
}

/// One device update's motion toward `desired`, the engine's
/// `accelerate_to_position` (H3 `0x1800a2fc0`, Ares `real_math.cpp:3150`;
/// CE `0x4e2e30` is the same with `dt` 1): when the remaining distance less
/// this update's travel at the current speed is within one update's largest
/// step (`min(dt × v_max, dt² × a_max)`) it arrives — the position snaps to
/// the target within `[lower, upper]`, the velocity becomes 0 and it
/// returns true. Otherwise the speed heads for `√(2 a_max |d|)` (capped at
/// `v_max`, signed toward the target), its change limited to `a_max`, and
/// the position moves by `(a/2 · dt + v) · dt`, wrapped when `circular`,
/// then clamped. Done in `f32`, as the game does.
#[allow(clippy::too_many_arguments)]
pub fn accelerate_to_position(position: &mut f32, velocity: &mut f32, desired: f32, dt: f32, acceleration_max: f32, velocity_max: f32, lower: f32, upper: f32, circular: bool) -> bool {
    let mut delta = desired - *position;
    if circular {
        let half = (upper - lower) * 0.5;
        if delta > half {
            delta -= half + half;
        } else if -half > delta {
            delta += half + half;
        }
    }
    if (delta - *velocity * dt).abs() <= (dt * velocity_max).min(dt * dt * acceleration_max) {
        *velocity = 0.0;
        *position = if lower <= desired { upper.min(desired) } else { lower };
        return true;
    }
    let mut target = velocity_max;
    let x = delta.abs() * (acceleration_max + acceleration_max);
    if x < velocity_max * velocity_max {
        target = x.sqrt();
    }
    if delta < 0.0 {
        target = -target;
    }
    let mut acceleration = (target - *velocity) / dt;
    if acceleration.abs() > acceleration_max {
        acceleration = if acceleration < 0.0 { -acceleration_max } else { acceleration_max };
    }
    *velocity += acceleration * dt;
    let mut next = *position + (acceleration * 0.5 * dt + *velocity) * dt;
    if circular {
        if lower > next {
            next += upper - lower;
        } else if next > upper {
            next -= upper - lower;
        }
    }
    *position = if lower <= next { upper.min(next) } else { lower };
    false
}

/// The most updates [`device_position_after`] and [`device_arrival_ticks`]
/// run before calling a device stuck (a rate of 0 never arrives: Ares
/// `devices.cpp:339` lets a device move only when both rates are positive).
const DEVICE_MOTION_TICK_LIMIT: u32 = 1_000_000;

/// Where a device that starts at rest at 0 heading for 1 stands after
/// `ticks` updates of its motion (the first is the update that starts it
/// moving, where the game fires `open (up)`), and whether it has arrived
/// (`Some(n)`: on the `n`th update, where the game fires `opened`). Full
/// power; [`device_motion_rates`] and [`accelerate_to_position`]. Closing
/// from 1 to 0 is the mirror image.
///
/// a50's `small door` (Halo CE, 1 s / 1 s at 30 Hz): 0.05 after the first
/// update, arriving on the 29th — 28 ticks after motion starts (ticks 16
/// and 44 of the native run, device-edges.md).
pub fn device_position_after(ticks: u32, game: GameId, transition_s: f32, acceleration_s: f32, tick_rate: f32) -> (f32, Option<u32>) {
    let rates = device_motion_rates(game, transition_s, acceleration_s, tick_rate);
    if !(rates.velocity_max > 0.0 && rates.acceleration_max > 0.0) {
        // It never moves (Ares `devices.cpp:339`).
        return (0.0, None);
    }
    let (mut position, mut velocity) = (0.0f32, 0.0f32);
    for update in 1..=ticks.min(DEVICE_MOTION_TICK_LIMIT) {
        if accelerate_to_position(&mut position, &mut velocity, 1.0, rates.dt, rates.acceleration_max, rates.velocity_max, 0.0, 1.0, false) {
            return (position, Some(update));
        }
    }
    (position, None)
}

/// How many ticks after a device starts moving it arrives: the arrival
/// update less the starting one ([`device_position_after`]); `None` when it
/// never arrives (a rate of 0). a50's `small door`: 28.
pub fn device_arrival_ticks(game: GameId, transition_s: f32, acceleration_s: f32, tick_rate: f32) -> Option<u32> {
    device_position_after(DEVICE_MOTION_TICK_LIMIT, game, transition_s, acceleration_s, tick_rate).1.map(|update| update - 1)
}

/// What an impulse needs.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpulseRequest {
    pub sound: Arc<SoundDefinition>,
    pub at: TickTime,
    /// Requested pitch cents (0: natural) and scale (`None`: no scale).
    pub pitch_cents: f32,
    pub scale: Option<f32>,
    /// Extra gain dB (a detail's gain, an effect part's).
    pub gain_db: f32,
}

/// Choose an impulse's permutation and build its one piece. `Err` says why
/// it is silent. The history and random belong to the owning scope.
///
/// Halo 2 on, the sound-level skip is tested first, once per request
/// ([`sound_skipped`]; Ares `sound_manager.cpp:2985`): a skipped request is
/// `NoTrigger` and chooses nothing; each permutation's own skip is the
/// selector's (classic.md §2: definition-level suppression is distinct from
/// candidate skip). Halo CE keeps its sound skip added to the candidates'
/// (its request-level test was not traced).
pub fn impulse_piece(request: &ImpulseRequest, game: GameId, history: &mut PermutationHistory, random: &mut SoundRandom, tables: &SoundTables) -> Result<Piece, SilenceReason> {
    impulse_piece_promoted(request, game, history, random, None, tables).map(|(piece, _)| piece)
}

/// [`impulse_piece`] with Reach's promotion (`reach_tag_test`
/// `0x1400CB8D0`: after the admission gate, `0x1400CAA40` picks the
/// request's rule, research wave 9 g4:151): `promotion` is the
/// definition's state and the sound manager clock (ms). The chosen rule
/// fixes the pitch range (`0x140263E90`) and is returned as the
/// candidate's signed promotion index (`−1`: none, as `0x140270D00`
/// initialises sound `+216`). A suppressed request is `GameLimit`
/// (`promotion_suppressed`) and draws no permutation. Other titles, or a
/// sound without rules, ignore `promotion`.
pub fn impulse_piece_promoted(
    request: &ImpulseRequest,
    game: GameId,
    history: &mut PermutationHistory,
    random: &mut SoundRandom,
    promotion: Option<(&mut PromotionState, i64)>,
    tables: &SoundTables,
) -> Result<(Piece, i8), SilenceReason> {
    if game != GameId::HaloCe && sound_skipped(&request.sound, request.scale, random) {
        return Err(SilenceReason::NoTrigger);
    }
    let mut selection = impulse_selection(request, game);
    let mut rule_index = -1i8;
    let rules = &request.sound.promotion_rules;
    if game == GameId::HaloReach
        && !rules.is_empty()
        && let Some((state, now_ms)) = promotion
    {
        match state.select(rules, now_ms) {
            PromotionChoice::Promoted(j) => {
                rule_index = i8::try_from(j).unwrap_or(i8::MAX);
                selection.pitch_range = Some(rules.get(j).and_then(|rule| rule.pitch_range).unwrap_or(0));
            }
            PromotionChoice::Suppressed(_) => return Err(SilenceReason::GameLimit),
        }
    }
    let chosen = choose_permutation(&request.sound, &selection, history, random, tables)?;
    let mut piece = chosen.piece(0, PieceKind::Impulse);
    piece.gain_db += request.gain_db;
    Ok((piece, rule_index))
}

/// What an impulse asks the selector for: the requested pitch, Reach's
/// in-order flag, and (Halo CE only) the sound's skip added to each
/// candidate's.
fn impulse_selection(request: &ImpulseRequest, game: GameId) -> SelectionRequest {
    let skip_modifier = if game == GameId::HaloCe { sound_skip_fraction(&request.sound, request.scale) } else { 0.0 };
    SelectionRequest {
        game,
        pitch_cents: request.pitch_cents,
        skip_modifier,
        in_order: request.sound.flags.play_permutations_in_order,
        invert_skip: false,
        stage: DrawStage::Impulse,
        pitch_range: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::{definitions_root, documents, kit, kit_root, tags_under};
    use blam_tags::{TagFieldData, TagFile, TagReferenceData};
    use std::collections::HashMap;

    fn cue(frame: u16, ordinal: u16) -> AnimationSoundCue {
        AnimationSoundCue {
            graph: "g".to_owned(),
            animation: 0,
            animation_name: "a".to_owned(),
            frame,
            sound: "s".to_owned(),
            marker: None,
            ordinal,
            source: "graph",
            flags: Vec::new(),
            footstep: false,
        }
    }

    #[test]
    fn later_games_take_the_half_open_interval() {
        let c = cue(3, 0);
        let cues = [&c];
        assert!(cue_occurrences(&cues, 2.0, 3.0, 10.0, 0.0, GameId::Halo3).is_empty());
        assert_eq!(cue_occurrences(&cues, 3.0, 4.0, 10.0, 0.0, GameId::Halo3), vec![(0, 3.0)]);
        // A step standing still crosses nothing.
        assert!(cue_occurrences(&cues, 3.0, 3.0, 10.0, 0.0, GameId::HaloReach).is_empty());
        // Splitting the travel keeps the collection.
        let whole = cue_occurrences(&cues, 0.0, 10.0, 10.0, 0.0, GameId::Halo2);
        let mut parts = cue_occurrences(&cues, 0.0, 2.5, 10.0, 0.0, GameId::Halo2);
        parts.extend(cue_occurrences(&cues, 2.5, 10.0, 10.0, 0.0, GameId::Halo2));
        assert_eq!(whole, parts);
    }

    /// readiness-h3-odst.md "Cue clock", animation-sync.md "Preview timing
    /// contract" #3: a six-frame clip looping `[2, 6)` at 30 frames/s and
    /// 48 kHz (1,600 samples a frame) puts its frame-2 cue at samples 3,200
    /// (first pass) and 9,600 (second), under one regular update or
    /// irregular ones (a zero step, an exact wrap, an update across the
    /// loop); duplicate rows fire in row order at the same samples.
    #[test]
    fn h3_six_frame_cue_lands_at_its_sample_targets() {
        const SAMPLES_PER_FRAME: f32 = 48_000.0 / 30.0;
        let (a, b) = (cue(2, 0), cue(2, 1));
        let samples = |occurrences: &[(usize, f32)]| occurrences.iter().map(|&(row, travel)| (row, (travel * SAMPLES_PER_FRAME).round() as u32)).collect::<Vec<_>>();
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let one = [&a];
            assert_eq!(samples(&cue_occurrences(&one, 0.0, 7.0, 6.0, 2.0, game)), vec![(0, 3_200), (0, 9_600)], "{game:?}: one update");
            let mut split = Vec::new();
            for (from, to) in [(0.0, 1.25), (1.25, 1.25), (1.25, 5.9), (5.9, 6.0), (6.0, 6.5), (6.5, 7.0)] {
                split.extend(cue_occurrences(&one, from, to, 6.0, 2.0, game));
            }
            assert_eq!(samples(&split), vec![(0, 3_200), (0, 9_600)], "{game:?}: irregular updates");
            let both = [&a, &b];
            assert_eq!(samples(&cue_occurrences(&both, 0.0, 7.0, 6.0, 2.0, game)), vec![(0, 3_200), (1, 3_200), (0, 9_600), (1, 9_600)], "{game:?}: duplicate rows");
        }
    }

    #[test]
    fn a_wrap_crosses_the_cue_once_a_lap_and_keeps_identical_rows() {
        // 20 frames looping to 12; two identical rows at 15 and one at 1.
        let (a, b, c) = (cue(15, 0), cue(15, 1), cue(1, 2));
        let cues = [&a, &b, &c];
        let got = cue_occurrences(&cues, 0.0, 40.0, 20.0, 12.0, GameId::HaloReach);
        assert_eq!(got, vec![(2, 1.0), (0, 15.0), (1, 15.0), (0, 23.0), (1, 23.0), (0, 31.0), (1, 31.0), (0, 39.0), (1, 39.0)]);
    }

    #[test]
    fn halo1_checks_the_discrete_frame_before_advancing() {
        // Six frames looping to 2, a cue on frame 2: ticks 2, 6 and 10
        // (`animation-sync.md`).
        let c = cue(2, 0);
        let cues = [&c];
        let fired: Vec<u32> = (0u32..12).filter(|&t| !cue_occurrences(&cues, t as f32, (t + 1) as f32, 6.0, 2.0, GameId::HaloCe).is_empty()).collect();
        assert_eq!(fired, vec![2, 6, 10]);
        // A step from 2.5: CE fires frame 2 (floor of the start), the
        // half-open rule does not.
        assert_eq!(cue_occurrences(&cues, 2.5, 3.5, 6.0, 2.0, GameId::HaloCe), vec![(0, 2.0)]);
        assert!(cue_occurrences(&cues, 2.5, 3.5, 6.0, 2.0, GameId::Halo2).is_empty());
    }

    #[test]
    fn imported_frames_add_a_valid_anchor_and_ignore_an_invalid_one() {
        let anchors = [ImportedAnchor { frame: 10, frame_offset: 3, foot: None }, ImportedAnchor { frame: 4, frame_offset: 0, foot: Some("left foot") }];
        let row = |frame_event: i32, frame_offset: i32| ImportedEventRow { frame_event, reference: 0, frame_offset, marker: None };
        assert_eq!(imported_event_frame(&anchors, &row(0, 5)), 18);
        assert_eq!(imported_event_frame(&anchors, &row(1, -1)), 3);
        // `NONE` and out of range: the offset alone.
        assert_eq!(imported_event_frame(&anchors, &row(-1, 7)), 7);
        assert_eq!(imported_event_frame(&anchors, &row(9, 7)), 7);
        // Identical rows stay two rows, in storage order.
        let rows = [row(0, 0), row(0, 0)];
        let resolved = resolve_imported_rows(&anchors, &rows);
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0], resolved[1]);
        assert_eq!(imported_foot_keys(&anchors), vec![FootKey { frame: 4, foot: "left foot" }]);
    }

    #[test]
    fn invalid_negative_anchors_are_diagnosed_not_indexed() {
        let anchors = [ImportedAnchor { frame: 10, frame_offset: 3, foot: None }];
        let row = |frame_event: i32| ImportedEventRow { frame_event, reference: 0, frame_offset: 7, marker: None };
        // −1 is NONE: valid, no diagnostic.
        assert!(!invalid_negative_anchor(&row(-1)));
        assert!(!invalid_negative_anchor(&row(0)));
        // −2 and below: diagnosed, and never indexed (offset alone).
        assert!(invalid_negative_anchor(&row(-2)));
        assert!(invalid_negative_anchor(&row(i32::MIN)));
        assert_eq!(imported_event_frame(&anchors, &row(-2)), 7);
        let mut notes = Vec::new();
        RowProblems { bad_anchor: 2, ..RowProblems::default() }.report("g", &mut notes);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("negative frame event"), "{notes:?}");
    }

    #[test]
    fn halo1_foot_bytes_follow_the_engine_rule() {
        assert!(halo1_foot_keys(0, 0).is_empty());
        assert_eq!(halo1_foot_keys(5, 5), vec![FootKey { frame: 5, foot: "left foot" }]);
        assert_eq!(halo1_foot_keys(1, 18).len(), 2);
    }

    fn reference(group: [u8; 4], path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(group)), path: path.to_owned() }
    }

    fn sound(effect: &str, delay: f32) -> EffectSound {
        EffectSound {
            effect: reference(EFFECT, effect),
            event: 0,
            part: 0,
            sound: reference(SOUND, effect),
            looping: false,
            location: None,
            delay_s: (delay, delay),
            via: Arc::default(),
            world_space: false,
            type_scales: [false; 2],
        }
    }

    fn nested(effect: &str, delay: f32) -> NestedEffect {
        NestedEffect { event: 0, part: 1, effect: reference(EFFECT, effect), delay_s: (delay, delay) }
    }

    /// An effect with one sound of its own that names `nested`.
    fn effect(name: &str, delay: f32, nested: Vec<NestedEffect>) -> OwnSounds {
        OwnSounds { sounds: vec![sound(name, delay)], nested, notes: Vec::new() }
    }

    fn walk(effects: &HashMap<&str, OwnSounds>, root: &str, depth: usize, cap: usize) -> (Vec<EffectSound>, Vec<String>) {
        let mut own = |effect: &TagReference| effects.get(effect.path.as_str()).cloned().unwrap_or_default();
        walk_effects(&reference(EFFECT, root), &mut own, depth, cap)
    }

    #[test]
    fn nested_effects_follow_with_their_chain_and_delay() {
        let effects = HashMap::from([("a", effect("a", 0.0, vec![nested("b", 0.5), nested("b", 1.0)])), ("b", effect("b", 0.25, Vec::new()))]);
        let (sounds, notes) = walk(&effects, "a", EFFECT_MAX_DEPTH, EFFECT_MAX_EXPANSIONS);
        assert!(notes.is_empty(), "{notes:?}");
        // The effect named by two parts is two instances.
        assert_eq!(sounds.len(), 3);
        assert_eq!(&*sounds[1].via, [reference(EFFECT, "a")]);
        assert_eq!(sounds[1].delay_s, (0.75, 0.75));
        assert_eq!(sounds[2].delay_s, (1.25, 1.25));
    }

    #[test]
    fn cycles_depth_and_count_are_guarded() {
        // A self-link and a two-step cycle.
        let effects = HashMap::from([("a", effect("a", 0.0, vec![nested("a", 0.0), nested("b", 0.0)])), ("b", effect("b", 0.0, vec![nested("A", 0.0)]))]);
        let (sounds, notes) = walk(&effects, "a", EFFECT_MAX_DEPTH, EFFECT_MAX_EXPANSIONS);
        assert_eq!(sounds.len(), 2);
        assert_eq!(notes.len(), 2, "{notes:?}");

        // A long chain, c0 → c1 → …, stops at the depth limit.
        let names: Vec<String> = (0..20).map(|i| format!("c{i}")).collect();
        let chain: HashMap<&str, OwnSounds> = names.windows(2).map(|pair| (pair[0].as_str(), effect(&pair[0], 0.0, vec![nested(&pair[1], 0.0)]))).collect();
        let (sounds, notes) = walk(&chain, "c0", 4, EFFECT_MAX_EXPANSIONS);
        assert_eq!(sounds.len(), 4);
        assert_eq!(notes.len(), 1);

        // A wide fan-out stops at the count, with one note.
        let leaves = OwnSounds { nested: (0..10).map(|_| nested("leaf", 0.0)).collect(), ..OwnSounds::default() };
        let wide = HashMap::from([("root", leaves), ("leaf", effect("leaf", 0.0, Vec::new()))]);
        let (sounds, notes) = walk(&wide, "root", EFFECT_MAX_DEPTH, 3);
        assert_eq!(sounds.len(), 3);
        assert_eq!(notes.len(), 1);
    }

    fn add(tag: &mut TagFile, block: &str) {
        tag.root_mut().field_path_mut(block).expect(block).as_block_mut().expect(block).add_element();
    }

    fn set(tag: &mut TagFile, field: &str, value: TagFieldData) {
        tag.root_mut().field_path_mut(field).expect(field).set(value).expect(field);
    }

    /// Halo 3: a part `disabled for debugging` has no row, one `never
    /// attached to object` plays in the world, and the loop slot that no
    /// event binds is held for the effect's life.
    #[test]
    fn sound_parts_and_the_loop_slot_are_an_effects_rows() {
        let new = |group: &str| TagFile::new(definitions_root().join(GameId::Halo3.as_str()).join(format!("{group}.json"))).expect("the definition");
        let names = |group: [u8; 4], path: &str| TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) });
        let mut tag = new("effect");
        add(&mut tag, "locations");
        add(&mut tag, "events");
        for part in 0..2 {
            add(&mut tag, "events[0]/parts");
            set(&mut tag, &format!("events[0]/parts[{part}]/type"), names(SOUND, "sound\\once"));
            set(&mut tag, &format!("events[0]/parts[{part}]/location"), TagFieldData::ShortBlockIndex(0));
        }
        set(&mut tag, "events[0]/parts[0]/flags", TagFieldData::WordFlags { value: 1 << 2, names: Vec::new() });
        set(&mut tag, "events[0]/parts[1]/flags", TagFieldData::WordFlags { value: 1 << 3, names: Vec::new() });
        set(&mut tag, "looping sound", names(SOUND_LOOPING, "sound\\held"));
        set(&mut tag, "location", TagFieldData::CharBlockIndex(0));
        set(&mut tag, "bind scale to event", TagFieldData::CharBlockIndex(-1));
        let kit = documents(GameId::Halo3, vec![(b"effe", "effects\\hum", tag), (b"snd!", "sound\\once", new("sound")), (b"lsnd", "sound\\held", new("sound_looping"))]);
        let (sounds, notes) = effect_sounds(&reference(EFFECT, "effects\\hum"), &kit.tags());
        assert!(notes.is_empty(), "{notes:?}");
        let (held, once): (Vec<&EffectSound>, Vec<&EffectSound>) = sounds.iter().partition(|s| s.looping);
        assert_eq!(once.len(), 1, "{once:?}");
        assert_eq!((once[0].event, once[0].part, once[0].sound.path.as_str(), once[0].world_space), (0, 0, "sound\\once", true));
        assert_eq!(held.len(), 1, "{held:?}");
        assert_eq!((held[0].event, held[0].part, held[0].sound.path.as_str(), held[0].world_space), (u16::MAX, 0, "sound\\held", false));
    }

    fn cue_with(flags: &[&str]) -> AnimationSoundCue {
        AnimationSoundCue { flags: flags.iter().map(|f| (*f).to_owned()).collect(), ..cue(3, 0) }
    }

    fn context(game: GameId) -> CueContext<'static> {
        CueContext { game, is_unit: true, player_controlled: false, first_person: false, left_arm_sounds: false, right_arm_sounds: false, reverse: false, model: None, variant: None, has_emitter: None }
    }

    /// Only a clip that has a cue in its own graph is offered for an
    /// audition; one of the same name in another graph is not it.
    #[test]
    fn cued_clips_are_the_clips_with_a_cue() {
        let clip = |graph: &str, animation: u16, name: &str| AnimationClip { graph: graph.to_owned(), animation, name: name.to_owned(), frame_count: 10, loop_frame: 0 };
        let sounds = AnimationSounds { cues: vec![cue(3, 0)], clips: vec![clip("g", 0, "a"), clip("g", 1, "b"), clip("h", 0, "a")], ..AnimationSounds::default() };
        let cued: Vec<&AnimationClip> = sounds.cued_clips().collect();
        assert_eq!(cued, vec![&clip("g", 0, "a")]);
    }

    /// Ares `animation_definitions.cpp:2249-2250`: an arm-only reference
    /// plays only on a channel that allows that arm (a dual-wielded first-
    /// person weapon's own side); an ordinary channel allows neither.
    #[test]
    fn arm_only_cues_need_their_arm_on_the_channel() {
        let left = cue_with(&["left arm only"]);
        let right = cue_with(&["right arm only"]);
        let plain = context(GameId::Halo3);
        assert!(!cue_permitted(&left, &plain) && !cue_permitted(&right, &plain), "an object channel allows no arm");
        let primary = CueContext { first_person: true, right_arm_sounds: true, ..plain };
        assert!(cue_permitted(&right, &primary) && !cue_permitted(&left, &primary));
        let secondary = CueContext { first_person: true, left_arm_sounds: true, ..plain };
        assert!(cue_permitted(&left, &secondary) && !cue_permitted(&right, &secondary));
        assert!(cue_permitted(&cue_with(&[]), &plain), "no arm flag: no arm check");
        // Halo CE has no reference flags: units only.
        assert!(cue_permitted(&left, &context(GameId::HaloCe)));
    }

    #[test]
    fn cue_permissions_follow_the_owner_and_the_view() {
        // CE: units only.
        assert!(cue_permitted(&cue_with(&[]), &context(GameId::HaloCe)));
        assert!(!cue_permitted(&cue_with(&[]), &CueContext { is_unit: false, ..context(GameId::HaloCe) }));
        // H2 on: a player's unit needs `allow on player`.
        let player = CueContext { player_controlled: true, ..context(GameId::Halo2) };
        assert!(!cue_permitted(&cue_with(&[]), &player));
        assert!(cue_permitted(&cue_with(&["allow on player"]), &player));
        assert!(cue_permitted(&cue_with(&[]), &CueContext { is_unit: false, ..player }), "a non-unit passes");
        // The camera and the direction.
        assert!(!cue_permitted(&cue_with(&["first-person only"]), &context(GameId::HaloReach)));
        assert!(cue_permitted(&cue_with(&["first-person only"]), &CueContext { first_person: true, ..context(GameId::HaloReach) }));
        assert!(!cue_permitted(&cue_with(&["third-person only"]), &CueContext { first_person: true, ..context(GameId::Halo4) }));
        assert!(!cue_permitted(&cue_with(&["reverse only"]), &context(GameId::Halo3)));
    }

    #[test]
    fn halo4_model_and_variant_filters_suppress_other_owners() {
        let filtered = cue_with(&["model objects\\characters\\masterchief\\masterchief", "variant mp"]);
        let mut ctx = context(GameId::Halo4);
        assert!(cue_permitted(&filtered, &ctx), "unknown owner model and variant: not applied");
        ctx.model = Some("objects\\characters\\masterchief\\masterchief.model");
        ctx.variant = Some("MP");
        assert!(cue_permitted(&filtered, &ctx));
        ctx.variant = Some("campaign");
        assert_eq!(cue_permission(&filtered, &ctx), Err("another variant's cue"));
        ctx.variant = Some("mp");
        ctx.model = Some("objects\\characters\\elite\\elite");
        assert_eq!(cue_permission(&filtered, &ctx), Err("another model's cue"));
    }

    /// animation-sync.md: H4 / H2AMP suppress a reference whose
    /// `model_index_required` bit is set while its model index is `NONE`.
    #[test]
    fn a_required_model_that_is_not_loaded_suppresses_the_cue() {
        let tags = documents(GameId::Halo4, Vec::new()).tags();
        let mut rows = vec![
            ReferenceRow { path: Some("s".into()), flags: Vec::new(), model_required: Some(None), combiner: None },
            ReferenceRow { path: Some("s".into()), flags: Vec::new(), model_required: Some(Some("objects\\missing\\missing".into())), combiner: None },
            ReferenceRow { path: Some("s".into()), flags: Vec::new(), model_required: None, combiner: None },
        ];
        mark_unloaded_models(&tags, &mut rows);
        mark_unloaded_models(&tags, &mut rows);
        assert_eq!(rows[0].flags, vec![MODEL_NOT_LOADED.to_owned()], "an empty required model; marked once");
        assert_eq!(rows[1].flags, vec![MODEL_NOT_LOADED.to_owned()], "a model the store does not hold");
        assert!(rows[2].flags.is_empty(), "no requirement, no mark");
        assert!(cue_permission(&cue_with(&[MODEL_NOT_LOADED]), &context(GameId::Halo4)).is_err());
        assert!(cue_permitted(&cue_with(&[]), &context(GameId::Halo4)));
    }

    /// H4 `0x140E3B3A0`: a combiner cue plays only on an owner without an
    /// emitter; an owner with no object type refuses it too, and
    /// other cues ignore the emitter.
    #[test]
    fn combiner_cues_play_only_without_an_emitter() {
        let combined = cue_with(&["sound_combiner sound\\comb"]);
        let with = |has_emitter| CueContext { has_emitter, ..context(GameId::Halo4) };
        assert!(cue_permitted(&combined, &with(Some(false))));
        assert!(cue_permission(&combined, &with(Some(true))).is_err());
        assert!(cue_permission(&combined, &with(None)).is_err());
        assert!(cue_permitted(&cue_with(&[]), &with(Some(true))), "a plain sound cue");
    }

    /// H4 `0x140E3B3A0` / H2AMP `0x140E3A450`: the emitter only when the
    /// sound's `has lipsync data` is clear and the object has one; a
    /// lipsync sound takes the impulse even on an emitter; a combiner's
    /// root never carries the bit; other titles are not decided here.
    #[test]
    fn cue_post_takes_the_impulse_for_lipsync_or_no_emitter() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(cue_post(game, false, Some(true), false), Some(CuePost::Emitter), "{game:?}");
            assert_eq!(cue_post(game, false, Some(false), false), Some(CuePost::ObjectImpulse), "{game:?}");
            assert_eq!(cue_post(game, false, Some(true), true), Some(CuePost::ObjectImpulse), "{game:?}: has lipsync data");
            assert_eq!(cue_post(game, false, None, true), Some(CuePost::ObjectImpulse), "{game:?}: the emitter is not read");
            assert_eq!(cue_post(game, false, None, false), None, "{game:?}: untraced emitter");
            assert_eq!(cue_post(game, true, Some(true), true), Some(CuePost::Emitter), "{game:?}: a combiner's byte is its entry count");
            assert_eq!(cue_post(game, true, Some(false), false), Some(CuePost::ObjectImpulse), "{game:?}");
        }
        assert_eq!(cue_post(GameId::HaloReach, false, Some(false), true), None);
        assert!(cue_impulse_origin_point(None) && cue_impulse_origin_point(Some(" ")));
        assert!(!cue_impulse_origin_point(Some("primary_trigger")));
    }

    /// An unresolved combiner row counts apart from other groups, and a
    /// resolved one emits a cue with the pick and the combiner flag.
    #[test]
    fn combiner_rows_emit_their_pick_or_count_apart() {
        let key = ClipKey { graph: "g", animation: 0, name: "a", source: "graph" };
        let table = vec![
            ReferenceRow { path: None, flags: Vec::new(), model_required: None, combiner: Some("sound\\comb".into()) },
            ReferenceRow { path: Some("sound\\picked".into()), flags: vec!["sound_combiner sound\\comb2".into()], model_required: None, combiner: Some("sound\\comb2".into()) },
            ReferenceRow::default(),
        ];
        let rows: Vec<AnimationEventRow> = (0..3).map(|reference| AnimationEventRow { frame: 1, reference, marker: None }).collect();
        let mut problems = RowProblems::default();
        let mut out = Vec::new();
        emit_rows(&key, &rows, &table, &mut problems, &mut out);
        assert_eq!((problems.combiner, problems.other_group), (1, 1));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].sound, "sound\\picked");
        assert!(out[0].flags.iter().any(|f| f.starts_with(COMBINER_CUE_PREFIX)));
        let mut notes = Vec::new();
        problems.report("g", &mut notes);
        assert_eq!(notes.len(), 2);
    }

    /// A device reference naming a combiner is noted, never played.
    #[test]
    fn device_combiner_notes_name_the_game_path() {
        assert!(device_combiner_note("d", "action denied sound", "sound\\c").contains("0x1401C6C60"));
        assert!(device_combiner_note("d", "on", "sound\\c").contains("0x140F2BE40"));
    }

    /// Kit (H4, H2AMP): every graph's `sound` reference to a combiner is
    /// either resolved into cues carrying the combiner flag or noted.
    #[test]
    #[ignore = "needs the Halo 4 / H2AMP editing kits (BLAM_TEST_H4EK, BLAM_TEST_H2AEK)"]
    fn kit_combiner_sound_references_resolve_or_are_noted() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let (Some(kit), Some(root)) = (kit(game), kit_root(game)) else { continue };
            let tags = kit.tags();
            let mut resolved = 0usize;
            for graph in tags_under(&root, &root, "model_animation_graph") {
                let Ok(sounds) = tags.runtime::<AnimationSounds>((b"jmad", graph.as_str()), &()) else { continue };
                assert!(sounds.cues.iter().all(|c| !c.sound.is_empty()), "{graph}: a cue with no sound");
                resolved += sounds.cues.iter().filter(|c| c.flags.iter().any(|f| f.starts_with(COMBINER_CUE_PREFIX))).count();
            }
            eprintln!("{game:?}: {resolved} animation cues resolved through a sound_combiner");
        }
    }

    /// device-edges.md "CE Sapien: the A50 small door": 1 s / 1 s at 30 Hz
    /// converts to 1/30 a tick for both (Sapien `0x5a57a1`); motion starts
    /// on tick 16 at 0.05 and arrives on tick 44, 28 ticks later. Closing
    /// is the mirror (tick 61 at 0.95, tick 89 at 0).
    #[test]
    fn a50_small_door_arrives_28_ticks_after_it_starts_moving() {
        let rates = device_motion_rates(GameId::HaloCe, 1.0, 1.0, 30.0);
        assert_eq!(rates, DeviceMotionRates { velocity_max: 1.0 / 30.0, acceleration_max: 1.0 / 30.0, dt: 1.0 });
        let (first, arrived) = device_position_after(1, GameId::HaloCe, 1.0, 1.0, 30.0);
        assert!((first - 0.05).abs() < 1e-6, "{first}");
        assert_eq!(arrived, None);
        assert_eq!(device_position_after(28, GameId::HaloCe, 1.0, 1.0, 30.0).1, None, "still moving 27 ticks after the start");
        assert_eq!(device_position_after(29, GameId::HaloCe, 1.0, 1.0, 30.0), (1.0, Some(29)));
        assert_eq!(device_arrival_ticks(GameId::HaloCe, 1.0, 1.0, 30.0), Some(28));
        // Closing: the same step from 1 toward 0.
        let (mut position, mut velocity) = (1.0f32, 0.0f32);
        let mut arrived = None;
        for update in 1..=40u32 {
            let done = accelerate_to_position(&mut position, &mut velocity, 0.0, rates.dt, rates.acceleration_max, rates.velocity_max, 0.0, 1.0, false);
            if update == 1 {
                assert!((position - 0.95).abs() < 1e-6, "{position}");
            }
            if done {
                arrived = Some(update);
                break;
            }
        }
        assert_eq!(arrived, Some(29), "tick 61 → tick 89");
        assert_eq!(position, 0.0);
    }

    /// ODST's conversion (`0x140b488e0`, device-edges.md): per-second rates
    /// `1 / max(t, 1/30)` and `1 / max(a, 1/900)` integrated with the tick
    /// length, so the same 1 s / 1 s machine gets up to speed far more
    /// slowly than CE's per-tick rates; a time of 0 moves at the clamps; a
    /// zero transition never moves.
    #[test]
    fn later_titles_convert_device_times_per_second() {
        let rates = device_motion_rates(GameId::Halo3Odst, 1.0, 1.0, 30.0);
        assert_eq!(rates, DeviceMotionRates { velocity_max: 1.0, acceleration_max: 1.0, dt: 1.0 / 30.0 });
        let (first, _) = device_position_after(1, GameId::Halo3Odst, 1.0, 1.0, 30.0);
        assert!((first - 1.5 / 900.0).abs() < 1e-6, "{first}");
        let slow = device_arrival_ticks(GameId::Halo3Odst, 1.0, 1.0, 30.0).expect("arrives");
        assert!(slow > 28, "{slow}");
        let zero_acceleration = device_motion_rates(GameId::Halo3, 1.0, 0.0, 30.0);
        assert_eq!(zero_acceleration.acceleration_max, 900.0);
        assert_eq!(device_arrival_ticks(GameId::Halo3, 0.0, 1.0, 30.0), None, "a zero transition rate never moves");
        assert_eq!(device_arrival_ticks(GameId::HaloCe, 1.0, 0.0, 30.0), None, "CE: a zero acceleration rate never moves");
    }

    /// Halo 2 (tag test postprocess `0x8e0c58`, step `0x41b550` with the
    /// tick length from `0x4ceef0`) and Reach (postprocess `0x140d915c0`,
    /// step `0x140094fe0` with the tick length from `0x1400bd2a0`): the
    /// transitions become `1 / max(t, 1/30)` when non-zero, the
    /// accelerations `1 / max(a, 1/900)` always, integrated per second —
    /// ODST's rule, and the same motion for the same machine.
    #[test]
    fn halo2_and_reach_convert_device_times_per_second() {
        for game in [GameId::Halo2, GameId::HaloReach] {
            assert_eq!(device_motion_rates(game, 1.0, 1.0, 30.0), DeviceMotionRates { velocity_max: 1.0, acceleration_max: 1.0, dt: 1.0 / 30.0 }, "{game:?}");
            assert_eq!(device_motion_rates(game, 2.0, 0.5, 30.0), DeviceMotionRates { velocity_max: 0.5, acceleration_max: 2.0, dt: 1.0 / 30.0 }, "{game:?}");
            // The clamps: 1/30 s and 1/900 s.
            let fast = device_motion_rates(game, 0.001, 0.0001, 30.0);
            assert!((fast.velocity_max - 30.0).abs() < 1e-3 && (fast.acceleration_max - 900.0).abs() < 1e-2, "{game:?}: {fast:?}");
            let zero = device_motion_rates(game, 0.0, 0.0, 30.0);
            assert_eq!((zero.velocity_max, zero.acceleration_max), (0.0, 900.0), "{game:?}: a zero transition stays 0; a zero acceleration clamps");
            assert_eq!(device_arrival_ticks(game, 0.0, 1.0, 30.0), None, "{game:?}: a zero transition never moves");
            assert_eq!(device_arrival_ticks(game, 1.0, 1.0, 30.0), device_arrival_ticks(GameId::Halo3Odst, 1.0, 1.0, 30.0), "{game:?}");
            let (first, _) = device_position_after(1, game, 1.0, 1.0, 30.0);
            assert!((first - 1.5 / 900.0).abs() < 1e-6, "{game:?}: {first}");
        }
    }

    #[test]
    fn footstep_outcomes_type_the_silences() {
        assert_eq!(primary_kind(SOUND, "sound\\walk.sound"), FootstepOutcome::Sound("sound\\walk".to_owned()));
        assert_eq!(primary_kind(EFFECT, "fx\\step.effect"), FootstepOutcome::Effect("fx\\step".to_owned()));
        assert_eq!(primary_kind(*b"bitm", "x"), FootstepOutcome::EmptyPrimary);
        assert_eq!(FootstepOutcome::NoRow.silence(), Some(SilenceReason::NoTrigger));
        assert_eq!(FootstepOutcome::EmptyPrimary.silence(), Some(SilenceReason::NoTrigger));
        assert_eq!(FootstepOutcome::MissingTag("t".into()).silence(), Some(SilenceReason::MissingTag));
        assert_eq!(FootstepOutcome::Effect("e".into()).silence(), None);
        assert_eq!(FootstepOutcome::Sound("s".into()).sound(), Some("s"));
    }

    /// Without a table of its own a walker's footstep is a missing tag where
    /// nothing else could answer, not a plain silence.
    #[test]
    fn a_footstep_without_any_table_is_a_missing_tag() {
        for (game, missing) in [(GameId::HaloCe, "the biped's footsteps"), (GameId::Halo2, "globals\\globals"), (GameId::Halo3, "globals\\globals")] {
            let tags = documents(game, Vec::new()).tags();
            let (parts, outcome) = footstep_parts(&tags, None, "water", 0, &SoundTables::empty(game), Sweetener::Medium);
            assert!(parts.is_empty(), "{game:?}: {parts:?}");
            assert_eq!(outcome, FootstepOutcome::MissingTag(missing.to_owned()), "{game:?}");
        }
    }

    fn sound_tables(tags: &Tags) -> Arc<SoundTables> {
        tags.runtime::<SoundTables>(("globals", "globals\\globals"), &false).expect("the kit's sound tables")
    }

    /// Kit: CE footsteps resolve through the biped's `footsteps` table
    /// (water is slot 28).
    #[test]
    fn kit_halo1_footstep_outcomes() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let tables = sound_tables(&tags);
        let cyborg = reference(*b"foot", "globals\\cyborg");
        let outcome = |material: &str| footstep_parts(&tags, Some(&cyborg), material, 0, &tables, Sweetener::Medium).1;
        assert_eq!(outcome("not a material"), FootstepOutcome::NoRow);
        let water = outcome("water");
        assert!(water.sound().is_some_and(|s| s.to_ascii_lowercase().contains("water")), "{water:?}");
    }

    /// Kit: a Halo 2 foot contact searches the walker's own table alone
    /// (`0x8B22F0` → `0x61E280` passes the object material `NONE`, so
    /// `0x61D7D0` falls back to nothing). `brittle\glass` has no action-10
    /// row for `default_material`; the material's own
    /// `tough\inorganic_plastic` table has one (`rubber_small`), which a
    /// footstep does not reach. With no table there is no footstep.
    #[test]
    fn kit_halo2_a_footstep_searches_the_walkers_table_alone() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let tables = sound_tables(&tags);
        let lookup = |table: Option<&TagReference>| footstep_parts(&tags, table, "default_material", 10, &tables, Sweetener::Default);
        let glass = reference(*b"foot", "effects\\materials\\brittle\\glass");
        let plastic = reference(*b"foot", "effects\\materials\\tough\\inorganic_plastic");
        let rubber = "sound\\materials\\tough\\rubber\\rubber_small";
        assert_eq!(lookup(Some(&plastic)).1, FootstepOutcome::Sound(rubber.to_owned()), "the row is in the material's table");
        let (parts, outcome) = lookup(Some(&glass));
        assert_eq!(outcome, FootstepOutcome::NoRow);
        assert!(!parts.iter().any(|p| p.tag.eq_ignore_ascii_case(rubber)), "{parts:?}");
        assert_eq!(lookup(None), (Vec::new(), FootstepOutcome::NoRow), "no table, no footstep");
    }

    fn material(name: &str, parent: Option<&str>) -> GlobalMaterial {
        GlobalMaterial {
            name: name.to_owned(),
            parent: parent.map(str::to_owned),
            sound_sweeteners: [None, None, None],
            effect_sweeteners: [None, None, None],
            sound_sweeteners_not_inherited: [false; 3],
            effect_sweeteners_not_inherited: [false; 3],
        }
    }

    #[test]
    fn sweeteners_inherit_down_the_chain_unless_the_flag_blocks_them() {
        // Halo 4 360 recursive_material_inherit 0x82E93A70: a child keeps
        // its own sweetener, takes its parent's into an empty slot, and
        // takes nothing for a slot whose inheritance flag is set.
        let mut root = material("stone", None);
        root.sound_sweeteners = [Some("s\\small".into()), Some("s\\medium".into()), None];
        root.effect_sweeteners = [None, Some("e\\medium".into()), None];
        let mut middle = material("gravel", Some("stone"));
        middle.sound_sweeteners_not_inherited = [true, false, false];
        let mut leaf = material("pebbles", Some("gravel"));
        leaf.sound_sweeteners = [None, Some("own\\medium".into()), None];
        let materials = [root, middle, leaf];
        let chain = material_chain(&materials, "pebbles");
        assert_eq!(material_sweetener(&chain, false, 1, true).as_deref(), Some("own\\medium"), "its own slot");
        assert_eq!(material_sweetener(&chain, true, 1, true).as_deref(), Some("e\\medium"), "two levels up");
        assert_eq!(material_sweetener(&chain, false, 0, true), None, "gravel's flag blocks stone's small sweetener for it and its children");
        assert_eq!(material_sweetener(&chain, false, 0, false).as_deref(), Some("s\\small"), "titles without the flags walk the chain");
        assert_eq!(material_sweetener(&chain, false, 2, true), None);
        assert!(SoundRules::of(GameId::Halo2Amp).sweetener_inheritance, "H2AMP 0x14010B840 tests the flags");
    }

    #[test]
    fn halo2_halo3_and_odst_honor_the_sweetener_inheritance_flags() {
        // The `matg` postprocess's top-down walk (Halo 3 MCC tool
        // 0x1407FC700, ODST atlas_tag_test 0x1403D5790, Halo 2
        // halo2_tag_test 0x4BFB00) skips a slot whose inheritance flag is
        // set, so a flagged child with an empty slot has no sweetener.
        let mut root = material("stone", None);
        root.sound_sweeteners = [Some("s\\small".into()), None, None];
        let mut leaf = material("gravel", Some("stone"));
        leaf.sound_sweeteners_not_inherited = [true, false, false];
        let materials = [root, leaf];
        let chain = material_chain(&materials, "gravel");
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            let flags = SoundRules::of(game).sweetener_inheritance;
            assert!(flags, "{game:?}");
            assert_eq!(material_sweetener(&chain, false, 0, flags), None, "{game:?}");
        }
    }

    #[test]
    fn the_material_chain_walks_parents_and_stops_on_a_loop() {
        let materials = [material("grass", Some("dirt")), material("dirt", Some("grass")), material("stone", None)];
        let chain = material_chain(&materials, "GRASS");
        assert_eq!(chain.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), vec!["grass", "dirt"]);
        assert!(material_chain(&materials, "unknown").is_empty());
    }

    /// Kit: a Halo 3 footstep submits every non-NONE slot of its rows, each
    /// typed by its block (sounds post, effects run), never a NONE slot.
    #[test]
    fn kit_halo3_footstep_parts_skip_none_and_keep_the_rest() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let tables = sound_tables(&tags);
        // footfalls.md: a footstep reads the walker's own response table, the
        // biped's `material effects`, as the plan does; the global materials'
        // tables carry no walk rows in this kit.
        let biped = tags.tag((b"bipd", "objects\\characters\\masterchief\\masterchief")).expect("the Master Chief biped");
        let root = biped.root();
        let own = root.holder_of("material effects").and_then(|holder| holder.reference("material effects")).expect("the biped names its material effects");
        let own = TagReference { group: Some(own.group), path: own.name.to_owned() };
        let mut any = false;
        for material in tables.materials.iter().take(40).map(|m| m.name.as_str()) {
            let (parts, outcome) = footstep_parts(&tags, Some(&own), material, 0, &tables, Sweetener::Medium);
            any |= !parts.is_empty();
            assert!(parts.iter().all(|p| !p.tag.is_empty() && p.slot <= 2), "{material}: {parts:?}");
            // The sounds block's primary, when a sound, is slot 0.
            if let Some(sound) = outcome.sound() {
                assert!(parts.iter().any(|p| p.slot == 0 && !p.effect && p.tag == sound), "{material}: {parts:?}");
            }
        }
        assert!(any, "some material has a footstep");
    }

    #[test]
    fn footstep_gait_follows_speed_and_sprint() {
        assert_eq!(footstep_action(GameId::Halo3, 1.5, false, false), 0);
        assert_eq!(footstep_action(GameId::Halo3, 1.501, false, false), 1);
        assert_eq!(footstep_action(GameId::Halo3, 2.0, true, false), 1, "H3 stays on run");
        assert_eq!(footstep_action(GameId::Halo3Odst, 2.0, true, false), 6);
        assert_eq!(footstep_action(GameId::Halo2, 2.0, true, false), 6);
        assert_eq!(footstep_action(GameId::Halo2, 1.5, true, false), 0, "H2 0x8B0B60: walk speed walks though sprinting");
        assert_eq!(footstep_action(GameId::HaloReach, 1.0, true, false), 0, "sprint needs run speed");
        assert_eq!(footstep_action(GameId::HaloReach, 1.5, true, false), 0, "Reach 0x82C0D0A8: walk speed walks though sprinting");
        assert_eq!(footstep_action(GameId::HaloReach, 2.0, true, false), 6);
        assert_eq!(footstep_action(GameId::Halo4, 1.5, true, false), 0, "H4 0x140F0F4C0: walk speed walks though sprinting");
        assert_eq!(footstep_action(GameId::Halo4, 2.0, true, false), 6);
        assert_eq!(footstep_action(GameId::Halo4, 2.0, false, false), 1);
        assert_eq!(footstep_action(GameId::Halo2Amp, 1.5, true, false), 0, "H2AMP 0x140F0E3C0: walk speed walks though sprinting");
        assert_eq!(footstep_action(GameId::Halo2Amp, 1.501, true, false), 6);
        assert_eq!(footstep_action(GameId::Halo2Amp, 1.501, false, false), 1);
        assert_eq!(footstep_action(GameId::HaloCe, 9.0, true, false), 0, "CE: the gait byte decides");
        assert_eq!(footstep_action(GameId::HaloCe, 0.0, false, true), 1);
    }
}
