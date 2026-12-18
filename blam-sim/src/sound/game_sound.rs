//! Ares `sound/game_sound`: the sounds objects make that are not their
//! `lsnd` attachments — animation cues, effect sound parts and loops,
//! device transitions, unit and vehicle sounds, footsteps — read from tags
//! into producer tables, and turned into impulses when their trigger fires
//! (spec §5.2, §5.3).
//!
//! **Animation cues** ([`read_animation_sounds`]). Each graph of the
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
//! **Effects** ([`read_effect_sounds`]). An event's `snd!` parts are
//! one-shots at the event's delay; `lsnd` loop slots (Halo 2 / 3 / ODST:
//! the root `looping sound`, Reach on: the `looping sounds` block) are held
//! for the effect's life (`effect-producers.md`). Nested `effe` parts are
//! expanded for preparation with cycle, depth and expansion guards
//! ([`expand_effect_sounds`]); a nested row carries the chain of effects
//! above it in [`EffectSound::via`] and plays only when the simulation
//! creates that child (Halo 3 and ODST's part switch spawns none,
//! `effect-producers.md`).
//!
//! **Devices** ([`read_device_sounds`]): the `device` struct's seven
//! transition references, each a sound or an effect (`device-edges.md`).
//!
//! Producers without a simulation behind them (solver contacts, seats, AI)
//! report `InputUnavailable` (spec §5.2). Nothing here edits a tag.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::game::world_clock::{TickTime, cue_crossings};
use crate::sound::sound_commands::{Piece, PieceKind, SilenceReason};
use crate::sound::sound_definitions::SoundDefinition;
use crate::sound::sound_permutations::{DrawStage, PermutationHistory, PromotionChoice, PromotionState, SelectionRequest, SoundRandom, choose_permutation, sound_skip_fraction, sound_skipped};
use crate::tag_files::{BackendTags, normalize_tag_path};

const SOUND: [u8; 4] = *b"snd!";
const SOUND_LOOPING: [u8; 4] = *b"lsnd";
const EFFECT: [u8; 4] = *b"effe";

/// The most graphs a `parent animation graph` chain is followed through.
const MAX_GRAPH_CHAIN: usize = 32;

/// One sound cue in an animation (`sound events` / imported `frms` rows).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationSoundCue {
    /// The graph that supplies the clip (the nearest graph can shadow a name).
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

/// Every sound cue of a graph and its inherited graphs, per animation name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimationSounds {
    pub cues: Vec<AnimationSoundCue>,
    pub notes: Vec<String>,
    /// The animations' effect cues (`effect events`), shaped as sound cues
    /// with the `effect` tag in `sound`; their sounds come from the effect
    /// producer ([`read_effect_sounds`]).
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

/// The elements of block `block` of `s` (none when absent).
fn elements<'a>(s: &TagStruct<'a>, block: &str) -> Vec<TagStruct<'a>> {
    s.field(block).and_then(|f| f.as_block()).map(|b| (0..b.len()).filter_map(|i| b.element(i)).collect()).unwrap_or_default()
}

/// `s` when it has a field `name`, else the first struct inside it (at most
/// `depth` levels down) that does: a graph keeps its tables at the root
/// (Halo CE), under `resources` (Halo 2) or under `definitions` (Halo 3 on).
fn holder<'a>(s: TagStruct<'a>, name: &str, depth: usize) -> Option<TagStruct<'a>> {
    if s.field(name).is_some() {
        return Some(s);
    }
    if depth == 0 {
        return None;
    }
    s.fields().filter_map(|f| f.as_struct()).find_map(|inner| holder(inner, name, depth - 1))
}

/// A string id (Halo 2 on) or a fixed string (Halo CE), empty read as none.
fn read_name(s: &TagStruct<'_>, field: &str) -> Option<String> {
    s.read_string_id(field).or_else(|| s.read_string(field)).filter(|n| !n.is_empty())
}

/// An integer field as `i32` (a block index reads `-1` when absent).
fn read_i32(s: &TagStruct<'_>, field: &str) -> Option<i32> {
    s.read_int_any(field).and_then(|v| i32::try_from(v).ok())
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
    s.read_tag_ref_with_group(field).filter(|(g, path)| g.to_be_bytes() == group && !path.is_empty()).map(|(_, path)| strip_extension(&path, extension))
}

fn same_path(a: &str, b: &str) -> bool {
    normalize_tag_path(a) == normalize_tag_path(b)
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
    elements(table, block)
        .iter()
        .map(|row| {
            let mut flags = flag_names(row, "flags");
            if let Some(model) = row.read_tag_ref_path("model").filter(|p| !p.is_empty()) {
                flags.push(format!("model {model}"));
            }
            if let Some(variant) = row.read_string_id("variant") {
                flags.push(format!("variant {variant}"));
            }
            let required = row.field("internal_flags").is_some_and(|f| f.flag_names().any(|(_, n)| blam_tags::option_display_name(n).trim().eq_ignore_ascii_case("model_index_required")));
            let model_required = required.then(|| row.read_tag_ref_path("model").filter(|p| !p.is_empty()).map(|p| strip_extension(&p, "model")));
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
fn resolve_reference_combiners(tags: &BackendTags, graph: &str, rows: &mut [ReferenceRow], notes: &mut Vec<String>) {
    use crate::sound::sound_combiners::{CombinerPick, combiner_impulse_pick, has_sound_combiners, read_sound_combiner};
    if !has_sound_combiners(tags.game()) {
        return;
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
            Err(error) => notes.push(format!("{what}: {error}")),
        }
    }
}

/// Give [`MODEL_NOT_LOADED`] to each row that requires its model when the
/// model is not a tag of the store (Halo 4 / H2AMP; the flag exists in no
/// other title's layout).
fn mark_unloaded_models(tags: &BackendTags, rows: &mut [ReferenceRow]) {
    for row in rows {
        let Some(model) = &row.model_required else { continue };
        let loaded = model.as_deref().is_some_and(|path| {
            let name = blam_tags::tag_files::TagFileName::new(u32::from_be_bytes(*b"hlmt"), "model", path.replace('/', "\\"));
            blam_tags::tag_files::TagFilesBackend::tag_file_exists(&**tags.backend(), &name)
        });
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
    elements(holder, block)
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
    let feet = elements(&holder, "frame events").iter().filter_map(|e| foot_of(e).map(|foot| FootKey { frame: read_i32(e, "frame").unwrap_or(0), foot })).collect();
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
    elements(animation, block)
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
        let animations = elements(root, "frame events")
            .iter()
            .map(|e| ImportedAnimation {
                name: read_name(e, "animation name").unwrap_or_default(),
                anchors: elements(e, "animation events")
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
fn parent_graph(root: TagStruct<'_>) -> Option<String> {
    let owner = holder(root, "parent animation graph", 2)?;
    reference_of(&owner, "parent animation graph", *b"jmad", "model_animation_graph")
}

/// Read an animation graph's sound cues (and its inherited graphs'), with
/// Reach / H4 imported events applied in a derived copy (never editing the
/// graph).
pub fn read_animation_sounds(tags: &BackendTags, graph: &str) -> AnimationSounds {
    let mut out = AnimationSounds::default();
    if tags.game() == GameId::HaloCe {
        read_halo1_animation_sounds(tags, &strip_extension(graph, "model_animations"), &mut out);
        return out;
    }
    // The chain, nearest first (`model_animations::load_graph_chain`'s
    // order; a parent that does not read ends it).
    let mut chain = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut next = Some(strip_extension(graph, "model_animation_graph"));
    while let Some(path) = next.take() {
        if !seen.insert(normalize_tag_path(&path)) {
            out.notes.push(format!("{path}: the parent animation graph chain loops; stopped there"));
            break;
        }
        if chain.len() >= MAX_GRAPH_CHAIN {
            out.notes.push(format!("{path}: more than {MAX_GRAPH_CHAIN} graphs in the parent chain; stopped there"));
            break;
        }
        match tags.read_tag_shared("model_animation_graph", &path) {
            Ok(tag) => {
                next = parent_graph(tag.root());
                chain.push((path, tag));
            }
            Err(error) => {
                out.notes.push(format!("model_animation_graph {path}: {error}"));
                break;
            }
        }
    }
    // A clip name a nearer graph holds shadows the same name above it.
    let mut shadowed: HashSet<String> = HashSet::new();
    for (path, tag) in &chain {
        let names = read_graph_cues(tags, path, tag.root(), &shadowed, &mut out);
        shadowed.extend(names);
    }
    out
}

/// One graph's cues for the clips `shadowed` does not hide; returns the
/// clip names it holds.
fn read_graph_cues(tags: &BackendTags, path: &str, root: TagStruct<'_>, shadowed: &HashSet<String>, out: &mut AnimationSounds) -> Vec<String> {
    let Some(animations) = holder(root, "animations", 2).map(|h| elements(&h, "animations")) else {
        out.notes.push(format!("{path}: no animations block"));
        return Vec::new();
    };
    let tables = holder(root, "sound references", 2);
    let mut sound_table = tables.map(|t| reference_rows(&t, "sound references", "sound", SOUND, "sound")).unwrap_or_default();
    let mut effect_table = tables.map(|t| reference_rows(&t, "effect references", "effect", EFFECT, "effect")).unwrap_or_default();

    // Reach on: the imported list replaces the tables and the matching
    // animations' rows (`native.md` §4).
    let import_ref = holder(root, "imported events", 2).and_then(|h| reference_of(&h, "imported events", *b"frms", "frame_event_list"));
    let import = import_ref.and_then(|frms| match tags.read_tag_shared("frame_event_list", &frms) {
        Ok(tag) => Some(ImportedEvents::read(&tag.root())),
        Err(error) => {
            out.notes.push(format!("{path}: imported events {frms}: {error}; the graph's own rows are used"));
            None
        }
    });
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
    resolve_reference_combiners(tags, path, &mut sound_table, &mut out.notes);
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
    names
}

/// Halo CE: `model_animations`' `sound references`, each animation's
/// `sound` at `sound frame index`, and its two foot frame bytes (both zero:
/// none; equal: the left one, `footfalls.md`).
fn read_halo1_animation_sounds(tags: &BackendTags, path: &str, out: &mut AnimationSounds) {
    let tag = match tags.read_tag_shared("model_animations", path) {
        Ok(tag) => tag,
        Err(error) => {
            out.notes.push(format!("model_animations {path}: {error}"));
            return;
        }
    };
    let root = tag.root();
    let table = reference_rows(&root, "sound references", "sound", SOUND, "sound");
    let mut problems = RowProblems::default();
    for (index, animation) in elements(&root, "animations").iter().enumerate() {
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

/// Halo CE's material types, the order its `material_effects` `materials`
/// rows are indexed by (`shader` / `model_collision_geometry` `material
/// type`).
const HALO1_MATERIAL_TYPES: [&str; 33] = [
    "dirt",
    "sand",
    "stone",
    "snow",
    "wood",
    "metal (hollow)",
    "metal (thin)",
    "metal (thick)",
    "rubber",
    "glass",
    "force field",
    "grunt",
    "hunter armor",
    "hunter skin",
    "elite",
    "jackal",
    "jackal energy shield",
    "engineer skin",
    "engineer force field",
    "flood combat form",
    "flood carrier form",
    "cyborg armor",
    "cyborg energy shield",
    "human armor",
    "human skin",
    "sentinel",
    "monitor",
    "plastic",
    "water",
    "leaves",
    "elite energy shield",
    "ice",
    "hunter shield",
];

/// The footstep material choices of a game: Halo CE's material types, or
/// the global materials' names (`globals\globals` `materials`). Empty when
/// the globals do not read.
pub fn footstep_materials(tags: &BackendTags, game: GameId) -> Vec<String> {
    if game == GameId::HaloCe {
        return HALO1_MATERIAL_TYPES.iter().map(|m| (*m).to_owned()).collect();
    }
    global_materials(tags).into_iter().map(|m| m.name).collect()
}

/// ODST: the global material `material`'s rain substitute, its `footsteps
/// in rain material name` ("When it's raining, use this as the footstep
/// material"; footfalls.md "ODST": concrete 104 names wet concrete 247).
/// `None` for the other titles (no such field), a material with none, or a
/// name no `materials` row has (an unavailable override keeps the
/// material).
pub fn rain_footstep_material(tags: &BackendTags, material: &str) -> Option<String> {
    if tags.game() != GameId::Halo3Odst {
        return None;
    }
    let globals = tags.read_tag_shared("globals", "globals\\globals").ok()?;
    let owner = holder(globals.root(), "materials", 1)?;
    let rows = elements(&owner, "materials");
    let row = rows.iter().find(|m| read_name(m, "name").is_some_and(|n| n.eq_ignore_ascii_case(material)))?;
    let rain = read_name(row, "footsteps in rain material name")?;
    rows.iter().any(|m| read_name(m, "name").is_some_and(|n| n.eq_ignore_ascii_case(&rain))).then_some(rain)
}

/// A `globals` `materials` row.
#[derive(Debug, Clone)]
struct GlobalMaterial {
    name: String,
    parent: Option<String>,
    material_effects: Option<String>,
    /// Its `sweeteners`: `sound sweetener (small|medium|large)` and
    /// `effect sweetener (small|medium|large)` (Halo 2 on), by size.
    sound_sweeteners: [Option<String>; 3],
    effect_sweeteners: [Option<String>; 3],
    /// Its `sweetener inheritance flags` `sound_small|medium|large` and
    /// `effect_small|medium|large`, by size: a set flag keeps the parent's
    /// sweetener of that kind and size from being inherited
    /// ([`material_sweetener`]).
    sound_sweeteners_not_inherited: [bool; 3],
    effect_sweeteners_not_inherited: [bool; 3],
}

fn global_materials(tags: &BackendTags) -> Vec<GlobalMaterial> {
    let Ok(globals) = tags.read_tag_shared("globals", "globals\\globals") else { return Vec::new() };
    let Some(owner) = holder(globals.root(), "materials", 1) else { return Vec::new() };
    elements(&owner, "materials")
        .iter()
        .filter_map(|m| {
            let sweeteners = m.field("sweeteners").and_then(|f| f.as_struct());
            let sweetener = |kind: &str, size: &str| -> Option<String> {
                let s = sweeteners.as_ref()?;
                let name = format!("{kind} sweetener ({size})");
                let (group, path) = s.read_tag_ref_with_group(&name).filter(|(_, p)| !p.is_empty())?;
                Some(match group.to_be_bytes() {
                    SOUND => strip_extension(&path, "sound"),
                    EFFECT => strip_extension(&path, "effect"),
                    _ => path,
                })
            };
            let sizes = |kind: &str| [sweetener(kind, "small"), sweetener(kind, "medium"), sweetener(kind, "large")];
            let not_inherited = |kind: &str| ["small", "medium", "large"].map(|size| sweeteners.as_ref().is_some_and(|s| crate::sound::sound_definitions::flag(s, "sweetener inheritance flags", &format!("{kind}_{size}"))));
            Some(GlobalMaterial {
                name: read_name(m, "name")?,
                parent: read_name(m, "parent name"),
                material_effects: reference_of(m, "material effects", *b"foot", "material_effects"),
                sound_sweeteners: sizes("sound"),
                effect_sweeteners: sizes("effect"),
                sound_sweeteners_not_inherited: not_inherited("sound"),
                effect_sweeteners_not_inherited: not_inherited("effect"),
            })
        })
        .collect()
}

/// Halo 2's one remastered-only sound legacy mode still plays: the sound
/// `globals\globals` `custom references[1]` names (`halo2_tag_test`
/// `0x450F10` rejects a `play only in remastered mode` sound in legacy mode
/// unless its index equals `0x4D1A50`'s; that helper returns the cached
/// index `dword_10054A8`, set at map init `0x4D1BB0`, else the tag index at
/// `+12` of element 1 of the 16-byte block at globals `+236`, `custom
/// references`, when the block has more than one element). The path
/// without its extension; `None` for every other game, a block of fewer
/// than two rows, or a row naming no sound.
pub fn halo2_legacy_exempt_sound(tags: &BackendTags) -> Option<String> {
    if tags.game() != GameId::Halo2 {
        return None;
    }
    let globals = tags.read_tag_shared("globals", "globals\\globals").ok()?;
    let owner = holder(globals.root(), "custom references", 1)?;
    legacy_exempt_row(&elements(&owner, "custom references"))
}

/// The exempt sound of a `custom references` block ([`halo2_legacy_exempt_sound`]):
/// row 1's `custom reference` when there are two or more rows and it names
/// a sound.
fn legacy_exempt_row(rows: &[TagStruct<'_>]) -> Option<String> {
    if rows.len() <= 1 {
        return None;
    }
    reference_of(&rows[1], "custom reference", SOUND, "sound")
}

/// The walk footstep sound for global material `material`, through the
/// game's `globals` (see [`footstep_sound_in`]). `None` when anything on the
/// way is missing; Halo CE keeps its footsteps on the biped (`footsteps`),
/// so it needs [`footstep_sound_in`].
pub fn footstep_sound(tags: &BackendTags, material: &str, game: GameId) -> Option<String> {
    footstep_sound_in(tags, None, material, 0, game)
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

/// The footstep sound for `material` and material-effect `action` (0 walk,
/// 1 run, … — the `effects` block's element order) from `material_effects`
/// (the object's `material effects` / Halo CE biped `footsteps` tag), or,
/// when `None`, the global material's own `material effects`. Only `snd!`
/// primaries are returned; [`footstep_outcome`] says why there is none.
pub fn footstep_sound_in(tags: &BackendTags, material_effects: Option<&str>, material: &str, action: usize, game: GameId) -> Option<String> {
    match footstep_outcome(tags, material_effects, material, action, game) {
        FootstepOutcome::Sound(s) => Some(s),
        _ => None,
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

/// The typed footstep lookup behind [`footstep_sound_in`].
///
/// Halo CE indexes the `materials` rows by material type. Halo 2 on find
/// the `sounds` row named `material`, then each `parent name` above it
/// (`footfalls.md`'s parent walk); a matched row with an empty primary is
/// silent, not a reason to look further (`footfalls.md` #9).
///
/// The tables searched ([`footstep_tables`]): the explicit one
/// (`material_effects`, the walker's own). Halo 2 searches it alone, and
/// without one makes no footstep **[traced: a foot contact
/// (`halo2_tag_test` `0x8B0B60` → `0x8B22F0`) runs only for a biped whose
/// `material effects` is set, and goes through `0x61E280`, which hands
/// `0x61DA20` the object material `NONE` (`word_E82AB4` = `0xFFFF`), so
/// the object-material fallback after an explicit miss (`0x61D7D0`,
/// h2-world.md "Surface and object lookup") finds no material
/// (`0x5E87D0` answers `NONE` with none) and no row]**. The other titles
/// keep their traced rule: the explicit table alone, else the chain's
/// first. The action fallbacks (`13 → 14`, `20 → 19 → 16 → 15`, `17 →
/// 15`) are contact-only and not applied.
pub fn footstep_outcome(tags: &BackendTags, material_effects: Option<&str>, material: &str, action: usize, game: GameId) -> FootstepOutcome {
    footstep_lookup(tags, material_effects, material, action, game).0
}

/// [`footstep_outcome`] and the table its row came from (else the first
/// table searched), for [`footstep_parts`] to read the row's other slots
/// from the same table.
fn footstep_lookup(tags: &BackendTags, material_effects: Option<&str>, material: &str, action: usize, game: GameId) -> (FootstepOutcome, Option<String>) {
    if game == GameId::HaloCe {
        return (halo1_footstep_outcome(tags, material_effects, material, action), None);
    }
    let materials = global_materials(tags);
    // The material, then its parents (guarded against a loop).
    let chain = material_chain(&materials, material);
    let tables = footstep_tables(material_effects, &chain, &materials, game);
    if tables.is_empty() {
        let outcome = if materials.is_empty() && material_effects.is_none() { FootstepOutcome::MissingTag("globals\\globals".to_owned()) } else { FootstepOutcome::NoRow };
        return (outcome, None);
    }
    let names: Vec<&str> = if chain.is_empty() { vec![material] } else { chain.iter().map(|m| m.name.as_str()).collect() };
    for foot in &tables {
        let Ok(tag) = tags.read_tag_shared("material_effects", foot) else { return (FootstepOutcome::MissingTag(foot.clone()), Some(foot.clone())) };
        let Some(effect) = elements(&tag.root(), "effects").into_iter().nth(action) else { continue };
        let rows = elements(&effect, "sounds");
        for name in &names {
            if let Some(row) = rows.iter().find(|r| read_name(r, "material name").is_some_and(|n| n.eq_ignore_ascii_case(name))) {
                return (primary_outcome(row, "tag (effect or sound)"), Some(foot.clone()));
            }
        }
    }
    (FootstepOutcome::NoRow, tables.first().cloned())
}

/// Halo CE's footstep: the biped's `footsteps` table, its `materials` row
/// by material type.
fn halo1_footstep_outcome(tags: &BackendTags, material_effects: Option<&str>, material: &str, action: usize) -> FootstepOutcome {
    let Some(foot) = material_effects else { return FootstepOutcome::MissingTag("the biped's footsteps".to_owned()) };
    let Some(index) = HALO1_MATERIAL_TYPES.iter().position(|m| m.eq_ignore_ascii_case(material)) else { return FootstepOutcome::NoRow };
    let path = strip_extension(foot, "material_effects");
    let Ok(tag) = tags.read_tag_shared("material_effects", &path) else { return FootstepOutcome::MissingTag(path) };
    let Some(effect) = elements(&tag.root(), "effects").into_iter().nth(action) else { return FootstepOutcome::NoRow };
    let Some(row) = elements(&effect, "materials").into_iter().nth(index) else { return FootstepOutcome::NoRow };
    primary_outcome(&row, "sound")
}

/// The material effects table a Halo 2-on footstep searches
/// ([`footstep_outcome`]): the explicit one; without it, none in Halo 2,
/// the chain's first in the other titles.
fn footstep_tables(material_effects: Option<&str>, chain: &[&GlobalMaterial], materials: &[GlobalMaterial], game: GameId) -> Vec<String> {
    let mut tables: Vec<String> = material_effects.map(|foot| strip_extension(foot, "material_effects")).into_iter().collect();
    if tables.is_empty() && game != GameId::Halo2 {
        tables.extend(footstep_table_path(None, chain, materials));
    }
    tables
}

/// A matched footstep row's primary reference, typed.
fn primary_outcome(row: &TagStruct<'_>, field: &str) -> FootstepOutcome {
    match row.read_tag_ref_with_group(field) {
        Some((group, path)) if !path.is_empty() => primary_kind(group.to_be_bytes(), &path),
        _ => FootstepOutcome::EmptyPrimary,
    }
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

/// Every slot a foot contact submits for `material` and `action`, and the
/// typed outcome of the sound block's primary (for diagnostics).
///
/// **Halo 2 on** (footfalls.md; H4 `0x14050D920` / `0x14050E340`; H2 to
/// H2AMP share the layout): the `effects[action]` row of the material
/// effects holds a `sounds` and an `effects` block; the row matching the
/// material (or, failing it, a parent material, [`footstep_outcome`]'s
/// walk) gives three sound slots — primary, sweetener, secondary — and
/// three effect slots likewise. The sweetener slot is filled only when the
/// row's `sweetener mode` is `sweetener enabled` and the object has a
/// sweetener size: the global material's `sound sweetener` / `effect
/// sweetener` of that size, after the `globals` postprocess's inheritance
/// (`material_sweetener`: Halo 2, Halo 3, ODST, Reach, Halo 4 and H2AMP
/// honor the `sweetener inheritance flags` \[traced:
/// `sweetener_inheritance_flags_apply`\]). Each slot is submitted on its own: a `NONE` slot is skipped
/// and the others still play (no early exit). A sound slot that names an
/// effect or a looping sound is not played by the sound post (H4 hands it
/// over as a tag index unrerouted; whether the post rejects it was not
/// confirmed): it is left out here. An effect slot naming a non-effect is
/// left out likewise.
///
/// **Halo CE** has one slot: [`footstep_outcome`]'s sound.
///
/// `sweetener_size`: 0 small, 1 medium, 2 large (the object's `sweetener
/// size` as the object postprocess leaves it; `None`: no sweetener. Halo
/// 3, ODST, Reach, Halo 4 and H2AMP read `default` as medium, and Halo 2's
/// enum has no `default`: `sound_scene`'s `sweetener_size`, traced).
pub fn footstep_parts(tags: &BackendTags, material_effects: Option<&str>, material: &str, action: usize, game: GameId, sweetener_size: Option<usize>) -> (Vec<FootstepPart>, FootstepOutcome) {
    let (outcome, table) = footstep_lookup(tags, material_effects, material, action, game);
    if game == GameId::HaloCe {
        let parts = outcome.sound().map(|s| vec![FootstepPart { slot: 0, effect: false, tag: s.to_owned() }]).unwrap_or_default();
        return (parts, outcome);
    }
    let materials = global_materials(tags);
    let chain = material_chain(&materials, material);
    // The table the sound row came from ([`footstep_outcome`]).
    let Some(foot) = table else { return (Vec::new(), outcome) };
    let Ok(tag) = tags.read_tag_shared("material_effects", &foot) else { return (Vec::new(), outcome) };
    let Some(row) = elements(&tag.root(), "effects").into_iter().nth(action) else { return (Vec::new(), outcome) };
    let names: Vec<&str> = if chain.is_empty() { vec![material] } else { chain.iter().map(|m| m.name.as_str()).collect() };
    let mut parts = Vec::new();
    for (block, effect) in [("sounds", false), ("effects", true)] {
        let rows = elements(&row, block);
        let Some(matched) = names.iter().find_map(|name| rows.iter().find(|r| read_name(r, "material name").is_some_and(|n| n.eq_ignore_ascii_case(name)))) else { continue };
        let wanted = if effect { EFFECT } else { SOUND };
        let typed = |field: &str| -> Option<String> {
            let (group, path) = matched.read_tag_ref_with_group(field).filter(|(_, p)| !p.is_empty())?;
            (group.to_be_bytes() == wanted).then(|| strip_extension(&path, if effect { "effect" } else { "sound" }))
        };
        let sweetener = if sweetener_enabled(matched) {
            sweetener_size.and_then(|size| material_sweetener(&chain, effect, size, sweetener_inheritance_flags_apply(game)))
        } else {
            None
        };
        for (slot, tag) in [(0u8, typed("tag (effect or sound)")), (1, sweetener), (2, typed("secondary tag (effect or sound)"))] {
            if let Some(tag) = tag {
                parts.push(FootstepPart { slot, effect, tag });
            }
        }
    }
    (parts, outcome)
}

/// A row's `sweetener mode` is `sweetener enabled` (by option name).
fn sweetener_enabled(row: &TagStruct<'_>) -> bool {
    row.field("sweetener mode").is_some_and(|f| f.enum_is("sweetener enabled"))
}

/// Whether `game`'s `globals` postprocess honors the materials'
/// `sweetener inheritance flags`: Reach (360 `recursive_material_inherit`
/// `0x830B9DB8`), Halo 4 (360 `recursive_material_inherit` `0x82E93A70`,
/// from `game_globals_postprocess_materials` `0x82E93518`), and H2AMP
/// **\[traced: `halo2a_tag_test` `0x14010B840` (`recursive_material_inherit`:
/// called with the root `NONE` by `0x14010B290`, from the `globals`
/// postprocess `0x140109D90`) recurses from the roots down and, for each
/// of the 17 slots `k` of a material with a parent, copies the parent's
/// reference only when bit `k` of the material's `sweetener inheritance
/// flags` (material `+392`) is clear and its own slot is empty; the
/// footstep reads slot `size` (sounds) or `8 + size` (effects):
/// `0x14050A2D0`, material `+132 + 16·size` / `+260 + 16·size`\]**. Before
/// that loop H2AMP also fills a material's own empty `sound sweetener
/// (melee small|melee|melee large)` from its `sound sweetener
/// (small|medium|large)` and its `effect sweetener (melee)` from its
/// `effect sweetener (medium)`, each unless that slot's flag is set; no
/// footstep reads those slots.
///
/// Halo 2, Halo 3 and ODST resolve it the same way at tag load \[traced:
/// the `matg` postprocess fills each material's parent index, then walks
/// the materials from the roots down, and for each slot `k` copies the
/// parent's reference into the child when the child's `sweetener
/// inheritance flags` bit `k` is clear, the parent's slot is set and the
/// child's is empty. Halo 3 MCC `tool` `0x1407FC3B0` → `0x1407FC700` (17
/// slots from material `+0x40`, flags `+0x150`); ODST `atlas_tag_test`
/// `0x1403D46F0` → `0x1403D53F0` → `0x1403D5790` (the same); Halo 2
/// `halo2_tag_test` `0x4BEEF0` → `0x4BFB00` (14 slots from material
/// `+72`, flags `+296`)\]. Before that loop the walk copies a child's
/// medium sweeteners into its empty melee slots (Halo 3 and ODST also the
/// small and large into the melee small and large), which no footstep
/// slot reads. The kit tags leave those slots empty because the game fills
/// them: the Halo 3 cache build reads the result (360
/// `material_effect_find_effects` `0x82C22480` reads the surface
/// material's own slots).
fn sweetener_inheritance_flags_apply(game: GameId) -> bool {
    matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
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

/// The material effects tag a Halo 2-on footstep reads: the object's, else
/// the first global material of the chain that names one.
fn footstep_table_path(material_effects: Option<&str>, chain: &[&GlobalMaterial], materials: &[GlobalMaterial]) -> Option<String> {
    match material_effects {
        Some(foot) => Some(strip_extension(foot, "material_effects")),
        None => chain.iter().find_map(|m| m.material_effects.clone()).filter(|_| !materials.is_empty()),
    }
}

// ---- effects ----

/// One sound an effect can make: an event's sound part (`snd!`) or a looping
/// sound (`lsnd`) it holds while alive.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectSound {
    /// The effect tag that holds the part (a nested effect's own path).
    pub effect: String,
    /// The event; for a loop slot the event it is bound to (`bind scale to
    /// event`), `u16::MAX` when unbound.
    pub event: u16,
    /// The part; for a loop slot its ordinal.
    pub part: u16,
    pub sound: String,
    /// `sound_looping` held for the effect's life (a loop slot), rather than
    /// a one-shot `sound`.
    pub looping: bool,
    /// The marker or location it plays at.
    pub location: Option<String>,
    /// Seconds after the event starts (for a nested effect's sound, plus the
    /// delays of the events above it that create the child).
    pub delay_s: (f32, f32),
    /// The effects above this one, root first; empty for the root effect's
    /// own sounds. A nested row plays only when the simulation creates that
    /// child.
    pub via: Vec<String>,
    /// A one-shot part dispatched detached, in world space: it plays where
    /// its location was when it fired and stays there while the owner moves
    /// (h2amp-emp.md #3: H2AMP's part bit 1, the kit's `offset origin away
    /// from geometry (lights)`, sends the request down the world-space path
    /// `0x14020d460` instead of the attached `0x140208ed0`; flipping only
    /// that bit reversed the routing; see [`effect_part_world_space`]).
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

/// Whether an effect part with `flags` (option names) is dispatched in
/// world space for `game`.
///
/// - Halo 4 / H2AMP: part bit 1, named `offset origin away from geometry
///   (lights)` (h2amp-emp.md: measured on H2AMP). Traced in H4: the effect
///   part loop `0x14037BCC0` passes `event_generate_part` (`0x14037A7B0`)
///   a "detached" argument that is the part's `never attached to object`
///   (`0x14037C27F`) and is set after the `offset origin away from
///   geometry (lights)` offset (`0x14037C308`); with it, or with no object,
///   the `snd!` part takes the world post (`0x14037BC04`), else the
///   object's emitter or the object impulse (`0x14037BB3E` –
///   `0x14037BBFD`). H2AMP `0x140377950` has the same branch
///   (`0x140378CCF` – `0x140378D9D`).
/// - Reach: the same rule (traced). `event_generate_parts` (360
///   `0x82EB4108`; MCC `0x140375B30`) starts the detached argument as the
///   part's `never attached to object` (`flags & 4`) and
///   sets it after the `offset origin away from geometry (lights)`
///   (`flags & 2`) unobstructed-point offset; `event_generate_part` (360
///   `0x82EB4FB8`; MCC `0x140374BC0`) sends a `snd!` part with it, or with
///   no object, to `unattached_impulse_sound_new` (`0x1401FAD40`), else to
///   `object_impulse_sound_new` (`0x1401F5BC0`).
/// - Halo 3 and ODST: the same rule [traced: Halo 3 360
///   `0x829F4460` (Ares `effects.cpp` `event_generate_parts`: the
///   detached argument starts as part flag bit 2 and is set after the bit 1
///   unobstructed-point offset) → `0x829F4E18`; Halo 3 MCC `0x180153E34` →
///   `event_generate_part` `0x180154288` (`snd!`: no object or detached →
///   unattached impulse); ODST `0x140499AF0` → `0x140498D90`
///   (`0x1404BB8F0` unattached, else `0x1404B7840`)].
/// - Other titles with it: `never attached to object`.
pub fn effect_part_world_space(game: GameId, flags: &[String]) -> bool {
    let has = |name: &str| flags.iter().any(|f| f.eq_ignore_ascii_case(name));
    has("never attached to object") || (matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) && has("offset origin away from geometry (lights)"))
}

/// A nested effect a part names.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectChild {
    pub event: u16,
    pub part: u16,
    pub effect: String,
    /// The creating event's delay.
    pub delay_s: (f32, f32),
}

/// What one effect tag holds before nested effects are expanded.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EffectNode {
    pub sounds: Vec<EffectSound>,
    pub children: Vec<EffectChild>,
    pub notes: Vec<String>,
}

/// The most effects on one chain from the root ([`expand_effect_sounds`]).
pub const EFFECT_MAX_DEPTH: usize = 8;
/// The most nested effects one expansion reads.
pub const EFFECT_MAX_EXPANSIONS: usize = 256;

/// Expand `root`'s sounds and those of the effects its parts name, depth
/// first in authored order. A child already on its own chain is a cycle and
/// is not entered; a chain is at most `max_depth` effects long; at most
/// `max_expansions` children are entered in all. The same child named by two
/// parts is entered twice (two parts create two instances). Each guard that
/// stops an expansion leaves a note.
pub fn expand_effect_sounds(root: &str, load: &mut dyn FnMut(&str) -> Result<EffectNode, String>, max_depth: usize, max_expansions: usize) -> (Vec<EffectSound>, Vec<String>) {
    let mut sounds = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut expansions = 0usize;
    let mut capped = false;
    // (effect, the effects above it, the delay its creating events add)
    let mut stack: Vec<(String, Vec<String>, (f32, f32))> = vec![(root.to_owned(), Vec::new(), (0.0, 0.0))];
    while let Some((effect, via, offset)) = stack.pop() {
        let node = match load(&effect) {
            Ok(node) => node,
            Err(error) => {
                notes.push(format!("effect {effect}: {error}"));
                continue;
            }
        };
        notes.extend(node.notes.iter().map(|n| format!("effect {effect}: {n}")));
        for sound in &node.sounds {
            let mut sound = sound.clone();
            sound.delay_s = (sound.delay_s.0 + offset.0, sound.delay_s.1 + offset.1);
            sound.via.clone_from(&via);
            sounds.push(sound);
        }
        let mut chain = via;
        chain.push(effect.clone());
        let mut children = Vec::new();
        for child in &node.children {
            if chain.iter().any(|above| same_path(above, &child.effect)) {
                notes.push(format!("effect {effect}: event {} part {} names {}, already above it; the cycle is not followed", child.event, child.part, child.effect));
                continue;
            }
            if chain.len() >= max_depth {
                notes.push(format!("effect {effect}: event {} part {} names {} past the nesting limit of {max_depth}; not followed", child.event, child.part, child.effect));
                continue;
            }
            if expansions >= max_expansions {
                if !capped {
                    notes.push(format!("effect {root}: more than {max_expansions} nested effects; the rest are not followed"));
                    capped = true;
                }
                continue;
            }
            expansions += 1;
            children.push((child.effect.clone(), chain.clone(), (offset.0 + child.delay_s.0, offset.1 + child.delay_s.1)));
        }
        // Reversed onto the stack so the first child is expanded first.
        stack.extend(children.into_iter().rev());
    }
    let mut seen = HashSet::new();
    notes.retain(|n| seen.insert(n.clone()));
    (sounds, notes)
}

/// One effect tag's sound parts, loop slots and nested effects.
fn read_effect_node(tags: &BackendTags, path: &str) -> Result<EffectNode, String> {
    let tag = tags.read_tag_shared("effect", path).map_err(|e| e.to_string())?;
    let root = tag.root();
    let mut node = EffectNode::default();
    let locations: Vec<Option<String>> = elements(&root, "locations").iter().map(|l| read_name(l, "marker name")).collect();
    let location_of = |index: Option<i32>| -> Option<String> { index.and_then(|i| usize::try_from(i).ok()).and_then(|i| locations.get(i).cloned().flatten()) };
    for (event_index, event) in elements(&root, "events").iter().enumerate() {
        let Ok(event_index) = u16::try_from(event_index) else { break };
        // The effect postprocess deletes events and parts marked `disabled
        // for debugging` (Halo 3 / ODST MCC tool.exe `effect_validate_events`
        // 0x140A82D60, `effect_validate_event_parts` 0x140A82B20; Reach's
        // scrubber `scrub_event_parts` 0x830824A0; the flag exists from
        // Halo 3 on): ODST `lightning_bolts_constant` parts 1 and 2, H4
        // `storm_hologram_spawn` parts 1 and 4 make no sound.
        if flag_names(event, "flags").iter().any(|f| f.eq_ignore_ascii_case("disabled for debugging")) {
            node.notes.push(format!("event {event_index} is disabled for debugging (deleted by the effect postprocess)"));
            continue;
        }
        let delay = event.read_real_bounds("delay bounds");
        let delay_s = (delay.lower, delay.upper);
        for (part_index, part) in elements(event, "parts").iter().enumerate() {
            let Ok(part_index) = u16::try_from(part_index) else { break };
            let part_flags = flag_names(part, "flags");
            if part_flags.iter().any(|f| f.eq_ignore_ascii_case("disabled for debugging")) {
                continue;
            }
            let Some((group, reference)) = part.read_tag_ref_with_group("type").filter(|(_, p)| !p.is_empty()) else { continue };
            let location = location_of(read_i32(part, "location"));
            let (looping, extension) = match group.to_be_bytes() {
                SOUND => (false, "sound"),
                SOUND_LOOPING => (true, "sound_looping"),
                EFFECT => {
                    node.children.push(EffectChild { event: event_index, part: part_index, effect: strip_extension(&reference, "effect"), delay_s });
                    continue;
                }
                _ => continue,
            };
            node.sounds.push(EffectSound {
                effect: path.to_owned(),
                event: event_index,
                part: part_index,
                sound: strip_extension(&reference, extension),
                looping,
                location,
                delay_s,
                via: Vec::new(),
                world_space: !looping && effect_part_world_space(tags.game(), &part_flags),
                type_scales: ["A scales values", "B scales values"].map(|field| !looping && flag_names(part, field).iter().any(|f| f.eq_ignore_ascii_case("type-specific scale"))),
            });
        }
    }
    // Loop slots: Reach on a `looping sounds` block, Halo 2 – ODST one slot
    // at the root.
    let slots: Vec<TagStruct<'_>> = if root.field("looping sounds").is_some() { elements(&root, "looping sounds") } else { vec![root] };
    for (slot, holder) in slots.iter().enumerate() {
        let Ok(slot) = u16::try_from(slot) else { break };
        let Some(looping) = reference_of(holder, "looping sound", SOUND_LOOPING, "sound_looping") else { continue };
        let location_index = read_i32(holder, "location");
        let location = location_of(location_index);
        if location.is_none() && !location_index.and_then(|i| usize::try_from(i).ok()).is_some_and(|i| i < locations.len()) {
            // Location NONE fails the source resolution: no loop plays
            // (effect-producers.md #9).
            node.notes.push(format!("MissingMarker: loop slot {slot} ({looping}) has no valid location; the game fails its source resolution and plays no loop (effect-producers.md)"));
            continue;
        }
        let event = read_i32(holder, "bind scale to event").and_then(|e| u16::try_from(e).ok()).unwrap_or(u16::MAX);
        node.sounds.push(EffectSound { effect: path.to_owned(), event, part: slot, sound: looping, looping: true, location, delay_s: (0.0, 0.0), via: Vec::new(), world_space: false, type_scales: [false; 2] });
    }
    Ok(node)
}

/// Every sound an effect can make, nested effects expanded with cycle and
/// expansion guards.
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
pub fn read_effect_sounds(tags: &BackendTags, effect: &str) -> (Vec<EffectSound>, Vec<String>) {
    let mut cache: HashMap<String, Result<EffectNode, String>> = HashMap::new();
    let mut load = |path: &str| -> Result<EffectNode, String> { cache.entry(normalize_tag_path(path)).or_insert_with(|| read_effect_node(tags, path)).clone() };
    let root = strip_extension(effect, "effect");
    let (sounds, mut notes) = expand_effect_sounds(&root, &mut load, EFFECT_MAX_DEPTH, EFFECT_MAX_EXPANSIONS);
    if matches!(tags.game(), GameId::Halo3 | GameId::Halo3Odst) && sounds.iter().any(|s| !s.via.is_empty()) {
        notes.push(format!(
            "effect {root}: nested effect parts are listed for preparation only; Halo 3 / ODST's part switch does not create the child (effect-producers.md)"
        ));
    }
    (sounds, notes)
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

const DEVICE_GROUPS: [&str; 3] = ["device_machine", "device_control", "device_terminal"];

/// A device tag's sounds. `device` is a tag path; its extension, when given,
/// names the group, else machine, control and terminal are tried in turn.
/// A device that does not read has none.
pub fn read_device_sounds(tags: &BackendTags, device: &str) -> DeviceSounds {
    let mut out = DeviceSounds::default();
    let named = DEVICE_GROUPS.iter().find(|g| device.rsplit_once('.').is_some_and(|(_, ext)| ext.eq_ignore_ascii_case(g)));
    let tag = match named {
        Some(group) => tags.read_tag_shared(group, &strip_extension(device, group)).ok(),
        None => DEVICE_GROUPS.iter().find_map(|g| tags.read_tag_shared(g, device).ok()),
    };
    let Some(tag) = tag else { return out };
    let root = tag.root();
    if let Some(device_struct) = holder(root, "delay time", 2) {
        out.delay_s = device_struct.read_real("delay time").map(|s| if s.is_finite() { s.max(0.0) } else { 0.0 });
        out.transition_s = device_struct.read_real("position transition time").map(|s| if s.is_finite() { s.max(0.0) } else { 0.0 });
        out.acceleration_s = device_struct.read_real("position acceleration time").map(|s| if s.is_finite() { s.max(0.0) } else { 0.0 });
    }
    if let Some(device_struct) = holder(root, "open (up)", 2) {
        for (field, edge) in DEVICE_EDGES {
            let Some((group, path)) = device_struct.read_tag_ref_with_group(field).filter(|(_, p)| !p.is_empty()) else { continue };
            match group.to_be_bytes() {
                SOUND => {
                    let sound = Some(strip_extension(&path, "sound"));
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
                EFFECT => out.effects.push((edge.to_owned(), strip_extension(&path, "effect"))),
                _ => {}
            }
        }
    }
    for (field, edge) in DEVICE_OTHER_EDGES {
        let Some(owner) = holder(root, field, 1) else { continue };
        let Some((group, path)) = owner.read_tag_ref_with_group(field).filter(|(_, p)| !p.is_empty()) else { continue };
        match &group.to_be_bytes() {
            &SOUND => out.other.push((edge.to_owned(), strip_extension(&path, "sound"))),
            &EFFECT => out.effects.push((edge.to_owned(), strip_extension(&path, "effect"))),
            b"scmb" => out.notes.push(device_combiner_note(device, field, &strip_extension(&path, "sound_combiner"))),
            _ => {}
        }
    }
    out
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
/// - Halo 2 on: per-second rates, `1 / max(t, 1/30)` (0 for a time of 0,
///   [`crate::devices::devices::device_position_velocity`]) and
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
            velocity_max: crate::devices::devices::device_position_velocity(t),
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
pub fn impulse_piece(request: &ImpulseRequest, game: GameId, history: &mut PermutationHistory, random: &mut SoundRandom) -> Result<Piece, SilenceReason> {
    impulse_piece_promoted(request, game, history, random, None).map(|(piece, _)| piece)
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
pub fn impulse_piece_promoted(request: &ImpulseRequest, game: GameId, history: &mut PermutationHistory, random: &mut SoundRandom, promotion: Option<(&mut PromotionState, i64)>) -> Result<(Piece, i8), SilenceReason> {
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
    let chosen = choose_permutation(&request.sound, &selection, history, random)?;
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

    fn sound(effect: &str, delay: f32) -> EffectSound {
        EffectSound { effect: effect.to_owned(), event: 0, part: 0, sound: format!("{effect}.snd"), looping: false, location: None, delay_s: (delay, delay), via: Vec::new(), world_space: false, type_scales: [false; 2] }
    }

    #[test]
    fn detached_parts_by_title_and_flag() {
        let flags = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
        let lights = flags(&["offset origin away from geometry (lights)"]);
        assert!(effect_part_world_space(GameId::Halo2Amp, &lights), "h2amp-emp.md: bit 1 routes to the world-space path");
        assert!(effect_part_world_space(GameId::Halo4, &lights));
        assert!(effect_part_world_space(GameId::HaloReach, &lights), "Reach event_generate_parts (0x140375B30) sets the detached argument after the lights offset");
        assert!(effect_part_world_space(GameId::Halo3, &lights), "Halo 3 event_generate_parts (MCC 0x180153E34) sets the detached argument after the lights offset");
        assert!(effect_part_world_space(GameId::Halo3Odst, &lights), "ODST 0x140499AF0 sets the detached argument after the lights offset");
        assert!(effect_part_world_space(GameId::HaloReach, &flags(&["Never Attached To Object"])));
        assert!(!effect_part_world_space(GameId::Halo2Amp, &flags(&["face down regardless of location (decals)"])));
    }

    fn child(effect: &str, delay: f32) -> EffectChild {
        EffectChild { event: 0, part: 1, effect: effect.to_owned(), delay_s: (delay, delay) }
    }

    fn run(nodes: &HashMap<&str, EffectNode>, root: &str, depth: usize, cap: usize) -> (Vec<EffectSound>, Vec<String>) {
        let mut load = |path: &str| -> Result<EffectNode, String> { nodes.get(path).cloned().ok_or_else(|| "missing".to_owned()) };
        expand_effect_sounds(root, &mut load, depth, cap)
    }

    #[test]
    fn nested_effects_expand_with_their_chain_and_delay() {
        let mut nodes = HashMap::new();
        nodes.insert("a", EffectNode { sounds: vec![sound("a", 0.0)], children: vec![child("b", 0.5), child("b", 1.0)], notes: Vec::new() });
        nodes.insert("b", EffectNode { sounds: vec![sound("b", 0.25)], children: Vec::new(), notes: Vec::new() });
        let (sounds, notes) = run(&nodes, "a", EFFECT_MAX_DEPTH, EFFECT_MAX_EXPANSIONS);
        assert!(notes.is_empty(), "{notes:?}");
        // The child named by two parts is two instances.
        assert_eq!(sounds.len(), 3);
        assert_eq!(sounds[1].via, vec!["a".to_owned()]);
        assert_eq!(sounds[1].delay_s, (0.75, 0.75));
        assert_eq!(sounds[2].delay_s, (1.25, 1.25));
    }

    #[test]
    fn cycles_depth_and_expansion_count_are_guarded() {
        // A self-link and a two-step cycle.
        let mut nodes = HashMap::new();
        nodes.insert("a", EffectNode { sounds: vec![sound("a", 0.0)], children: vec![child("a", 0.0), child("b", 0.0)], notes: Vec::new() });
        nodes.insert("b", EffectNode { sounds: vec![sound("b", 0.0)], children: vec![child("A", 0.0)], notes: Vec::new() });
        let (sounds, notes) = run(&nodes, "a", EFFECT_MAX_DEPTH, EFFECT_MAX_EXPANSIONS);
        assert_eq!(sounds.len(), 2);
        assert_eq!(notes.len(), 2, "{notes:?}");

        // An endless chain: c0 → c1 → … stops at the depth limit.
        let names: Vec<String> = (0..20).map(|i| format!("c{i}")).collect();
        let mut chain = HashMap::new();
        for pair in names.windows(2) {
            chain.insert(pair[0].as_str(), EffectNode { sounds: vec![sound(&pair[0], 0.0)], children: vec![child(&pair[1], 0.0)], notes: Vec::new() });
        }
        let (sounds, notes) = run(&chain, "c0", 4, EFFECT_MAX_EXPANSIONS);
        assert_eq!(sounds.len(), 4);
        assert_eq!(notes.len(), 1);

        // A wide fan-out stops at the expansion cap, with one note.
        let mut wide = HashMap::new();
        wide.insert("root", EffectNode { sounds: Vec::new(), children: (0..10).map(|_| child("leaf", 0.0)).collect(), notes: Vec::new() });
        wide.insert("leaf", EffectNode { sounds: vec![sound("leaf", 0.0)], children: Vec::new(), notes: Vec::new() });
        let (sounds, notes) = run(&wide, "root", EFFECT_MAX_DEPTH, 3);
        assert_eq!(sounds.len(), 3);
        assert_eq!(notes.len(), 1);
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
        let tags = BackendTags::documents_only(GameId::Halo4);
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
        use crate::tag_files::test_kits::{definitions_root, kit_source, tags_under};
        use std::sync::Arc;
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(source) = kit_source(game) else { continue };
            let tags = BackendTags::new(Arc::new(source), game, &definitions_root());
            let root = tags.tags().to_path_buf();
            let mut resolved = 0usize;
            for graph in tags_under(&root, &root, "model_animation_graph") {
                let sounds = read_animation_sounds(&tags, &graph);
                resolved += sounds.cues.iter().filter(|c| c.flags.iter().any(|f| f.starts_with(COMBINER_CUE_PREFIX))).count();
            }
            eprintln!("{game:?}: {resolved} animation cues resolved through a sound_combiner");
        }
    }

    /// Kit: Halo 2's legacy-mode exemption is `custom references[1]` of the
    /// globals (`0x4D1A50`), a sound when it is anything.
    #[test]
    fn kit_halo2_legacy_exempt_sound_is_a_custom_reference() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let kit = BackendTags::kit_folder(GameId::Halo2, tags, blam_tags::test_kits::definitions_root());
        if let Some(path) = halo2_legacy_exempt_sound(&kit) {
            assert!(!path.is_empty() && !path.ends_with(".sound"), "{path}");
        }
        let other = BackendTags::documents_only(GameId::Halo3);
        assert_eq!(halo2_legacy_exempt_sound(&other), None);
    }

    /// Kit: a50's `small door` waits 0.5 s before it moves (device-edges.md:
    /// Sapien converts it to 15 ticks) and names its delay cue.
    #[test]
    fn kit_halo1_small_door_reads_its_authored_delay() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else { return };
        let kit = BackendTags::kit_folder(GameId::HaloCe, tags, blam_tags::test_kits::definitions_root());
        let door = read_device_sounds(&kit, "levels\\a50\\devices\\small door\\small door.device_machine");
        assert_eq!(door.delay_s, Some(0.5), "{door:?}");
        // 1 s each for position transition and acceleration (device-edges.md):
        // the native run arrives 28 ticks after motion starts.
        assert_eq!((door.transition_s, door.acceleration_s), (Some(1.0), Some(1.0)), "{door:?}");
        assert_eq!(device_arrival_ticks(GameId::HaloCe, door.transition_s.unwrap_or(0.0), door.acceleration_s.unwrap_or(0.0), 30.0), Some(28));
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

    /// Kit: CE footsteps resolve through the biped's `footsteps` table
    /// (water is slot 28), and a missing table is a `MissingTag`, not a
    /// silent `None`.
    #[test]
    fn kit_halo1_footstep_outcomes() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else { return };
        let kit = BackendTags::kit_folder(GameId::HaloCe, tags, blam_tags::test_kits::definitions_root());
        assert!(matches!(footstep_outcome(&kit, None, "water", 0, GameId::HaloCe), FootstepOutcome::MissingTag(_)));
        assert_eq!(footstep_outcome(&kit, Some("globals\\cyborg"), "not a material", 0, GameId::HaloCe), FootstepOutcome::NoRow);
        let water = footstep_outcome(&kit, Some("globals\\cyborg"), "water", 0, GameId::HaloCe);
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
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let kit = BackendTags::kit_folder(GameId::Halo2, tags, blam_tags::test_kits::definitions_root());
        let glass = Some("effects\\materials\\brittle\\glass");
        let plastic = Some("effects\\materials\\tough\\inorganic_plastic");
        let rubber = FootstepOutcome::Sound("sound\\materials\\tough\\rubber\\rubber_small".to_owned());
        assert_eq!(footstep_lookup(&kit, plastic, "default_material", 10, GameId::Halo2).0, rubber, "the row is in the material's table");
        assert_eq!(footstep_lookup(&kit, glass, "default_material", 10, GameId::Halo2), (FootstepOutcome::NoRow, Some("effects\\materials\\brittle\\glass".to_owned())));
        assert_eq!(footstep_outcome(&kit, glass, "default_material", 10, GameId::Halo3), FootstepOutcome::NoRow);
        let (parts, outcome) = footstep_parts(&kit, glass, "default_material", 10, GameId::Halo2, None);
        assert_eq!(outcome, FootstepOutcome::NoRow);
        assert!(!parts.iter().any(|p| p.tag.eq_ignore_ascii_case("sound\\materials\\tough\\rubber\\rubber_small")), "{parts:?}");
        assert_eq!(footstep_outcome(&kit, None, "default_material", 10, GameId::Halo2), FootstepOutcome::NoRow, "no table, no footstep");
    }

    fn material(name: &str, parent: Option<&str>, foot: Option<&str>) -> GlobalMaterial {
        GlobalMaterial { name: name.to_owned(), parent: parent.map(str::to_owned), material_effects: foot.map(str::to_owned), sound_sweeteners: [None, None, None], effect_sweeteners: [None, None, None], sound_sweeteners_not_inherited: [false; 3], effect_sweeteners_not_inherited: [false; 3] }
    }

    #[test]
    fn sweeteners_inherit_down_the_chain_unless_the_flag_blocks_them() {
        // Halo 4 360 recursive_material_inherit 0x82E93A70: a child keeps
        // its own sweetener, takes its parent's into an empty slot, and
        // takes nothing for a slot whose inheritance flag is set.
        let mut root = material("stone", None, None);
        root.sound_sweeteners = [Some("s\\small".into()), Some("s\\medium".into()), None];
        root.effect_sweeteners = [None, Some("e\\medium".into()), None];
        let mut middle = material("gravel", Some("stone"), None);
        middle.sound_sweeteners_not_inherited = [true, false, false];
        let mut leaf = material("pebbles", Some("gravel"), None);
        leaf.sound_sweeteners = [None, Some("own\\medium".into()), None];
        let materials = [root, middle, leaf];
        let chain = material_chain(&materials, "pebbles");
        assert_eq!(material_sweetener(&chain, false, 1, true).as_deref(), Some("own\\medium"), "its own slot");
        assert_eq!(material_sweetener(&chain, true, 1, true).as_deref(), Some("e\\medium"), "two levels up");
        assert_eq!(material_sweetener(&chain, false, 0, true), None, "gravel's flag blocks stone's small sweetener for it and its children");
        assert_eq!(material_sweetener(&chain, false, 0, false).as_deref(), Some("s\\small"), "titles without the flags walk the chain");
        assert_eq!(material_sweetener(&chain, false, 2, true), None);
        assert!(sweetener_inheritance_flags_apply(GameId::Halo2Amp), "H2AMP 0x14010B840 tests the flags");
    }

    #[test]
    fn halo2_halo3_and_odst_honor_the_sweetener_inheritance_flags() {
        // The `matg` postprocess's top-down walk (Halo 3 MCC tool
        // 0x1407FC700, ODST atlas_tag_test 0x1403D5790, Halo 2
        // halo2_tag_test 0x4BFB00) skips a slot whose inheritance flag is
        // set, so a flagged child with an empty slot has no sweetener.
        let mut root = material("stone", None, None);
        root.sound_sweeteners = [Some("s\\small".into()), None, None];
        let mut leaf = material("gravel", Some("stone"), None);
        leaf.sound_sweeteners_not_inherited = [true, false, false];
        let materials = [root, leaf];
        let chain = material_chain(&materials, "gravel");
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            assert!(sweetener_inheritance_flags_apply(game), "{game:?}");
            assert_eq!(material_sweetener(&chain, false, 0, sweetener_inheritance_flags_apply(game)), None, "{game:?}");
        }
    }

    #[test]
    fn the_material_chain_walks_parents_and_stops_on_a_loop() {
        let materials = [material("grass", Some("dirt"), None), material("dirt", Some("grass"), Some("fx\\foot")), material("stone", None, None)];
        let chain = material_chain(&materials, "GRASS");
        assert_eq!(chain.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), vec!["grass", "dirt"]);
        // The object's table wins; else the first material of the chain naming one.
        assert_eq!(footstep_table_path(Some("objects\\b.material_effects"), &chain, &materials).as_deref(), Some("objects\\b"));
        assert_eq!(footstep_table_path(None, &chain, &materials).as_deref(), Some("fx\\foot"));
        assert_eq!(footstep_table_path(None, &material_chain(&materials, "stone"), &materials), None);
        assert!(material_chain(&materials, "unknown").is_empty());
    }

    /// Kit: a Halo 3 footstep submits every non-NONE slot of its rows, each
    /// typed by its block (sounds post, effects run), never a NONE slot.
    #[test]
    fn kit_halo3_footstep_parts_skip_none_and_keep_the_rest() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H3EK") else { return };
        let kit = BackendTags::kit_folder(GameId::Halo3, tags, blam_tags::test_kits::definitions_root());
        // footfalls.md: a footstep reads the walker's own response table, the
        // biped's (nested) `object/material effects`, as the plan does; the
        // global materials' tables carry no walk rows in this kit.
        let biped = kit.read_tag("biped", "objects\\characters\\masterchief\\masterchief").expect("the Master Chief biped");
        fn table(s: &blam_tags::TagStruct<'_>, depth: usize) -> Option<String> {
            if let Some((_, path)) = s.read_tag_ref_with_group("material effects").filter(|(_, p)| !p.is_empty()) {
                return Some(path);
            }
            if depth == 0 {
                return None;
            }
            s.fields().filter_map(|f| f.as_struct()).find_map(|inner| table(&inner, depth - 1))
        }
        let own = table(&biped.root(), 4).expect("the biped names its material effects");
        let materials = footstep_materials(&kit, GameId::Halo3);
        let mut any = false;
        for material in materials.iter().take(40) {
            let (parts, outcome) = footstep_parts(&kit, Some(&own), material, 0, GameId::Halo3, Some(1));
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
