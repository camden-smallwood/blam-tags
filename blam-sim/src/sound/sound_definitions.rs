//! Ares `sound/sound_definitions`: a `sound` (`snd!`) tag as the sound
//! engine uses it — its class, distances, scale modifiers, pitch ranges and
//! permutations, and where each permutation's recording lies. One runtime
//! form ([`SoundDefinition`]) per tag, language and edition: made once,
//! immutable, shared by every scene and player that names the sound. It
//! holds no samples, only their places in the tag
//! ([`crate::sound::sound_media::TagSamples`]).
//!
//! Readers per game live beside this file (`sound_definitions_halo1`,
//! `_halo2`, and the gen3 reader here for Halo 3, ODST and Reach); Halo 4
//! and H2AMP sounds name Wwise events ([`SoundDefinition::events`]). What a
//! game changes in the tag when it loads is done on the form
//! (`sound_postprocess`): the tag stays as stored, for the editor.
//! The permutation selector is [`crate::sound::sound_permutations`].

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{TagBlock, TagField, TagFieldData, TagFieldType, TagFile, TagKey, TagLoadError, TagOptions, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::sound::sound_classes::{SoundTables, class_is_multilingual, reach_class_keeps_every_language};
use crate::sound::sound_ids::{MediaId, StableHasher};
use crate::sound::sound_media::{MediaRef, MediaSource, ReachChunk, ResourceStamp};
use crate::sound::{sound_definitions_halo1, sound_definitions_halo2};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// A sound's flags the engine reads (by option name; layouts differ).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SoundFlags {
    /// `always spatialize`.
    pub always_spatialize: bool,
    /// `never obstruct`.
    pub never_obstruct: bool,
    /// `use huge sound transmission` (Halo 2 flags bit 5, `0x20`; Halo 3 /
    /// ODST bit 4, `0x10`): with the class flag `use huge transmission`,
    /// the source takes the large-source branch (Halo 2: the cluster path
    /// in place of the ray, `halo2_tag_test` `0x4337F0`; Halo 3 / ODST:
    /// the room-distance formula with the dead band, `0x1800AD3A8` /
    /// `0x14033D9C0`; research wave 9, g0:27).
    pub use_huge_transmission: bool,
    /// `link count to owner unit`.
    pub link_count_to_owner_unit: bool,
    /// `pitch range is language` (Halo 2 on).
    pub pitch_range_is_language: bool,
    /// `don't use sound class speaker flag`.
    pub dont_use_class_speaker_flag: bool,
    /// `don't use lipsync data`.
    pub dont_use_lipsync: bool,
    /// Halo CE `split long sound into permutations` (the chained pieces).
    pub split_long_sound: bool,
    /// Halo 2: the sound's own min distance is replaced by its class's
    /// (`0x1000` at +16, read by option name).
    pub use_class_minimum_distance: bool,
    /// Halo 2: the max distance by its class's (`0x2000`).
    pub use_class_maximum_distance: bool,
    /// Halo 2 legacy-only / remastered-only marks (impulse layout).
    pub legacy_only: bool,
    pub remastered_only: bool,
    /// Reach `play permutations in order` (`0x1000`; the first one is drawn
    /// at random): what a caller passes as
    /// [`crate::sound::sound_permutations::SelectionRequest::in_order`].
    pub play_permutations_in_order: bool,
    /// `instant sound propagation` (Halo 3 on, and the Halo 4 / H2AMP event
    /// flags; Ares `_sound_definition_infinite_speed_of_sound`): an impulse
    /// of this sound has no travel delay (classic.md §4: the delay is
    /// `trunc(distance · 8.96470642)` ms "unless instantaneous"; audit
    /// group 0 classic #25). Halo CE and Halo 2 name no such flag.
    pub instant_propagation: bool,
    /// `fake spatialization with distance` (Halo 3, ODST, Reach `sound`
    /// flags; read by option name, absent elsewhere): a one-shot of this
    /// sound plays without the `3d` playback bit, so it is not panned and
    /// takes no Doppler, though it still fades with distance. Ares
    /// `game_sound.cpp:4019–4030` builds an impulse's playback flags as
    /// first person + 3d only when the source is spatialized **and** the
    /// definition lacks `_sound_definition_fake_spatialization_with_distance_bit`;
    /// `sound_manager.cpp:3779–3791` adds Doppler only under the 3d bit
    /// (reach-moving-loop.md: "A cleared Doppler flag bypasses it";
    /// `verify_reach_moving_loop.py` clears voice +8 bit 1). A loop's
    /// component sounds take the loop's own flag instead (Ares
    /// `game_sound.cpp:4189–4192`); see
    /// [`crate::sound::game_sound_spatialization::VoiceSelection`].
    pub fake_spatialization_with_distance: bool,
    /// Halo 4 / H2AMP `radio combo voice` (event-layout `flags` bit 16,
    /// `0x10000`; read by option name): `0x1400D0EC0` → `0x14034BEC0` sets
    /// the playing emitter's flag `0x100`, and the speaker-matrix callback
    /// fades its rear gain over listener distance 30 → 40 (research wave 9,
    /// g0:44; the world publishes [`crate::sound::sound_commands::SoundOp::SetRadioCombo`]).
    pub radio_combo_voice: bool,
    /// Halo 4 / H2AMP `ignore node transform` (`SoundEventDefinitionFlags`;
    /// read by option name): the object impulse's location takes the given
    /// point as a world point rather than transforming it by the marker's
    /// node (H4 `0x14020D140`, H2AMP `0x140208DD0`, location bit 0, read by
    /// the callback table's slot 0: H4 `0x1402036D0`, H2AMP `0x1401FF2F0`;
    /// see [`crate::sound::sound_combiners::impulse_world_point`]).
    pub ignore_node_transform: bool,
    /// Halo 4 / H2AMP `has lipsync data` (`SoundEventDefinitionFlags`; read
    /// by option name; the stored bit, set in the kits' dialog tags): the
    /// animation cue callback (H4 `0x140E3B3A0`, H2AMP `0x140E3A450`) tests
    /// the sign of the definition's first byte, `tag_get('snd!') >= 0`, and
    /// posts on the object's emitter only when it is clear; with it set the
    /// cue goes through the object impulse (H4 `0x14020D230`, H2AMP
    /// `0x140208ED0`) even on an object with an emitter
    /// ([`crate::sound::game_sound::cue_post`]).
    pub has_lipsync_data: bool,
}

/// `sound_playback_parameters` (Halo 3 on; Halo CE and Halo 2 keep the
/// same fields at the root): how loud, how far and how it points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundPlayback {
    /// As stored; `None` when the field is absent or zero. A negative value
    /// is kept: Reach's overlay replaces on any nonzero field
    /// ([`crate::sound::game_sound_spatialization::reach_distance_parameters`],
    /// `0x140263140`), while every title's bounds
    /// ([`crate::sound::game_sound_spatialization::sound_distance_bounds`])
    /// take a nonpositive one as unset (the class default applies, spec:
    /// native.md §1).
    pub minimum_distance: Option<f32>,
    pub maximum_distance: Option<f32>,
    pub skip_fraction_modifier: f32,
    /// `gain base` dB.
    pub gain_base_db: f32,
    /// `gain variance` dB (a random draw in `±variance`).
    pub gain_variance_db: f32,
    /// `random pitch bounds` cents.
    pub random_pitch_bounds: (f32, f32),
    /// `maximum bend per second`: how fast a playing loop's pitch may move,
    /// cents per second; zero for no limit. Halo CE stores a ratio per
    /// second, converted by its reader.
    pub maximum_bend_per_second: f32,
    /// Cone: inner and outer angles (radians), outer gain dB.
    pub inner_cone_angle: f32,
    pub outer_cone_angle: f32,
    pub outer_cone_gain_db: f32,
    /// Whether the cone fields are in use (`override cone` / nonzero angles).
    pub has_cone: bool,
    /// Halo 3 on: `override azimuth`, `positional gain`, `first person gain`.
    pub azimuth: Option<f32>,
    pub positional_gain_db: f32,
    pub first_person_gain_db: f32,
    /// The distance-curve points beyond minimum and maximum (Halo 3 / ODST
    /// `don't play distance`, `attack distance`; Reach's `distance
    /// parameters` add the sustain points), as stored; zero when absent.
    pub envelope: DistanceEnvelope,
    /// Halo 2 `inner_silence_distance` ("don't play below this distance",
    /// the root's field), as stored; zero when absent. A listener nearer
    /// than it is no candidate for the sound (`halo2_tag_test` `0x4E8030`:
    /// the sound's when positive, else its class's
    /// [`crate::sound::sound_classes::SoundClass::inner_silence_distance`];
    /// `0x433370`'s minimum in the running-sound check `0x42D6A0`).
    pub inner_silence_distance: f32,
}

/// The extra distance points a gen3 sound stores (spatial.md "Reach"
/// table; H3/ODST attack mirror). Zero means unset: the curves drop points
/// at distances ≤ 0 (`reach_tag_test` `0x1400CFFC0`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DistanceEnvelope {
    /// Reach `don't obstruct distance` (not a gain point).
    pub dont_obstruct: f32,
    /// `don't play distance`: gain 0 at and below it.
    pub dont_play: f32,
    /// `attack distance`: full gain from here.
    pub attack: f32,
    /// Reach `sustain begin distance`, `sustain end distance`, and the
    /// `sustain db` level held between them.
    pub sustain_begin: f32,
    pub sustain_end: f32,
    pub sustain_db: f32,
}

/// Reach's whole `sound_distance_parameters_struct` as stored (Reach on:
/// the class's, the sound's `playback/distance parameters`, each pitch
/// range's `distance parameters` and a placement's `override distance
/// parameters`). Zero means "not set here": the voice resolver
/// ([`crate::sound::game_sound_spatialization::reach_distance_parameters`])
/// overlays each nonzero field class → definition → pitch range → source
/// (spatial.md "Reach": `reach_tag_test` `0x1402635E0`, `0x140263140`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DistanceParameters {
    pub minimum: f32,
    pub maximum: f32,
    /// The other six fields (`don't obstruct`, `don't play`, `attack`,
    /// `sustain begin`/`end`, `sustain db`).
    pub envelope: DistanceEnvelope,
}

impl DistanceParameters {
    /// Whether every field is zero (or not finite): nothing to overlay.
    pub fn is_empty(&self) -> bool {
        let e = &self.envelope;
        [self.minimum, self.maximum, e.dont_obstruct, e.dont_play, e.attack, e.sustain_begin, e.sustain_end, e.sustain_db].iter().all(|v| !v.is_finite() || *v == 0.0)
    }
}

/// A `sound_distance_parameters_struct` read by field name from `s` (the
/// struct itself or one holding it, two levels at most). Absent fields read
/// as zero (unset).
pub(crate) fn read_distance_parameters(s: &TagStruct<'_>) -> DistanceParameters {
    let real = |name: &str| number_deep(s, name, 2).filter(|v| v.is_finite()).unwrap_or(0.0);
    DistanceParameters {
        minimum: real("minimum distance"),
        maximum: real("maximum distance"),
        envelope: DistanceEnvelope {
            dont_obstruct: real("don't obstruct distance"),
            dont_play: real("don't play distance"),
            attack: real("attack distance"),
            sustain_begin: real("sustain begin distance"),
            sustain_end: real("sustain end distance"),
            sustain_db: real("sustain db"),
        },
    }
}

impl Default for SoundPlayback {
    fn default() -> Self {
        SoundPlayback {
            minimum_distance: None,
            maximum_distance: None,
            skip_fraction_modifier: 0.0,
            gain_base_db: 0.0,
            gain_variance_db: 0.0,
            random_pitch_bounds: (0.0, 0.0),
            maximum_bend_per_second: 0.0,
            inner_cone_angle: 0.0,
            outer_cone_angle: 0.0,
            outer_cone_gain_db: 0.0,
            has_cone: false,
            azimuth: None,
            positional_gain_db: 0.0,
            first_person_gain_db: 0.0,
            envelope: DistanceEnvelope::default(),
            inner_silence_distance: 0.0,
        }
    }
}

/// `sound_scale_modifiers`: what a 0..1 scale (an object function, a loop's
/// scale) does to gain, pitch and skip fraction, interpolated between the
/// bounds (Ares `game_sound_definitions.cpp:48–104`: gain endpoints are
/// converted to amplitude, interpolated, and back to dB).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SoundScale {
    pub gain_modifier_db: (f32, f32),
    pub pitch_modifier_cents: (i16, i16),
    pub skip_fraction_modifier: (f32, f32),
    /// Whether the sound has a scale block at all.
    pub present: bool,
    /// Halo CE: the pitch modifier pair as the stored ratios (1 =
    /// recorded). CE's pitch scales as a multiplier interpolated in ratio,
    /// not in cents (audit producers #4: interpolating the cents would be
    /// geometric); `None` for later games, whose modifier is cents.
    pub pitch_modifier_ratio: Option<(f32, f32)>,
}

/// How often a request for a permutation is refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkipFraction {
    /// The permutation's own, `0..=1`.
    Fixed(f32),
    /// Reach: a row of [`SoundTables::reach_named_skips`], which the
    /// selector reads with every draw (`0x1402644C0`). The value is the
    /// globals', so the row is kept and not the value.
    Named(u8),
}

impl SkipFraction {
    pub fn value(self, tables: &SoundTables) -> f32 {
        match self {
            SkipFraction::Fixed(skip) => skip,
            SkipFraction::Named(row) => tables.reach_named_skips.get(usize::from(row)).copied().unwrap_or(0.0),
        }
    }
}

/// One permutation of a pitch range.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundPermutation {
    /// As stored, empty when unnamed.
    pub name: String,
    pub skip: SkipFraction,
    /// `gain` dB.
    pub gain_db: f32,
    /// The recording; `None` when the permutation has none in this kit (the
    /// trace says why in [`SoundDefinition::notes`]).
    pub media: Option<MediaId>,
    /// Halo CE: the next piece's permutation index in a chain (already
    /// folded into the media's pieces; kept for the trace).
    pub next_piece: Option<u16>,
    /// Sample frames, when the tag records them.
    pub sample_count: Option<u64>,
    /// Reach: the frame counts of the permutation's 12 language rows, by
    /// [`REACH_LANGUAGES`]; a language with no raw info entry is 0. Empty
    /// for a permutation without raw info, and for every other title.
    ///
    /// The game has these rows only for a class that keeps every language
    /// (`0x140269580`: its internal flags hold both `multilingual` and
    /// `don't strip languages`;
    /// [`crate::sound::sound_classes::SoundClass::keeps_every_language`]).
    /// Any other class has one row, whose count is [`Self::sample_count`].
    pub language_sample_counts: Vec<u64>,
}

/// One pitch range.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundPitchRange {
    /// As stored, empty when unnamed.
    pub name: String,
    /// `natural pitch` cents.
    pub natural_pitch: f32,
    /// `bend bounds` cents, lower first: the pitch window this range serves.
    pub bend_bounds: (f32, f32),
    /// `max gain pitch bounds` (`full volume bounds`) cents, as stored. The
    /// games overwrite it when the sound loads, from the neighboring
    /// ranges ([`crate::sound::sound_pitch_ranges::runtime_bend`]).
    pub max_gain_pitch_bounds: (f32, f32),
    /// `playback bend bounds` (Halo 3 on) cents, as stored: what a loop's
    /// played pitch is held to
    /// ([`crate::sound::sound_pitch_ranges::played_pitch`]). Both zero: no
    /// limit.
    pub playback_bend_bounds: (f32, f32),
    /// Halo CE `actual permutation count` (the rest are chained pieces);
    /// for later games the number of permutations.
    pub actual_permutation_count: u16,
    pub permutations: Vec<SoundPermutation>,
}

impl SoundPitchRange {
    /// The permutations a selection draws from (Halo CE: the first
    /// `actual permutation count`; else all).
    pub fn playable(&self) -> &[SoundPermutation] {
        let n = (self.actual_permutation_count as usize).min(self.permutations.len());
        if n == 0 { &self.permutations } else { &self.permutations[..n] }
    }
}

/// A Halo 4 / H2AMP sound's Wwise events, as the native `.sound`
/// postprocess leaves them (wwise-routing.md: H4 `halo4_tag_test`, H2AMP
/// `halo2a_tag_test`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SoundEvents {
    pub event: Option<String>,
    pub player_event: Option<String>,
    pub fallback_event: Option<String>,
    /// `Max Radius` after the postprocess: a stored radius below 0.1 becomes
    /// 20 (wwise-routing.md: radius 0 → 20 on both builds).
    pub max_radius: f32,
    /// `Don't play time.` seconds, as stored.
    pub dont_play_time_s: f32,
    /// Whether the definition has a retrigger cooldown: the postprocess sets
    /// `0x800` (`use don't play time`) when the interval exceeds 0.02 s
    /// (wwise-routing.md); see [`event_cooldown_allows`].
    pub cooldown: bool,
    /// `is external source` (`0x200`): external voice dispatch.
    pub external_source: bool,
    /// `override external source event` (`0x400`): the external post uses
    /// the primary `Event Name`, never the player event (external-tags.md
    /// §3).
    pub override_external_event: bool,
    /// `lipsync info[0]` → `deterministic event info`: the external voice
    /// variants (external-tags.md §2).
    pub voice_variants: Vec<ExternalVoiceVariant>,
    /// `delay start if sound bank not loaded` (`0x1000`): a start post that
    /// fails is queued and retried instead of posting the fallback at once;
    /// the fallback posts only when the countdown expires (wwise.md
    /// "Dispatch" 2–3: H4 `0x140348390` / `0x14034A050`, H2AMP
    /// `0x1403455F0` / `0x1403471F0`; see
    /// [`crate::sound::sound_world::DELAYED_POST_UPDATES`]).
    pub delay_if_bank_missing: bool,
}

/// The Wwise external source cookie `external_voice` (external-tags.md §4:
/// FNV-1 32 of the lowercased name, 4101615991).
pub const EXTERNAL_VOICE_COOKIE: u32 = 4_101_615_991;
/// The external source codec the post supplies (external-tags.md §4).
pub const EXTERNAL_VOICE_CODEC: u8 = 4;

/// Whether an external voice post has an object on its emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalVoiceEmitter {
    Detached,
    Attached,
}

impl SoundEvents {
    /// The external post uses only a valid primary override, otherwise the
    /// generic event for the emitter (H4 `0x140205150` → `0x14034A990`;
    /// H2AMP `0x140200D90` → `0x140347B40`).
    pub fn external_voice_event(&self, emitter: ExternalVoiceEmitter) -> Option<&str> {
        if !self.external_source {
            return None;
        }
        let primary = self.event.as_deref().filter(|event| {
            self.override_external_event && !event.is_empty()
                && crate::sound::sound_media::wwise_short_id(event) != 0
        });
        Some(primary.unwrap_or(match emitter {
            ExternalVoiceEmitter::Detached => "play_external_voice_2D",
            ExternalVoiceEmitter::Attached => "play_external_voice_3D",
        }))
    }

    /// Bind one usable descriptor, preserving the authored variant index.
    pub fn external_voice_binding(&self, variant: usize) -> Option<crate::sound::sound_commands::ExternalSourceBinding> {
        use crate::sound::sound_commands::ExternalSourceBinding;

        let row = self.voice_variants.get(variant)?;
        if !self.external_source || row.voice_path.is_empty() || row.file_id == 0 {
            return None;
        }
        Some(ExternalSourceBinding {
            cookie: EXTERNAL_VOICE_COOKIE,
            codec: EXTERNAL_VOICE_CODEC,
            file_id: row.file_id,
            variant,
            voice_path: row.voice_path.clone(),
        })
    }
}

/// One external voice variant row (16 bytes natively: flags +0, voice path
/// +4, duration +8, skip +12; external-tags.md §2, postprocess H4
/// `0x1403472B0`, H2AMP `0x140344070`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalVoiceVariant {
    /// `flags` (`SpeechEventInfoFlags`) bits as stored.
    pub flags: u32,
    /// `voice file path` as authored (backslashes, `.wav` suffix and letter
    /// case kept).
    pub voice_path: String,
    /// What the postprocess writes at `+4`: [`external_voice_file_id`] of
    /// the full path (the Wwise external source's file id).
    pub file_id: u32,
    /// `event duration` seconds.
    pub duration_s: f32,
    /// `skip fraction`.
    pub skip_fraction: f32,
}

/// The external voice file id: unsigned FNV-1 32 (seed `0x811c9dc5`,
/// multiply by `0x01000193`, then XOR) over the voice path's bytes exactly
/// as authored — no lower-casing, no separator change (external-tags.md
/// §2; H4 `0x1403472B0`). Not [`crate::sound::sound_media`]'s Wwise short
/// id, which lower-cases.
pub fn external_voice_file_id(voice_path: &str) -> u32 {
    voice_path.bytes().fold(0x811c_9dc5u32, |hash, byte| hash.wrapping_mul(0x0100_0193) ^ u32::from(byte))
}

/// Whether a Wwise sound with a cooldown may post at `now_s`, given when it
/// last posted (per definition, game seconds since the map began): blocked
/// while `now <= last + interval` (wwise-routing.md: posted at tick 600,
/// blocked at 899 and at exactly 900 of a 30 Hz clock with a 10 s interval,
/// posted at 901). A blocked attempt does not move `last` (the caller
/// stamps only the posts it lets through). A definition without
/// [`SoundEvents::cooldown`] always posts.
///
/// A definition that has not posted since the map began (`None`) has `last
/// = 0` \[traced: the per-definition times are a 100-entry table the new map
/// clears, H4 360 `game_sound_initialize_for_new_map` `memset(...,
/// 0, 0x190)` at `0x82F80B50`, MCC `0x14020A310` / `0x140209840` over
/// `0x14472B0B0`, H2AMP `0x140205FA0` / `0x1402054D0` over `0x142D8E5A0`;
/// `SoundPostEvent` `0x82F816F8` / `0x140204DF0` / `0x140200A30` compares
/// `now <= table[i] + interval`\], so it is blocked through its first
/// `interval` seconds of game time. The caller applies this test only to
/// sounds with a slot in the map's cooldown table.
pub fn event_cooldown_allows(events: &SoundEvents, last_post_s: Option<f64>, now_s: f64) -> bool {
    if !events.cooldown {
        return true;
    }
    now_s > last_post_s.unwrap_or(0.0) + f64::from(events.dont_play_time_s)
}

/// One Reach promotion rule as the sound postprocess leaves it
/// (`reach_tag_test` `0x140264820`, `0x140265216..0x1402654DF`; the 16-byte
/// `s_sound_promotion_rule`: `pitch range` short, `maximum playing count`
/// short, `suppression time` real seconds, `runtime rollover time` and
/// `impulse promotion time` longs, both milliseconds of the sound manager
/// clock).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromotionRule {
    /// The pitch range this rule plays; `None` for an invalid index (the
    /// postprocess stores −1; `0x140263E90` maps 0xFFFF to range 0).
    pub pitch_range: Option<u16>,
    /// `maximum playing count`; the last rule's is forced to 0.
    pub maximum_playing_count: i16,
    /// `suppression time`, seconds: how long a request of this rule keeps
    /// equal or lower rules from playing.
    pub suppression_time_s: f32,
    /// `runtime rollover time`, ms: the timer value that carries a request
    /// over into the next rule (`(int)(max(0, count − 0.25) · T[pr])`).
    pub threshold_ms: i32,
    /// `impulse promotion time`, ms: what each request adds to this rule's
    /// timer (`T[pr]`, the pitch range's mean permutation length; 0 for an
    /// invalid pitch range).
    pub increment_ms: i32,
}

/// The sample rate Reach's permutation length (`0x140269790`) divides by
/// under FMOD: the rate table's index 3 (`0x14164CCD8`: 22,050, 44,100,
/// 32,000, 48,000) whenever `use_fmod` (`byte_141E57325`, 1 in the
/// executable; `0x140258BC0` clears it only when the FMOD cache fails),
/// whatever the tag's `sample rate`.
pub const REACH_FMOD_LENGTH_RATE: u32 = 48_000;

/// The mean length of pitch range `range`'s permutations, ms, truncated
/// (`T[pr]`, `0x140264DB3..0x14026510B`): every permutation of the range
/// (the usable and the unusable alike) contributes `0x140269790` =
/// `samples · 1000 · 2^(natural/1200) / (48000 · 2^(min/1200))`, where
/// `natural` is the range's `natural pitch` and `min` the sound's lower
/// `random pitch bounds` plus its lower scale `pitch modifier` (each the
/// smaller of its pair: sound `+72`/`+74` and `+112`/`+114`) [traced:
/// 2026-12-18]; the rate is [`REACH_FMOD_LENGTH_RATE`]. Each permutation
/// contributes the mean of that length over its runtime language rows
/// ([`reach_language_frames`], 12 when the class keeps every language,
/// `every_language`): `0x140264820` sums `0x140269790` over the
/// permutation's language block (`+24`) and divides by its count, then
/// divides the range's sum by its permutation count (1 when it has none)
/// [traced: `0x140264820`, `0x140269580`]. A row the postprocess left
/// without frames (no raw info for that language, no chunks) is 0 and
/// still counts; no permutation gives 0.
fn promotion_pitch_range_ms(sound: &SoundDefinition, range: usize, every_language: bool) -> i32 {
    let Some(r) = sound.pitch_ranges.get(range) else { return 0 };
    let sum: f64 = r
        .permutations
        .iter()
        .map(|p| {
            let rows = reach_language_frames(p, every_language);
            rows.iter().map(|&frames| reach_permutation_length_ms(sound, r, frames)).sum::<f64>() / rows.len().max(1) as f64
        })
        .sum();
    let mean = sum / r.permutations.len().max(1) as f64;
    if mean.is_finite() { mean.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32 } else { 0 }
}

/// The frame counts of a Reach permutation's runtime language rows, each
/// row the `+8` that `0x140264820` hands `0x140269790`: the 12 per-language
/// rows ([`SoundPermutation::language_sample_counts`]) when its class keeps
/// every language, else the one row ([`SoundPermutation::sample_count`]).
/// None for a permutation without frames, which counts as 0 [traced:
/// `0x140269580`, `0x140267CA0`].
fn reach_language_frames(permutation: &SoundPermutation, every_language: bool) -> &[u64] {
    if every_language && !permutation.language_sample_counts.is_empty() { &permutation.language_sample_counts } else { permutation.sample_count.as_slice() }
}

/// `0x140269790`: one Reach recording of `frames` samples in range `r`,
/// ms (`promotion_pitch_range_ms`'s per-permutation length).
pub fn reach_permutation_length_ms(sound: &SoundDefinition, r: &SoundPitchRange, frames: u64) -> f64 {
    let random = &sound.playback.random_pitch_bounds;
    let modifier = sound.scale.pitch_modifier_cents;
    let random_low = if random.0 <= random.1 { random.0 } else { random.1 };
    let low = random_low + f32::from(modifier.0.min(modifier.1));
    let scale = f64::from((r.natural_pitch / 1200.0).exp2()) / f64::from((low / 1200.0).exp2());
    frames as f64 * 1000.0 * scale / f64::from(REACH_FMOD_LENGTH_RATE)
}

/// A Reach promotion rule as the tag stores it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StoredPromotionRule {
    /// `pitch range`, a block index (−1: none).
    pitch_range: i64,
    maximum_playing_count: i16,
    suppression_time_s: f32,
}

/// The `promotion` → `promotion rules` of a Reach `sound` root.
fn stored_promotion_rules(root: &TagStruct<'_>) -> Vec<StoredPromotionRule> {
    let Some(block) = struct_named(root, "promotion").and_then(|promotion| promotion.block_containing("promotion rules")) else { return Vec::new() };
    block
        .iter()
        .map(|rule| StoredPromotionRule {
            pitch_range: rule.int_or("pitch range", -1),
            maximum_playing_count: i16::try_from(rule.int("maximum playing count")).unwrap_or(0),
            suppression_time_s: rule.real("suppression time"),
        })
        .collect()
}

/// Reach's promotion rules after the sound postprocess (`0x140264820`):
/// each rule's increment is its pitch range's `T[pr]`
/// ([`promotion_pitch_range_ms`]) and its threshold `(int)(max(0,
/// maximum playing count − 0.25) · T[pr])`; a rule whose pitch range is
/// not valid keeps pitch range −1 and increment 0 (threshold 0); the last
/// rule's `maximum playing count` is forced to 0 (the postprocess warns and
/// clears it). A non-last rule with count 0 is kept: it stops the walk, so
/// the later rules never apply (the postprocess's "will suppress later
/// promotion rules" warning).
fn promotion_rules_postprocess(sound: &SoundDefinition, stored: &[StoredPromotionRule], every_language: bool) -> Vec<PromotionRule> {
    let last = stored.len().saturating_sub(1);
    stored
        .iter()
        .enumerate()
        .map(|(i, rule)| {
            let count = if i == last { 0 } else { rule.maximum_playing_count };
            let pitch_range = usize::try_from(rule.pitch_range).ok().filter(|&r| r < sound.pitch_ranges.len()).map(index_u16);
            let (increment_ms, threshold_ms) = match pitch_range {
                Some(r) => {
                    let t = promotion_pitch_range_ms(sound, usize::from(r), every_language);
                    let threshold = (f64::from((f32::from(count) - 0.25).max(0.0)) * f64::from(t)).clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                    (t, threshold)
                }
                None => (0, 0),
            };
            PromotionRule { pitch_range, maximum_playing_count: count, suppression_time_s: rule.suppression_time_s, threshold_ms, increment_ms }
        })
        .collect()
}

/// What a sound's form depends on besides its tag.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct SoundParams {
    /// `None`: the kit's default language.
    pub language: Option<Arc<str>>,
    /// Halo 2: the remastered edition. False for every other game.
    pub h2_remastered: bool,
    /// Halo 3 multiplayer: the class this sound is moved to
    /// ([`crate::sound::sound_classes::Halo3MultiplayerMix::moved_class`]).
    /// `None` for all others.
    pub class: Option<u16>,
    /// Halo 2, legacy mode: the one remastered-only sound that still plays
    /// ([`SoundTables::halo2_legacy_exempt`], `halo2_tag_test` `0x4D1A50`).
    pub exempt: bool,
}

/// A `sound` tag as the engine uses it.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundDefinition {
    /// The tag's name as tags compare: `\`, lower case, no extension.
    pub path: String,
    /// The tag the recordings are of: this one, or what Halo 2's remastered
    /// edition plays in its place.
    pub source: TagReference,
    pub game: GameId,
    /// The `sound class` index, and its name where the class table names it.
    pub class: Option<u16>,
    pub class_name: Option<String>,
    pub flags: SoundFlags,
    pub playback: SoundPlayback,
    pub scale: SoundScale,
    pub pitch_ranges: Vec<SoundPitchRange>,
    /// Reach on: each pitch range's own `distance parameters`, index for
    /// index with [`Self::pitch_ranges`] (the native pitch range +20, eight
    /// floats; `verify_reach_moving_loop.py` overlays it between the
    /// definition's and the source's). Empty for titles whose pitch ranges
    /// carry none; read it through [`Self::pitch_range_distance`].
    pub pitch_range_distances: Vec<DistanceParameters>,
    /// Every recording the permutations name, in the tag's order.
    pub media: Vec<Arc<MediaRef>>,
    /// Halo 2: the `remastered sound` redirect, when it names a tag.
    pub remastered: Option<String>,
    /// Halo 4 / H2AMP events.
    pub events: SoundEvents,
    /// The `encoding` as the channel pools index it (mono 0, stereo 1, quad
    /// 2, 5.1 3, codec 4: [`crate::sound::sound_admission::Encoding`]),
    /// resolved by option name — Halo 2's enum orders `codec` before `quad`,
    /// so the stored index is not used. `None` without an `encoding` field
    /// (Halo 4, H2AMP) or for an unknown name.
    pub encoding: Option<u8>,
    /// The `compression` as a code resolved by option name
    /// ([`compression_index`]): Halo 3 / ODST the definition's `compression`
    /// (H3 codec-row byte 2, ODST runtime `+107`); Reach the selected
    /// compression row of language permutation info 0
    /// ([`reach_selected_compression`], `reach_tag_test` `0x140261710`:
    /// the first `raw data` row the platform plays, else 3). `None` when
    /// absent or unknown (H3 / ODST). Read
    /// with [`Self::encoding`] for the same-channel transition compare
    /// (research w9 g3:78).
    pub compression: Option<u8>,
    /// Reach `sub priority` (definition +124, a `real`): compares sounds of
    /// one class; negative leaves the sound out of the class counts
    /// (reach-impulses.md, `0x1400cb350`). `0` for every other game.
    pub sub_priority: f32,
    /// Halo CE: `sample rate` is `44kHz` (the channel type's 44 kHz bit,
    /// `haloce_mcc_tag_test` `0x8868F0`). `false` for every other game.
    pub ce_44khz: bool,
    /// Reach: the `promotion` → `promotion rules`, as the sound postprocess
    /// leaves them (`reach_tag_test` `0x140264820`,
    /// `promotion_rules_postprocess`).
    /// The rule a request plays is a runtime selection the world makes per
    /// request ([`crate::sound::sound_permutations::PromotionState`],
    /// `0x1400CAA40`); empty for every other title and for a sound without
    /// rules.
    pub promotion_rules: Vec<PromotionRule>,
    /// The tag's `sample rate` in Hz where it names one: what turns a
    /// permutation's [`SoundPermutation::sample_count`] into time when the
    /// recording itself is not inline (FMOD banks; Reach schedules details
    /// by `frames × 1000 / rate`, reach-timing.md).
    pub sample_rate: Option<u32>,
    /// Reach: per recording, index for index with [`Self::media`], which of
    /// its marker chunks ([`MediaRef::marker_chunk_ends`], by index) carry
    /// the `can transition` bit 27 (`0x140274CA2` tests it before an early
    /// marker transition, loop-scheduler.md "Markers and hardware
    /// compatibility"); a chunk with only bit 29 stamps the marker gate but
    /// allows no transition. Empty for the other titles.
    pub transition_chunks: Vec<Vec<u32>>,
    /// Halo 4 / H2AMP: the `Sound bank` its events are in, when it names
    /// one ([`crate::sound::sound_banks::bank_request`]).
    pub(crate) sound_bank: Option<TagReference>,
    /// What the read could not use, and why. Each starts with the
    /// [`crate::sound::sound_commands::SilenceReason`] label it explains
    /// (`MissingTag: …`, `UnsupportedCodec: …`).
    pub notes: Vec<String>,
}

/// The group of every game's `sound` tags.
const SOUND_GROUP: u32 = u32::from_be_bytes(*b"snd!");

impl SoundDefinition {
    /// An empty definition for `path` (no pitch ranges): a sound that will
    /// report `MissingMedia` if asked to play.
    pub fn empty(path: &str, game: GameId) -> Self {
        SoundDefinition {
            path: path.to_owned(),
            source: TagReference { group: Some(SOUND_GROUP), path: path.to_owned() },
            game,
            class: None,
            class_name: None,
            flags: SoundFlags::default(),
            playback: SoundPlayback::default(),
            scale: SoundScale::default(),
            pitch_ranges: Vec::new(),
            pitch_range_distances: Vec::new(),
            media: Vec::new(),
            remastered: None,
            events: SoundEvents::default(),
            sample_rate: None,
            encoding: None,
            compression: None,
            sub_priority: 0.0,
            ce_44khz: false,
            promotion_rules: Vec::new(),
            transition_chunks: Vec::new(),
            sound_bank: None,
            notes: Vec::new(),
        }
    }

    /// Pitch range `index`'s own distance parameters; all zero (nothing to
    /// overlay) when the title stores none or `index` is out of range.
    pub fn pitch_range_distance(&self, index: usize) -> DistanceParameters {
        self.pitch_range_distances.get(index).copied().unwrap_or_default()
    }

    /// Whether any permutation has a recording.
    pub fn has_media(&self) -> bool {
        self.pitch_ranges.iter().any(|r| r.permutations.iter().any(|p| p.media.is_some()))
    }

    /// Pitch range `index`, when the sound has it.
    pub fn pitch_range(&self, index: usize) -> Option<&SoundPitchRange> {
        self.pitch_ranges.get(index)
    }

    /// The recording of one of this sound's permutations.
    pub fn recording(&self, permutation: &SoundPermutation) -> Option<&Arc<MediaRef>> {
        let id = permutation.media?;
        self.media.iter().find(|media| media.id == id)
    }
}

/// Per game: Halo CE ([`crate::sound::sound_definitions_halo1`]: Ogg, Xbox
/// ADPCM or PCM in the tag, chained pieces), Halo 2
/// ([`crate::sound::sound_definitions_halo2`]: per-language entries, chunk
/// offsets, the remastered redirect, class distance flags), Halo 3 / ODST /
/// Reach here (an FMOD subsound per permutation, found by the engine's
/// subsound id hash: Baboon `src/app/editor/sound/model.rs` `row_bank_id`),
/// Halo 4 / H2AMP event names. The reading rules are Baboon's audition rules
/// (`src/app/editor/sound/{model,h2}.rs`), which its kit tests cover.
///
/// A tag that does not read gives an empty definition with one `MissingTag`
/// note and no error: the scene that names it goes on without it and says so.
impl RuntimeTag for SoundDefinition {
    type Params = SoundParams;
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, params: &SoundParams) -> Result<Self, TagLoadError> {
        let path = cx.key().name.as_str();
        let Some(game) = cx.game() else {
            return Err(TagLoadError::NotUsable { file: format!("{path}.sound"), why: "no game to read it for".into() });
        };
        let skim = match cx.own_skim() {
            Ok(skim) => skim,
            Err(error) => {
                let mut definition = SoundDefinition::empty(path, game);
                definition.notes.push(missing_tag("sound", path, error)?);
                return Ok(definition);
            }
        };
        let context = ReadContext::new(cx, game, params);
        let definition = read_sound(&skim.root(), &context)?;
        if !context.passed_over.get() {
            return Ok(definition);
        }
        read_sound(&cx.own_raw()?.tag.root(), &context)
    }

    fn heap_bytes(&self) -> usize {
        let ranges: usize = self
            .pitch_ranges
            .iter()
            .map(|range| {
                let names: usize = range.permutations.iter().map(|p| p.name.capacity() + p.language_sample_counts.capacity() * size_of::<u64>()).sum();
                range.name.capacity() + range.permutations.capacity() * size_of::<SoundPermutation>() + names
            })
            .sum();
        let media: usize = self.media.iter().map(|media| size_of::<MediaRef>() + media.reach_chunks.capacity() * size_of::<ReachChunk>()).sum();
        self.pitch_ranges.capacity() * size_of::<SoundPitchRange>() + ranges + media + self.notes.iter().map(String::capacity).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The note of a tag that did not read. A tag that changed under the
/// job, and a cancel, are not the tag's fault and stay errors.
pub(crate) fn missing_tag(group: &str, path: &str, error: TagLoadError) -> Result<String, TagLoadError> {
    match error {
        TagLoadError::Changed { .. } | TagLoadError::Cancelled => Err(error),
        TagLoadError::NoReference
        | TagLoadError::UnknownGroup(_)
        | TagLoadError::NotFound { .. }
        | TagLoadError::Unreadable { .. }
        | TagLoadError::NotUsable { .. }
        | TagLoadError::Cyclic { .. } => Ok(format!("MissingTag: {group} {path}: {error}")),
    }
}

/// The sound at `root` as its game reads it, with the load steps done.
fn read_sound(root: &TagStruct<'_>, context: &ReadContext<'_>) -> Result<SoundDefinition, TagLoadError> {
    let mut definition = match context.game {
        GameId::HaloCe => sound_definitions_halo1::read(root, context)?,
        GameId::Halo2 => sound_definitions_halo2::read(root, context)?,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => read_gen3(root, context)?,
        GameId::Halo4 | GameId::Halo2Amp => read_events(root, context),
        GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            let mut definition = SoundDefinition::empty(context.path, context.game);
            definition.notes.push(format!("UnsupportedVersion: sound {}: no sound reader for {:?}", context.path, context.game));
            definition
        }
    };
    if definition.sample_rate.is_none() {
        definition.sample_rate = enum_name(root, "sample rate").and_then(|name| sound_definitions_halo1::rate_for(&name));
    }
    // Halo 3's multiplayer cache load moves only a sound whose class is
    // `no_pad` (`halo3.dll` `0x180171FB8`).
    if let Some(class) = context.params.class
        && let Some(field) = named(root, "class")
        && field.enum_is("no_pad")
    {
        definition.class = Some(class);
        definition.class_name = match field.options() {
            Some(TagOptions::Enum { names, .. }) => names.get(usize::from(class)).map(|name| blam_tags::option_display_name(name).into_owned()),
            Some(TagOptions::Flags(_)) | None => None,
        };
    }
    Ok(definition)
}

// ---- what the games do when the tag loads ----

/// What the load steps need of a tag and its form does not keep.
#[derive(Debug, Default)]
struct LoadInputs {
    /// Reach: what orders each pitch range's permutations, index for index.
    reach_order: Vec<Vec<ReachPermutationKey>>,
    promotion_rules: Vec<StoredPromotionRule>,
    /// Reach: the sound's class keeps every language.
    every_language: bool,
}

/// What the game changes in a `sound` tag when it loads, on the form (the
/// steps' addresses in each MCC Sapien stand in
/// `tag_files/load_steps`):
///
/// - **bend bounds in order**, every pitch range of Halo 2 on ([`sorted`]);
/// - **Reach**: each pitch range's permutations in the runtime order with
///   the usable ones first ([`reach_runtime_permutation_order`]), then the
///   promotion rules ([`promotion_rules_postprocess`]). What a permutation's
///   raw info says of its skip fraction, its frames and its languages is
///   taken while it is read ([`reach_permutation_postprocess`]);
/// - **Halo 4, H2AMP**: the event's radius and cooldown and the file id of
///   each external voice ([`events_postprocess`]).
///
/// Halo CE's steps (haloce_mcc_tag_test `0x87BFA0`, `0x87C510`, `0x87C5F0`)
/// work on its ratios and fractions, and are done where the reader turns
/// those into cents and decibels
/// ([`crate::sound::sound_definitions_halo1`]); Halo 2's redirect is
/// followed by its reader. The full-volume bend bounds, which every game
/// also writes here, are [`crate::sound::sound_pitch_ranges::runtime_bend`].
fn sound_postprocess(definition: &mut SoundDefinition, load: LoadInputs) {
    match definition.game {
        GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {}
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => sort_bend_bounds(definition),
        GameId::HaloReach => {
            sort_bend_bounds(definition);
            for (range, keys) in definition.pitch_ranges.iter_mut().zip(load.reach_order) {
                let (ordered, usable) = reach_runtime_permutation_order(std::mem::take(&mut range.permutations), keys);
                range.permutations = ordered;
                // The selector draws from the usable ones. None usable: the
                // postprocess warns "has no usable permutation" and the
                // selector asserts on a zero count; the preview keeps them
                // all (a zero count reads as every permutation,
                // [`SoundPitchRange::playable`]).
                range.actual_permutation_count = index_u16(usable);
            }
            definition.promotion_rules = promotion_rules_postprocess(definition, &load.promotion_rules, load.every_language);
        }
        GameId::Halo4 | GameId::Halo2Amp => events_postprocess(&mut definition.events),
    }
}

fn sort_bend_bounds(definition: &mut SoundDefinition) {
    for range in &mut definition.pitch_ranges {
        range.bend_bounds = sorted(range.bend_bounds);
    }
}

/// [`sound_postprocess`] of a game whose steps need nothing but the form.
pub(crate) fn postprocess_form(definition: &mut SoundDefinition) {
    sound_postprocess(definition, LoadInputs::default());
}

// ---- the read context ----

/// What every per-game reader needs: whose tag it is, for which game and
/// params, and what a recording of it is stamped with.
pub(crate) struct ReadContext<'a> {
    pub cx: &'a BuildContext<'a>,
    /// The definition's name, for its notes.
    pub path: &'a str,
    pub game: GameId,
    pub params: &'a SoundParams,
    /// [`ResourceStamp::source`] of this kit.
    pub source: Arc<str>,
    /// Set by a reader that needs rows a skim did not read: the tag is then
    /// read whole.
    passed_over: Cell<bool>,
}

impl<'a> ReadContext<'a> {
    fn new(cx: &'a BuildContext<'a>, game: GameId, params: &'a SoundParams) -> Self {
        ReadContext { cx, path: cx.key().name.as_str(), game, params, source: ResourceStamp::source_of(cx.kit().store().id()), passed_over: Cell::new(false) }
    }

    /// The stamp of the recordings in the tag `key`.
    pub(crate) fn stamp(&self, key: &TagKey, language: Option<Arc<str>>) -> Arc<ResourceStamp> {
        Arc::new(ResourceStamp { source: Arc::clone(&self.source), tag: Arc::from(key.name.as_str()), language, edition: self.params.h2_remastered })
    }
}

/// An index as the `u16` the media and choice records keep (saturating; a
/// tag block never holds that many).
pub(crate) fn index_u16(index: usize) -> u16 {
    u16::try_from(index).unwrap_or(u16::MAX)
}

// ---- reading fields by name, whatever their width ----

/// The field whose clean name is `name`, letter case aside (the event
/// layouts write `Max Radius`); else the one that was called so once.
pub(crate) fn named<'a>(s: &TagStruct<'a>, name: &str) -> Option<TagField<'a>> {
    s.field_ci(name).or_else(|| s.field(name))
}

/// Every field whose clean name is `name`, in layout order: Halo CE's root
/// repeats `gain modifier`, `pitch modifier` and `skip fraction modifier`.
pub(crate) fn all_named<'a>(s: &TagStruct<'a>, name: &str) -> impl Iterator<Item = TagField<'a>> {
    s.fields().filter(move |field| !field.name().is_empty() && field.clean_name().eq_ignore_ascii_case(name))
}

/// A scalar field's value as `f32`: reals, fractions, angles and integers
/// (Halo 2's and later games' pitches are `short` cents where older layouts
/// keep `real`).
pub(crate) fn number_of(field: TagField<'_>) -> Option<f32> {
    if matches!(field.field_type(), TagFieldType::Data | TagFieldType::Block | TagFieldType::Struct | TagFieldType::Array) {
        return None;
    }
    match field.value()? {
        TagFieldData::Real(v) | TagFieldData::RealFraction(v) | TagFieldData::RealSlider(v) | TagFieldData::Angle(v) => Some(v),
        TagFieldData::CharInteger(v) => Some(f32::from(v)),
        TagFieldData::ShortInteger(v) => Some(f32::from(v)),
        TagFieldData::LongInteger(v) => Some(v as f32),
        TagFieldData::ByteInteger(v) => Some(f32::from(v)),
        TagFieldData::WordInteger(v) => Some(f32::from(v)),
        _ => None,
    }
}

/// [`number_of`] of the field named `name`: the first of that name that
/// holds a number, as Reach's low-pass settings put an editor's marker of
/// the same name ahead of each value.
pub(crate) fn number(s: &TagStruct<'_>, name: &str) -> Option<f32> {
    all_named(s, name).find_map(number_of).or_else(|| s.field(name).and_then(number_of))
}

/// [`number`] in `s` or a struct inside it, at most `depth` levels down
/// (Reach keeps its distances in `playback/distance parameters`).
pub(crate) fn number_deep(s: &TagStruct<'_>, name: &str, depth: usize) -> Option<f32> {
    if let Some(value) = number(s, name) {
        return Some(value);
    }
    if depth == 0 {
        return None;
    }
    s.fields().filter_map(|field| field.as_struct()).find_map(|inner| number_deep(&inner, name, depth - 1))
}

/// A bounds field's `(lower, upper)`: real, fraction, angle or short bounds.
pub(crate) fn bounds_of(field: TagField<'_>) -> Option<(f32, f32)> {
    match field.value()? {
        TagFieldData::RealBounds(b) | TagFieldData::FractionBounds(b) | TagFieldData::AngleBounds(b) => Some((b.lower, b.upper)),
        TagFieldData::ShortIntegerBounds(b) => Some((f32::from(b.lower), f32::from(b.upper))),
        _ => None,
    }
}

/// [`bounds_of`] of the field named `name`.
pub(crate) fn bounds(s: &TagStruct<'_>, name: &str) -> Option<(f32, f32)> {
    named(s, name).and_then(bounds_of)
}

/// A name field's text: a `string`, `long_string` or `string_id`; empty when
/// absent or unnamed.
pub(crate) fn text(s: &TagStruct<'_>, name: &str) -> String {
    let Some(field) = named(s, name) else { return String::new() };
    match field.value() {
        Some(TagFieldData::String(t) | TagFieldData::LongString(t)) => t,
        Some(TagFieldData::StringId(sid) | TagFieldData::OldStringId(sid)) => sid.string,
        _ => String::new(),
    }
}

/// An enum field's option as stored (markup included), for names matched
/// with [`crate::sound::sound_definitions_halo1::codec_for`] and friends.
pub(crate) fn enum_name(s: &TagStruct<'_>, name: &str) -> Option<String> {
    named(s, name).and_then(|field| field.enum_option()).map(str::to_owned)
}

/// The struct field named `name`.
pub(crate) fn struct_named<'a>(s: &TagStruct<'a>, name: &str) -> Option<TagStruct<'a>> {
    named(s, name).and_then(|field| field.as_struct())
}

/// Whether the flags field `field` of `s` has `option` set (by option name,
/// as the editors show it).
pub(crate) fn flag(s: &TagStruct<'_>, field: &str, option: &str) -> bool {
    match named(s, field) {
        Some(f) => s.has_flag(f.name(), option),
        None => false,
    }
}

/// The sound's `class`: its index, and its option name where the enum names
/// it (the class tables carry no names; the `sound` tag's enum does).
pub(crate) fn read_class(root: &TagStruct<'_>) -> (Option<u16>, Option<String>) {
    let Some(field) = named(root, "class") else { return (None, None) };
    let index = field.enum_index().and_then(|index| u16::try_from(index).ok());
    let name = field.enum_option().map(|stored| blam_tags::option_display_name(stored).into_owned()).filter(|name| !name.is_empty());
    (index, name)
}

/// The flags every game from Halo 2 on names alike (Halo CE has only the
/// first two, which its reader reads).
pub(crate) fn read_flags(root: &TagStruct<'_>) -> SoundFlags {
    let has = |option: &str| flag(root, "flags", option);
    SoundFlags {
        always_spatialize: has("always spatialize"),
        never_obstruct: has("never obstruct"),
        use_huge_transmission: has("use huge sound transmission"),
        link_count_to_owner_unit: has("link count to owner unit"),
        pitch_range_is_language: has("pitch range is language"),
        dont_use_class_speaker_flag: has("don't use sound class speaker flag"),
        dont_use_lipsync: has("don't use lipsync data"),
        split_long_sound: has("split long sound into permutations"),
        play_permutations_in_order: has("play permutations in order"),
        instant_propagation: has("instant sound propagation"),
        fake_spatialization_with_distance: has("fake spatialization with distance"),
        ..SoundFlags::default()
    }
}

/// The channel pools index of an `encoding` option name (mono 0, stereo 1,
/// quad 2, 5.1 3, codec 4), by name: the games order the enum differently
/// (Halo 2: mono, stereo, codec, quad; Halo 3 on: mono, stereo, quad, 5.1,
/// codec; Halo CE: mono, stereo).
pub fn encoding_index(encoding: &str) -> Option<u8> {
    match blam_tags::option_display_name(encoding.trim()).to_ascii_lowercase().as_str() {
        "mono" => Some(0),
        "stereo" => Some(1),
        "quad" => Some(2),
        "5.1" => Some(3),
        "codec" => Some(4),
        _ => None,
    }
}

/// A `sound_compression_enum` option as a code, by name (the Halo 3,
/// ODST and Reach enums name the same nine options in the same order:
/// `none (big endian)` 0, `xbox adpcm` 1, `ima adpcm` 2, `none (little
/// endian)` 3, `wma` 4, `none (endian agnostic)` 5, `xma` 6, `xma v2.0` 7,
/// `ms adpcm` 8). `None` for another name.
pub fn compression_index(compression: &str) -> Option<u8> {
    let name = blam_tags::option_display_name(compression.trim()).to_ascii_lowercase();
    ["none (big endian)", "xbox adpcm", "ima adpcm", "none (little endian)", "wma", "none (endian agnostic)", "xma", "xma v2.0", "ms adpcm"].iter().position(|n| *n == name).and_then(|i| u8::try_from(i).ok())
}

/// The compressions the Reach MCC PC build plays, as a bit mask by
/// [`compression_index`] code: `reach_tag_test` `0x1400CA6E0` maps the
/// platform global `0x141E30F28` (initially 6) to `0x14027A320` = 392 =
/// bits 3, 7 and 8 (`none (little endian)`, `xma v2.0`, `ms adpcm`);
/// platforms 1 and 2 would give 192 and 128 and are not the PC build's.
pub const REACH_PC_COMPRESSION_MASK: u32 = 0x188;

/// Reach's selected compression row (`reach_tag_test` `0x140261710`, the
/// second half of the codec compare `0x1400CA790` the looping chunk
/// service `0x140274610` runs at a transition, research w9 g3:78):
///
/// - the mask is the platform's ([`REACH_PC_COMPRESSION_MASK`]) when the
///   sound imports at least one of its compressions (`imported`, the
///   sound's `compression` flags at `+12`), else every compression;
/// - the row is the first of `rows` (the `raw data` compressions of the
///   raw info row `0x140266390(sound, 0, 0)` returns) whose compression is
///   in the mask;
/// - no such row (or no raw info) asserts `"0"` and reads as 3, `none
///   (little endian)`.
///
/// The compare is per definition, not per permutation: both sides go
/// through this with language permutation info 0, whatever permutation
/// plays.
pub fn reach_selected_compression(platform: u32, imported: u32, rows: &[Option<u8>]) -> u8 {
    let mask = if platform & imported == 0 { u32::MAX } else { platform };
    rows.iter().flatten().copied().find(|&code| 1u32.checked_shl(u32::from(code)).is_some_and(|bit| mask & bit != 0)).unwrap_or(3)
}

/// Reach's compression ([`reach_selected_compression`]) from a `sound`
/// root: `extra info[0]` → `language permutation info[0]` → its `raw info
/// block` row in language 0 (English; `0x140266390` with language 0 takes
/// the first row whose `language` byte `+5` is 0, and nothing when there
/// is none) → each `raw data` row's `compression`, by name; the imported
/// set is the root's `compression` flags, by option name.
fn reach_compression(root: &TagStruct<'_>) -> Option<u8> {
    let imported = match named(root, "compression").and_then(|field| field.options()) {
        Some(blam_tags::TagOptions::Flags(options)) => options.iter().filter(|o| o.is_set).filter_map(|o| compression_index(o.name)).fold(0u32, |mask, code| mask | (1u32 << code)),
        _ => 0,
    };
    let rows: Vec<Option<u8>> = reach_language_zero_raw_info(root)
        .and_then(|info| info.block_containing("raw data"))
        .map(|block| (0..block.len()).filter_map(|i| block.element(i)).map(|raw| enum_name(&raw, "compression").and_then(|name| compression_index(&name))).collect())
        .unwrap_or_default();
    Some(reach_selected_compression(REACH_PC_COMPRESSION_MASK, imported, &rows))
}

/// The raw info row `0x140266390(sound, 0, 0)` returns: `extra info[0]` →
/// `language permutation info[0]` → the first `raw info block` row whose
/// `language` is `english` (option 0, by name); `None` when any is
/// missing.
fn reach_language_zero_raw_info<'a>(root: &TagStruct<'a>) -> Option<TagStruct<'a>> {
    let extra = root.block_containing("extra info")?.element(0)?;
    let info = extra.block_containing("language permutation info")?.element(0)?;
    let raw = info.block_containing("raw info")?;
    (0..raw.len()).filter_map(|i| raw.element(i)).find(|e| enum_name(e, "language").is_some_and(|l| blam_tags::option_display_name(&l).eq_ignore_ascii_case("english")))
}

/// What admission reads from a `sound` root (`sound_admission`'s inputs),
/// every field by name: `encoding`, Reach's `sub priority`, Halo CE's
/// `sample rate` `44kHz`. Reach's promotion rules need the pitch ranges'
/// lengths and come after them ([`sound_postprocess`]).
pub(crate) fn read_admission_inputs(root: &TagStruct<'_>, game: GameId, definition: &mut SoundDefinition) {
    definition.encoding = enum_name(root, "encoding").and_then(|name| encoding_index(&name));
    definition.compression = match game {
        GameId::Halo3 | GameId::Halo3Odst => enum_name(root, "compression").and_then(|name| compression_index(&name)),
        GameId::HaloReach => reach_compression(root),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    };
    definition.sub_priority = number(root, "sub priority").filter(|v| v.is_finite()).unwrap_or(0.0);
    definition.ce_44khz = game == GameId::HaloCe && enum_name(root, "sample rate").is_some_and(|name| blam_tags::option_display_name(name.trim()).eq_ignore_ascii_case("44khz"));
}

/// `sound_playback_parameters` (Halo 2's `playback` struct and every later
/// game's) by field name. A zero (or absent) distance reads as `None`; a
/// negative one is kept for Reach's nonzero overlay, and the other uses
/// treat it as unset ([`SoundPlayback::minimum_distance`]). Reach keeps the
/// distances one struct down (`distance parameters`).
pub(crate) fn read_playback(playback: &TagStruct<'_>) -> SoundPlayback {
    let nonzero = |name: &str| number_deep(playback, name, 2).filter(|value| value.is_finite() && *value != 0.0);
    let outer = number(playback, "outer cone angle").unwrap_or(0.0);
    let inner = number(playback, "inner cone angle").unwrap_or(0.0);
    let has_cone = outer > 0.0 && outer < std::f32::consts::TAU - 1.0e-4;
    let azimuth = flag(playback, "flags", "override azimuth").then(|| number(playback, "azimuth").unwrap_or(0.0));
    SoundPlayback {
        minimum_distance: nonzero("minimum distance"),
        maximum_distance: nonzero("maximum distance"),
        skip_fraction_modifier: number(playback, "skip fraction").unwrap_or(0.0),
        gain_base_db: number(playback, "gain base").unwrap_or(0.0),
        gain_variance_db: number(playback, "gain variance").unwrap_or(0.0),
        random_pitch_bounds: bounds(playback, "random pitch bounds").unwrap_or((0.0, 0.0)),
        maximum_bend_per_second: number(playback, "maximum bend per second").filter(|v| v.is_finite()).unwrap_or(0.0),
        inner_cone_angle: inner,
        outer_cone_angle: outer,
        outer_cone_gain_db: number(playback, "outer cone gain").unwrap_or(0.0),
        has_cone,
        azimuth,
        positional_gain_db: number(playback, "positional gain").unwrap_or(0.0),
        first_person_gain_db: number(playback, "first person gain").unwrap_or(0.0),
        envelope: DistanceEnvelope {
            dont_obstruct: number_deep(playback, "don't obstruct distance", 2).unwrap_or(0.0),
            dont_play: number_deep(playback, "don't play distance", 2).unwrap_or(0.0),
            attack: number_deep(playback, "attack distance", 2).unwrap_or(0.0),
            sustain_begin: number_deep(playback, "sustain begin distance", 2).unwrap_or(0.0),
            sustain_end: number_deep(playback, "sustain end distance", 2).unwrap_or(0.0),
            sustain_db: number_deep(playback, "sustain db", 2).unwrap_or(0.0),
        },
        inner_silence_distance: 0.0,
    }
}

/// `sound_scale_modifiers` (Halo 2 on) by field name.
pub(crate) fn read_scale(scale: Option<&TagStruct<'_>>) -> SoundScale {
    let Some(scale) = scale else { return SoundScale::default() };
    let pitch = bounds(scale, "pitch modifier").unwrap_or((0.0, 0.0));
    SoundScale {
        gain_modifier_db: bounds(scale, "gain modifier").unwrap_or((0.0, 0.0)),
        pitch_modifier_cents: (cents_i16(pitch.0), cents_i16(pitch.1)),
        skip_fraction_modifier: bounds(scale, "skip fraction modifier").unwrap_or((0.0, 0.0)),
        present: true,
        pitch_modifier_ratio: None,
    }
}

/// Cents as the scale's `short`, rounded and clamped.
pub(crate) fn cents_i16(cents: f32) -> i16 {
    if cents.is_finite() { cents.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16 } else { 0 }
}

/// A pair with its lower value first. The pitch range postprocess sorts the
/// bend bounds this way (Halo 2 tag_test `0x4E44D0`, Halo 3 Sapien
/// `0x1404CE520`, ODST tag_test `0x14055FD20`, Reach Sapien `0x14054CA50`).
pub(crate) fn sorted((a, b): (f32, f32)) -> (f32, f32) {
    (a.min(b), a.max(b))
}

/// One pitch range's fields every game from Halo 2 on names alike: name,
/// natural pitch, bend bounds, playback bend bounds and full-volume bounds
/// (cents), as stored. Permutations are left to the caller.
pub(crate) fn pitch_range_header(range: &TagStruct<'_>) -> SoundPitchRange {
    SoundPitchRange {
        name: text(range, "name"),
        natural_pitch: number(range, "natural pitch").unwrap_or(0.0),
        bend_bounds: bounds(range, "bend bounds").unwrap_or((0.0, 0.0)),
        max_gain_pitch_bounds: bounds(range, "full volume bounds").or_else(|| bounds(range, "max gain pitch bounds")).unwrap_or((0.0, 0.0)),
        playback_bend_bounds: bounds(range, "playback bend bounds").unwrap_or((0.0, 0.0)),
        actual_permutation_count: 0,
        permutations: Vec::new(),
    }
}

/// A permutation's name, skip fraction and gain (dB, Halo 2 on), without
/// its recording.
pub(crate) fn permutation_header(permutation: &TagStruct<'_>) -> SoundPermutation {
    SoundPermutation {
        name: text(permutation, "name"),
        skip: SkipFraction::Fixed(number(permutation, "skip fraction").unwrap_or(0.0)),
        gain_db: number(permutation, "gain").unwrap_or(0.0),
        media: None,
        next_piece: None,
        sample_count: None,
        language_sample_counts: Vec::new(),
    }
}

// ---- Halo 3, ODST, Reach: FMOD banks ----

/// A Halo 3 / ODST / Reach sound: every permutation is an FMOD subsound,
/// found by the engine's subsound id hash over the tag's path, the pitch
/// range's raw name (folded in when the tag has more than one range or the
/// one range is not `|default|`) and the permutation's raw name (Baboon
/// `model.rs` `row_bank_id`; halo3_sapien `sub_140600800`, reach_tag_test
/// `sub_140256B00`). The leaf-name fallback is off: on an id miss the session
/// reports `MissingMedia` rather than play another tag's same-named clip
/// (classic.md §5).
///
/// Reach also takes what the pitch-range postprocess `reach_tag_test`
/// `0x140269BE0` reads of each permutation's raw info
/// ([`reach_permutation_postprocess`]): scheduling frames, the named skip
/// fractions, the language rows and what orders the permutations.
fn read_gen3(root: &TagStruct<'_>, context: &ReadContext<'_>) -> Result<SoundDefinition, TagLoadError> {
    let reach = context.game == GameId::HaloReach;
    let mut definition = SoundDefinition::empty(context.path, context.game);
    (definition.class, definition.class_name) = read_class(root);
    definition.flags = read_flags(root);
    read_admission_inputs(root, context.game, &mut definition);
    if let Some(playback) = struct_named(root, "playback") {
        definition.playback = read_playback(&playback);
    }
    definition.scale = read_scale(struct_named(root, "scale").as_ref());
    let Some(pitch_ranges) = root.block_containing("pitch range") else {
        definition.notes.push(format!("EmptyEvent: sound {}: no pitch ranges block", context.path));
        return Ok(definition);
    };
    // Another language is another recording only where the class has one per
    // language; without a class both banks are searched.
    let language = match &context.params.language {
        Some(language) if class_is_multilingual(context.cx, definition.class)? != Some(false) => Some(Arc::clone(language)),
        Some(_) | None => None,
    };
    let stamp = context.stamp(context.cx.key(), language);
    let tags_root: Arc<Path> = Arc::from(context.cx.kit().store().backend().root_directory_path());
    let raw_infos = if reach { reach_raw_infos(root) } else { None };
    let mut load = LoadInputs::default();
    let multiple_ranges = pitch_ranges.len() > 1;
    for (pr_index, range_struct) in pitch_ranges.iter().enumerate() {
        let mut range = pitch_range_header(&range_struct);
        // Reach: the range's own `distance parameters` (zero, i.e. nothing
        // to overlay, for Halo 3 / ODST, which have no such struct).
        let range_distance = struct_named(&range_struct, "distance parameters").map(|d| read_distance_parameters(&d)).unwrap_or_default();
        let mut keys = Vec::new();
        if let Some(permutations) = range_struct.block_containing("permutation") {
            for (perm_index, perm_struct) in permutations.iter().enumerate() {
                let mut permutation = permutation_header(&perm_struct);
                if reach {
                    keys.push(reach_permutation_postprocess(raw_infos.as_ref(), &perm_struct, &mut permutation));
                }
                let id = fmod_bank_subsound_id_hash(context.path, fmod_pitch_range_folder(&range.name, multiple_ranges), &permutation.name);
                let source = MediaSource::Fmod {
                    tags_root: Arc::clone(&tags_root),
                    subsound_id: Some(id),
                    key: Arc::from(permutation.name.as_str()),
                    language: context.params.language.clone(),
                    allow_name_fallback: false,
                    // The world plays the scene's submitted length.
                    audition: false,
                };
                let content = {
                    let mut hasher = StableHasher::default();
                    hasher.u64(u64::from(id)).str(&permutation.name).finish()
                };
                let mut media = MediaRef::at(&stamp, source, content, (index_u16(pr_index), index_u16(perm_index), 0), permutation.sample_count);
                // Reach's marker chunks (the sound source's marker stamps,
                // loop-scheduler.md); Halo 3 and ODST have no marker gate.
                if reach {
                    let words = reach_permutation_chunk_words(&perm_struct, context);
                    let markers = reach_marker_chunk_ends(&words);
                    media.marker_chunk_ends = (!markers.is_empty()).then(|| Arc::from(markers));
                    media.reach_chunks = reach_chunks(&words);
                    definition.transition_chunks.push(reach_transition_chunks(&words));
                }
                permutation.media = Some(media.id);
                definition.media.push(Arc::new(media));
                range.permutations.push(permutation);
            }
        }
        range.actual_permutation_count = index_u16(range.permutations.len());
        load.reach_order.push(keys);
        definition.pitch_ranges.push(range);
        definition.pitch_range_distances.push(range_distance);
    }
    if reach {
        load.promotion_rules = stored_promotion_rules(root);
        // The one thing of the class table a sound's load step needs
        // (`0x140269580`), and only for the lengths its rules count in.
        let has_languages = || definition.pitch_ranges.iter().flat_map(|range| &range.permutations).any(|p| !p.language_sample_counts.is_empty());
        load.every_language = !load.promotion_rules.is_empty() && has_languages() && reach_class_keeps_every_language(context.cx, definition.class)?;
    }
    sound_postprocess(&mut definition, load);
    Ok(definition)
}

// ---- Reach: the pitch-range postprocess ----

/// What Reach's permutation comparator (`reach_tag_test` `0x140269480`)
/// orders by, read before the permutations move.
#[derive(Debug, Clone, PartialEq)]
struct ReachPermutationKey {
    /// `permutation flags` bit 0, `don't play in dvd build`: last.
    dvd_excluded: bool,
    /// A nonzero `mission range` bound: after those without.
    mission_limited: bool,
    /// A skip (`skip fraction > 0` or a named skip type): after those
    /// without.
    skips: bool,
    /// The permutation's name, compared without letter case (`0x14005D540`).
    name: String,
    /// Whether the partition keeps it among the usable permutations
    /// ([`reach_permutation_usable`]).
    usable: bool,
}

/// Reach's languages in the order of the game's language index (the raw
/// info's `language` byte `0x140260BB0` compares, and the row index of
/// [`SoundPermutation::language_sample_counts`]): the `sound_language`
/// enum's options.
pub const REACH_LANGUAGES: [&str; 12] = ["english", "japanese", "german", "french", "spanish", "mexican spanish", "italian", "korean", "chinese-traditional", "chinese-simplified", "portuguese", "polish"];

/// The named skip a raw info's `skip fraction name` selects
/// (`0x140269BE0`, by the string ids it compares, resolved through the
/// executable's static string-id table): a skip type for the four named
/// fractions, a fixed skip for `always`, `never` and `secret`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ReachSkipName {
    /// Skip type `0..=3` (`almost_never`, `rarely`, `somewhat`, `often`).
    Named(i16),
    /// `always` (string id 760: skip 0), `never` (383) or `secret` (815:
    /// skip 1): the skip fraction is replaced and the stored type kept
    /// (`0x140269BE0` compares the ids; 383 and 756–760 match the faux
    /// constant table's `never` and `almost_never`…`always`, which names
    /// 815 `secret`).
    Fixed(f32),
    /// Any other name, or none: skip type `NONE`.
    None,
}

/// [`ReachSkipName`] for a `skip fraction name` string.
fn reach_skip_name(name: &str) -> ReachSkipName {
    match name.trim().to_ascii_lowercase().as_str() {
        "almost_never" | "almost never" => ReachSkipName::Named(0),
        "rarely" => ReachSkipName::Named(1),
        "somewhat" => ReachSkipName::Named(2),
        "often" => ReachSkipName::Named(3),
        "always" => ReachSkipName::Fixed(0.0),
        "never" | "secret" => ReachSkipName::Fixed(1.0),
        _ => ReachSkipName::None,
    }
}

/// Whether a Reach permutation stays usable through `0x140269BE0`'s
/// partition (a stable partition, `0x14025F2E0`, run after each
/// permutation's skip name has been applied): it is moved past the usable
/// ones when its `raw info` row's **first** entry (element 0, whatever its
/// language) has `skip fraction name` `never` (string id 383), or has no
/// name (string id 0) and a skip fraction (after the name's override) of
/// at least 1. A permutation whose row has no entries stays usable.
/// `first_name`: that entry's `skip fraction name`, `None` with no entry.
fn reach_permutation_usable(first_name: Option<&str>, skip_fraction: f32) -> bool {
    match first_name {
        None => true,
        Some(name) if name.trim().eq_ignore_ascii_case("never") => false,
        Some("") => skip_fraction.is_nan() || skip_fraction < 1.0,
        Some(_) => true,
    }
}

/// The `language permutation info` block of a Reach `sound` root, which
/// every permutation's `raw info` indexes.
fn reach_raw_infos<'a>(root: &TagStruct<'a>) -> Option<TagBlock<'a>> {
    root.block_containing("extra info")?.element(0)?.block_containing("language permutation info")
}

/// The entries of the raw info a Reach permutation's `raw info` index names:
/// `extra info` → `language permutation info[index]` → `raw info block`, one
/// per language it was imported in.
fn reach_raw_info_entries<'a>(infos: Option<&TagBlock<'a>>, permutation: &TagStruct<'_>) -> Vec<TagStruct<'a>> {
    let entries = || infos?.element(permutation.index("raw info")?)?.block_containing("raw info");
    entries().map(|block| block.iter().collect()).unwrap_or_default()
}

/// The index in [`REACH_LANGUAGES`] of a raw info entry's `language`.
fn reach_entry_language(entry: &TagStruct<'_>) -> Option<usize> {
    let language = entry.option("language");
    REACH_LANGUAGES.iter().position(|name| language.eq_ignore_ascii_case(name))
}

/// The frame count of a raw info entry: its first raw data's `+8` (the
/// field the tag shell labels `block alignment`; `0x140267CA0` copies it to
/// the language row the scheduler reads, reach-rows.md). 0 when it has none.
fn reach_entry_frames(entry: &TagStruct<'_>) -> u64 {
    let data = entry.block_containing("raw data").and_then(|data| data.element(0));
    data.map_or(0, |data| u64::try_from(data.int("block alignment")).unwrap_or(0))
}

/// One permutation's part of `0x140269BE0`, from one walk over its raw
/// info:
///
/// - the `skip fraction name` of its English entry (else the first;
///   `0x140266390` is asked for language 0) sets the skip type (or a fixed
///   skip), and that entry's frame count becomes
///   [`SoundPermutation::sample_count`];
/// - the 12 language rows `0x140269580` builds for a class that keeps every
///   language become [`SoundPermutation::language_sample_counts`]: row `i`
///   takes, through `0x140266390` → `0x140260BB0`, the first entry whose
///   `language` is [`REACH_LANGUAGES`]`[i]`; a language with no entry (or
///   no frames) leaves the row's 0;
/// - the first entry decides whether the permutation stays usable
///   ([`reach_permutation_usable`]).
///
/// Returns the comparator's key.
fn reach_permutation_postprocess(infos: Option<&TagBlock<'_>>, perm: &TagStruct<'_>, permutation: &mut SoundPermutation) -> ReachPermutationKey {
    let entries = reach_raw_info_entries(infos, perm);
    let mut english = None;
    if !entries.is_empty() {
        let mut rows = vec![None; REACH_LANGUAGES.len()];
        for entry in &entries {
            let Some(language) = reach_entry_language(entry) else { continue };
            if rows[language].is_none() {
                rows[language] = Some(reach_entry_frames(entry));
                if language == 0 {
                    english = Some(entry);
                }
            }
        }
        permutation.language_sample_counts = rows.into_iter().map(Option::unwrap_or_default).collect();
    }
    let mut skip = number(perm, "skip fraction").unwrap_or(0.0);
    let mut skip_type = i16::try_from(perm.int_or("play fraction type", -1)).unwrap_or(-1);
    if let Some(entry) = english.or(entries.first()) {
        match reach_skip_name(entry.string_id("skip fraction name")) {
            ReachSkipName::Named(named) => skip_type = named,
            ReachSkipName::Fixed(fixed) => skip = fixed,
            ReachSkipName::None => skip_type = -1,
        }
        permutation.sample_count = Some(reach_entry_frames(entry)).filter(|&frames| frames > 0);
    }
    let first_name = entries.first().map(|entry| entry.string_id("skip fraction name"));
    // The selector `0x1402644C0`: a type above 9 (unsigned; NONE included)
    // keeps the local fraction; 0–9 reads the named table.
    permutation.skip = match u8::try_from(skip_type) {
        Ok(row @ 0..=9) => SkipFraction::Named(row),
        Ok(_) | Err(_) => SkipFraction::Fixed(skip),
    };
    ReachPermutationKey {
        dvd_excluded: flag(perm, "permutation flags", "don't play in dvd build"),
        mission_limited: bounds(perm, "mission range").is_some_and(|(lo, hi)| lo > 0.0 || hi > 0.0),
        skips: skip > 0.0 || skip_type != -1,
        name: permutation.name.clone(),
        usable: reach_permutation_usable(first_name, skip),
    }
}

/// The marker flags of a Reach permutation chunk's `encoded size and
/// flags` word (chunk `+4`): bit 27 `can transition` and bit 29, the bits
/// the sound source tests when it retires a played chunk (`reach_tag_test`
/// `0x1405B8DB7`, `0x1405B9299`, `0x1405BA458`: `test [chunk+4],
/// 28000000h`; bit 27 is the chunk transition bit `0x140274CA2` reads,
/// loop-scheduler.md "Markers and hardware compatibility").
const REACH_CHUNK_MARKER_BITS: u32 = 0x2800_0000;

/// The encoded size in a Reach chunk word: its low 25 bits (Ares
/// `c_sound_chunk_flags_and_sample_size`: 25 size bits, 2 encoding bits,
/// 5 flag bits from bit 27).
const REACH_CHUNK_SIZE_MASK: u32 = 0x01FF_FFFF;

/// Where a recording's marker chunks end, as fractions of the whole
/// (ascending), from its chunks' `encoded size and flags` words in play
/// order: each chunk with [`REACH_CHUNK_MARKER_BITS`] ends at the
/// cumulative size through it over the total size. The session plays the
/// decoded recording whole, so a chunk's end is placed in proportion to
/// its encoded bytes: the native queue retires a chunk as its buffer
/// finishes, at its last frame, and for the PC codecs a chunk's share of
/// the bytes is its share of the frames \[traced: the postprocess cuts
/// `none (little endian)`, `ima adpcm` and `ms adpcm` chunks at whole
/// codec blocks (`0x140267CA0`: `(chunk->get_sample_size() %
/// permutation_raw_data->block_alignment) == 0` for compressions 3, 2
/// and 8), and those codecs give every block the same frame count; XMA,
/// the 360's, is not\]. Empty when no chunk is flagged or the sizes are all zero.
fn reach_marker_chunk_ends(words: &[u32]) -> Vec<f32> {
    let total: u64 = words.iter().map(|w| u64::from(w & REACH_CHUNK_SIZE_MASK)).sum();
    if total == 0 {
        return Vec::new();
    }
    let mut through = 0u64;
    let mut out = Vec::new();
    for w in words {
        through += u64::from(w & REACH_CHUNK_SIZE_MASK);
        if w & REACH_CHUNK_MARKER_BITS != 0 {
            out.push((through as f64 / total as f64) as f32);
        }
    }
    out
}

/// The `can transition` bit of a Reach chunk word (bit 27; `0x140274CA2`,
/// loop-scheduler.md: the chunk transition test of an early marker
/// transition).
const REACH_CHUNK_CAN_TRANSITION: u32 = 0x0800_0000;

/// Which of a recording's marker chunks (the chunks
/// [`reach_marker_chunk_ends`] places, by index among them) carry
/// [`REACH_CHUNK_CAN_TRANSITION`]. Same chunk words, same order.
fn reach_transition_chunks(words: &[u32]) -> Vec<u32> {
    let total: u64 = words.iter().map(|w| u64::from(w & REACH_CHUNK_SIZE_MASK)).sum();
    if total == 0 {
        return Vec::new();
    }
    words.iter().filter(|w| *w & REACH_CHUNK_MARKER_BITS != 0).enumerate().filter(|(_, w)| *w & REACH_CHUNK_CAN_TRANSITION != 0).map(|(i, _)| i as u32).collect()
}

fn reach_chunks(words: &[u32]) -> Vec<ReachChunk> {
    let total: u64 = words.iter().map(|w| u64::from(w & REACH_CHUNK_SIZE_MASK)).sum();
    if total == 0 {
        // The decoder uses this to recognize Reach recordings and find the
        // bank's real chunk layout even when the loose tag has no samples.
        return vec![ReachChunk { end: 1.0, can_transition: true }];
    }
    let mut through = 0;
    words.iter().map(|word| {
        through += u64::from(word & REACH_CHUNK_SIZE_MASK);
        ReachChunk { end: (through as f64 / total as f64) as f32, can_transition: word & REACH_CHUNK_CAN_TRANSITION != 0 }
    }).collect()
}

/// The `encoded size and flags` words of a Reach permutation's chunks: of
/// the loose `languages` block's English row (as for the raw info), else the
/// first row. For bank playback the decoder reports the actual selected
/// subsound's chunk stride instead, even for localized audio.
fn reach_permutation_chunk_words(perm: &TagStruct<'_>, context: &ReadContext<'_>) -> Vec<u32> {
    let Some(languages) = perm.block_containing("languages") else { return Vec::new() };
    let row = languages.iter().find(|row| row.int_or("source language", -1) == 0).or_else(|| languages.element(0));
    let Some(chunks) = row.and_then(|row| row.block_containing("chunks")) else { return Vec::new() };
    if !chunks.is_read() {
        context.passed_over.set(true);
        return Vec::new();
    }
    // A set top bit reads as a negative number.
    chunks.iter().map(|chunk| chunk.int("encoded size and flags") as u32).collect()
}

/// Reach's runtime permutation order (`0x140269BE0`): a stable partition
/// (`0x14025F2E0`) puts the usable permutations
/// ([`ReachPermutationKey::usable`]) first, their count becomes the pitch
/// range's `runtime usable permutation count` (`+56`, the count the
/// selector `0x1402644C0` draws from), and only those are sorted with the
/// comparator `0x140269480` (`0x1402601C0` over `[0, usable)`): `don't
/// play in dvd build` last, then mission-limited after unlimited, then
/// skipping after non-skipping, then by name without letter case. The
/// unusable keep their relative order after them. Each permutation keeps
/// its recording (its media id was made from its loose position and name,
/// so the raw-info index follows the permutation as the engine's does).
/// Boneyard (reach-rows.md): `desert_wind2_1`…`_7` before `m70_ext1`…`5`,
/// runtime 0..11 → loose 5..11, 0..4.
///
/// Returns the permutations and how many of them are usable.
fn reach_runtime_permutation_order(permutations: Vec<SoundPermutation>, keys: Vec<ReachPermutationKey>) -> (Vec<SoundPermutation>, usize) {
    let (mut usable, unusable): (Vec<_>, Vec<_>) = keys.into_iter().zip(permutations).partition(|(k, _)| k.usable);
    usable.sort_by(|(a, _), (b, _)| {
        a.dvd_excluded
            .cmp(&b.dvd_excluded)
            .then(a.mission_limited.cmp(&b.mission_limited))
            .then(a.skips.cmp(&b.skips))
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    let count = usable.len();
    (usable.into_iter().chain(unusable).map(|(_, p)| p).collect(), count)
}

/// The engine's `fmod bank subsound id hash`: djb2 (seed 5381, × 33,
/// wrapping) over the bytes after the first 11 of the lower-case
/// `data\<tag path>[\<pitch range>]\<permutation>` (the constant
/// `data\sound\`; the whole string when it is not longer than that).
///
/// A copy of blam-tags' `audio::fsb5::fmod_bank_subsound_id_hash`, which is
/// behind its `audio` feature (blam-sim does not turn that on: it never
/// decodes). Reverse-engineered there from reach_tag_test `sub_140256B00`;
/// the tests below repeat its vectors.
fn fmod_bank_subsound_id_hash(tag_path: &str, pitch_range: Option<&str>, permutation: &str) -> u32 {
    fn push_normalized(out: &mut String, part: &str) {
        for ch in part.chars() {
            out.push(if ch == '/' { '\\' } else { ch.to_ascii_lowercase() });
        }
    }
    let mut s = String::with_capacity(tag_path.len() + permutation.len() + 24);
    s.push_str("data\\");
    push_normalized(&mut s, tag_path);
    s.push('\\');
    if let Some(range) = pitch_range {
        push_normalized(&mut s, range);
        s.push('\\');
    }
    push_normalized(&mut s, permutation);
    let bytes = s.as_bytes();
    let tail = bytes.get(11..).filter(|tail| !tail.is_empty()).unwrap_or(bytes);
    tail.iter().fold(5381u32, |hash, &b| u32::from(b).wrapping_add(hash.wrapping_mul(33)))
}

/// Whether the pitch range's name is folded into the subsound id: with more
/// than one range always (an unnamed one as an empty component), with one
/// unless it is the implicit `|default|` (blam-tags `fmod_pitch_range_folder`,
/// copied for the same reason as [`fmod_bank_subsound_id_hash`]).
fn fmod_pitch_range_folder(pitch_range: &str, multiple_ranges: bool) -> Option<&str> {
    if multiple_ranges || !pitch_range.eq_ignore_ascii_case("|default|") { Some(pitch_range) } else { None }
}

// ---- Halo 4, H2AMP: Wwise events ----

/// A Halo 4 / H2AMP sound names Wwise events (`event name`, `player event
/// name`, `fallback event name`; Baboon `model.rs` `h4_event_names`); it has
/// no pitch ranges the classic path plays, and no media here. The native
/// postprocess's derived values are applied to this runtime copy (the tag
/// keeps the authored ones): the radius floor, the cooldown bit and each
/// external voice variant's file id (wwise-routing.md, external-tags.md).
fn read_events(root: &TagStruct<'_>, context: &ReadContext<'_>) -> SoundDefinition {
    let mut definition = SoundDefinition::empty(context.path, context.game);
    (definition.class, definition.class_name) = read_class(root);
    definition.events = stored_events(root);
    let has = |option: &str| flag(root, "flags", option);
    // The event layout's flags field carries the propagation bit too.
    definition.flags.instant_propagation = has("instant sound propagation");
    definition.flags.radio_combo_voice = has("radio combo voice");
    definition.flags.ignore_node_transform = has("ignore node transform");
    definition.flags.has_lipsync_data = has("has lipsync data");
    definition.sound_bank = root.reference("Sound bank").map(|bank| TagReference { group: Some(bank.group), path: bank.name.to_owned() });
    if definition.events.event.is_none() && definition.events.player_event.is_none() && definition.events.fallback_event.is_none() {
        definition.notes.push(format!("UnknownEvent: sound {}: names no event", context.path));
    }
    postprocess_form(&mut definition);
    definition
}

/// Read and postprocess the Wwise event fields directly from a Halo 4 or H2AMP
/// `sound` document, including any unsaved edits to its external voice rows.
pub fn read_wwise_sound_events(tag: &TagFile) -> SoundEvents {
    let mut events = stored_events(&tag.root());
    events_postprocess(&mut events);
    events
}

/// The event fields as the tag stores them.
fn stored_events(root: &TagStruct<'_>) -> SoundEvents {
    let event = |name: &str| Some(text(root, name)).filter(|event| !event.is_empty());
    let has = |option: &str| flag(root, "flags", option);
    SoundEvents {
        event: event("event name"),
        player_event: event("player event name"),
        fallback_event: event("fallback event name"),
        max_radius: number(root, "max radius").unwrap_or(0.0),
        // The layouts name it `Don't play time.`, the period included.
        dont_play_time_s: number(root, "don't play time.").or_else(|| number(root, "don't play time")).unwrap_or(0.0),
        cooldown: false,
        external_source: has("is external source"),
        override_external_event: has("override external source event"),
        voice_variants: read_voice_variants(root),
        delay_if_bank_missing: has("delay start if sound bank not loaded"),
    }
}

/// The `.sound` load step of Halo 4 and H2AMP (wwise-routing.md,
/// external-tags.md §2): a radius below 0.1 becomes 20, an interval of more
/// than 0.02 s sets the cooldown bit, and each external voice takes the id
/// of its file (H4 `0x1403472B0`, H2AMP `0x140344070`). A voice without a
/// path keeps 0: there is nothing to hash.
fn events_postprocess(events: &mut SoundEvents) {
    if events.max_radius < 0.1 || !events.max_radius.is_finite() {
        events.max_radius = 20.0;
    }
    events.cooldown = events.dont_play_time_s > 0.02;
    for voice in &mut events.voice_variants {
        voice.file_id = if voice.voice_path.is_empty() { 0 } else { external_voice_file_id(&voice.voice_path) };
    }
}

/// `lipsync info[0]` → `deterministic event info`, each row by field name
/// (external-tags.md §2).
fn read_voice_variants(root: &TagStruct<'_>) -> Vec<ExternalVoiceVariant> {
    let Some(rows) = root.block_containing("lipsync info").and_then(|b| b.element(0)).and_then(|info| info.block_containing("deterministic event info")) else {
        return Vec::new();
    };
    (0..rows.len())
        .filter_map(|index| rows.element(index))
        .map(|row| ExternalVoiceVariant {
            flags: named(&row, "flags").and_then(|field| field.flag_bits()).map_or(0, |bits| u32::try_from(bits & 0xFFFF_FFFF).unwrap_or(0)),
            voice_path: text(&row, "voice file path"),
            file_id: 0,
            duration_s: number(&row, "event duration").unwrap_or(0.0),
            skip_fraction: number(&row, "skip fraction").unwrap_or(0.0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reach chunk words: 25 size bits, flags from bit 27; a chunk with
    /// bit 27 (`can transition`) or bit 29 marks where it ends, in
    /// proportion to the encoded sizes (loop-scheduler.md, `0x1405B8D40`).
    #[test]
    fn reach_marker_chunks_end_at_their_cumulative_size() {
        let word = |size: u32, flags: u32| size | flags;
        let words = [word(100, 0), word(100, 1 << 27), word(200, 1 << 28), word(600, 1 << 29)];
        assert_eq!(reach_marker_chunk_ends(&words), vec![0.2, 1.0]);
        assert_eq!(
            reach_chunks(&words),
            vec![
                ReachChunk { end: 0.1, can_transition: false },
                ReachChunk { end: 0.2, can_transition: true },
                ReachChunk { end: 0.4, can_transition: false },
                ReachChunk { end: 1.0, can_transition: false },
            ]
        );
        // The encoding bits (25-26) and bit 28 are not markers.
        assert!(reach_marker_chunk_ends(&[word(10, 3 << 25), word(10, 1 << 28)]).is_empty());
        assert!(reach_marker_chunk_ends(&[1 << 27]).is_empty(), "no size: nowhere to place it");
        assert!(reach_marker_chunk_ends(&[]).is_empty());
        let whole_recording = vec![ReachChunk { end: 1.0, can_transition: true }];
        assert_eq!(reach_chunks(&[]), whole_recording);
        assert_eq!(reach_chunks(&[1 << 27]), whole_recording);
        // Bit 27 allows a transition; bit 29 alone only stamps the gate.
        assert_eq!(reach_transition_chunks(&[word(10, 1 << 29), word(10, 0), word(10, 1 << 27)]), vec![1]);
        assert!(reach_transition_chunks(&[1 << 27]).is_empty(), "no size");
        // A sign-extended word (bit 31 set) keeps its flags.
        let negative = (-1i32) as u32 & !(1 << 27) & !(1 << 29);
        assert!(reach_marker_chunk_ends(&[negative]).is_empty());
    }

    /// research w9 g3:78, `reach_tag_test` `0x140261710`: the selected row
    /// is the first the platform plays (PC mask 392: `none (little
    /// endian)` 3, `xma v2.0` 7, `ms adpcm` 8), whichever row comes first
    /// in the block; a sound importing none of the platform's compressions
    /// takes its first row; nothing selectable reads as 3.
    #[test]
    fn reach_compares_the_selected_compression_row() {
        let xma = Some(6);
        let xma2 = Some(7);
        let adpcm = Some(8);
        let imports = |codes: &[u8]| codes.iter().fold(0u32, |m, c| m | (1 << c));
        assert_eq!(REACH_PC_COMPRESSION_MASK, 392);
        // The first row is XMA (not a PC compression): the second is taken.
        assert_eq!(reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[6, 8]), &[xma, adpcm]), 8);
        assert_eq!(reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[6, 7]), &[xma, xma2]), 7);
        // Two sounds whose first rows agree but whose selected rows differ.
        let a = reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[6, 8]), &[xma, adpcm]);
        let b = reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[6, 7]), &[xma, xma2]);
        assert_ne!(a, b, "the compare sees a codec change the first rows hide");
        // Importing no PC compression: every compression is allowed.
        assert_eq!(reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[6]), &[xma]), 6);
        // Nothing selectable, an unknown row or no rows: 3.
        assert_eq!(reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[8]), &[xma]), 3);
        assert_eq!(reach_selected_compression(REACH_PC_COMPRESSION_MASK, imports(&[8]), &[None]), 3);
        assert_eq!(reach_selected_compression(REACH_PC_COMPRESSION_MASK, 0, &[]), 3);
    }

    /// Vectors from blam-tags `audio::fsb5` tests (reach_tag_test
    /// `sub_140256B00`, checked against haloreach_mcc `*.fsb.info` ids).
    #[test]
    fn subsound_id_hash_matches_the_engine() {
        let ambush = r"sound\dialog\combat\civilian_1\default\01_contact\ambush";
        assert_eq!(fmod_bank_subsound_id_hash(ambush, None, "ambush_1"), 0x0a77_3133);
        assert_eq!(fmod_bank_subsound_id_hash(ambush, None, "ambush_5"), 0x0a77_3137);
        let charge = r"sound\dialog\combat\grunt2\default\02_combat\charge";
        assert_eq!(fmod_bank_subsound_id_hash(charge, None, "charge1"), 0x3b31_4bb6);
        assert_eq!(fmod_bank_subsound_id_hash(charge, None, "charge10"), 0xa15a_c2a6);
        let dash = r"sound\characters\footsteps\chief\concrete_h3\dash";
        assert_eq!(fmod_bank_subsound_id_hash(dash, None, "concrete_dash9"), 0x7d1d_e8af);
        assert_eq!(fmod_bank_subsound_id_hash("SOUND/dialog/combat/civilian_1/default/01_contact/ambush", None, "AMBUSH_1"), 0x0a77_3133);
    }

    #[test]
    fn a_lone_default_range_is_not_folded_in() {
        assert_eq!(fmod_pitch_range_folder("|default|", false), None);
        assert_eq!(fmod_pitch_range_folder("|default|", true), Some("|default|"));
        assert_eq!(fmod_pitch_range_folder("low", false), Some("low"));
        assert_eq!(fmod_pitch_range_folder("", true), Some(""));
    }

    /// A Halo CE sound of one PCM permutation holding `samples`.
    fn ce_sound(samples: &[u8], gain: f32) -> TagFile {
        let path = blam_tags::test_kits::definitions_root().join("haloce_mcc").join("sound.json");
        let mut tag = TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut root = tag.root_mut();
        let mut ranges = root.field_mut("pitch ranges").expect("pitch ranges");
        let mut ranges = ranges.as_block_mut().expect("a block");
        ranges.add_element();
        let mut range = ranges.element_mut(0).expect("the range just added");
        let mut permutations = range.field_mut("permutations").expect("permutations");
        let mut permutations = permutations.as_block_mut().expect("a block");
        permutations.add_element();
        let mut permutation = permutations.element_mut(0).expect("the permutation just added");
        permutation.field_mut("samples").expect("samples").set(TagFieldData::Data(samples.to_vec())).expect("data");
        permutation.field_mut("gain").expect("gain").set(TagFieldData::RealFraction(gain)).expect("a fraction");
        tag
    }

    /// The form of `tag`, open under the name `sound\\a` in a kit of its own.
    fn form(tag: TagFile) -> Arc<SoundDefinition> {
        let kit = crate::tag_files::test_kits::documents(GameId::HaloCe, vec![(b"snd!", r"sound\a", tag)]);
        kit.tags().runtime::<SoundDefinition>((b"snd!", r"sound\a"), &SoundParams::default()).expect("a sound always gives a form")
    }

    /// Another version of the tag with the same samples has the same
    /// recordings: only other samples make another one.
    #[test]
    fn a_recording_is_known_by_its_samples_not_by_the_tags_version() {
        let content = |sound: &SoundDefinition| sound.media.iter().map(|media| media.content).collect::<Vec<_>>();
        let before = form(ce_sound(&[1; 64], 1.0));
        assert_eq!(before.media.len(), 1, "{:?}", before.notes);
        let louder = form(ce_sound(&[1; 64], 0.5));
        assert_ne!(before.pitch_ranges, louder.pitch_ranges);
        assert_eq!(content(&before), content(&louder));
        assert_ne!(content(&before), content(&form(ce_sound(&[2; 64], 1.0))));
        let permutation = &before.pitch_ranges[0].permutations[0];
        assert_eq!(before.recording(permutation).map(|media| media.id), permutation.media);
    }

    /// The samples stay in the tag: the form has their place, and gives them
    /// back whole.
    #[test]
    fn the_samples_are_read_from_their_place_in_the_tag() {
        let samples: Vec<u8> = (0..=255).cycle().take(70_000).collect();
        let sound = form(ce_sound(&samples, 1.0));
        let Some(MediaSource::InTag { samples: place, .. }) = sound.media.first().map(|media| &media.source) else { panic!("{:?}", sound.notes) };
        let read = place.read().expect("the kit is still open");
        assert_eq!((read.bytes, read.pieces), (samples, vec![70_000]));
    }

    #[test]
    fn a_tag_that_does_not_load_is_an_empty_sound_with_a_note() {
        let kit = crate::tag_files::test_kits::documents(GameId::Halo3, Vec::new());
        let sound = kit.tags().runtime::<SoundDefinition>((b"snd!", r"sound\none"), &SoundParams::default()).expect("no error");
        assert_eq!((sound.path.as_str(), sound.has_media(), sound.notes.len()), (r"sound\none", false, 1));
        assert!(sound.notes[0].starts_with("MissingTag: "), "{:?}", sound.notes);
    }

    fn key(name: &str) -> ReachPermutationKey {
        ReachPermutationKey { dvd_excluded: false, mission_limited: false, skips: false, name: name.to_owned(), usable: true }
    }

    fn named_permutation(name: &str) -> SoundPermutation {
        SoundPermutation { name: name.to_owned(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: None, language_sample_counts: Vec::new() }
    }

    #[test]
    fn reach_runtime_order_matches_boneyard() {
        // reach-rows.md: loose m70_ext1..5 then desert_wind2_1..7 run as
        // desert_wind2_1..7 then m70_ext1..5 (runtime 0..11 → loose 5..11, 0..4).
        let names: Vec<String> = (1..=5).map(|i| format!("m70_ext{i}")).chain((1..=7).map(|i| format!("desert_wind2_{i}"))).collect();
        let permutations = names.iter().map(|n| named_permutation(n)).collect();
        let keys = names.iter().map(|n| key(n)).collect();
        let runtime: Vec<String> = reach_runtime_permutation_order(permutations, keys).0.into_iter().map(|p| p.name).collect();
        let expected: Vec<String> = (5..12).chain(0..5).map(|i| names[i].clone()).collect();
        assert_eq!(runtime, expected);
    }

    #[test]
    fn reach_order_puts_dvd_mission_and_skipping_permutations_last() {
        let names = ["b", "a", "c", "d"];
        let mut keys: Vec<ReachPermutationKey> = names.iter().map(|n| key(n)).collect();
        keys[0].dvd_excluded = true;
        keys[1].skips = true;
        keys[2].mission_limited = true;
        let permutations = names.iter().map(|n| named_permutation(n)).collect();
        let runtime: Vec<String> = reach_runtime_permutation_order(permutations, keys).0.into_iter().map(|p| p.name).collect();
        assert_eq!(runtime, vec!["d", "a", "c", "b"]);
        // The name comparison ignores letter case.
        let permutations = vec![named_permutation("B"), named_permutation("a")];
        let runtime: Vec<String> = reach_runtime_permutation_order(permutations, vec![key("B"), key("a")]).0.into_iter().map(|p| p.name).collect();
        assert_eq!(runtime, vec!["a", "B"]);
    }

    #[test]
    fn reach_unusable_permutations_follow_the_sorted_usable_ones() {
        // 0x14025F2E0: a stable partition, then 0x1402601C0 sorts only the
        // usable prefix; the selector draws from that count.
        let names = ["d", "z", "c", "y", "a"];
        let mut keys: Vec<ReachPermutationKey> = names.iter().map(|n| key(n)).collect();
        keys[1].usable = false;
        keys[3].usable = false;
        let permutations = names.iter().map(|n| named_permutation(n)).collect();
        let (runtime, usable) = reach_runtime_permutation_order(permutations, keys);
        let runtime: Vec<String> = runtime.into_iter().map(|p| p.name).collect();
        assert_eq!(runtime, vec!["a", "c", "d", "z", "y"]);
        assert_eq!(usable, 3);
    }

    #[test]
    fn reach_partition_drops_never_and_unnamed_full_skips() {
        // 0x14025F2E0: unusable when the first raw-info entry's name is
        // string id 383 (`never`), or id 0 with a skip of at least 1.
        assert!(!reach_permutation_usable(Some("never"), 1.0));
        assert!(!reach_permutation_usable(Some(""), 1.0));
        assert!(reach_permutation_usable(Some(""), 0.99));
        // `secret` (815) skips always but stays usable; no entry: usable.
        assert!(reach_permutation_usable(Some("secret"), 1.0));
        assert!(reach_permutation_usable(Some("often"), 1.0));
        assert!(reach_permutation_usable(None, 1.0));
    }

    #[test]
    fn encodings_map_by_name_not_by_stored_index() {
        assert_eq!(encoding_index("mono"), Some(0));
        assert_eq!(encoding_index("stereo"), Some(1));
        // Halo 2 stores quad at 3 and codec at 2; the pools index is by name.
        assert_eq!(encoding_index("quad"), Some(2));
        assert_eq!(encoding_index("5.1"), Some(3));
        assert_eq!(encoding_index("codec"), Some(4));
        assert_eq!(encoding_index("surround"), None);
        assert_eq!(compression_index("xma"), Some(6));
        assert_eq!(compression_index("none (endian agnostic)"), Some(5));
        assert_eq!(compression_index("flac"), None);
        let d = SoundDefinition::empty("s", GameId::HaloReach);
        assert_eq!((d.encoding, d.sub_priority, d.ce_44khz, d.promotion_rules.is_empty()), (None, 0.0, false, true));
    }

    #[test]
    fn promotion_rules_take_their_pitch_range_length_and_clear_the_last_count() {
        // 0x140264820: increment T[pr], threshold (int)(max(0, n − 0.25)·T),
        // an invalid pitch range gives −1 and 0, the last rule's count is 0.
        let mut sound = SoundDefinition::empty("s", GameId::HaloReach);
        sound.sample_rate = Some(48_000);
        let permutation = |frames: u64| SoundPermutation { name: String::new(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: Some(frames), language_sample_counts: Vec::new() };
        sound.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 2,
            // 4,800 and 9,600 frames at 48 kHz: 100 and 200 ms, mean 150.
            permutations: vec![permutation(4_800), permutation(9_600)],
        });
        assert_eq!(promotion_pitch_range_ms(&sound, 0, false), 150);
        let stored = [(0, 3, 0.5), (7, 2, 1.0), (0, 4, 2.0)].map(|(pitch_range, maximum_playing_count, suppression_time_s)| StoredPromotionRule { pitch_range, maximum_playing_count, suppression_time_s });
        let rules = promotion_rules_postprocess(&sound, &stored, false);
        assert_eq!(rules.len(), 3);
        assert_eq!((rules[0].pitch_range, rules[0].increment_ms, rules[0].threshold_ms, rules[0].maximum_playing_count), (Some(0), 150, 412, 3));
        assert_eq!((rules[1].pitch_range, rules[1].increment_ms, rules[1].threshold_ms), (None, 0, 0));
        assert_eq!((rules[2].maximum_playing_count, rules[2].threshold_ms), (0, 0), "the last rule's count is forced to 0");
    }

    #[test]
    fn promotion_length_reads_the_sounds_lowest_pitch_at_the_fmod_rate() {
        // 0x140269790: min = the smaller random pitch bound plus the
        // smaller scale pitch modifier (sound +72/+74, +112/+114), not the
        // range's bend bounds; the rate is 48 kHz under FMOD, not the tag's.
        let mut sound = SoundDefinition::empty("s", GameId::HaloReach);
        sound.sample_rate = Some(22_050);
        sound.playback.random_pitch_bounds = (0.0, -600.0);
        sound.scale.pitch_modifier_cents = (100, -600);
        let permutation = |frames: u64| SoundPermutation { name: String::new(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: Some(frames), language_sample_counts: Vec::new() };
        sound.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (-2400.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            // Both permutations count, usable or not.
            actual_permutation_count: 1,
            // 4,800 and 9,600 frames at 48 kHz, ×2 for min = −1200 cents.
            permutations: vec![permutation(4_800), permutation(9_600)],
        });
        assert_eq!(promotion_pitch_range_ms(&sound, 0, false), 300);
    }

    #[test]
    fn promotion_length_averages_language_rows_and_counts_every_permutation() {
        // 0x140264820: each permutation's mean over its language rows
        // (0x140269580: 12 rows when the class keeps every language, a
        // missing language 0), summed and divided by the range's
        // permutation count; a permutation without frames still counts, as 0.
        let mut sound = SoundDefinition::empty("s", GameId::HaloReach);
        let mut rows = vec![0u64; 12];
        rows[0] = 48_000;
        rows[1] = 96_000;
        // English 1 s, Japanese 2 s, the other ten 0: a 250 ms mean.
        let multilingual = SoundPermutation { name: String::new(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: Some(48_000), language_sample_counts: rows };
        let one_row = SoundPermutation { name: String::new(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: Some(84_000), language_sample_counts: Vec::new() };
        let no_frames = SoundPermutation { name: String::new(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: None, language_sample_counts: Vec::new() };
        sound.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 3,
            // (250 + 1750 + 0) / 3.
            permutations: vec![multilingual, one_row, no_frames],
        });
        assert_eq!(promotion_pitch_range_ms(&sound, 0, true), 666);
        // A class that does not has the one row: (1000 + 1750 + 0) / 3.
        assert_eq!(promotion_pitch_range_ms(&sound, 0, false), 916);
        let rows = |permutation: usize, every_language| reach_language_frames(&sound.pitch_ranges[0].permutations[permutation], every_language).len();
        assert_eq!([rows(0, true), rows(0, false), rows(1, true), rows(2, true)], [12, 1, 1, 0]);
    }

    #[test]
    fn reach_languages_follow_the_language_enum() {
        // The row index is the raw info `language` byte 0x140260BB0
        // compares: the `sound_language` enum's option order.
        assert_eq!(REACH_LANGUAGES.len(), 12);
        assert_eq!((REACH_LANGUAGES[0], REACH_LANGUAGES[2], REACH_LANGUAGES[11]), ("english", "german", "polish"));
    }

    #[test]
    fn external_voice_ids_are_case_preserving_fnv1_32() {
        // FNV-1 (multiply, then XOR) of "a" from seed 0x811c9dc5.
        assert_eq!(external_voice_file_id("a"), 0x050c_5d7e);
        assert_eq!(external_voice_file_id(""), 0x811c_9dc5);
        assert_ne!(external_voice_file_id(r"sound\Dialog\A.wav"), external_voice_file_id(r"sound\dialog\a.wav"));
        assert_ne!(external_voice_file_id(r"a\b.wav"), external_voice_file_id("a/b.wav"));
    }

    #[test]
    fn event_cooldown_blocks_through_the_interval() {
        // wwise-routing.md: 30 Hz, 10 s, posted at tick 600.
        let events = SoundEvents { dont_play_time_s: 10.0, cooldown: true, ..SoundEvents::default() };
        let at = |tick: f64| tick / 30.0;
        assert!(event_cooldown_allows(&events, None, at(600.0)));
        // Never posted: `last` is the cleared table's 0, so the first 10 s
        // of the map are blocked too.
        assert!(!event_cooldown_allows(&events, None, at(299.0)));
        assert!(!event_cooldown_allows(&events, None, at(300.0)), "exactly 10 s after the map began");
        assert!(event_cooldown_allows(&events, None, at(301.0)));
        assert!(!event_cooldown_allows(&events, Some(at(600.0)), at(899.0)));
        assert!(!event_cooldown_allows(&events, Some(at(600.0)), at(900.0)), "exactly 10 s is still blocked");
        assert!(event_cooldown_allows(&events, Some(at(600.0)), at(901.0)));
        // Without the 0x800 bit (interval ≤ 0.02 s) every post goes.
        let none = SoundEvents { dont_play_time_s: 0.02, cooldown: false, ..SoundEvents::default() };
        assert!(event_cooldown_allows(&none, Some(1.0), 1.0));
    }

    #[test]
    fn pitch_range_distances_read_zero_when_absent() {
        let mut d = SoundDefinition::empty("s", GameId::HaloReach);
        assert!(d.pitch_range_distance(0).is_empty());
        d.pitch_range_distances.push(DistanceParameters { maximum: 8.0, ..DistanceParameters::default() });
        assert_eq!(d.pitch_range_distance(0).maximum, 8.0);
        assert!(!d.pitch_range_distance(0).is_empty());
        assert!(d.pitch_range_distance(3).is_empty());
        let sustain = DistanceParameters { envelope: DistanceEnvelope { sustain_db: -3.0, ..DistanceEnvelope::default() }, ..DistanceParameters::default() };
        assert!(!sustain.is_empty(), "a nonzero sustain level is a field to overlay");
        assert!(!SoundFlags::default().fake_spatialization_with_distance);
    }

    /// With `BLAM_TEST_H4EK`: the event layout's `has lipsync data` is read
    /// by option name (a dialog line sets it; a weapon sound does not), the
    /// bit the cue callback `0x140E3B3A0` tests.
    #[test]
    #[ignore = "reads the H4 editing kit (BLAM_TEST_H4EK)"]
    fn kit_halo4_has_lipsync_data_is_read_by_option_name() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let dialog = r"sound\dialog\combat\storm_marine01\default\09_involuntary\pain";
        if !tags.exists((b"snd!", dialog)) {
            eprintln!("skip: {dialog} is not in the kit");
            return;
        }
        let read = tags.runtime::<SoundDefinition>((b"snd!", dialog), &SoundParams::default()).expect("a sound always gives a form");
        assert!(read.flags.has_lipsync_data, "{dialog}: {:?}", read.notes);
        assert!(!SoundFlags::default().has_lipsync_data);
    }

    #[test]
    fn reach_skip_names_map_like_the_postprocess() {
        assert_eq!(reach_skip_name("almost_never"), ReachSkipName::Named(0));
        assert_eq!(reach_skip_name("Often"), ReachSkipName::Named(3));
        assert_eq!(reach_skip_name("always"), ReachSkipName::Fixed(0.0));
        assert_eq!(reach_skip_name("never"), ReachSkipName::Fixed(1.0));
        assert_eq!(reach_skip_name("secret"), ReachSkipName::Fixed(1.0), "string id 815 takes skip 1 (0x140269BE0)");
        assert_eq!(reach_skip_name(""), ReachSkipName::None);
    }

    #[test]
    fn a_named_skip_is_the_globals_row() {
        let mut tables = SoundTables::empty(GameId::HaloReach);
        tables.reach_named_skips[2] = 0.4;
        assert_eq!(SkipFraction::Named(2).value(&tables), 0.4);
        assert_eq!(SkipFraction::Named(9).value(&tables), 0.0);
        assert_eq!(SkipFraction::Fixed(0.7).value(&tables), 0.7);
    }

    /// Reach's distance overlay replaces on any nonzero field
    /// (`reach_tag_test` `0x140263140` tests `!= 0.0`), so a negative
    /// definition minimum is read and overlays the class's; the other
    /// titles' bounds still take it as unset and fall back to the class.
    #[test]
    fn reach_overlays_a_negative_definition_distance() {
        use crate::sound::game_sound_spatialization::{reach_distance_parameters, sound_distance_bounds};
        use crate::sound::sound_classes::SoundClass;
        let path = blam_tags::test_kits::definitions_root().join("haloreach_mcc").join("sound.json");
        let mut tag = TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("playback/distance parameters/minimum distance").expect("Reach keeps the distances one struct down");
            assert!(field.set(TagFieldData::Real(-2.0)).is_ok());
        }
        let root = tag.root();
        let playback = read_playback(&struct_named(&root, "playback").expect("a playback struct"));
        assert_eq!((playback.minimum_distance, playback.maximum_distance), (Some(-2.0), None));
        let mut sound = SoundDefinition::empty("s", GameId::HaloReach);
        sound.playback = playback;
        let class = SoundClass::unlimited(0, "c", 1.0, 30.0);
        let (bounds, _) = reach_distance_parameters(&sound, Some(&class), None, None);
        assert_eq!((bounds.minimum, bounds.minimum_source, bounds.maximum, bounds.maximum_source), (-2.0, "sound", 30.0, "class"));
        let bounds = sound_distance_bounds(GameId::HaloReach, &sound, Some(&class), None);
        assert_eq!((bounds.minimum, bounds.minimum_source), (1.0, "class"), "the loop summary's positive-only fallback");
    }
}
