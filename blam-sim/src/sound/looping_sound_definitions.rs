//! A `sound_looping` (`lsnd`) tag as the loop controller uses it (Ares
//! `looping_sound_manager.h`; classic.md §3; native.md §1).
//!
//! Halo CE reads 160-byte tracks with start/loop/end/alt loop/alt end (MCC
//! `0x884620`); Halo 2 through Reach have in/loop/out/alt loop/alt out/alt
//! trans in/alt trans out; Reach adds marker waiting, period types,
//! explicit fade modes and layers. Every field is read by name and every
//! flag by option name, so the per-game positions never matter.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{TagFieldData, TagStruct};

use crate::tag_files::BackendTags;

/// A track's flags (by option name; positions differ per game).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrackFlags {
    pub fade_in_at_start: bool,
    pub fade_out_at_stop: bool,
    pub crossfade_alt_loop: bool,
    pub master_surround_sound_track: bool,
    pub fade_out_at_alt_stop: bool,
    /// Reach `make fades wait for markers` (track flag `0x10`): while the
    /// marker gate is closed the stop's authored fade bits are suppressed
    /// (loop-scheduler.md "Stop selection", `0x14027423D`).
    pub wait_for_marker: bool,
    /// Reach `layer flags` → `make layer wait for markers`: a layer change
    /// waits for an open marker gate (loop-scheduler.md "Layer selection",
    /// `0x140272D00`).
    pub layer_wait_for_marker: bool,
}

/// Reach's `looping_sound_fade_modes` (a track's four fades and its two
/// layer fades, a detail's fade out), resolved by option name. The
/// session's fade shapes are chosen by the world
/// ([`crate::sound::sound_commands::FadeCurve`]); this is the authored
/// choice it reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LoopFadeMode {
    /// `default`: the class's loop fade shape.
    #[default]
    Default,
    Linear,
    EqualPower,
    InversePower,
    SCurve,
}

impl LoopFadeMode {
    /// The mode a `... mode` enum field names; `Default` when absent or
    /// unrecognized.
    fn read(s: &TagStruct<'_>, field: &str) -> Self {
        let Some(f) = s.field(field) else { return LoopFadeMode::Default };
        if f.enum_is("linear") {
            LoopFadeMode::Linear
        } else if f.enum_is("equal power") {
            LoopFadeMode::EqualPower
        } else if f.enum_is("inverse power") {
            LoopFadeMode::InversePower
        } else if f.enum_is("s curve") {
            LoopFadeMode::SCurve
        } else {
            LoopFadeMode::Default
        }
    }
}

/// A track's fade modes (Reach; `Default` elsewhere).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrackFadeModes {
    pub fade_in: LoopFadeMode,
    pub fade_out: LoopFadeMode,
    pub alt_crossfade: LoopFadeMode,
    pub alt_fade_out: LoopFadeMode,
    pub layer_fade_in: LoopFadeMode,
    pub layer_fade_out: LoopFadeMode,
}

/// One loop track (Halo 2 on; Halo CE's five references map onto
/// `in`/`loop`/`out`/`alt_loop`/`alt_out`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoopTrack {
    pub name: String,
    pub flags: TrackFlags,
    /// `gain` dB.
    pub gain_db: f32,
    /// `fade in duration`, `fade out duration` seconds.
    pub fade_in_s: f32,
    pub fade_out_s: f32,
    /// The `sound` tags of each component, `None` when empty.
    pub r#in: Option<String>,
    pub r#loop: Option<String>,
    pub out: Option<String>,
    pub alt_loop: Option<String>,
    pub alt_out: Option<String>,
    pub alt_trans_in: Option<String>,
    pub alt_trans_out: Option<String>,
    /// `alt crossfade duration`, `alt fade out duration` seconds.
    pub alt_crossfade_s: f32,
    pub alt_fade_out_s: f32,
    /// Reach: the layer this track belongs to, 1–4 (`None`: layer zero,
    /// always active).
    pub layer: Option<u16>,
    /// Reach `layer fade in duration`, `layer fade out duration` seconds:
    /// the ramp when the layer mask turns the track on or off.
    pub layer_fade_in_s: f32,
    pub layer_fade_out_s: f32,
    /// Reach: the authored fade modes (the explicit `... mode` fields).
    pub fade_modes: TrackFadeModes,
}

/// A detail's flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DetailFlags {
    pub dont_play_with_alternate: bool,
    pub dont_play_without_alternate: bool,
    pub start_immediately_with_loop: bool,
    /// Reach: the detail keeps playing when the loop fades (`don't fade with loop`).
    pub dont_fade_with_loop: bool,
    /// Reach: inherit the loop's scale.
    pub inherit_scale: bool,
    /// Halo 3 / ODST `stop with loop`: the detail stops when the loop does
    /// (Ares `_detail_stop_with_loop_bit`). Not Reach's `don't fade with loop`,
    /// which sits at the same position with the opposite sense.
    pub stop_with_loop: bool,
}

/// Reach's `period type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DetailPeriod {
    /// The period counts from the previous detail's start.
    #[default]
    FromStart,
    /// It ignores how long the previous detail played.
    IgnorePlaybackTime,
    /// It counts from the end of the previous detail's playback.
    FromEndOfPlayback,
}

/// One detail sound.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoopDetail {
    pub name: String,
    pub sound: Option<String>,
    /// `random period bounds` seconds.
    pub period_bounds: (f32, f32),
    pub gain_db: f32,
    pub flags: DetailFlags,
    pub period: DetailPeriod,
    /// `yaw bounds`, `pitch bounds` radians; `distance bounds` world units.
    pub yaw_bounds: (f32, f32),
    pub pitch_bounds: (f32, f32),
    pub distance_bounds: (f32, f32),
    /// Reach: the detail's own `fade out duration` seconds (when the loop
    /// fades it).
    pub fade_out_s: f32,
    /// Reach: the detail's `fade out mode`.
    pub fade_out_mode: LoopFadeMode,
    /// Halo CE: the loop's `detail sound period` multipliers at scale zero
    /// and one (MCC `0x884620` lerps the initial period by the loop's scale);
    /// a stored zero reads as one. `None` for later games.
    pub period_scale: Option<(f32, f32)>,
}

/// The loop's flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopFlags {
    pub deafening_to_ai: bool,
    pub not_a_loop: bool,
    pub stops_music: bool,
    pub always_spatialize: bool,
    pub synchronize_playback: bool,
    pub synchronize_tracks: bool,
    pub fake_spatialization_with_distance: bool,
    pub combine_all_3d_playback: bool,
    /// Halo 2: the loop's legacy-only / remastered-only marks (loop layout).
    pub legacy_only: bool,
    pub remastered_only: bool,
    /// Reach `don't apply random spatialization to details` (Halo 2, Halo 3
    /// and ODST name no such flag): a detail plays at the loop's own point,
    /// with no random offset and none of the offset's draws
    /// ([`crate::sound::looping_sound_manager`]; `reach_tag_test`
    /// `0x14026F6A0`).
    pub dont_apply_random_spatialization_to_details: bool,
    /// Halo 4 / H2AMP `Use vehicle parent for playerness`: a loop that gets
    /// its own Wwise game object takes its `player_type` from its vehicle
    /// owner's parent vehicle (whether a player sits in it) instead of its
    /// owner (H4 `0x140204BC0`, H2AMP `0x140200800`;
    /// [`crate::sound::sound_wwise_emitters::loop_emitter_is_player`]).
    pub use_vehicle_parent_for_playerness: bool,
    /// Halo 4 / H2AMP `Implicit speed RPTC` (its option's explanation names
    /// the parameter: `looping_sound_speed`): the loop's update sends its
    /// owner object's speed as `looping_sound_speed`, on an object record
    /// only (H4 `0x140212350` case 4, H2AMP `0x14020E020`;
    /// [`crate::sound::sound_wwise_emitters`]). Without it no speed is sent.
    pub implicit_speed_rtpc: bool,
    /// Halo 4 / H2AMP `don't delay retries!` (its explanation: "don't delay
    /// retrying the looping sound, in case the bank is loaded now"; looping
    /// sound definition flag `0x800`): a loop whose start failed posts again
    /// without its backoff wait (H4 360 `update_potentially_audible_looping_sound`
    /// `0x82F88998`, H4 `0x140212350`, H2AMP `0x14020E020`: the wait is only
    /// counted down with `0x800` clear).
    pub dont_delay_retries: bool,
}

/// A `sound_looping` tag.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopingSoundDefinition {
    pub path: String,
    pub game: GameId,
    pub flags: LoopFlags,
    /// `martys music time` seconds, `runtime distance bounds` (tool-computed;
    /// zero in loose tags).
    pub music_time_s: f32,
    pub distance_bounds: (f32, f32),
    /// Halo CE: `detail sound period` scale, `continuous damage effect`.
    pub sound_class: Option<u16>,
    pub tracks: Vec<LoopTrack>,
    pub details: Vec<LoopDetail>,
    /// Halo 2: the `remastered` loop redirect, when valid.
    pub remastered: Option<String>,
    /// Halo 4 / H2AMP: the first track's `in`/`out` events go to Wwise
    /// (spec §6.2); the classic controller reports `UnsupportedVersion`.
    pub wwise: bool,
    /// Halo 4 / H2AMP: the loop's `maximum radius` after the tag
    /// postprocess (below 0.1 it becomes 7.0: native.md §2, H4
    /// `0x140346C10`, H2AMP `0x140344270`, definition +32;
    /// [`crate::sound::game_sound_spatialization::wwise_loop_maximum_radius`]).
    /// The distance resolver uses it where nothing else bounds the loop.
    /// `None` for the other titles.
    pub maximum_radius: Option<f32>,
    pub notes: Vec<String>,
}

impl LoopingSoundDefinition {
    /// Every `sound` tag it names (tracks' components, details), once each,
    /// in authored order: what preparation reads.
    pub fn sounds(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut push = |s: &Option<String>| {
            if let Some(s) = s
                && !out.iter().any(|o| o.eq_ignore_ascii_case(s))
            {
                out.push(s.clone());
            }
        };
        for t in &self.tracks {
            for s in [&t.r#in, &t.r#loop, &t.out, &t.alt_loop, &t.alt_out, &t.alt_trans_in, &t.alt_trans_out] {
                push(s);
            }
        }
        for d in &self.details {
            push(&d.sound);
        }
        out
    }
}

/// Read `path` as a `sound_looping` tag. `Err` carries why it could not be
/// read (the caller reports `MissingTag`).
///
/// Every field is read by name, so one reader serves every game's layout
/// (definitions `<game>/sound_looping.json`):
///
/// - **Halo CE** (and Halo 2's version-0 tracks): `start`, `loop`, `end`,
///   `alternate loop`, `alternate end`, mapped onto `in`, `loop`, `out`,
///   `alt loop`, `alt out`. CE's gains are `real_fraction` amplitudes where a
///   stored zero is the default of one (240 of the CE kit's 407 loops store
///   zero on track 0), converted to dB here. CE has one fade-out duration
///   (`+12`), which MCC `0x884620` also uses for the alternate crossfade and
///   the alternate stop (loop-scheduler.md "CE ... `+12` shared").
/// - **Halo 2 on**: `in`, `loop`, `out`, `alt loop`, `alt out`,
///   `alt trans in`, `alt trans out`, `alt crossfade duration`,
///   `alt fade out duration`. Halo 2's version-1 detail gain is unnamed: it
///   is the real right after `random period bounds`.
/// - **Reach**: the `master marker track`'s flags, gain and fades are copied
///   onto the other tracks as the load postprocess does (loop-scheduler.md
///   "Reach master tracks": MCC `0x14025B2F0`, first name match wins, an
///   unmatched nonempty name falls back to track zero); `period type`,
///   layers and the detail's own fade-out.
/// - **Halo 4 / H2AMP**: read the same way, marked [`LoopingSoundDefinition::wwise`].
pub fn read_looping_sound(tags: &BackendTags, path: &str) -> Result<Arc<LoopingSoundDefinition>, String> {
    let game = tags.game();
    let tag = tags.read_tag_shared("sound_looping", path).map_err(|e| format!("sound_looping {path}: {e}"))?;
    let root = tag.root();
    let mut notes = Vec::new();
    let classic_halo1 = game == GameId::HaloCe;

    let flags = LoopFlags {
        deafening_to_ai: flag(&root, "flags", "deafening to AIs"),
        not_a_loop: flag(&root, "flags", "not a loop"),
        stops_music: flag(&root, "flags", "stops music"),
        always_spatialize: flag(&root, "flags", "always spatialize"),
        synchronize_playback: flag(&root, "flags", "synchronize playback"),
        synchronize_tracks: flag(&root, "flags", "synchronize tracks"),
        fake_spatialization_with_distance: flag(&root, "flags", "fake spatialization with distance"),
        combine_all_3d_playback: flag(&root, "flags", "combine all 3d playback"),
        legacy_only: flag(&root, "flags", "legacy only"),
        remastered_only: flag(&root, "flags", "remastered only"),
        dont_apply_random_spatialization_to_details: flag(&root, "flags", "don't apply random spatialization to details"),
        use_vehicle_parent_for_playerness: flag(&root, "flags", "Use vehicle parent for playerness"),
        implicit_speed_rtpc: flag(&root, "flags", "Implicit speed RPTC"),
        dont_delay_retries: flag(&root, "flags", "don't delay retries!"),
    };

    // `marty's music time`: a real before Reach, real bounds from Reach on
    // (the upper bound kept).
    let music_time_s = root.read_real("marty's music time").unwrap_or_else(|| root.read_real_bounds("marty's music time").upper);
    let distance = root.read_real_bounds("runtime distance bounds");
    let sound_class = root
        .field("runtime sound class")
        .and_then(|f| f.enum_index())
        .and_then(|i| u16::try_from(i).ok());

    // Halo CE: the two `detail sound period` multipliers (at scale zero,
    // then at scale one), as MCC `0x884620` reads them at +4 and +16.
    let period_scale = if classic_halo1 {
        let periods: Vec<f32> = root
            .fields()
            .filter(|f| f.clean_name().eq_ignore_ascii_case("detail sound period"))
            .filter_map(|f| match f.value() {
                Some(TagFieldData::Real(r)) => Some(r),
                _ => None,
            })
            .collect();
        let one_if_zero = |v: f32| if v == 0.0 || !v.is_finite() { 1.0 } else { v };
        Some((one_if_zero(periods.first().copied().unwrap_or(0.0)), one_if_zero(periods.get(1).copied().unwrap_or(0.0))))
    } else {
        None
    };

    let mut tracks = Vec::new();
    if let Some(block) = root.field("tracks").and_then(|f| f.as_block()) {
        for i in 0..block.len() {
            let Some(e) = block.element(i) else { continue };
            tracks.push(read_track(&e, game));
        }
    }
    if game == GameId::HaloReach || game == GameId::Halo4 || game == GameId::Halo2Amp || game == GameId::CampaignEvolved {
        apply_master_track(&root, &mut tracks, &mut notes);
    }

    let mut details = Vec::new();
    if let Some(block) = root.field("detail sounds").and_then(|f| f.as_block()) {
        for i in 0..block.len() {
            let Some(e) = block.element(i) else { continue };
            let mut detail = read_detail(&e, game);
            detail.period_scale = period_scale;
            details.push(detail);
        }
    }

    let remastered = reference(&root, "remastered looping sound");
    let wwise = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    if wwise {
        notes.push("Wwise title: the loop's events play through the Wwise runtime (spec §6.2), not the classic controller".to_owned());
    }

    Ok(Arc::new(LoopingSoundDefinition {
        path: path.to_owned(),
        game,
        flags,
        music_time_s,
        distance_bounds: (distance.lower, distance.upper),
        sound_class,
        tracks,
        details,
        remastered,
        wwise,
        maximum_radius: wwise.then(|| crate::sound::game_sound_spatialization::wwise_loop_maximum_radius(crate::sound::sound_definitions::number(&root, "maximum radius").unwrap_or(0.0))),
        notes,
    }))
}

/// Whether the flags field `field` has its option `option` set (matched by
/// stored name, display name or `{alias}`; false when either is absent).
fn flag(s: &TagStruct<'_>, field: &str, option: &str) -> bool {
    s.field(field).and_then(|f| f.flag(option)).is_some_and(|f| f.is_set())
}

/// The `sound` path a reference names, without its extension; `None` when
/// empty.
fn reference(s: &TagStruct<'_>, name: &str) -> Option<String> {
    let (_, path) = s.read_tag_ref_with_group(name)?;
    if path.is_empty() {
        return None;
    }
    let stem = match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("sound") || ext.eq_ignore_ascii_case("sound_looping") => stem.to_owned(),
        _ => path,
    };
    Some(stem)
}

/// The first of `names` that `s` has, as a reference.
fn reference_any(s: &TagStruct<'_>, names: &[&str]) -> Option<String> {
    names.iter().find(|n| s.field(n).is_some()).and_then(|n| reference(s, n))
}

/// A Halo CE `real_fraction` gain as dB: a stored zero (or less) is the
/// default of one.
fn fraction_to_db(g: f32) -> f32 {
    if g > 0.0 && g.is_finite() { 20.0 * g.log10() } else { 0.0 }
}

fn read_track(e: &TagStruct<'_>, game: GameId) -> LoopTrack {
    let halo1 = game == GameId::HaloCe;
    let flags = TrackFlags {
        fade_in_at_start: flag(e, "flags", "fade in at start"),
        fade_out_at_stop: flag(e, "flags", "fade out at stop"),
        // Halo CE calls it `fade in alternate`.
        crossfade_alt_loop: flag(e, "flags", "crossfade alt loop") || flag(e, "flags", "fade in alternate"),
        master_surround_sound_track: flag(e, "flags", "master surround sound track"),
        fade_out_at_alt_stop: flag(e, "flags", "fade out at alt stop"),
        wait_for_marker: flag(e, "flags", "make fades wait for markers"),
        layer_wait_for_marker: flag(e, "layer flags", "make layer wait for markers"),
    };
    let gain = e.read_real("gain").unwrap_or(0.0);
    let gain_db = if halo1 { fraction_to_db(gain) } else { gain };
    let fade_out_s = e.read_real("fade out duration").unwrap_or(0.0);
    // Halo CE (and Halo 2 version-0 tracks) share the one fade-out duration
    // for the alternate crossfade and stop (MCC `0x884620` reads +12).
    let has_alt_durations = e.field("alt crossfade duration").is_some();
    let layer = e.field("layer").and_then(|f| f.enum_index()).and_then(|i| u16::try_from(i).ok()).filter(|&i| i > 0);
    LoopTrack {
        name: e.read_string_id("name").unwrap_or_default(),
        flags,
        gain_db,
        fade_in_s: e.read_real("fade in duration").unwrap_or(0.0),
        fade_out_s,
        r#in: reference_any(e, &["in", "start"]),
        r#loop: reference(e, "loop"),
        out: reference_any(e, &["out", "end"]),
        alt_loop: reference_any(e, &["alt loop", "alternate loop"]),
        alt_out: reference_any(e, &["alt out", "alternate end"]),
        alt_trans_in: reference(e, "alt trans in"),
        alt_trans_out: reference(e, "alt trans out"),
        alt_crossfade_s: if has_alt_durations { e.read_real("alt crossfade duration").unwrap_or(0.0) } else { fade_out_s },
        alt_fade_out_s: if has_alt_durations { e.read_real("alt fade out duration").unwrap_or(0.0) } else { fade_out_s },
        layer,
        layer_fade_in_s: e.read_real("layer fade in duration").unwrap_or(0.0),
        layer_fade_out_s: e.read_real("layer fade out duration").unwrap_or(0.0),
        fade_modes: TrackFadeModes {
            fade_in: LoopFadeMode::read(e, "fade in mode"),
            fade_out: LoopFadeMode::read(e, "fade out mode"),
            alt_crossfade: LoopFadeMode::read(e, "alt crossfade mode"),
            alt_fade_out: LoopFadeMode::read(e, "alt fade out mode"),
            layer_fade_in: LoopFadeMode::read(e, "layer fade in mode"),
            layer_fade_out: LoopFadeMode::read(e, "layer fade out mode"),
        },
    }
}

fn read_detail(e: &TagStruct<'_>, game: GameId) -> LoopDetail {
    let halo1 = game == GameId::HaloCe;
    let period = e.read_real_bounds("random period bounds");
    let gain = e.read_real("detail gain").or_else(|| e.read_real("gain")).or_else(|| real_after(e, "random period bounds")).unwrap_or(0.0);
    let yaw = e.read_angle_bounds("yaw bounds");
    let pitch = e.read_angle_bounds("pitch bounds");
    let distance = e.read_real_bounds("distance bounds");
    let is_reach_style = e.field("period type").is_some();
    let period_type = match e.field("period type") {
        Some(f) if f.enum_is("relative to end of playback") => DetailPeriod::FromEndOfPlayback,
        Some(_) => DetailPeriod::IgnorePlaybackTime,
        None => DetailPeriod::FromStart,
    };
    LoopDetail {
        name: e.read_string_id("name").unwrap_or_default(),
        sound: reference(e, "sound"),
        period_bounds: (period.lower, period.upper),
        gain_db: if halo1 { fraction_to_db(gain) } else { gain },
        flags: DetailFlags {
            dont_play_with_alternate: flag(e, "flags", "don't play with alternate"),
            dont_play_without_alternate: flag(e, "flags", "don't play without alternate"),
            start_immediately_with_loop: flag(e, "flags", "start immediately with loop"),
            dont_fade_with_loop: is_reach_style && flag(e, "flags", "don't fade with loop"),
            inherit_scale: flag(e, "flags", "inherit scale from loop"),
            stop_with_loop: flag(e, "flags", "stop with loop"),
        },
        period: period_type,
        yaw_bounds: (yaw.lower, yaw.upper),
        pitch_bounds: (pitch.lower, pitch.upper),
        distance_bounds: (distance.lower, distance.upper),
        fade_out_s: e.read_real("fade out duration").unwrap_or(0.0),
        fade_out_mode: LoopFadeMode::read(e, "fade out mode"),
        period_scale: None,
    }
}

/// The value of the first `real` field after the field named `name` (Halo
/// 2's version-1 detail gain has no name in the definitions).
fn real_after(e: &TagStruct<'_>, name: &str) -> Option<f32> {
    e.fields_all()
        .skip_while(|f| !f.clean_name().eq_ignore_ascii_case(name))
        .skip(1)
        .find_map(|f| match f.value() {
            Some(TagFieldData::Real(r)) => Some(r),
            _ => None,
        })
}

/// Reach's `master marker track` postprocess (loop-scheduler.md "Reach
/// master tracks", MCC `0x14025B2F0` / `0x14025B98E`): the first track whose
/// name matches is the master; a nonempty name that matches none falls back
/// to track zero; an unset name names no master. The ordinary copy moves
/// flags, gain and the four fade duration/mode pairs onto every other
/// track; the layer fields (from `+156`) are not copied. The
/// separate surround-master branch and the copy onto details are not
/// ported (noted).
fn apply_master_track(root: &TagStruct<'_>, tracks: &mut [LoopTrack], notes: &mut Vec<String>) {
    let Some(name) = root.read_string_id("master marker track") else { return };
    if tracks.len() < 2 {
        return;
    }
    let master = tracks.iter().position(|t| t.name.eq_ignore_ascii_case(&name)).unwrap_or(0);
    let Some(source) = tracks.get(master).cloned() else { return };
    for (i, t) in tracks.iter_mut().enumerate() {
        if i == master {
            continue;
        }
        // The copy covers the track flags word and the four duration/mode
        // pairs (`+124…+155`); the layer fields start at `+156` and stay
        // the recipient's own.
        let layer_wait = t.flags.layer_wait_for_marker;
        t.flags = TrackFlags { layer_wait_for_marker: layer_wait, ..source.flags };
        t.fade_modes = TrackFadeModes { layer_fade_in: t.fade_modes.layer_fade_in, layer_fade_out: t.fade_modes.layer_fade_out, ..source.fade_modes };
        t.gain_db = source.gain_db;
        t.fade_in_s = source.fade_in_s;
        t.fade_out_s = source.fade_out_s;
        t.alt_crossfade_s = source.alt_crossfade_s;
        t.alt_fade_out_s = source.alt_fade_out_s;
    }
    notes.push(format!("master marker track `{name}` (track {master}): flags, gain and fades copied to the other tracks; the copy onto details is not applied"));
}
