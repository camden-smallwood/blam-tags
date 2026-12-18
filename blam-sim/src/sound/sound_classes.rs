//! Ares `sound/sound_classes`: each game's sound classes — default distance
//! bounds, gain, limits and cache-miss policy — read from the game's
//! `sound_classes` tag (Halo 2 on: `globals\globals` → `sound globals` →
//! `sound classes`, Halo 2 MCC `legacy`/`remastered sound classes`; else
//! `sound\sound_classes`) or, for Halo CE, from the table its executable
//! carries (haloce_mcc_tag_test `0xC5BF88`, stride 44; native.md §1 names
//! its distance pair at `0xC5BFA0`). Halo 2's load rewrites the tag's rows
//! from a table of its own (`halo2_tag_test` `0x4EBD10`,
//! `halo2_postprocess_classes`). Fields are read by name through
//! `TagStruct`; classic.md §4 and native.md §1 are the references.

use blam_tags::game::GameId;

use crate::tag_files::BackendTags;

/// What a class does when its recording is not ready in time
/// (`cache miss mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheMissMode {
    /// Drop the sound.
    #[default]
    Discard,
    /// Wait for the recording and play late.
    Postpone,
}

/// One sound class.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundClass {
    pub index: u16,
    pub name: String,
    /// Default distance bounds a sound of this class falls back to when its
    /// own are nonpositive (world units).
    pub default_minimum_distance: f32,
    pub default_maximum_distance: f32,
    /// Reach on: the rest of the class's `distance parameters` (`don't
    /// obstruct`, `don't play`, `attack`, `sustain begin`/`end`, `sustain
    /// db`; class +60, eight floats with the two distances above), the base
    /// the voice resolver overlays the definition, pitch range and source
    /// on (spatial.md "Reach", `reach_tag_test` `0x1402635E0`;
    /// [`crate::sound::game_sound_spatialization::reach_distance_parameters`]).
    /// All zero for earlier titles, whose classes store only `distance
    /// bounds`.
    pub default_envelope: crate::sound::sound_definitions::DistanceEnvelope,
    /// Halo 2 `inner_silence_distance` (class +92), the fallback of a
    /// sound's own when that is not positive (`halo2_tag_test` `0x4E8030`;
    /// [`crate::sound::sound_definitions::SoundPlayback::inner_silence_distance`]).
    /// Zero elsewhere.
    pub inner_silence_distance: f32,
    /// `max sounds per tag` and `max sounds per object` (Reach: `max sounds
    /// per object per tag`), kept as stored (classic.md §4). What a stored
    /// zero means is admission's rule: Reach compares it with no zero guard,
    /// so 0 refuses every play (`reach_tag_test` `0x1400C9200` copies the
    /// shorts raw, `0x1400cb24e` / `0x1400cb214` test `matches >= limit`;
    /// [`crate::sound::sound_admission`]).
    pub max_sounds_per_tag: u16,
    pub max_sounds_per_object: u16,
    /// Reach: `max sounds per object per class`.
    pub max_sounds_per_object_per_class: u16,
    /// Reach: `max sounds per class` (`0`: ignore, as its field says).
    pub max_sounds_per_class: u16,
    /// `preemption time` ms.
    pub preemption_time_ms: u32,
    /// `priority` (internal priority).
    pub priority: i16,
    pub cache_miss_mode: CacheMissMode,
    /// `gain bounds`/`class gain` dB added to every sound of the class.
    pub gain_db: f32,
    /// Reach on: the lower `gain bounds`, dB. With [`Self::gain_db`] (the
    /// upper bound) it brackets the scale gain the sound's own scale
    /// modifiers add to ([`crate::sound::game_sound_spatialization::scaled_class_gain_db`]).
    /// 0 where the layout has none.
    pub gain_lower_db: f32,
    /// `distance gain` curves the class's sounds use; see
    /// [`crate::sound::game_sound_spatialization`].
    pub doppler_factor: f32,
    /// Flags by name: `plays during pause`, `dry stereo mix`,
    /// `no object obstruction`, `use center speaker unless spatial`,
    /// `send (mono) to lfe`, `deterministic`, `use huge transmission`,
    /// `always use speakers`, `don't strip from main menu`,
    /// `ignore stereo headroom`, `loop fade out is linear`,
    /// `stop when object dies`, `allow cache file editing`.
    pub dry_stereo: bool,
    pub no_object_obstruction: bool,
    pub stop_when_object_dies: bool,
    pub plays_during_pause: bool,
    /// `send (mono) to lfe` (Halo 2, Reach): Halo 2 puts a mono
    /// voice on the LFE alone (`0x5D3510`); Reach redirects it to the LFE
    /// as well (`REDIRECT_TO_LFE`, `0x1405BB790`).
    pub send_to_lfe: bool,
    /// Halo 2's `bypass lfe`: no LFE share (`0x5D3510`).
    pub bypass_lfe: bool,
    /// Reach's `send to lfe gain` (dB): the extra gain on the LFE when
    /// `send (mono) to lfe` is set [traced: `channel_properties_initialize_
    /// from_sound` (360 `0x82D38F20`, MCC `0x1400C482C`) copies the class's
    /// `+0xC4` into the channel properties' `+0x28`;
    /// `source_update_properties` (360 `0x835FD650`) copies that to the
    /// XAudio source state's `+108`; the spatial matrix (MCC `0x1405BB9D0`)
    /// multiplies the mono voice's LFE coefficient (matrix entry 3) by
    /// `10^(+108 / 20)` (`expf_w`, `0x14025A940`), after the gain every
    /// speaker takes. The coefficient is nonzero only with the class's
    /// `send (mono) to lfe` (`REDIRECT_TO_LFE`'s constant-1 curve).]
    pub send_to_lfe_gain_db: f32,
    /// The class is a first-person / non-spatial class (`first person`
    /// classes, `ui`, music).
    pub nonspatial: bool,
    /// Reverb send gain dB (`air reverb gain`; Halo 2 `reverb gain`).
    pub room_gain_db: f32,
    /// Direct-path gain dB (`air direct path gain`, Halo 3 on; 0 where a
    /// title has none): Ares `channel_properties_initialize_from_sound`
    /// (`0x1801B6C00`, `sound_manager.cpp:2005–2016`) adds it to the global
    /// direct-path gain ([`SoundGlobals::direct_path_gain`]) for the dry
    /// path, as the reverb gain to the global room gain.
    pub direct_gain_db: f32,
    /// The underwater propagation's pair (`underwater reverb gain`,
    /// `underwater direct path gain`, `underwater base obstruction`,
    /// `underwater base occlusion`; Halo 3 on), used instead of the air
    /// fields when the listener is underwater (Ares `sound_manager.cpp:
    /// 2005`; [`SoundClass::in_water`]).
    pub underwater_room_gain_db: f32,
    pub underwater_direct_gain_db: f32,
    pub underwater_base_obstruction: f32,
    pub underwater_base_occlusion: f32,
    /// `transmission multiplier` and the air `base obstruction` / `base
    /// occlusion` (Halo 3 on): the class curve that turns the obstruction
    /// and exclusion controls into direct and reverb losses
    /// (acoustic-dsp.md §2, [`crate::sound::sound_obstruction::class_loss`]).
    /// `transmission_multiplier` 1 and both bases 0 where a title has none.
    pub transmission_multiplier: f32,
    /// `transmission interpolation time` seconds (Reach on; 0 where a title
    /// has none): the slew time of the obstruction and occlusion values,
    /// with ≤ 0 meaning 0.5 s (`reach_tag_test` `0x1400C3F10` reads class
    /// `+0xBC`; [`crate::sound::sound_obstruction::reach_transmission_step`]).
    pub transmission_interpolation_s: f32,
    pub base_obstruction: f32,
    pub base_occlusion: f32,
    /// Ducking applied to other classes while this one plays.
    pub ducks: bool,
    /// `loop fade out is linear` (the flags' bit 10, Halo 2 – Reach): the
    /// loop fade mode is the inverse of this bit ([`Self::loop_fade_curve`]).
    pub loop_fade_out_is_linear: bool,
    /// `don't promote priority by proximity` (external `flags` bit 13,
    /// mask `0x2000`; Halo 3, ODST, Reach): the class keeps its authored
    /// priority at any distance (h3-channels.md "Priority and victim
    /// selection"; Reach `0x1400c6130` tests `(class + 14) & 0x2000`).
    /// Read by option name; Halo CE and Halo 2 name no such flag and do not
    /// promote at all.
    pub no_proximity_promotion: bool,
    /// `use huge transmission` (Halo 2 class flags bit 6, `0x40`): the
    /// class's sources take the cluster path instead of the obstruction ray
    /// (`halo2_tag_test` `0x4337F0` sets entry +71; `0x4EFE80`;
    /// [`crate::sound::sound_obstruction::ObstructionWorld::h2_cluster_path_obstruction`]).
    /// Read by option name.
    pub use_huge_transmission: bool,
    /// The internal flag `is speech` (Halo 2 on, Halo 2 from its
    /// executable's table: `halo2_postprocess_classes`; Halo CE: the class
    /// table's speech byte at +8, `0x87BFA0`): a speaker's new line takes the
    /// channel of its previous one (h3-channels.md reason 13,
    /// reach-speech.md).
    pub is_speech: bool,
    /// The internal flag `multilingual` (Halo 2 on): the class's recordings
    /// live in the language bank, not `sfx.fsb` (classic-language.md,
    /// language-route.md: Reach `0x1405b5dc0` routes the manifest by it).
    /// `false` for Halo CE, which has no language banks.
    pub multilingual: bool,
    /// The internal flags `multilingual` and `don't strip languages`
    /// together (`& 0x180`): Reach's sound postprocess gives each
    /// permutation of the class one runtime language row per language
    /// (`reach_tag_test` `0x140269580`; `class_keeps_every_language`).
    /// Read by option name.
    pub keeps_every_language: bool,
    /// The internal flag `stops with object` (Halo 2 on, read by option
    /// name; Halo 2 from its executable's table,
    /// `halo2_postprocess_classes`): with `is speech` and `stop when object dies`, a sound of
    /// this class attached to an object stops with it (Ares
    /// `sound_classes.inl:141`, `stops_when_attached_to_object`; ODST
    /// `0x140335D70` tests internal flags `& 0xA`, `is speech` and `stops
    /// with object` by the ODST definition's order;
    /// [`crate::sound::sound_loops_halo3::class_stops_when_attached_to_object`]).
    /// `false` for Halo CE, whose class table has no such flag.
    pub stops_with_object: bool,
    /// ODST (and the later layouts that keep the fields): `bind to
    /// acoustics` and `suppress spatialization`, read by option name
    /// (`outside` / `inside`, `first person` / `third person`); all clear
    /// where the layout has neither field (Halo CE – Halo 3). Only ODST's
    /// `0x140337F00` is applied
    /// ([`crate::sound::sound_loops_halo3::odst_class_admits`]).
    pub odst_gate: crate::sound::sound_loops_halo3::OdstClassGate,
}

/// The shape of a loop voice's fade (h2-paired-loops.md "Fade controls",
/// halo2_tag_test `0x4F1AD0` → `0x432530` → `0x42E1B0`; the same envelope
/// in Reach, reach-refresh.md `0x1400C8D30`). Both run over `D + 1` ms
/// from a −64 dB floor: with `u = elapsed / (D + 1)` and `floor =
/// 10^(−64/20)`, an exit is `floor + (start − floor)·f(1 − u)` and an
/// entry `floor + (peak − floor)·f(u)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopFadeCurve {
    /// Mode 0: `f(x) = x` (linear amplitude; the class says `loop fade out
    /// is linear`).
    Linear,
    /// Mode 1: `f(x) = sqrt(x)` (the default: 100 ms out is −19.99 dB at
    /// 100 ms against linear's −39.56).
    SquareRoot,
}

impl LoopFadeCurve {
    /// The linear amplitude of a fade from `start` toward the −64 dB floor
    /// `elapsed_ms` into a `duration_ms` fade out (the `+1 ms` endpoint
    /// included); `entering` fades in toward `start` instead.
    pub fn level(self, start: f32, elapsed_ms: f32, duration_ms: f32, entering: bool) -> f32 {
        let floor = 10f32.powf(-64.0 / 20.0);
        let span = duration_ms.max(0.0) + 1.0;
        let u = (elapsed_ms.max(0.0) / span).clamp(0.0, 1.0);
        let x = if entering { u } else { 1.0 - u };
        let f = match self {
            LoopFadeCurve::Linear => x,
            LoopFadeCurve::SquareRoot => x.sqrt(),
        };
        floor + (start - floor) * f
    }
}

impl SoundClass {
    /// The loop fade shape of this class: linear when `loop fade out is
    /// linear` is set, else the square-root mode (`0x4F1AD0` selects the
    /// mode as the inverse of class bit 10).
    pub fn loop_fade_curve(&self) -> LoopFadeCurve {
        if self.loop_fade_out_is_linear { LoopFadeCurve::Linear } else { LoopFadeCurve::SquareRoot }
    }

    /// The class as an underwater listener hears it: the `underwater`
    /// propagation pair (reverb gain, direct path gain, base obstruction,
    /// base occlusion) in place of the air one. Ares
    /// `sound_class_get_propagation(class, listener->underwater)`
    /// (`sound_classes.cpp:315`, `0x180377EF0`) hands the voice the
    /// underwater block while the listener is underwater
    /// (`sound_manager.cpp:1996-1997`, `:4270-4310`); acoustic-dsp.md: the
    /// air and underwater levels differ for 39 of 54 Halo 3 classes, 48/64
    /// ODST, 55/71 Reach. Only the titles of
    /// [`underwater_propagation_applies`] use it.
    pub fn in_water(&self) -> SoundClass {
        SoundClass {
            room_gain_db: self.underwater_room_gain_db,
            direct_gain_db: self.underwater_direct_gain_db,
            base_obstruction: self.underwater_base_obstruction,
            base_occlusion: self.underwater_base_occlusion,
            ..self.clone()
        }
    }
}

/// Whether `game` has a listener-underwater propagation the preview
/// models: Halo 3, ODST and Reach (the class `underwater` pairs, the
/// `sound_global_propagation` `underwater propagation` bed, ducking,
/// reverb and entry/exit one-shots; Ares `sound_try_to_get_global_propagation`
/// `0x1801B78A0`, Reach `0x1400D0060`). Halo CE's water is its fog's `is
/// water` environment pair (the environment selection's own); Halo 2 has
/// no listener medium; Halo 4 and H2AMP route it through Wwise, which the
/// preview does not model.
pub fn underwater_propagation_applies(game: GameId) -> bool {
    matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach)
}

impl SoundClass {
    /// A class with no limits and the given default distances.
    pub fn unlimited(index: u16, name: &str, min: f32, max: f32) -> Self {
        SoundClass {
            index,
            name: name.to_owned(),
            default_minimum_distance: min,
            default_maximum_distance: max,
            default_envelope: crate::sound::sound_definitions::DistanceEnvelope::default(),
            inner_silence_distance: 0.0,
            max_sounds_per_tag: 0,
            max_sounds_per_object: 0,
            max_sounds_per_object_per_class: 0,
            max_sounds_per_class: 0,
            preemption_time_ms: 0,
            priority: 0,
            cache_miss_mode: CacheMissMode::Discard,
            gain_db: 0.0,
            gain_lower_db: 0.0,
            doppler_factor: 1.0,
            dry_stereo: false,
            no_object_obstruction: false,
            stop_when_object_dies: false,
            plays_during_pause: false,
            send_to_lfe: false,
            bypass_lfe: false,
            send_to_lfe_gain_db: 0.0,
            nonspatial: false,
            room_gain_db: 0.0,
            direct_gain_db: 0.0,
            underwater_room_gain_db: 0.0,
            underwater_direct_gain_db: 0.0,
            underwater_base_obstruction: 0.0,
            underwater_base_occlusion: 0.0,
            transmission_multiplier: 1.0,
            transmission_interpolation_s: 0.0,
            base_obstruction: 0.0,
            base_occlusion: 0.0,
            ducks: false,
            loop_fade_out_is_linear: false,
            no_proximity_promotion: false,
            use_huge_transmission: false,
            is_speech: false,
            multilingual: false,
            keeps_every_language: false,
            stops_with_object: false,
            odst_gate: crate::sound::sound_loops_halo3::OdstClassGate::default(),
        }
    }
}

/// A game's classes.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundClasses {
    pub game: GameId,
    pub classes: Vec<SoundClass>,
    /// Where they came from (`sound\sound_classes`, or the executable table
    /// for CE/H2) and anything that could not be read.
    pub source: String,
    pub notes: Vec<String>,
}

impl SoundClasses {
    /// The class at `index`, if any.
    pub fn class(&self, index: Option<u16>) -> Option<&SoundClass> {
        index.and_then(|i| self.classes.get(i as usize))
    }

    /// The game's classes: read from its `sound_classes` tag through `tags`
    /// (Halo 3 on), or the executable's table (Halo CE, Halo 2). Never
    /// fails: a class table that cannot be read gives an empty table and a
    /// note, and sounds then keep their own distances.
    ///
    /// Halo 2 reads its `legacy sound classes` (the default edition); use
    /// [`Self::read_for_edition`] for the remastered ones.
    pub fn read(tags: &BackendTags) -> SoundClasses {
        Self::read_for_edition(tags, false)
    }

    /// [`Self::read`], choosing Halo 2's `remastered sound classes` when
    /// `h2_remastered` (Halo 2 MCC's `sound_globals` names both; other games
    /// have one table).
    pub fn read_for_edition(tags: &BackendTags, h2_remastered: bool) -> SoundClasses {
        let game = tags.game();
        match game {
            GameId::HaloCe => halo1_classes(),
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => read_tag_classes(tags, h2_remastered),
            _ => {
                let mut classes = SoundClasses::empty(game);
                classes.notes.push(format!("no sound classes for {game:?}"));
                classes
            }
        }
    }

    /// An empty table (tests, unknown games).
    pub fn empty(game: GameId) -> SoundClasses {
        SoundClasses { game, classes: Vec::new(), source: String::new(), notes: Vec::new() }
    }
}

// ---- the global gains, propagation and mix ----

/// The global inputs the game adds to every class's sends, and the
/// `sound globals` tags beside the classes (acoustic-dsp.md #17, #23, #24).
///
/// **The global room and direct-path gains are script globals, not tag
/// data**: Ares `sound/sound_manager.cpp:294–295` declares
/// `sound_global_room_gain = 1.0f` (H3 `0x1810D6F1C`) and
/// `sound_direct_path_gain = 1.0f` (`0x1810D6F20`), set only by the HS
/// externals of the same names (`hs_globals_external.cpp:2436–2437`; HS
/// globals `0x13B` in Halo 2 MCC, `0x068`/`0x069` in H3, `0x070`/`0x071` in
/// ODST, `0x0BC`/`0x0BD` in Reach). The preview runs no scripts, so both
/// stay at their initial 1.0 (0 dB) unless a host sets them. Ares
/// `channel_properties_initialize_from_sound` (`0x1801B6C00`,
/// `sound_manager.cpp:2005–2016`; lines 4280 and 4288 alike) then forms
///
/// ```text
/// reverb dB = class reverb gain + real_gain_to_decibels(global room gain)
/// direct dB = class direct path gain + real_gain_to_decibels(direct path gain)
/// ```
///
/// with `real_gain_to_decibels` pinned to `[-64, 0]` (a gain ≤ 0 is −64)
/// and the sum **not** pinned again (a plain `real_decibel` add).
///
/// The tags (`globals\globals` → `sound globals[0]`): `sound mix` (Halo 2
/// on) and `sound propagation` (Halo 3 on). The propagation tag holds only
/// the `underwater propagation` (environment, fog background bed and its
/// gain, environment ducking, entry and exit sounds); the air path is the
/// palette or BSP environment. Reach's `sound mix` adds the `default
/// transmission settings`, the forced obstruction and occlusion low-pass
/// pairs (acoustic-dsp.md §3: absent, 1000 Hz / −6 dB and 500 Hz / −10 dB).
#[derive(Debug, Clone, PartialEq)]
pub struct SoundGlobals {
    /// `sound_global_room_gain`, linear (1.0: the script global's initial
    /// value).
    pub global_room_gain: f32,
    /// `sound_direct_path_gain`, linear (1.0 initially; Halo 2 has none).
    pub direct_path_gain: f32,
    /// The `sound mix` tag path, when `sound globals` names one.
    pub sound_mix: Option<String>,
    /// The `sound propagation` tag path (Halo 3 on), when named.
    pub sound_propagation: Option<String>,
    /// The propagation tag's `underwater propagation`, when it read.
    pub underwater: Option<UnderwaterPropagation>,
    /// Reach's `sound mix` `default transmission settings`: the obstruction
    /// and occlusion low-pass pairs `(cutoff Hz, output gain dB)`.
    pub transmission: Option<MixTransmission>,
    /// What could not be read.
    pub notes: Vec<String>,
}

impl Default for SoundGlobals {
    fn default() -> Self {
        SoundGlobals { global_room_gain: 1.0, direct_path_gain: 1.0, sound_mix: None, sound_propagation: None, underwater: None, transmission: None, notes: Vec::new() }
    }
}

/// `sound_global_propagation` `underwater propagation` (Halo 3 on).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UnderwaterPropagation {
    pub sound_environment: Option<String>,
    pub background_sound: Option<String>,
    /// `background sound gain` dB (scales the fog background bed).
    pub background_sound_gain_db: f32,
    /// `environment ducking` dB (scales the surrounding background).
    pub environment_ducking_db: f32,
    pub entry_sound: Option<String>,
    pub exit_sound: Option<String>,
}

/// Reach `sound_mix` `default transmission settings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixTransmission {
    /// `obstruction settings`: cutoff Hz, output gain dB.
    pub obstruction: (f32, f32),
    /// `occlusion settings`: cutoff Hz, output gain dB.
    pub occlusion: (f32, f32),
}

impl MixTransmission {
    /// The pairs when the mix names none (acoustic-dsp.md §3, Reach
    /// `0x1401F49C0`).
    pub const FALLBACK: MixTransmission = MixTransmission { obstruction: (1000.0, -6.0), occlusion: (500.0, -10.0) };
}

impl SoundGlobals {
    /// The room send's dB for `class`: its reverb gain plus the global room
    /// gain through `real_gain_to_decibels`, unpinned (see the type docs).
    pub fn room_db(&self, class_room_gain_db: f32) -> f32 {
        finite_or_zero(class_room_gain_db) + crate::sound::game_sound_spatialization::gain_to_decibels(self.global_room_gain)
    }

    /// The direct path's dB for `class`, likewise.
    pub fn direct_db(&self, class_direct_gain_db: f32) -> f32 {
        finite_or_zero(class_direct_gain_db) + crate::sound::game_sound_spatialization::gain_to_decibels(self.direct_path_gain)
    }

    /// Read the `sound globals` tags of the game (Halo 2 on; Halo CE has
    /// none: its classes are the executable's). Never fails: what does not
    /// read is noted and left `None`; the script gains stay 1.0.
    pub fn read(tags: &BackendTags) -> SoundGlobals {
        let mut out = SoundGlobals::default();
        if tags.game() == GameId::HaloCe {
            return out;
        }
        let Ok(globals) = tags.read_tag_shared("globals", "globals\\globals") else {
            out.notes.push("MissingTag: globals\\globals did not read; no sound mix or propagation".to_owned());
            return out;
        };
        let root = globals.root();
        let Some(sound_globals) = root.block_containing("sound globals").and_then(|b| b.element(0)) else {
            return out;
        };
        let reference = |name: &str| -> Option<String> {
            match sound_globals.field_ci(name)?.value()? {
                blam_tags::TagFieldData::TagReference(reference) => reference.group_tag_and_name.map(|(_, path)| path).filter(|path| !path.is_empty()),
                _ => None,
            }
        };
        out.sound_mix = reference("sound mix");
        out.sound_propagation = reference("sound propagation");
        if let Some(path) = out.sound_propagation.clone() {
            let path = strip_group_extension(&path, "sound_global_propagation");
            match tags.read_tag_shared("sound_global_propagation", &path) {
                Ok(tag) => out.underwater = read_underwater(&tag.root()),
                Err(error) => out.notes.push(format!("MissingTag: sound_global_propagation {path}: {error}")),
            }
        }
        if let Some(path) = out.sound_mix.clone() {
            let path = strip_group_extension(&path, "sound_mix");
            match tags.read_tag_shared("sound_mix", &path) {
                Ok(tag) => out.transmission = read_transmission(&tag.root()),
                Err(error) => out.notes.push(format!("MissingTag: sound_mix {path}: {error}")),
            }
        }
        out
    }
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// `path` without a trailing `.group`.
fn strip_group_extension(path: &str, group: &str) -> String {
    match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case(group) => stem.to_owned(),
        _ => path.to_owned(),
    }
}

/// The struct `name` in `s` or a struct or first block element inside it
/// (at most `depth` levels down).
fn find_struct<'a>(s: &blam_tags::TagStruct<'a>, name: &str, depth: usize) -> Option<blam_tags::TagStruct<'a>> {
    if let Some(field) = s.field_ci(name) {
        if let Some(inner) = field.as_struct() {
            return Some(inner);
        }
        if let Some(element) = field.as_block().and_then(|b| b.element(0)) {
            return Some(element);
        }
    }
    if depth == 0 {
        return None;
    }
    s.fields().filter_map(|f| f.as_struct().or_else(|| f.as_block().and_then(|b| b.element(0)))).find_map(|inner| find_struct(&inner, name, depth - 1))
}

fn read_underwater(root: &blam_tags::TagStruct<'_>) -> Option<UnderwaterPropagation> {
    use crate::sound::sound_definitions::number;
    let s = find_struct(root, "underwater propagation", 2)?;
    let reference = |name: &str| s.read_tag_ref_path(name).filter(|p| !p.is_empty());
    Some(UnderwaterPropagation {
        sound_environment: reference("sound environment"),
        background_sound: reference("background sound"),
        background_sound_gain_db: number(&s, "background sound gain").unwrap_or(0.0),
        environment_ducking_db: number(&s, "environment ducking").unwrap_or(0.0),
        entry_sound: reference("entry sound"),
        exit_sound: reference("exit sound"),
    })
}

fn read_transmission(root: &blam_tags::TagStruct<'_>) -> Option<MixTransmission> {
    use crate::sound::sound_definitions::number;
    let settings = find_struct(root, "default transmission settings", 2)?;
    let pair = |name: &str, fallback: (f32, f32)| -> (f32, f32) {
        find_struct(&settings, name, 0).map_or(fallback, |s| (number(&s, "cutoff frequency").unwrap_or(fallback.0), number(&s, "output gain").unwrap_or(fallback.1)))
    };
    Some(MixTransmission { obstruction: pair("obstruction settings", MixTransmission::FALLBACK.obstruction), occlusion: pair("occlusion settings", MixTransmission::FALLBACK.occlusion) })
}

// ---- Halo 3 on, and Halo 2: the `sound_classes` tag ----

/// The conventional path of a game's classes, when `globals` does not say.
const SOUND_CLASSES_PATH: &str = "sound\\sound_classes";

/// The `sound_classes` tag `globals\globals` names in its `sound globals`
/// (Halo 2: `legacy sound classes` or `remastered sound classes`; older
/// Halo 2 layouts and later games: `sound classes`), else
/// [`SOUND_CLASSES_PATH`].
fn sound_classes_path(tags: &BackendTags, h2_remastered: bool, notes: &mut Vec<String>) -> String {
    let from_globals = || -> Option<String> {
        let globals = tags.read_tag_shared("globals", "globals\\globals").ok()?;
        let root = globals.root();
        let sound_globals = root.block_containing("sound globals")?.element(0)?;
        let preferred: &[&str] = if h2_remastered { &["remastered sound classes", "sound classes"] } else { &["legacy sound classes", "sound classes"] };
        preferred.iter().find_map(|name| {
            let field = sound_globals.field_ci(name)?;
            match field.value()? {
                blam_tags::TagFieldData::TagReference(reference) => reference.group_tag_and_name.map(|(_, path)| path).filter(|path| !path.is_empty()),
                _ => None,
            }
        })
    };
    match from_globals() {
        Some(path) => crate::sound::sound_definitions::sound_tag_path(&path).trim_end_matches(".sound_classes").to_owned(),
        None => {
            notes.push(format!("globals\\globals names no sound classes; reading {SOUND_CLASSES_PATH}"));
            SOUND_CLASSES_PATH.to_owned()
        }
    }
}

/// Read the game's `sound_classes` tag by field name. Every layout from
/// Halo 2 on keeps `max sounds per tag`, `max sounds per object` (Reach on:
/// `max sounds per object per tag`), `preemption time`, `flags`,
/// `priority`, `cache miss mode`, `gain bounds`, `doppler factor`; the
/// default distances are `distance bounds` (Halo 2 – ODST; Halo 3 class
/// +60/+64, native.md §1) or `distance parameters/minimum distance`,
/// `maximum distance` (Reach on: class +72/+84). A stored zero limit is
/// kept (classic.md §4). Class names come from the `sound` tag's `class`
/// enum, not from this table: they are left empty here (Halo 2's named
/// rows take the executable's names, `halo2_postprocess_classes`).
fn read_tag_classes(tags: &BackendTags, h2_remastered: bool) -> SoundClasses {
    use crate::sound::sound_definitions::{bounds, number, number_deep};
    let game = tags.game();
    let mut out = SoundClasses::empty(game);
    let path = sound_classes_path(tags, h2_remastered, &mut out.notes);
    out.source.clone_from(&path);
    let tag = match tags.read_tag_shared("sound_classes", &path) {
        Ok(tag) => tag,
        Err(error) => {
            out.notes.push(format!("MissingTag: sound_classes {path}: {error}"));
            return out;
        }
    };
    let root = tag.root();
    let Some(block) = root.block_containing("sound classes") else {
        out.notes.push(format!("sound_classes {path}: no sound classes block"));
        return out;
    };
    let count = |s: &blam_tags::TagStruct<'_>, names: &[&str]| -> u16 {
        names.iter().find_map(|name| number(s, name)).map_or(0, |value| value.clamp(0.0, f32::from(u16::MAX)) as u16)
    };
    // Halo 2: each row's `valid` bits as the tag stores them, for the load's
    // postprocess ([`halo2_postprocess_classes`]).
    let mut halo2_validity: Vec<Halo2RowValidity> = Vec::new();
    for index in 0..block.len() {
        let Some(class) = block.element(index) else { continue };
        let distances = bounds(&class, "distance bounds").unwrap_or_else(|| (number_deep(&class, "minimum distance", 2).unwrap_or(0.0), number_deep(&class, "maximum distance", 2).unwrap_or(0.0)));
        // Reach on: the whole `distance parameters` struct, by name (absent
        // fields, and every field of the older `distance bounds` layouts,
        // read as zero: nothing to overlay).
        let default_envelope = class.field_ci("distance parameters").and_then(|field| field.as_struct()).map(|parameters| crate::sound::sound_definitions::read_distance_parameters(&parameters).envelope).unwrap_or_default();
        let has = |option: &str| crate::sound::sound_definitions::flag(&class, "flags", option);
        let internal = |option: &str| crate::sound::sound_definitions::flag(&class, "internal flags", option);
        let postpone = class.field_ci("cache miss mode").is_some_and(|field| field.enum_is("postpone"));
        if game == GameId::Halo2 {
            halo2_validity.push(Halo2RowValidity { valid: internal("valid"), doppler_factor: internal("valid doppler factor"), obstruction_factor: internal("valid obstruction factor") });
        }
        out.classes.push(SoundClass {
            index: u16::try_from(index).unwrap_or(u16::MAX),
            name: String::new(),
            default_minimum_distance: distances.0,
            default_maximum_distance: distances.1,
            default_envelope,
            // Halo 2's `inner_silence_distance`; Halo 3 and ODST keep it as
            // the lower bound of `attack bounds` (Ares class +0x34, ODST +56:
            // `sound_definition_get_silence_distance`, sound_definitions.cpp:445).
            inner_silence_distance: if matches!(game, GameId::Halo3 | GameId::Halo3Odst) { bounds(&class, "attack bounds").map(|b| b.0) } else { number(&class, "inner_silence_distance") }.filter(|v| v.is_finite()).unwrap_or(0.0),
            max_sounds_per_tag: count(&class, &["max sounds per tag"]),
            max_sounds_per_object: count(&class, &["max sounds per object", "max sounds per object per tag"]),
            max_sounds_per_object_per_class: count(&class, &["max sounds per object per class"]),
            max_sounds_per_class: count(&class, &["max sounds per class"]),
            preemption_time_ms: number(&class, "preemption time").map_or(0, |ms| ms.max(0.0) as u32),
            priority: number(&class, "priority").map_or(0, |p| p.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16),
            cache_miss_mode: if postpone { CacheMissMode::Postpone } else { CacheMissMode::Discard },
            // Halo 2 interpolates the bounds as Halo 3 and Reach do
            // (`game_sound_spatialization::scaled_class_gain_db`) [traced:
            // Halo 2 `halo2_tag_test` `0x42EDC0` (`gain + 0x430B70(master,
            // runtime class gain and ducking) + interpolate(1, 0x4E7F00:
            // class +32 + sound +80, 0x4E7F70: class +36 + sound +84,
            // scale)`, from the impulse `0x433BA0`, the loop channel
            // `0x4F4E00` and `0x42E9F0` / `0x42FBA0`)].
            // H2AMP never reaches this gain [traced: its `sound` tag is a
            // Wwise event (`definitions/halo2amp_mcc/sound.json`, 72 bytes:
            // flags, event names, radius, duration, cooldown, bank,
            // lipsync) with no `class`, gain or scale modifier field, so
            // `read_class` gives its sounds no class].
            // Halo 3 and ODST (`scaled_class_gain_db`'s own trace), Reach
            // and Halo 4 [traced: Reach 360
            // `sound_definition_map_gain_db` `0x82D2C8A8`, MCC
            // `0x1400CA960`; Halo 4 360 `0x82C830A8`]: the master gain is
            // the class's runtime modifiers (0 at map start: 360
            // `sound_classes_initialize_for_new_map` `0x83329FF0`) and
            // ducking, not the `gain bounds`; the bounds are added to the
            // sound's scale gain modifiers and interpolated by the scale
            // (`gain_lower_db` below,
            // `game_sound_spatialization::scaled_class_gain_db`).
            gain_db: bounds(&class, "gain bounds").map_or(0.0, |(_, upper)| upper),
            gain_lower_db: bounds(&class, "gain bounds").map_or(0.0, |(lower, _)| lower),
            doppler_factor: number(&class, "doppler factor").unwrap_or(1.0),
            dry_stereo: has("dry stereo mix"),
            no_object_obstruction: has("no object obstruction"),
            stop_when_object_dies: has("stop when object dies"),
            plays_during_pause: has("plays during pause"),
            send_to_lfe: has("send (mono) to lfe"),
            bypass_lfe: has("bypass lfe"),
            send_to_lfe_gain_db: number(&class, "send to lfe gain").unwrap_or(0.0),
            // [U] Which classes the engine treats as non-spatial (`stereo
            // playback type`, Reach's `suppress spatialization`) was not read.
            nonspatial: false,
            room_gain_db: number(&class, "air reverb gain").or_else(|| number(&class, "reverb gain")).unwrap_or(0.0),
            direct_gain_db: number(&class, "air direct path gain").unwrap_or(0.0),
            underwater_room_gain_db: number(&class, "underwater reverb gain").unwrap_or(0.0),
            underwater_direct_gain_db: number(&class, "underwater direct path gain").unwrap_or(0.0),
            underwater_base_obstruction: number(&class, "underwater base obstruction").unwrap_or(0.0),
            underwater_base_occlusion: number(&class, "underwater base occlusion").unwrap_or(0.0),
            transmission_multiplier: number(&class, "transmission multiplier").unwrap_or(1.0),
            transmission_interpolation_s: number(&class, "transmission interpolation time").unwrap_or(0.0),
            base_obstruction: number(&class, "air base obstruction").unwrap_or(0.0),
            base_occlusion: number(&class, "air base occlusion").unwrap_or(0.0),
            // [U] The ducker rows (`ext ducking`, the per-channel ducking
            // fields) are not interpreted yet.
            ducks: false,
            loop_fade_out_is_linear: has("loop fade out is linear"),
            no_proximity_promotion: has("don't promote priority by proximity"),
            use_huge_transmission: has("use huge transmission"),
            is_speech: internal("is speech"),
            multilingual: internal("multilingual"),
            keeps_every_language: internal("multilingual") && internal("don't strip languages"),
            // Ares `sound_classes.inl:141` (`stops_with_object`).
            stops_with_object: internal("stops with object"),
            // ODST `sound_classes`: `bind to acoustics` (class +15) and
            // `suppress spatialization` (+16), byte flags, by option name
            // (`atlas_tag_test` `0x140337F00`, `0x14055E800`).
            odst_gate: crate::sound::sound_loops_halo3::OdstClassGate {
                suppress_first_person: crate::sound::sound_definitions::flag(&class, "suppress spatialization", "first person"),
                suppress_third_person: crate::sound::sound_definitions::flag(&class, "suppress spatialization", "third person"),
                bind_outside: crate::sound::sound_definitions::flag(&class, "bind to acoustics", "outside"),
                bind_inside: crate::sound::sound_definitions::flag(&class, "bind to acoustics", "inside"),
            },
        });
    }
    if game == GameId::Halo2 {
        halo2_postprocess_classes(&mut out.classes, &halo2_validity);
    }
    if game == GameId::Halo3 {
        halo3_postprocess_mix_values(&mut out.classes);
    }
    out
}

// ---- Halo 2: the load's postprocess from the executable's table ----

/// `NUMBER_OF_SOUND_CLASSES` in Halo 2 (the `sound classes` block's
/// maximum count, `halo2_tag_test` `0x4EBD10`'s 54).
const HALO2_CLASS_COUNT: usize = 54;

/// A Halo 2 row's `internal flags` bits the postprocess tests, as the tag
/// stored them (read by option name).
#[derive(Debug, Clone, Copy, Default)]
struct Halo2RowValidity {
    /// `valid` (bit 0).
    valid: bool,
    /// `valid doppler factor` (bit 5).
    doppler_factor: bool,
    /// `valid obstruction factor` (bit 6).
    obstruction_factor: bool,
}

/// The `internal flags` of a row of Halo 2's built-in class table, by option
/// name (`halo2_mcc` `sound_classes`: `valid`, `is speech`, `scripted`,
/// `stops with object`, `unused`, `valid doppler factor`, `valid
/// obstruction factor`, `multilingual`). The table's words are `0`, `0x4`
/// (`scripted`), `0x8` (`stops with object`), `0x80` (`multilingual`),
/// `0x82` (`is speech`, `multilingual`) and `0x86` (`is speech`,
/// `scripted`, `multilingual`); `scripted` is not read by the preview.
#[derive(Debug, Clone, Copy, Default)]
struct Halo2InternalFlags {
    is_speech: bool,
    stops_with_object: bool,
    multilingual: bool,
}

const H2_NO_INTERNAL: Halo2InternalFlags = Halo2InternalFlags { is_speech: false, stops_with_object: false, multilingual: false };
const H2_STOPS_WITH_OBJECT: Halo2InternalFlags = Halo2InternalFlags { stops_with_object: true, ..H2_NO_INTERNAL };
/// `scripted` alone (`0x4`): nothing the preview reads.
const H2_SCRIPTED: Halo2InternalFlags = H2_NO_INTERNAL;
const H2_MULTILINGUAL: Halo2InternalFlags = Halo2InternalFlags { multilingual: true, ..H2_NO_INTERNAL };
/// `is speech` and `multilingual` (`0x82`); with `scripted` too (`0x86`).
const H2_SPEECH: Halo2InternalFlags = Halo2InternalFlags { is_speech: true, multilingual: true, ..H2_NO_INTERNAL };

/// One named row of Halo 2's built-in class table (`halo2_tag_test` rows of
/// 128 bytes from `0xE56CA0`, the tag's own layout): the fields the preview
/// reads. Every row's `flags` (+10), duckings (+40 … +68), `doppler factor`
/// (+72), `stereo playback type` (+76), `transmission multiplier` (+80) and
/// bends are zero; `override speaker gain` (+20, −64 dB in every named row
/// but `lfe`) is not read by the preview.
struct Halo2Class {
    name: &'static str,
    max_per_tag: u16,
    max_per_object: u16,
    preemption_ms: u32,
    internal: Halo2InternalFlags,
    priority: i16,
    postpone: bool,
    /// `reverb gain` (+16), dB.
    reverb_db: f32,
    /// `distance bounds` (+24, +28).
    distances: (f32, f32),
    /// `gain bounds` (+32 lower, +36 upper), dB.
    gain_bounds: (f32, f32),
}

#[allow(clippy::too_many_arguments)]
const fn h2(name: &'static str, max_per_tag: u16, max_per_object: u16, preemption_ms: u32, internal: Halo2InternalFlags, priority: i16, postpone: bool, reverb_db: f32, distances: (f32, f32), gain_bounds: (f32, f32)) -> Option<Halo2Class> {
    Some(Halo2Class { name, max_per_tag, max_per_object, preemption_ms, internal, priority, postpone, reverb_db, distances, gain_bounds })
}

/// Halo 2's built-in class table, read with the IDA bridge from
/// `halo2_tag_test` (rows from `0xE56CA0`, stride 128; names from the
/// pointer table `0xE56BC8`). `None`: a row whose name is the empty string
/// (`0xE1A68F`), which the postprocess treats as unnamed whatever the row
/// holds (rows 27, 35 and 44 hold data, never used).
const HALO2_CLASSES: [Option<Halo2Class>; HALO2_CLASS_COUNT] = [
    h2("projectile_impact", 6, 4, 100, H2_NO_INTERNAL, 4, false, -6.0206, (1.4, 8.0), (0.0, 0.0)),
    h2("projectile_detonation", 4, 1, 200, H2_NO_INTERNAL, 5, true, -6.0206, (8.0, 120.0), (0.0, 0.0)),
    h2("projectile_flyby", 6, 4, 100, H2_NO_INTERNAL, 4, false, -6.0206, (1.4, 8.0), (0.0, 0.0)),
    None,
    h2("weapon_fire", 8, 2, 0, H2_NO_INTERNAL, 4, true, -6.0206, (4.0, 70.0), (0.0, 0.0)),
    h2("weapon_ready", 4, 1, 500, H2_STOPS_WITH_OBJECT, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_reload", 8, 2, 500, H2_STOPS_WITH_OBJECT, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_empty", 4, 1, 60, H2_NO_INTERNAL, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_charge", 4, 1, 500, H2_NO_INTERNAL, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_overheat", 4, 1, 500, H2_NO_INTERNAL, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_idle", 4, 1, 500, H2_STOPS_WITH_OBJECT, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_melee", 4, 1, 500, H2_NO_INTERNAL, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("weapon_animation", 4, 1, 500, H2_STOPS_WITH_OBJECT, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    h2("object_impacts", 4, 1, 100, H2_NO_INTERNAL, 3, true, -6.0206, (0.5, 3.0), (-20.0, 0.0)),
    h2("particle_impacts", 4, 1, 100, H2_NO_INTERNAL, 3, false, -6.0206, (0.5, 3.0), (-20.0, 0.0)),
    h2("weapon_fire_lod", 8, 2, 0, H2_NO_INTERNAL, 4, true, -6.0206, (4.0, 70.0), (0.0, 0.0)),
    h2("weapon_fire_lod_far", 8, 2, 0, H2_NO_INTERNAL, 4, false, -6.0206, (50.0, 200.0), (0.0, 0.0)),
    h2("lfe", 0, 0, 0, H2_NO_INTERNAL, 0, false, 0.0, (0.0, 0.0), (0.0, 0.0)),
    h2("unit_footsteps", 4, 1, 200, H2_NO_INTERNAL, 3, false, -6.0206, (0.9, 10.0), (0.0, 0.0)),
    h2("unit_dialog", 4, 1, 100, H2_SPEECH, 3, true, -14.0, (3.0, 20.0), (-20.0, 0.0)),
    h2("unit_animation", 8, 2, 500, H2_STOPS_WITH_OBJECT, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    None,
    h2("vehicle_collision", 4, 2, 400, H2_NO_INTERNAL, 3, false, -6.0206, (1.4, 8.0), (0.0, 0.0)),
    h2("vehicle_engine", 8, 3, 100, H2_NO_INTERNAL, 3, true, -20.0, (1.4, 8.0), (0.0, 0.0)),
    h2("vehicle_animation", 10, 2, 500, H2_STOPS_WITH_OBJECT, 4, true, -6.0206, (1.0, 9.0), (0.0, 0.0)),
    None,
    h2("device_door", 4, 1, 100, H2_NO_INTERNAL, 2, true, -6.0206, (0.9, 5.0), (0.0, 0.0)),
    None,
    h2("device_machinery", 4, 1, 100, H2_NO_INTERNAL, 1, true, -6.0206, (0.9, 5.0), (0.0, 0.0)),
    h2("device_stationary", 4, 1, 100, H2_NO_INTERNAL, 1, true, -6.0206, (0.9, 5.0), (0.0, 0.0)),
    None,
    None,
    h2("music", 4, 4, 100, H2_SCRIPTED, 2, true, -64.0, (0.9, 5.0), (-20.0, 0.0)),
    h2("ambient_nature", 4, 1, 100, H2_NO_INTERNAL, 1, true, -64.0, (0.9, 5.0), (-20.0, 0.0)),
    h2("ambient_machinery", 4, 1, 100, H2_NO_INTERNAL, 1, true, -64.0, (0.9, 5.0), (-20.0, 0.0)),
    None,
    h2("huge_ass", 4, 1, 100, H2_NO_INTERNAL, 1, true, 0.0, (100.0, 300.0), (0.0, 0.0)),
    h2("object_looping", 4, 1, 100, H2_NO_INTERNAL, 3, true, -6.0206, (0.5, 3.0), (-20.0, 0.0)),
    h2("cinematic_music", 4, 4, 100, H2_SCRIPTED, 2, true, -64.0, (0.9, 5.0), (-20.0, 0.0)),
    h2("reflection", 8, 2, 0, H2_NO_INTERNAL, 4, true, -6.0206, (4.0, 70.0), (0.0, 0.0)),
    h2("reflection_lod", 8, 2, 0, H2_NO_INTERNAL, 4, true, -6.0206, (4.0, 70.0), (0.0, 0.0)),
    h2("reflection_lod_far", 8, 2, 0, H2_NO_INTERNAL, 4, false, -6.0206, (50.0, 200.0), (0.0, 0.0)),
    None,
    None,
    None,
    h2("cortana_mission", 4, 4, 100, H2_SPEECH, 6, true, -64.0, (3.0, 20.0), (-20.0, 0.0)),
    h2("cortana_cinematic", 4, 4, 100, H2_SPEECH, 5, true, -64.0, (3.0, 20.0), (-20.0, 0.0)),
    h2("mission_dialog", 4, 4, 100, H2_SPEECH, 6, true, -14.0, (3.0, 20.0), (-20.0, 0.0)),
    h2("cinematic_dialog", 4, 4, 100, H2_SPEECH, 6, true, -14.0, (3.0, 20.0), (-20.0, 0.0)),
    h2("scripted_cinematic_foley", 4, 4, 100, H2_SCRIPTED, 2, true, -64.0, (0.9, 5.0), (-20.0, 0.0)),
    h2("game_event", 4, 1, 100, H2_NO_INTERNAL, 5, true, 0.0, (3.0, 20.0), (0.0, 0.0)),
    h2("ui", 4, 1, 100, H2_NO_INTERNAL, 5, true, 0.0, (3.0, 20.0), (0.0, 0.0)),
    h2("test", 16, 16, 100, H2_NO_INTERNAL, 0, true, 0.0, (1.0, 1000.0), (0.0, 0.0)),
    h2("multilingual_test", 16, 16, 100, H2_MULTILINGUAL, 0, true, 0.0, (1.0, 1000.0), (0.0, 0.0)),
];

/// A row as the tag stores it when every field is zero: what the block's
/// resize appends.
fn zeroed_class(index: usize) -> SoundClass {
    SoundClass { doppler_factor: 0.0, transmission_multiplier: 0.0, ..SoundClass::unlimited(u16::try_from(index).unwrap_or(u16::MAX), "", 0.0, 0.0) }
}

/// Halo 2's `sound_classes` postprocess, run on every load (the group's
/// postprocess, `halo2_tag_test` `0x4EBD10`, named by the group
/// definition at `0xE56B58`) **\[traced: `0x4EBD10` read whole\]**:
///
/// 1. The block is resized to [`HALO2_CLASS_COUNT`] rows (`0x45F230`):
///    missing rows are appended zeroed.
/// 2. For each row whose class has a name in the executable's table
///    ([`HALO2_CLASSES`]):
///    - when the stored `valid` bit is clear, the row's first 92 bytes (up
///      to `inner_silence_distance`) are copied from the table, and
///      `inner_silence_distance`, the low-pass parameters and `ext ducking`
///      are cleared;
///    - when `valid doppler factor` is clear, `doppler factor` becomes 0
///      for a table row with `is speech` and 1 otherwise;
///    - when `valid obstruction factor` is clear, `transmission
///      multiplier` becomes 1;
///    - the `internal flags` become the table's with `valid`, `valid
///      doppler factor` and `valid obstruction factor` set, **whatever the
///      tag stored**: `is speech`, `stops with object` and `multilingual`
///      are the executable's.
/// 3. A row with no name has `valid`, `valid doppler factor` and `valid
///    obstruction factor` cleared, and keeps its other flags.
///
/// `validity` holds each read row's stored bits, in `classes`' order.
fn halo2_postprocess_classes(classes: &mut Vec<SoundClass>, validity: &[Halo2RowValidity]) {
    while classes.len() < HALO2_CLASS_COUNT {
        classes.push(zeroed_class(classes.len()));
    }
    for (index, class) in classes.iter_mut().enumerate().take(HALO2_CLASS_COUNT) {
        let Some(row) = HALO2_CLASSES.get(index).and_then(Option::as_ref) else { continue };
        let stored = validity.get(index).copied().unwrap_or_default();
        if !stored.valid {
            *class = SoundClass {
                default_minimum_distance: row.distances.0,
                default_maximum_distance: row.distances.1,
                max_sounds_per_tag: row.max_per_tag,
                max_sounds_per_object: row.max_per_object,
                preemption_time_ms: row.preemption_ms,
                priority: row.priority,
                cache_miss_mode: if row.postpone { CacheMissMode::Postpone } else { CacheMissMode::Discard },
                room_gain_db: row.reverb_db,
                gain_lower_db: row.gain_bounds.0,
                gain_db: row.gain_bounds.1,
                ..zeroed_class(index)
            };
        }
        // The copied row's own bits are the table's, which never hold
        // either `valid …factor` bit.
        if !stored.valid || !stored.doppler_factor {
            class.doppler_factor = if row.internal.is_speech { 0.0 } else { 1.0 };
        }
        if !stored.valid || !stored.obstruction_factor {
            class.transmission_multiplier = 1.0;
        }
        // The name the postprocess tests (`off_E56BC8`).
        row.name.clone_into(&mut class.name);
        class.is_speech = row.internal.is_speech;
        class.stops_with_object = row.internal.stops_with_object;
        class.multilingual = row.internal.multilingual;
    }
}

/// Halo 3 `weapon fire` (class 4) and `weapon fire lod` (15).
const HALO3_CLASS_WEAPON_FIRE: [usize; 2] = [4, 15];
/// Halo 3 `projectile detonation` (class 1) and `projectile detonation
/// lod` (3).
const HALO3_CLASS_PROJECTILE_DETONATION: [usize; 2] = [1, 3];

/// Halo 3's cache-load class override (Ares `sound_class_postprocess_mix_values`
/// [traced: MCC `halo3.dll` `0x180171FB8`, called unconditionally by the
/// cache-file load `0x1800A6538` with the `matg` and `scnr` tags]): both
/// `gain bounds` of `weapon fire` and `weapon fire lod` become −9 dB, of
/// `projectile detonation` and `projectile detonation lod` −10 dB, whatever
/// the tag holds (the MCC tags hold −12/−12/−12/−15).
/// The same function's multiplayer half needs the scenario and the
/// globals' player representations: [`Halo3MultiplayerMix`].
/// ODST has the function (`atlas_tag_test` `0x140565EB0`, the same four
/// writes at class `+72`/`+76`) but no caller in `tag_test`, and no ODST
/// game binary was available to see its cache load: not applied there.
fn halo3_postprocess_mix_values(classes: &mut [SoundClass]) {
    for (indices, db) in [(HALO3_CLASS_WEAPON_FIRE, -9.0), (HALO3_CLASS_PROJECTILE_DETONATION, -10.0)] {
        for index in indices {
            if let Some(class) = classes.get_mut(index) {
                class.gain_lower_db = db;
                class.gain_db = db;
            }
        }
    }
}

/// Halo 3 class `no_pad` (42): the row the multiplayer half copies (MCC
/// `halo3.dll` `0x180171FB8` reads the class table at `+6384` = 42 × 152).
const HALO3_CLASS_NO_PAD: usize = 42;
/// Halo 3 class `unused1_impacts!` (16): the row it overwrites (`+2432` =
/// 16 × 152).
const HALO3_CLASS_UNUSED1_IMPACTS: usize = 16;
/// The `distance bounds` (class `+60` / `+64`) the copy gets: 3 and 15
/// (`0x40400000`, `0x41700000`).
const HALO3_MULTIPLAYER_MELEE_DISTANCES: (f32, f32) = (3.0, 15.0);
/// The `player representation` rows whose `third person unit`'s `melee
/// sound` the multiplayer half moves: 2 and 3 (`chief_multiplayer` and
/// `elite_multiplayer` in the MCC `globals`), read as the game reads them,
/// at fixed rows `+236` and `+328` of the 92-byte block.
const HALO3_MULTIPLAYER_REPRESENTATIONS: [usize; 2] = [2, 3];

/// The multiplayer half of Halo 3's cache-load class override (Ares
/// `sound_class_postprocess_mix_values` \[traced: MCC `halo3.dll`
/// `0x180171FB8`, from the cache-file load `0x1800A6538` with the `matg`
/// and `scnr` tags; read whole\]). With a scenario whose `type` (byte `+0`)
/// is `multiplayer` (1), after the four gain writes
/// ([`halo3_postprocess_mix_values`]) the load:
///
/// - copies class `no_pad` whole (152 bytes) over class `unused1_impacts!`
///   and sets the copy's `distance bounds` to 3–15;
/// - for `player representation` rows 2 and 3 (`globals` `+1088`, the
///   92-byte rows' `third person unit` index at `+52`), reads the unit's
///   `melee sound` (object `+144`, its index at `+156`) and, when that
///   sound's `class` (sound `+2`) is `no_pad`, sets it to
///   `unused1_impacts!`.
///
/// The sound's class byte is changed in the loaded tag, so every use of
/// that sound hears the new class. No scenario (an object preview: the
/// load's `scnr` is `NONE`) or another scenario type changes nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Halo3MultiplayerMix {
    /// The moved `melee sound` paths, lowercase, each once.
    pub melee_sounds: Vec<String>,
}

impl Halo3MultiplayerMix {
    /// The mix the cache load makes for `scenario`: `Some` only for Halo 3
    /// with a scenario whose `type` is `multiplayer`.
    pub fn read(tags: &BackendTags, scenario: &str) -> Option<Halo3MultiplayerMix> {
        if tags.game() != GameId::Halo3 {
            return None;
        }
        let scenario = tags.read_tag_shared("scenario", scenario).ok()?;
        if !scenario.root().field_ci("type").is_some_and(|field| field.enum_is("multiplayer")) {
            return None;
        }
        let mut mix = Halo3MultiplayerMix::default();
        let Ok(globals) = tags.read_tag_shared("globals", "globals\\globals") else { return Some(mix) };
        let root = globals.root();
        let Some(representations) = root.fields().find(|f| f.clean_name().trim_start_matches('@').eq_ignore_ascii_case("player representation")).and_then(|f| f.as_block()) else { return Some(mix) };
        for row in HALO3_MULTIPLAYER_REPRESENTATIONS {
            let Some((group, path)) = representations.element(row).and_then(|r| r.read_tag_ref_with_group("third person unit")).filter(|(_, p)| !p.is_empty()) else { continue };
            let reference = blam_tags_definitions::runtime::TagReference { group: Some(group), path };
            let Ok(unit) = tags.read_tag_shared(tags.group_name(&reference), &reference.path) else { continue };
            let Some(sound) = melee_sound(unit.root(), 3) else { continue };
            let sound = crate::tag_files::normalize_tag_path(&sound);
            if !mix.melee_sounds.contains(&sound) {
                mix.melee_sounds.push(sound);
            }
        }
        Some(mix)
    }

    /// Class `no_pad` copied over class `unused1_impacts!`, its distances
    /// 3–15. A table without both rows is left alone.
    pub fn apply_to_classes(&self, classes: &mut SoundClasses) {
        let Some(mut copy) = classes.classes.get(HALO3_CLASS_NO_PAD).cloned() else { return };
        let Some(row) = classes.classes.get_mut(HALO3_CLASS_UNUSED1_IMPACTS) else { return };
        copy.index = row.index;
        copy.name = std::mem::take(&mut row.name);
        (copy.default_minimum_distance, copy.default_maximum_distance) = HALO3_MULTIPLAYER_MELEE_DISTANCES;
        *row = copy;
    }

    /// The class the load leaves the sound at `path` with, given its tag's
    /// `class` field: `unused1_impacts!` for a moved melee sound whose class
    /// is `no_pad`; `None` for every other sound (its own class stands).
    pub(crate) fn moved_class(&self, path: &str, class: &blam_tags::TagField<'_>) -> Option<(u16, String)> {
        let path = crate::tag_files::normalize_tag_path(path);
        if !self.melee_sounds.contains(&path) || !class.enum_is("no_pad") {
            return None;
        }
        let index = u16::try_from(class.option_index("unused1_impacts!")?).ok()?;
        Some((index, blam_tags::option_display_name("unused1_impacts!").into_owned()))
    }
}

/// The `melee sound` reference of an object tag's root (Halo 3 keeps it in
/// the `object` struct, inside the `unit` struct of a biped), at most
/// `depth` structs down.
fn melee_sound(s: blam_tags::TagStruct<'_>, depth: usize) -> Option<String> {
    if s.field("melee sound").is_some() {
        return s.read_tag_ref_with_group("melee sound").map(|(_, path)| path).filter(|p| !p.is_empty());
    }
    if depth == 0 {
        return None;
    }
    s.fields().filter_map(|f| f.as_struct()).find_map(|inner| melee_sound(inner, depth - 1))
}

// ---- Halo CE: the executable's table ----

/// One row of Halo CE's class table (haloce_mcc_tag_test `0xC5BF88`, 51 rows
/// of 44 bytes; class `n` at `0xC5BF88 + 44n`). Offsets and their readers:
/// +0 and +2 shorts (`0x882FA0`: +2 is asserted against
/// `MAXIMUM_SOUND_INSTANCES_PER_DEFINITION`, named
/// `maximum_source_instance_count`; taken as max per tag / per object in the
/// later games' field order), +4 preemption ms (`0x8836D0` compares a
/// sound's age with it), +8 a speech byte (`0x87BFA0`: "speech must be
/// mono, 22kHz"), +10 priority (`0x884470`), +12 `cache_miss_mode`
/// (`0x881B80`, `sound_manager.c:2846` asserts a sound waiting on the cache
/// is delayed or its class's `cache_miss_mode==_sound_cache_miss_mode_postpone`
/// against the value 1; 0 deletes the waiting sound, any other value asserts
/// at line 2836: 0 discard, 1 postpone), +24/+28
/// the default distances (`0x87BFA0`, native.md §1), +32/+36 the default
/// scale gain pair (`0x87BFA0`, amplitude).
struct Halo1Class {
    name: &'static str,
    max_per_tag: u16,
    max_per_object: u16,
    preemption_ms: u32,
    speech: bool,
    priority: i16,
    postpone: bool,
    min: f32,
    max: f32,
    scale_gain: (f32, f32),
}

#[allow(clippy::too_many_arguments)]
const fn ce(name: &'static str, max_per_tag: u16, max_per_object: u16, preemption_ms: u32, speech: bool, priority: i16, postpone: bool, min: f32, max: f32, scale_gain: (f32, f32)) -> Halo1Class {
    Halo1Class { name, max_per_tag, max_per_object, preemption_ms, speech, priority, postpone, min, max, scale_gain }
}

const fn unused() -> Halo1Class {
    ce("", 0, 0, 0, false, 0, false, 0.0, 0.0, (0.0, 0.0))
}

/// Read with the IDA bridge from haloce_mcc_tag_test (`0xC5BF88`); names
/// from the class name table at `0xC5C850` (the `sound` tag's `class` enum).
const HALO1_CLASSES: [Halo1Class; 51] = [
    ce("projectile_impact", 3, 2, 100, false, 4, false, 1.4, 8.0, (1.0, 1.0)),
    ce("projectile_detonation", 4, 1, 200, false, 5, true, 8.0, 120.0, (1.0, 1.0)),
    unused(),
    unused(),
    ce("weapon_fire", 4, 1, 0, false, 4, true, 4.0, 70.0, (1.0, 1.0)),
    ce("weapon_ready", 4, 1, 500, false, 4, true, 1.0, 9.0, (1.0, 1.0)),
    ce("weapon_reload", 4, 1, 500, false, 4, true, 1.0, 9.0, (1.0, 1.0)),
    ce("weapon_empty", 4, 1, 60, false, 4, true, 1.0, 9.0, (1.0, 1.0)),
    ce("weapon_charge", 4, 1, 500, false, 4, true, 1.0, 9.0, (1.0, 1.0)),
    ce("weapon_overheat", 4, 1, 500, false, 4, true, 1.0, 9.0, (1.0, 1.0)),
    ce("weapon_idle", 4, 1, 500, false, 4, true, 1.0, 9.0, (1.0, 1.0)),
    unused(),
    unused(),
    ce("object_impacts", 2, 1, 100, false, 3, true, 0.5, 3.0, (0.0, 1.0)),
    ce("particle_impacts", 2, 1, 100, false, 3, false, 0.5, 3.0, (0.0, 1.0)),
    ce("slow_particle_impacts", 2, 1, 1000, false, 3, false, 0.5, 3.0, (0.0, 1.0)),
    unused(),
    unused(),
    ce("unit_footsteps", 4, 1, 200, false, 3, false, 0.9, 10.0, (1.0, 1.0)),
    ce("unit_dialog", 4, 1, 100, true, 3, true, 3.0, 20.0, (0.0, 1.0)),
    unused(),
    unused(),
    ce("vehicle_collision", 4, 2, 400, false, 3, false, 1.4, 8.0, (1.0, 1.0)),
    ce("vehicle_engine", 4, 2, 100, false, 3, true, 1.4, 8.0, (1.0, 1.0)),
    unused(),
    unused(),
    ce("device_door", 4, 1, 100, false, 2, true, 0.9, 5.0, (1.0, 1.0)),
    ce("device_force_field", 4, 1, 100, false, 2, true, 0.9, 5.0, (1.0, 1.0)),
    ce("device_machinery", 4, 1, 100, false, 1, true, 0.9, 5.0, (1.0, 1.0)),
    ce("device_nature", 4, 1, 100, false, 1, true, 0.9, 5.0, (1.0, 1.0)),
    ce("device_computers", 4, 1, 100, false, 1, true, 0.5, 3.0, (1.0, 1.0)),
    unused(),
    ce("music", 4, 4, 100, false, 2, true, 0.9, 5.0, (0.0, 1.0)),
    ce("ambient_nature", 4, 1, 100, false, 1, true, 0.9, 5.0, (0.0, 1.0)),
    ce("ambient_machinery", 4, 1, 100, false, 1, true, 0.9, 5.0, (0.0, 1.0)),
    ce("ambient_computers", 4, 1, 100, false, 1, true, 0.5, 3.0, (0.0, 1.0)),
    unused(),
    unused(),
    unused(),
    ce("first_person_damage", 4, 1, 100, false, 4, true, 0.5, 3.0, (1.0, 1.0)),
    unused(),
    unused(),
    unused(),
    unused(),
    ce("scripted_dialog_player", 4, 4, 100, true, 6, true, 3.0, 20.0, (0.0, 1.0)),
    ce("scripted_effect", 4, 4, 100, false, 3, true, 2.0, 5.0, (0.0, 1.0)),
    ce("scripted_dialog_other", 4, 4, 100, true, 5, true, 3.0, 20.0, (0.0, 1.0)),
    ce("scripted_dialog_force_unspatialized", 4, 4, 100, true, 6, true, 3.0, 20.0, (0.0, 1.0)),
    unused(),
    unused(),
    ce("game_event", 4, 1, 100, false, 5, true, 3.0, 20.0, (1.0, 1.0)),
];

/// Halo CE's classes, from the executable's table.
fn halo1_classes() -> SoundClasses {
    let classes = HALO1_CLASSES
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let mut class = SoundClass::unlimited(u16::try_from(index).unwrap_or(u16::MAX), row.name, row.min, row.max);
            class.max_sounds_per_tag = row.max_per_tag;
            class.max_sounds_per_object = row.max_per_object;
            class.preemption_time_ms = row.preemption_ms;
            class.priority = row.priority;
            class.cache_miss_mode = if row.postpone { CacheMissMode::Postpone } else { CacheMissMode::Discard };
            // `sound_start` (haloce_mcc_tag_test `0x883D20`) sets the
            // source's spatialization mode to none for class 47
            // (`scripted_dialog_force_unspatialized`) only. Classes 44 and
            // 46 (`scripted_dialog_player`, `scripted_dialog_other`) lose
            // it too only while the script global `loud_dialog_hack`
            // (`0x57030ED`, its one reader) is set, which no shipped
            // campaign script does.
            class.nonspatial = row.name == "scripted_dialog_force_unspatialized";
            class.is_speech = row.speech;
            class
        })
        .collect();
    SoundClasses {
        game: GameId::HaloCe,
        classes,
        source: "haloce_mcc_tag_test 0xC5BF88 (class table, stride 44)".to_owned(),
        notes: vec!["Halo CE class limits (+0/+2) are named by inference; distances are native.md \u{a7}1".to_owned()],
    }
}

/// Whether the class at `class` keeps every language
/// ([`SoundClass::keeps_every_language`]); `false` for an unknown class.
pub(crate) fn class_keeps_every_language(tags: &BackendTags, class: Option<u16>) -> bool {
    SoundClasses::read(tags).class(class).is_some_and(|row| row.keeps_every_language)
}

/// The `multilingual` flag of the class at `class` in the game's class
/// table: what [`crate::sound::sound_media::MediaSource::Fmod`]'s
/// `localized` carries (`Some(true)`: the language bank only; `Some(false)`:
/// `sfx.fsb` only; classic-language.md, language-route.md). `None` when the
/// sound names no class or the table has no such row (the media then
/// searches both banks).
pub(crate) fn class_multilingual(tags: &BackendTags, class: Option<u16>) -> Option<bool> {
    SoundClasses::read(tags).class(class).map(|row| row.multilingual)
}

/// Halo CE's default scale gain pair for `class` (amplitude, at scale 0 and
/// 1): what a sound whose scale gain pair is stored as two zeros takes
/// (haloce_mcc_tag_test `0x87BFA0`); `(1, 1)` for an unknown class.
pub(crate) fn halo1_class_default_scale_gain(class: Option<u16>) -> (f32, f32) {
    class.and_then(|index| HALO1_CLASSES.get(usize::from(index))).map_or((1.0, 1.0), |row| row.scale_gain)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An underwater listener hears the class's underwater pair, every
    /// other field kept (Ares `sound_class_get_propagation`).
    #[test]
    fn in_water_swaps_the_propagation_pair_only() {
        let mut class = SoundClass::unlimited(3, "c", 2.0, 9.0);
        class.room_gain_db = -1.0;
        class.direct_gain_db = -2.0;
        class.base_obstruction = 0.1;
        class.base_occlusion = 0.2;
        class.underwater_room_gain_db = -10.0;
        class.underwater_direct_gain_db = -20.0;
        class.underwater_base_obstruction = 0.5;
        class.underwater_base_occlusion = 0.6;
        let wet = class.in_water();
        assert_eq!((wet.room_gain_db, wet.direct_gain_db, wet.base_obstruction, wet.base_occlusion), (-10.0, -20.0, 0.5, 0.6));
        assert_eq!((wet.index, wet.default_maximum_distance), (3, 9.0));
        assert!(underwater_propagation_applies(GameId::Halo3Odst));
        assert!(!underwater_propagation_applies(GameId::HaloCe));
        assert!(!underwater_propagation_applies(GameId::Halo4));
    }

    #[test]
    fn halo3_cache_load_sets_the_fire_and_detonation_gains() {
        let mut classes: Vec<SoundClass> = (0..20).map(|i| SoundClass { gain_lower_db: -12.0, gain_db: -12.0, ..SoundClass::unlimited(i, "c", 1.0, 2.0) }).collect();
        halo3_postprocess_mix_values(&mut classes);
        let gains: Vec<(f32, f32)> = classes.iter().map(|c| (c.gain_lower_db, c.gain_db)).collect();
        for (index, expected) in [(1, -10.0), (3, -10.0), (4, -9.0), (15, -9.0), (0, -12.0), (2, -12.0), (16, -12.0)] {
            assert_eq!(gains[index], (expected, expected), "class {index}");
        }
    }

    /// MCC `halo3.dll` `0x180171FB8`, multiplayer half: class `no_pad`
    /// (42) is copied whole over class `unused1_impacts!` (16), whose
    /// `distance bounds` become 3–15; every other row is untouched.
    #[test]
    fn halo3_multiplayer_copies_no_pad_over_unused1_impacts() {
        let mut table = SoundClasses::empty(GameId::Halo3);
        table.classes = (0..54).map(|i| SoundClass { gain_db: -f32::from(i), priority: i as i16, preemption_time_ms: u32::from(i) * 10, ..SoundClass::unlimited(i, "", f32::from(i), f32::from(i) * 2.0) }).collect();
        let before = table.clone();
        Halo3MultiplayerMix::default().apply_to_classes(&mut table);
        let copy = &table.classes[16];
        assert_eq!(copy.index, 16, "the row keeps its own index");
        assert_eq!((copy.default_minimum_distance, copy.default_maximum_distance), (3.0, 15.0));
        assert_eq!((copy.gain_db, copy.priority, copy.preemption_time_ms), (-42.0, 42, 420), "the rest is class 42's");
        for (i, (after, was)) in table.classes.iter().zip(&before.classes).enumerate() {
            if i != 16 {
                assert_eq!(after, was, "class {i}");
            }
        }
        // A table too short for either row is left alone.
        let mut short = SoundClasses::empty(GameId::Halo3);
        short.classes = (0..20).map(|i| SoundClass::unlimited(i, "", 1.0, 2.0)).collect();
        let kept = short.clone();
        Halo3MultiplayerMix::default().apply_to_classes(&mut short);
        assert_eq!(short, kept);
    }

    #[test]
    fn unlimited_classes_have_no_envelope() {
        let class = SoundClass::unlimited(0, "c", 3.0, 8.0);
        assert_eq!(class.default_envelope, crate::sound::sound_definitions::DistanceEnvelope::default());
    }

    #[test]
    fn halo1_table_matches_the_native_examples() {
        let classes = halo1_classes();
        assert_eq!(classes.classes.len(), 51);
        let at = |i: u16| classes.class(Some(i)).map(|c| (c.default_minimum_distance, c.default_maximum_distance));
        // native.md §1: class 0 = (1.4, 8), 1 = (8, 120), 31 = (0, 0).
        assert_eq!(at(0), Some((1.4, 8.0)));
        assert_eq!(at(1), Some((8.0, 120.0)));
        assert_eq!(at(31), Some((0.0, 0.0)));
        assert_eq!(classes.class(Some(32)).map(|c| c.name.as_str()), Some("music"));
        assert_eq!(classes.class(Some(51)), None);
        assert_eq!(halo1_class_default_scale_gain(Some(32)), (0.0, 1.0));
        assert_eq!(halo1_class_default_scale_gain(None), (1.0, 1.0));
        // The speech byte (+8): the dialogue classes only.
        let speech = |i: u16| classes.class(Some(i)).is_some_and(|c| c.is_speech);
        assert!(speech(19) && speech(44) && speech(46) && speech(47));
        assert!(!speech(0) && !speech(32) && !speech(45));
        assert!(classes.classes.iter().all(|c| !c.multilingual && !c.no_proximity_promotion && c.max_sounds_per_class == 0));
        // `0x883D20`: class 47 alone is started with no spatialization
        // (44 and 46 only under the unset `loud_dialog_hack`).
        let unspatialized: Vec<u16> = classes.classes.iter().filter(|c| c.nonspatial).map(|c| c.index).collect();
        assert_eq!(unspatialized, vec![47]);
        // +12 `cache_miss_mode` (`0x881B80`): 0 discard, 1 postpone.
        let mode = |i: u16| classes.class(Some(i)).map(|c| c.cache_miss_mode);
        assert_eq!(mode(0), Some(CacheMissMode::Discard));
        assert_eq!(mode(1), Some(CacheMissMode::Postpone));
        assert_eq!(mode(14), Some(CacheMissMode::Discard));
        assert_eq!(mode(47), Some(CacheMissMode::Postpone));
    }

    /// A Halo 2 `sound_classes` tag of `rows` rows, each row `i` given
    /// `edit(i, row)`, served alone at `sound\sound_classes`.
    fn halo2_class_tag(rows: usize, edit: impl Fn(usize, &mut blam_tags::TagStructMut<'_>)) -> BackendTags {
        let path = blam_tags::test_kits::definitions_root().join("halo2_mcc").join("sound_classes.json");
        let mut tag = blam_tags::TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("sound classes").expect("a Halo 2 sound_classes tag has its block");
            let mut block = field.as_block_mut().expect("sound classes is a block");
            for i in 0..rows {
                block.add_element();
                let mut row = block.element_mut(i).expect("the row just added");
                edit(i, &mut row);
            }
        }
        BackendTags::documents_only(GameId::Halo2).with_document("sound_classes", SOUND_CLASSES_PATH, tag)
    }

    /// `halo2_tag_test` `0x4EBD10`: the load sets every named class's
    /// internal flags from the executable's table, whatever the tag says;
    /// a row whose `valid` bit is clear is the table's row; the block grows
    /// to 54 rows; an unnamed row keeps its own flags.
    #[test]
    fn halo2_load_takes_the_executables_class_rows() {
        use blam_tags::TagFieldData;
        let tags = halo2_class_tag(20, |i, row| {
            match i {
                // `weapon_ready` (5): valid, `stops with object` clear in
                // the tag, its own distances and doppler kept.
                5 => {
                    assert_eq!(row.set_flags("internal flags", &["valid", "valid doppler factor", "valid obstruction factor"], true), 3);
                    assert!(row.field_mut("distance bounds").expect("distance bounds").set(TagFieldData::RealBounds(blam_tags::math::RealBounds { lower: 2.0, upper: 7.0 })).is_ok());
                    assert!(row.field_mut("doppler factor").expect("doppler factor").set(TagFieldData::Real(0.5)).is_ok());
                    assert!(row.field_mut("transmission multiplier").expect("transmission multiplier").set(TagFieldData::Real(0.25)).is_ok());
                }
                // `unit_dialog` (19): valid but neither factor valid, `is
                // speech` clear and `stops with object` set in the tag.
                19 => {
                    assert_eq!(row.set_flags("internal flags", &["valid", "stops with object"], true), 2);
                    assert!(row.field_mut("doppler factor").expect("doppler factor").set(TagFieldData::Real(1.0)).is_ok());
                }
                // Unnamed (3): its own `is speech` stays.
                3 => assert_eq!(row.set_flags("internal flags", &["valid", "is speech"], true), 2),
                // `weapon_fire` (4) is left zeroed: not valid.
                _ => {}
            }
        });
        let classes = SoundClasses::read(&tags);
        assert_eq!(classes.classes.len(), 54, "the block is resized to NUMBER_OF_SOUND_CLASSES");
        let at = |i: u16| classes.class(Some(i)).expect("a row");
        let ready = at(5);
        assert_eq!(ready.name, "weapon_ready");
        assert!(ready.stops_with_object && !ready.is_speech && !ready.multilingual, "weapon_ready's internal flags are the table's 0x8");
        assert_eq!((ready.default_minimum_distance, ready.default_maximum_distance, ready.doppler_factor, ready.transmission_multiplier), (2.0, 7.0, 0.5, 0.25), "a valid row keeps its fields");
        let dialog = at(19);
        assert!(dialog.is_speech && dialog.multilingual && !dialog.stops_with_object, "unit_dialog's internal flags are the table's 0x82");
        assert_eq!((dialog.doppler_factor, dialog.transmission_multiplier), (0.0, 1.0), "a speech class's unvalidated doppler is 0");
        let fire = at(4);
        assert_eq!((fire.default_minimum_distance, fire.default_maximum_distance), (4.0, 70.0), "an invalid row is the table's");
        assert_eq!((fire.max_sounds_per_tag, fire.max_sounds_per_object, fire.priority, fire.cache_miss_mode), (8, 2, 4, CacheMissMode::Postpone));
        assert_eq!((fire.room_gain_db, fire.gain_lower_db, fire.gain_db, fire.doppler_factor, fire.transmission_multiplier), (-6.0206, 0.0, 0.0, 1.0, 1.0));
        assert!(at(3).is_speech, "an unnamed row keeps its own internal flags");
        // Appended rows: `mission_dialog` (47) is the table's speech row.
        let mission = at(47);
        assert!(mission.is_speech && mission.multilingual);
        assert_eq!((mission.default_minimum_distance, mission.default_maximum_distance, mission.priority, mission.room_gain_db, mission.gain_lower_db), (3.0, 20.0, 6, -14.0, -20.0));
        assert!(at(20).stops_with_object && at(24).stops_with_object && !at(32).stops_with_object);
    }

    #[test]
    fn loop_fades_match_the_measured_table() {
        // h2-paired-loops.md: a 100 ms fade out, dB at 25/50/75/100/101 ms.
        let db = |curve: LoopFadeCurve, at: f32| 20.0 * curve.level(1.0, at, 100.0, false).log10();
        let close = |a: f32, b: f32| (a - b).abs() < 0.01;
        assert!(close(db(LoopFadeCurve::Linear, 25.0), -2.4684));
        assert!(close(db(LoopFadeCurve::Linear, 100.0), -39.5550));
        assert!(close(db(LoopFadeCurve::SquareRoot, 50.0), -2.9653));
        assert!(close(db(LoopFadeCurve::SquareRoot, 100.0), -19.9938));
        assert!(close(db(LoopFadeCurve::SquareRoot, 101.0), -64.0));
        let mut class = SoundClass::unlimited(0, "c", 1.0, 2.0);
        assert_eq!(class.loop_fade_curve(), LoopFadeCurve::SquareRoot);
        class.loop_fade_out_is_linear = true;
        assert_eq!(class.loop_fade_curve(), LoopFadeCurve::Linear);
    }
}
