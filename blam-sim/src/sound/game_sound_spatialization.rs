//! Ares `sound/game_sound_spatialization`: where a voice is and how loud,
//! per game — distance bounds (sound, class default, placement override),
//! the distance gain curve, cone, Doppler, direction in listener space and
//! the scale's gain and pitch (spec §8.1; native.md §1; classic.md §4;
//! spatial.md).
//!
//! **Per-title curves** ([`distance_gain`]):
//!
//! | Title | Curve | Evidence |
//! |---|---|---|
//! | Halo CE | 3D buffers: `min / d` past `min` (rolloff 1, device maximum `FLT_MAX`). Positioned stereo: linear from 1 at `min` to 0 at `max`. | `dsound.dll` `CSw3dObject::UpdatePositionAttenuation` `0x180018120`; `haloce_mcc_tag_test` `0x886E60`, `0x886C50`, `0x8875E0`; Sapien `0x50F2F0` `SetRolloffFactor(1)` |
//! | Halo 2 | `S(max(min, 0.001), max, d)` with `min / max(min, d)` | `halo2_tag_test` `0x4EB650`, callers `0x431CA0`/`0x431D10` (spatial.md, h2-cue-distance.md) |
//! | Halo 3, ODST | `S` with the epsilon rolloff `max(min,e) / max(min,d,e)` | `halo3.dll` `0x180181E34`, `atlas_tag_test` `0x14056F7F0`; Ares `sound_math.cpp` `calculate_simple_distance_attenuation` |
//! | Reach and later | the distance envelope (points ≤ 0 dropped, `gR + (gL-gR)·L·(R-d)/(d·(R-L))`) | `reach_tag_test` `0x14026E320`, `0x1400CFFC0` (spatial.md, reach-moving-loop.md) |
//!
//! With only a minimum and a maximum the Reach envelope and the H3 curve
//! agree. A sound's extra points ([`DistanceEnvelope`]: H3/ODST `don't play`
//! and `attack` distances, Reach's sustain points) shape the curve through
//! [`distance_gain_with`]: H3/ODST mirror below the attack distance
//! ([`fancy_distance_attenuation`]), Reach builds its full point list
//! ([`envelope_points`]), complemented by the source's inversion flag.
//! Halo 4 / H2AMP attenuate in Wwise; the Reach envelope stands in for the
//! overlay, not as a second gain stage over the event's own.
//!
//! **Halo CE's DirectSound.** Halo CE hands DirectSound the bounds, cone
//! and velocities and lets it compute the 3D level. Its rules here are
//! measured in Microsoft's `dsound.dll` (the Windows on ARM64 build the
//! owner supplied, `dsound.dll.i64`; the arithmetic is C and the same on
//! x86): every 3D buffer, whatever algorithm GUID it asked for, becomes a
//! `CMultiPan3dObject` (`CLeapSecondaryRenderWaveBuffer::Create3dObject`
//! `0x180050E80` logs "Replaced unsupported 3D algorithm … with
//! MultiPan3D"), so there is no HRTF: [`distance_gain`], [`cone_gain`] and
//! [`doppler_cents`] follow its `CSw3dObject` / `C3dObject` updates, and
//! [`dsound_pan_gains`] its speaker law. The device's level is
//! [`dsound_3d_volume_mb`] of `distance · cone` (a constant −500 mB under
//! the buffer volume) through [`dsound_amplitude`].
//!
//! **Volumes.** A sound scenery's cylinder or pill is measured by
//! [`crate::sound::sound_scenery::volume_distance`] (spatial.md "Shapes"),
//! which a caller hands in as the distance.

use blam_tags::game::GameId;

use crate::sound::looping_sound_definitions::LoopingSoundDefinition;
use crate::sound::sound_classes::SoundClass;
use crate::sound::sound_commands::{ListenerState, VoiceSpatial};
use crate::sound::sound_definitions::{DistanceEnvelope, DistanceParameters, SoundDefinition, SoundPlayback};

/// Where a voice's source is this step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emitter {
    pub position: [f32; 3],
    /// The source's forward (for cones) and up.
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// World units a second (zeroed on teleport).
    pub velocity: [f32; 3],
    /// The owner object's geometric scale (1 for none). **No title scales
    /// a sound's distance bounds or its listener distance by it**, so
    /// [`spatialize`] does not read it: Halo CE resolves bounds in
    /// `0x87CC40`/`0x87CC90` and culls on the unscaled squared distance
    /// (`0x886950`), and no sound routine reads `object.scale` (+0x6C);
    /// Halo 2 `0x431CA0`/`0x431D10` take the source's override or the
    /// definition's bounds (overrides written unscaled by `0x44FBC0`,
    /// `0x4F5D80`, `0x4F1150`, `0x4F1440`); Halo 3 `0x1800AF608` and
    /// `0x1800ABCEC` feed `0x180181E34` unscaled; Reach `0x1400CF0D0` and
    /// `0x1400CECB0` likewise, with no read of `object.scale` (+0x80) in the
    /// sound code. Ares' one use, the sound scenery activation radius
    /// (`sound_scenery.cpp:136`), is not a playback bound. Kept for hosts
    /// and diagnostics.
    pub scale: f32,
}

impl Default for Emitter {
    fn default() -> Self {
        Emitter { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], velocity: [0.0; 3], scale: 1.0 }
    }
}

/// Resolved distance bounds and where each came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceBounds {
    pub minimum: f32,
    pub maximum: f32,
    /// `sound`, `class`, `override`, `loop`.
    pub minimum_source: &'static str,
    pub maximum_source: &'static str,
}

/// A placement's overrides of its sound's distance and cone parameters (a
/// sound scenery element's `sound_scenery` struct: Halo 2 / 3 / ODST
/// `override distance bounds`, Reach on the whole `override distance
/// parameters`; every title from Halo 2 `override cone angle bounds` and
/// `override outer cone gain`). A zero (or nonpositive) field overrides
/// nothing.
///
/// Rules (producers.md: Ares `sound/game_sound.cpp:3094–3151`; spatial.md
/// "Reach"):
///
/// - The positive minimum, maximum, inner and outer cone angles override
///   **independently** (Ares; Reach `0x140263140` replaces each nonzero
///   distance field from +4 to +28 independently, so its `don't play`,
///   `attack`, sustain points and `sustain db` do too). Halo 2's resolver
///   was not read: it keeps the rule the bounds resolver gave it, the
///   override only with a positive maximum ([`sound_distance_bounds`]).
/// - The outer cone gain overrides when it is below unity (below 0 dB).
/// - Reach's `don't obstruct distance` is not a gain point (spatial.md)
///   and is carried for completeness only.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlacementOverride {
    pub minimum: f32,
    pub maximum: f32,
    /// Reach on: the rest of the distance parameters, each overriding when
    /// nonzero (`envelope.sustain_db` included). Zero for earlier titles.
    pub envelope: DistanceEnvelope,
    /// Cone half-angles, radians, as the definition stores them.
    pub inner_cone_angle: f32,
    pub outer_cone_angle: f32,
    pub outer_cone_gain_db: f32,
}

impl PlacementOverride {
    /// Whether any field overrides anything.
    pub fn is_empty(&self) -> bool {
        let e = &self.envelope;
        ![self.minimum, self.maximum, self.inner_cone_angle, self.outer_cone_angle, e.dont_obstruct, e.dont_play, e.attack, e.sustain_begin, e.sustain_end]
            .iter()
            .any(|v| positive(*v))
            && !(self.outer_cone_gain_db.is_finite() && self.outer_cone_gain_db < 0.0)
            && !(e.sustain_db.is_finite() && e.sustain_db != 0.0)
    }

    /// The distance pair for [`sound_distance_bounds`]: `None` when neither
    /// bound is positive.
    pub fn distance_bounds(&self) -> Option<(f32, f32)> {
        (positive(self.minimum) || positive(self.maximum)).then_some((self.minimum, self.maximum))
    }

    /// `playback` with the cone overrides (every title) and, for the Reach
    /// family, the per-field distance-parameter overrides applied. A cone
    /// override turns the cone on when the resulting outer angle is
    /// positive (the definition's own `has_cone` rule).
    pub fn apply(&self, game: GameId, playback: &SoundPlayback) -> SoundPlayback {
        let mut out = *playback;
        if positive(self.inner_cone_angle) {
            out.inner_cone_angle = self.inner_cone_angle;
        }
        if positive(self.outer_cone_angle) {
            out.outer_cone_angle = self.outer_cone_angle;
        }
        if self.outer_cone_gain_db.is_finite() && self.outer_cone_gain_db < 0.0 {
            out.outer_cone_gain_db = self.outer_cone_gain_db;
        }
        if positive(self.inner_cone_angle) || positive(self.outer_cone_angle) || (self.outer_cone_gain_db.is_finite() && self.outer_cone_gain_db < 0.0) {
            out.has_cone = out.outer_cone_angle > 0.0 && out.outer_cone_angle < std::f32::consts::TAU - 1.0e-4;
        }
        if is_reach_family(game) {
            // `0x140263140`: each nonzero field, independently.
            let nonzero = |v: f32| v.is_finite() && v != 0.0;
            let (from, to) = (&self.envelope, &mut out.envelope);
            for (value, slot) in [
                (from.dont_obstruct, &mut to.dont_obstruct),
                (from.dont_play, &mut to.dont_play),
                (from.attack, &mut to.attack),
                (from.sustain_begin, &mut to.sustain_begin),
                (from.sustain_end, &mut to.sustain_end),
                (from.sustain_db, &mut to.sustain_db),
            ] {
                if nonzero(value) {
                    *slot = value;
                }
            }
        }
        out
    }
}

fn positive(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

/// A placement's distances over the distances `base` its sounds resolve to
/// (the minimum and maximum), by the per-title override rule of
/// [`sound_distance_bounds`]: Halo 3 on replace each positive bound
/// independently (Ares `game_sound.cpp:3094–3151`; Reach `0x140263140`),
/// Halo 2 takes the override only with a positive maximum (then its
/// minimum when positive); Halo 3 on clamp the minimum to the maximum
/// (Reach `0x14025B2F0`). Returns the bounds and whether the override
/// supplied either; `None` without a positive maximum. The debug overlay
/// and the sound card share it with the voices (native.md §1
/// "Consequence").
pub fn placement_distance(game: GameId, base: Option<(f32, f32)>, over: Option<(f32, f32)>) -> Option<((f32, f32), bool)> {
    let (mut minimum, mut maximum) = base.map_or((0.0, 0.0), |(lo, hi)| (if lo.is_finite() { lo.max(0.0) } else { 0.0 }, if hi.is_finite() { hi } else { 0.0 }));
    let mut overridden = false;
    if let Some((lower, upper)) = over {
        let applies = positive(upper) || override_is_independent(game);
        if applies && positive(upper) {
            maximum = upper;
            overridden = true;
        }
        if applies && positive(lower) {
            minimum = lower;
            overridden = true;
        }
    }
    if !positive(maximum) {
        return None;
    }
    Some(((minimum.min(maximum), maximum), overridden))
}

/// Whether `game` replaces each positive override bound independently
/// (Halo 3 on: Ares `game_sound.cpp:3094–3151`, Reach `0x140263140`) rather
/// than only with a positive maximum (Halo 2, not read; Halo CE has no
/// placement override).
fn override_is_independent(game: GameId) -> bool {
    !matches!(game, GameId::HaloCe | GameId::Halo2)
}

/// What else shapes a voice.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SpatialInputs {
    /// The loop's or the object function's scale `0..=1`; `None`: no scale.
    pub scale: Option<f32>,
    /// A placement's distance and cone overrides ([`PlacementOverride`]).
    pub placement: Option<PlacementOverride>,
    /// Played from the listener's own point of view (first person).
    pub first_person: bool,
    /// Force non-positional (a stereo bed, a loop flagged so).
    pub nonspatial: bool,
    /// The listener's room send, from the environment.
    pub wet: f32,
    pub occlusion: f32,
    /// The script globals `sound_global_room_gain` and
    /// `sound_direct_path_gain`, linear (`None`: their initial 1.0; see
    /// [`crate::sound::sound_classes::SoundGlobals`]).
    pub global_gains: Option<(f32, f32)>,
    /// The runtime source's `invert rolloff` flag (Ares
    /// `_sound_source_invert_rolloff_bit`, source flags `0x200` in Halo 2
    /// and ODST; Reach's `0x80`). Not a tag field.
    ///
    /// - Halo 2 (`halo2_tag_test` `0x431D10`) and ODST (`atlas_tag_test`
    ///   `0x14033BEC0`, `sound_source_calculate_rolloff`): the geometric
    ///   gain is `1 − cone·distance`, with no clamp (the factors are already
    ///   in `0..=1`); the orientation factor is inverted too (`1 − cone`),
    ///   which the preview does not consume.
    /// - The Reach family: the distance points are complemented
    ///   ([`envelope_points`]).
    /// - Halo CE and Halo 3: not read (H3's equivalent was not traced).
    ///
    /// **Producers.** ODST sets it only on the copied source of a
    /// radio-hack impulse sound effect (`0x1405783F0`,
    /// `sound_effect_manager.cpp`: a source with `0x100` radioize hack gets
    /// override min/max and `flags |= 0x208`; Ares
    /// `sound_effect_manager.cpp:779–787`). Halo 2 has no producer (no `or
    /// …, 0x200` on a sound source among its 15 sites). The preview builds
    /// no sound effects and so no radio-hack copy: every producer passes
    /// `false` (research wave 9 g5:40).
    pub invert_rolloff: bool,
}

/// What the world knows about the one voice it spatializes beyond the
/// [`SpatialInputs`]: the pitch range it plays and its `3d` playback bit
/// ([`spatialize_selected`]). The default is "the sound's own rule": no
/// pitch range, the impulse rule for the `3d` bit.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VoiceSelection {
    /// The pitch range the voice plays (an index into
    /// [`SoundDefinition::pitch_ranges`]): Reach's distance parameters
    /// overlay that range's own between the definition's and the source's
    /// ([`reach_distance_parameters`]). `None`: no pitch-range level.
    pub pitch_range: Option<usize>,
    /// The request's `3d` playback bit (Ares `_sound_playback_3d_bit`): the
    /// voice is panned and takes Doppler only with it
    /// (`sound_manager.cpp:3779–3791`, `looping_sound_manager.cpp:1359`;
    /// reach-moving-loop.md "A cleared Doppler flag bypasses it").
    ///
    /// `None` applies the one-shot rule from the sound itself
    /// ([`playback_3d`]). A loop's component sound sets it from the
    /// **loop's** flags: `Some(!looping.flags.fake_spatialization_with_distance)`
    /// for a spatialized loop type (Ares `game_sound.cpp:4189–4192`); a
    /// detail sound has it only when its encoding is mono
    /// (`looping_sound_manager.cpp:2223`).
    pub playback_3d: Option<bool>,
    /// What the loop controller knows of a loop's track voice
    /// ([`TrackVoice`]); `None`: any other voice.
    pub track: Option<TrackVoice>,
}

/// The pitch and level a loop's track gives one of its voices at an update
/// ([`crate::sound::looping_sound_manager::LoopingSoundController::track_voice`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackVoice {
    /// The scale's pitch in cents, in place of [`scale_modifiers`]' own: it
    /// follows the scale no faster than the sound's `maximum bend per
    /// second` and is held to its pitch range's playback bounds.
    pub pitch_cents: f32,
    /// The level the track's pitch maps the voice's range to, where ranges
    /// overlap; 0 otherwise. Not part of the voice's audibility, which is
    /// its source's.
    pub gain_db: f32,
}

/// A one-shot's `3d` playback bit (Ares `game_sound.cpp:4019–4030`): set
/// unless the definition is flagged `fake spatialization with distance`
/// ([`crate::sound::sound_definitions::SoundFlags::fake_spatialization_with_distance`],
/// read by option name; Halo 3, ODST and Reach name it). A non-spatial
/// request is the caller's [`SpatialInputs::nonspatial`].
pub fn playback_3d(sound: &SoundDefinition) -> bool {
    !sound.flags.fake_spatialization_with_distance
}

/// Reach's voice distance parameters (spatial.md "Reach":
/// `reach_tag_test` `0x1402635E0` resolves class → definition → the
/// selected pitch range, then `0x1400CF0D0` applies the source override;
/// the overlay helper `0x140263140` replaces **each nonzero field**
/// independently; `verify_reach_moving_loop.py` overlays class +60,
/// sound +32, pitch range +20 and source +92 the same way). Every one of
/// the eight fields — `don't obstruct`, `don't play`, `attack`, minimum,
/// `sustain begin`/`end`, maximum, `sustain db` — goes through the chain,
/// so a source that overrides only its minimum (or only its maximum) keeps
/// the other side from below.
///
/// This differs from the loop summary's positive-only class fallback
/// ([`sound_distance_bounds`], [`loop_distance_bounds`]: `0x14026BCB0`,
/// `0x14026BD70`). A negative definition distance overlays too: the helper
/// tests `!= 0.0` (`0x140263140`), and the sound postprocess
/// (`sound_definition_postprocess`, 360 `0x83248048`, whose playback step
/// `sound_playback_validify` `0x83252D10` clamps only the skip fraction,
/// cone and gains) leaves the distance parameters as stored, so
/// [`SoundPlayback`] keeps every nonzero distance \[traced: `0x140263140`,
/// `0x83248048`, `0x83252D10`; no kit has one: a blam_tags scan
/// of every `minimum distance` / `maximum distance` field found none below
/// zero in Reach's 10,624 `sound` tags, and Halo 4's 18,653 and H2AMP's
/// 4,785 have no such field\]. The final minimum is clamped to at most the
/// maximum, as the sound's bounds are (`0x14025B2F0`).
///
/// Returns the bounds with where each came from (`class`, `sound`, `pitch
/// range`, `override`, or `none`) and the resolved envelope.
pub fn reach_distance_parameters(sound: &SoundDefinition, class: Option<&SoundClass>, pitch_range: Option<usize>, source: Option<&PlacementOverride>) -> (DistanceBounds, DistanceEnvelope) {
    let nonzero = |v: f32| v.is_finite() && v != 0.0;
    let mut minimum = (0.0_f32, "none");
    let mut maximum = (0.0_f32, "none");
    let mut envelope = DistanceEnvelope::default();
    let mut overlay = |layer: &DistanceParameters, name: &'static str| {
        if nonzero(layer.minimum) {
            minimum = (layer.minimum, name);
        }
        if nonzero(layer.maximum) {
            maximum = (layer.maximum, name);
        }
        let (from, to) = (&layer.envelope, &mut envelope);
        for (value, slot) in [
            (from.dont_obstruct, &mut to.dont_obstruct),
            (from.dont_play, &mut to.dont_play),
            (from.attack, &mut to.attack),
            (from.sustain_begin, &mut to.sustain_begin),
            (from.sustain_end, &mut to.sustain_end),
            (from.sustain_db, &mut to.sustain_db),
        ] {
            if nonzero(value) {
                *slot = value;
            }
        }
    };
    if let Some(class) = class {
        overlay(&DistanceParameters { minimum: class.default_minimum_distance, maximum: class.default_maximum_distance, envelope: class.default_envelope }, "class");
    }
    let playback = &sound.playback;
    overlay(&DistanceParameters { minimum: playback.minimum_distance.unwrap_or(0.0), maximum: playback.maximum_distance.unwrap_or(0.0), envelope: playback.envelope }, "sound");
    if let Some(index) = pitch_range {
        overlay(&sound.pitch_range_distance(index), "pitch range");
    }
    if let Some(source) = source {
        overlay(&DistanceParameters { minimum: source.minimum, maximum: source.maximum, envelope: source.envelope }, "override");
    }
    let (mut lower, minimum_source) = minimum;
    let (upper, maximum_source) = maximum;
    if lower > upper {
        lower = upper;
    }
    (DistanceBounds { minimum: lower, maximum: upper, minimum_source, maximum_source }, envelope)
}

/// The H3 reference speed of sound, world units a second (340 m/s at
/// 3.048 m a world unit; Ares `sound_manager.cpp` `k_speed_of_sound`,
/// Reach `0x1400C3DC0`).
pub const SPEED_OF_SOUND: f32 = 111.548_55;

/// Milliseconds an impulse travels per world unit (`1000 / c`; Ares
/// `sound_manager.cpp` `oo_speed_of_sound`, CE `0x883D20`).
pub const MILLISECONDS_PER_WORLD_UNIT: f32 = 8.964_706;

/// The quietest gain the engine represents, dB (Ares
/// `game_sound_definitions.h` `k_minimum_sound_gain_db`).
pub const MINIMUM_GAIN_DB: f32 = -64.0;

/// The loudest, dB (`k_maximum_sound_gain_db`).
pub const MAXIMUM_GAIN_DB: f32 = 0.0;

/// The epsilon of the gen3 distance primitive (`k_real_epsilon`).
const REAL_EPSILON: f32 = 0.0001;

/// Halo 2's callers floor the minimum here before the primitive
/// (`0x431CA0`, `0x431D10`; spatial.md).
const H2_MINIMUM_FLOOR: f32 = 0.001;

/// Below this squared length a vector has no direction.
const DIRECTION_EPSILON_SQUARED: f32 = 1.0e-12;

/// A sound's distance bounds in `game` (native.md §1): its own, else its
/// class's default, else the override.
///
/// - Halo CE (`0x87BFA0`): each bound independently takes the class default
///   when the sound's is nonpositive; a zero class default survives.
/// - Halo 2 (`sapien` `0x685970`/`0x685A20`): the `use class minimum/maximum
///   distance` flags select the class's (`0x1000`/`0x2000` at +16).
/// - Halo 3 / ODST (`0x1404CEBF0`, `0x1405603F0`): the same two selections
///   from the playback `internal flags` masks 4 and 8 (Ares
///   `_sound_playback_use_class_minimum/maximum_distance_bit`), carried in
///   the same [`crate::sound::sound_definitions::SoundFlags`] fields.
/// - Reach and later (`0x14026BCB0`, `0x14026BD70`): each nonpositive local
///   bound falls back to the class; the minimum is clamped to the maximum.
///
/// In every title a nonpositive local bound ([`SoundPlayback`] stores
/// `None`) falls back to the class: those flags are runtime bits the tools
/// set for exactly that case (h2-cue-distance.md: loose tags store zero).
///
/// The placement override (a sound scenery's `override distance bounds` /
/// Reach's `override distance parameters`) then wins, each positive bound
/// independently from Halo 3 on (Ares `game_sound.cpp:3094–3151`; Reach
/// `0x140263140` replaces each nonzero field independently; Reach 360
/// `0x82FCF5C0` prefers a positive source maximum); Halo 2 takes it only
/// with a positive maximum, then its minimum when positive.
///
/// [`SoundPlayback`]: crate::sound::sound_definitions::SoundPlayback
pub fn sound_distance_bounds(game: GameId, sound: &SoundDefinition, class: Option<&SoundClass>, override_bounds: Option<(f32, f32)>) -> DistanceBounds {
    let playback = &sound.playback;
    let class_selects = matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst);
    let pick = |local: Option<f32>, use_class: bool, class_value: Option<f32>| -> (f32, &'static str) {
        let local = local.filter(|v| v.is_finite() && *v > 0.0);
        match (local, class_value) {
            (Some(_), Some(c)) if use_class && class_selects => (c, "class"),
            (Some(v), _) => (v, "sound"),
            (None, Some(c)) if c.is_finite() => (c, "class"),
            _ => (0.0, "none"),
        }
    };
    let (mut minimum, mut minimum_source) = pick(playback.minimum_distance, sound.flags.use_class_minimum_distance, class.map(|c| c.default_minimum_distance));
    let (mut maximum, mut maximum_source) = pick(playback.maximum_distance, sound.flags.use_class_maximum_distance, class.map(|c| c.default_maximum_distance));

    if let Some((lower, upper)) = override_bounds {
        // Halo 3 on replace each positive field independently (Ares
        // `game_sound.cpp:3094–3151`; Reach `0x140263140`, spatial.md: a
        // lone minimum override applies); Halo 2 takes the override only
        // when its maximum is positive.
        let applies = (upper.is_finite() && upper > 0.0) || override_is_independent(game);
        if applies && upper.is_finite() && upper > 0.0 {
            maximum = upper;
            maximum_source = "override";
        }
        if applies && lower.is_finite() && lower > 0.0 {
            minimum = lower;
            minimum_source = "override";
        }
    }

    if is_reach_family(game) && minimum > maximum {
        // Reach `0x14025B2F0`: clamp the final minimum to at most the maximum.
        minimum = maximum;
    }
    DistanceBounds { minimum, maximum, minimum_source, maximum_source }
}

/// A loop's aggregate bounds (native.md §1: H2–Reach `in`, `loop`, `out`,
/// `alt loop`, `alt out` contribute to the maximum; `loop` and `alt loop`
/// to the minimum; details to both; Reach clamps min ≤ max).
///
/// Reach (`reach_tag_test` `0x14025B2F0`; 360 `0x8324C860`, `0x8324D748`,
/// `0x8324D7D8`) starts the minimum at the largest finite float and the
/// maximum at 0.001; `alt trans in/out` are checked but do not contribute.
/// H2 (`sapien` `0x67F3EC–0x67F4F6`), H3 (`0x1404CEBF0`) and ODST
/// (`0x1405603F0`) use the same roles; their starting values were not
/// read, so the Reach ones are used and the minimum is clamped to the
/// maximum for every title (otherwise a track with no `loop` would leak the
/// starting minimum). **Halo CE** is not verified: its `start`/`loop`/`end`/
/// `alt loop`/`alt end` map onto the same roles here pending a read of
/// `0x884620`'s caller.
///
/// Each contributing sound's bounds are its own resolved bounds
/// ([`sound_distance_bounds`], class from `class`). With no contributing
/// sound, the tag's tool-computed `runtime distance bounds` are used when
/// their maximum is positive; else `None`.
pub fn loop_distance_bounds(game: GameId, looping: &LoopingSoundDefinition, sound: &dyn Fn(&str) -> Option<std::sync::Arc<SoundDefinition>>, class: &dyn Fn(Option<u16>) -> Option<SoundClass>) -> Option<DistanceBounds> {
    loop_distance_bounds_with_radius(game, looping, looping.maximum_radius, sound, class)
}

/// A Halo 4 / H2AMP loop's `maximum radius` default: the `sound_looping`
/// postprocess sets a stored radius below 0.1 to 7.0 (native.md §2: H4
/// `halo4_tag_test` `0x140346C10`, H2AMP `halo2a_tag_test` `0x140344270`,
/// definition +32; wwise.md: "The loop definition has a separate 7
/// default", apart from the `sound` event's `Max Radius` floor of 20).
pub const WWISE_LOOP_DEFAULT_MAXIMUM_RADIUS: f32 = 7.0;

/// A stored H4 / H2AMP loop `maximum radius` after the postprocess:
/// below 0.1 (or not finite) it becomes
/// [`WWISE_LOOP_DEFAULT_MAXIMUM_RADIUS`].
pub fn wwise_loop_maximum_radius(stored: f32) -> f32 {
    if stored.is_finite() && stored >= 0.1 { stored } else { WWISE_LOOP_DEFAULT_MAXIMUM_RADIUS }
}

/// A `sound_looping` tag's `maximum radius` (read by field name) after the
/// H4 / H2AMP postprocess ([`wwise_loop_maximum_radius`]). `None` for
/// every other title (they have no such field or no such rule) or a tag
/// that does not read.
pub fn read_loop_maximum_radius(tags: &crate::tag_files::BackendTags, path: &str) -> Option<f32> {
    if !matches!(tags.game(), GameId::Halo4 | GameId::Halo2Amp) {
        return None;
    }
    let tag = tags.read_tag_shared("sound_looping", path).ok()?;
    let stored = crate::sound::sound_definitions::number(&tag.root(), "maximum radius").unwrap_or(0.0);
    Some(wwise_loop_maximum_radius(stored))
}

/// [`loop_distance_bounds`] with a Halo 4 / H2AMP loop's postprocessed
/// `maximum radius` ([`read_loop_maximum_radius`]). Wwise attenuates those
/// loops by the bank's data, which this resolver does not see (native.md
/// §2: the radius "is not a substitute for the bank's attenuation data"),
/// so the radius only stands in where nothing else resolves: when no
/// contributing sound and no tool-computed `runtime distance bounds` give
/// a positive maximum, the bounds are `0..radius` (source `radius`).
/// Ignored for other titles.
pub fn loop_distance_bounds_with_radius(game: GameId, looping: &LoopingSoundDefinition, maximum_radius: Option<f32>, sound: &dyn Fn(&str) -> Option<std::sync::Arc<SoundDefinition>>, class: &dyn Fn(Option<u16>) -> Option<SoundClass>) -> Option<DistanceBounds> {
    let radius = maximum_radius.filter(|_| matches!(game, GameId::Halo4 | GameId::Halo2Amp)).map(wwise_loop_maximum_radius);
    let resolved = loop_summary_bounds(game, looping, sound, class);
    match (resolved, radius) {
        (Some(bounds), _) if bounds.maximum > 0.0 => Some(bounds),
        (_, Some(radius)) => Some(DistanceBounds { minimum: 0.0, maximum: radius, minimum_source: "radius", maximum_source: "radius" }),
        (resolved, None) => resolved,
    }
}

/// [`loop_distance_bounds`]'s body.
fn loop_summary_bounds(game: GameId, looping: &LoopingSoundDefinition, sound: &dyn Fn(&str) -> Option<std::sync::Arc<SoundDefinition>>, class: &dyn Fn(Option<u16>) -> Option<SoundClass>) -> Option<DistanceBounds> {
    let mut minimum = f32::MAX;
    let mut maximum = 0.001_f32;
    let mut contributed = false;

    let resolve = |path: &Option<String>| -> Option<DistanceBounds> {
        let path = path.as_deref()?;
        let definition = sound(path)?;
        let sound_class = class(definition.class);
        Some(sound_distance_bounds(game, &definition, sound_class.as_ref(), None))
    };

    for track in &looping.tracks {
        for component in [&track.r#in, &track.r#loop, &track.out, &track.alt_loop, &track.alt_out] {
            if let Some(bounds) = resolve(component) {
                maximum = maximum.max(bounds.maximum);
                contributed = true;
            }
        }
        for component in [&track.r#loop, &track.alt_loop] {
            if let Some(bounds) = resolve(component) {
                minimum = minimum.min(bounds.minimum);
                contributed = true;
            }
        }
    }
    for detail in &looping.details {
        if let Some(bounds) = resolve(&detail.sound) {
            maximum = maximum.max(bounds.maximum);
            minimum = minimum.min(bounds.minimum);
            contributed = true;
        }
    }

    if !contributed {
        let (lower, upper) = looping.distance_bounds;
        if upper.is_finite() && upper > 0.0 {
            let lower = if lower.is_finite() { lower.clamp(0.0, upper) } else { 0.0 };
            return Some(DistanceBounds { minimum: lower, maximum: upper, minimum_source: "loop", maximum_source: "loop" });
        }
        return None;
    }
    if minimum > maximum {
        minimum = maximum;
    }
    Some(DistanceBounds { minimum, maximum, minimum_source: "loop", maximum_source: "loop" })
}

/// Linear gain at `distance` for `bounds` in `game` (the table in the
/// module docs). `1` at or inside the minimum; Halo 2 through Reach reach
/// `0` at the maximum. For Halo CE these are the DirectSound device
/// bounds. [`spatialize_selected`] passes `FLT_MAX` to the 3D device and
/// uses the authored maximum separately to decide audibility.
///
/// Halo CE hands its bounds to DirectSound unguarded (`haloce_mcc_tag_test`
/// `0x880BB0`), which refuses a minimum or maximum `≤ 0`
/// (`CImpDirectSound3dBuffer::SetMinDistance` `0x180027EB0`,
/// `SetMaxDistance` `0x180027CF0`: "out of bounds", `E_INVALIDARG`): the
/// buffer keeps the value it had, here the fresh buffer's defaults
/// [`DS3D_DEFAULT_MINIMUM_DISTANCE`] / [`DS3D_DEFAULT_MAXIMUM_DISTANCE`]
/// (`C3dObject::C3dObject` `0x180014D98`). A reused DirectSound channel
/// would keep the previous voice's value instead; that is not modelled.
/// The Reach family gives `1` when no maximum resolved (Reach's empty
/// envelope `0x14026E320`); Halo 2 / H3 / ODST run their primitive on
/// whatever resolved, as the engine does.
pub fn distance_gain(game: GameId, distance: f32, bounds: &DistanceBounds) -> f32 {
    distance_gain_with(game, distance, bounds, &DistanceEnvelope::default(), false)
}

/// Reach's distance points for `bounds` and a sound's `envelope`, in the
/// engine's order (spatial.md "Reach", `reach_tag_test` `0x1400CFFC0`):
/// don't play 0, attack 1, minimum 1, sustain begin and end at `sustain
/// db`, maximum 0; distances ≤ 0 dropped; `inverted` (the source's `0x80`
/// flag) complements every gain.
pub fn envelope_points(bounds: &DistanceBounds, envelope: &DistanceEnvelope, inverted: bool) -> Vec<(f32, f32)> {
    let sustain = decibels_to_gain(finite_or_zero(envelope.sustain_db));
    let points = [
        (envelope.dont_play, 0.0),
        (envelope.attack, 1.0),
        (bounds.minimum, 1.0),
        (envelope.sustain_begin, sustain),
        (envelope.sustain_end, sustain),
        (bounds.maximum, 0.0),
    ];
    points.iter().filter(|(at, _)| at.is_finite() && *at > 0.0).map(|&(at, gain)| (at, if inverted { 1.0 - gain } else { gain })).collect()
}

/// [`distance_gain`] with a sound's extra distance points and the source's
/// inversion: Halo 3 / ODST take the attack mirror below a positive attack
/// distance (H3 `0x1801D4958`, ODST `0x14056F350`); Reach and later build
/// [`envelope_points`] and `inverted` (the source's `0x80`) complements
/// the points. Halo CE and Halo 2 have no extra points.
///
/// `inverted` is read by the Reach family only. Halo 2 and ODST invert the
/// **product** of the distance and cone factors, not the distance alone
/// (H2 `0x431D10`, ODST `0x14033BEC0`; research wave 9 g5:40): that is
/// [`spatialize_selected`]'s step, from [`SpatialInputs::invert_rolloff`].
pub fn distance_gain_with(game: GameId, distance: f32, bounds: &DistanceBounds, envelope: &DistanceEnvelope, inverted: bool) -> f32 {
    let d = if distance.is_finite() { distance.max(0.0) } else { 0.0 };
    let (min, max) = (finite_or_zero(bounds.minimum), finite_or_zero(bounds.maximum));
    let gain = match game {
        GameId::HaloCe => {
            // DirectSound refuses non-positive bounds; a fresh buffer keeps
            // its defaults (see above). Rolloff factor 1 (Sapien
            // `0x50F2F0`).
            let min = if min > 0.0 { min } else { DS3D_DEFAULT_MINIMUM_DISTANCE };
            let max = if max > 0.0 { max } else { DS3D_DEFAULT_MAXIMUM_DISTANCE };
            dsound_distance_attenuation(min, max, 1.0, d)
        }
        GameId::Halo2 => {
            let min = min.max(H2_MINIMUM_FLOOR);
            distance_shape(min, max, d) * min / min.max(d)
        }
        GameId::Halo3 | GameId::Halo3Odst => {
            let attack = finite_or_zero(envelope.attack);
            if attack > 0.0 { fancy_distance_attenuation(finite_or_zero(envelope.dont_play), attack, min, max, d) } else { simple_distance_attenuation(min, max, d) }
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {
            let resolved = DistanceBounds { minimum: min, maximum: max, ..*bounds };
            envelope_gain(&envelope_points(&resolved, envelope, inverted), d)
        }
    };
    if gain.is_finite() { gain.clamp(0.0, 1.0) } else { 0.0 }
}

/// Ares `sound_math.cpp` `calculate_simple_distance_attenuation` (H3 MCC
/// `0x180181E34`, ODST `0x14056F7F0`): `S(min, max, d)` with the epsilon
/// rolloff.
pub fn simple_distance_attenuation(minimum: f32, maximum: f32, distance: f32) -> f32 {
    let rolloff = minimum.max(REAL_EPSILON) / minimum.max(distance).max(REAL_EPSILON);
    distance_shape(minimum, maximum, distance) * rolloff
}

/// Ares `sound_math.cpp:100–130` `calculate_fancy_distance_attenuation`
/// (H3 `0x1801D4958`, ODST `0x14056F350`): above or at the attack distance
/// the simple curve; below it the simple curve with all three arguments
/// mirrored about the maximum. `silence` is the `don't play distance`.
pub fn fancy_distance_attenuation(silence: f32, attack: f32, minimum: f32, maximum: f32, distance: f32) -> f32 {
    if distance >= attack {
        simple_distance_attenuation(minimum, maximum, distance)
    } else {
        simple_distance_attenuation(maximum - attack, maximum - silence, maximum - distance)
    }
}

/// Reach's distance envelope (`reach_tag_test` `0x14026E320`): `points`
/// are `(distance, linear gain)` in authored order with distances ≤ 0
/// already dropped (`0x1400CFFC0`). Empty: `1`. The first point strictly
/// beyond `d` closes the segment; before the first or past the last the
/// endpoint's gain holds.
pub fn envelope_gain(points: &[(f32, f32)], distance: f32) -> f32 {
    let Some(&(_, last_gain)) = points.last() else {
        return 1.0;
    };
    let Some(index) = points.iter().position(|(at, _)| *at > distance) else {
        return last_gain;
    };
    let (Some(&(right, right_gain)), Some(&(left, left_gain))) = (points.get(index), index.checked_sub(1).and_then(|i| points.get(i))) else {
        return points.first().map(|p| p.1).unwrap_or(1.0);
    };
    if (right - left).abs() < REAL_EPSILON || distance <= 0.0 {
        return right_gain;
    }
    right_gain + (left_gain - right_gain) * left * (right - distance) / (distance * (right - left))
}

/// `clamp((d - max) / (min - max), 0, 1)`, or a step when the bounds meet
/// (spatial.md `S`; Ares `normalize_and_clamp_linear(max, min, d)`).
fn distance_shape(minimum: f32, maximum: f32, distance: f32) -> f32 {
    if (maximum - minimum).abs() < REAL_EPSILON {
        if distance < maximum { 1.0 } else { 0.0 }
    } else {
        ((distance - maximum) / (minimum - maximum)).clamp(0.0, 1.0)
    }
}

/// The cone's linear factor: the angle between the emitter's forward and
/// the direction from the source toward the listener, normalized between
/// the inner and outer half-angles (`t`, 0 inside the inner cone, 1 outside
/// the outer one).
///
/// - **Halo 2 on**: interpolated from 1 to the outside gain in linear
///   amplitude (Ares `sound_manager.cpp`
///   `sound_source_calculate_location_rolloff_factor`, H3 `0x1801BD5C0`;
///   spatial.md "directional sound"). The angles are half-angles clamped to
///   `[0, π]`, and a cone with a zero outer angle or a ~0 dB outside gain is
///   no cone (Ares `sound_definitions.cpp:1108–1115`). Halo 2's Miles cone
///   was not read; it takes this reading.
/// - **Halo CE** computes no level between the edges itself: the channel
///   update (`haloce_mcc_tag_test` `0x880BB0`, Sapien `0x5108D0`) hands
///   DirectSound `SetConeAngles` with each stored angle as **whole
///   degrees**, `trunc(rad · 57.29578)`, unhalved (whole cone widths), and
///   `SetConeOutsideVolume` with `trunc(2000·log10 g)` mB clamped to
///   `[−10000, 0]` (`0x880740`; ce-cone-boundary.md). DirectSound
///   ([`dsound_cone_attenuation`], `CSw3dObject::UpdateConeAttenuation`
///   `0x180017C40`) refuses an outside width below the inside one or
///   either above 360 (`IsValidDs3dBufferConeAngles` `0x180010F60`; the
///   fresh buffer's 360/360 stays, no cone), treats an inside width of 360
///   as no cone, halves each width **as a real** (`deg · 0.0087266`, no
///   integer division), and compares **cosines**: inside when
///   `cos θ > cos(inside/2)`, outside when `cos θ ≤ cos(outside/2)`,
///   otherwise `t = (cos(inside/2) − cos θ) / (cos(inside/2) −
///   cos(outside/2))`, linear in the cosine. The level is
///   `2^(t · mB / 600)` (`pow(2, mB · 0.0016667)`: 6 dB a halving, not
///   `10^(mB/2000)`).
pub fn cone_gain(game: GameId, playback: &crate::sound::sound_definitions::SoundPlayback, emitter: &Emitter, listener_position: [f32; 3]) -> f32 {
    if !playback.has_cone {
        return 1.0;
    }
    let mut inner = finite_or_zero(playback.inner_cone_angle);
    let mut outer = finite_or_zero(playback.outer_cone_angle);
    let outside_db = finite_or_zero(playback.outer_cone_gain_db);
    if game == GameId::HaloCe {
        // `(int)(float)(rad · 57.29578)` as the DWORD `SetConeAngles`
        // takes (`0x880BB0`): a negative angle wraps past 360 and is
        // refused.
        let whole_degrees = |radians: f32| (radians * 57.295_78) as i32 as u32;
        // `2000·log10 g` = `100·dB`, truncated, clamped (`0x880740`): a
        // −100 dB floor, not the later −64.
        let outside_mb = (100.0 * outside_db).trunc().clamp(-10_000.0, 0.0) as i32;
        // DirectSound's cosine: the listener seen from the source against
        // the cone orientation (`SubtractVector(listener, source)`,
        // `DotProduct` / `MagnitudeVector`). At the source: no cone.
        let toward_listener = sub(listener_position, emitter.position);
        let magnitude = length(toward_listener);
        let Some(forward) = normalized(emitter.forward) else {
            return 1.0;
        };
        if magnitude <= 0.0 || !magnitude.is_finite() {
            return 1.0;
        }
        let cosine = dot(toward_listener, forward) / magnitude;
        return dsound_cone_attenuation(whole_degrees(inner), whole_degrees(outer), outside_mb, cosine);
    }
    let pi = std::f32::consts::PI;
    inner = inner.clamp(0.0, pi);
    outer = outer.clamp(0.0, pi);
    if outer == 0.0 || outside_db.abs() < REAL_EPSILON {
        return 1.0;
    }
    let Some(forward) = normalized(emitter.forward) else {
        return 1.0;
    };
    let Some(toward_listener) = normalized(sub(listener_position, emitter.position)) else {
        return 1.0;
    };
    let angle = dot(forward, toward_listener).clamp(-1.0, 1.0).acos();
    let t = if outer - inner > REAL_EPSILON {
        ((angle - inner) / (outer - inner)).clamp(0.0, 1.0)
    } else if angle > inner {
        1.0
    } else {
        0.0
    };
    let outside = decibels_to_gain(outside_db.clamp(MINIMUM_GAIN_DB, MAXIMUM_GAIN_DB));
    1.0 + (outside - 1.0) * t
}

/// Doppler pitch in cents for a source moving relative to the listener.
///
/// With `u` the unit vector from the listener to the source (Ares
/// `sound_manager.cpp:2159–2177` `calculate_doppler_shift_cents`, H3
/// `0x1801B7470`; Reach `0x1400C3DC0`, reach-moving-loop.md):
///
/// ```text
/// ratio = (c + dot(u, listener_velocity)) / max(0.001, c + dot(u, source_velocity))
/// cents = 1200 · log2(clamp(ratio, 0.125, 4)) · class doppler factor
/// ```
///
/// Approaching (either side) gives positive cents. Velocities are world
/// space (Ares transforms the listener's local velocity through its basis
/// first). The class factor is Ares `sound_manager.cpp:3791` (Reach's
/// `hot_metal` class has 0); a title without one carries 1. Halo 2's Miles
/// Doppler was not read: same shape.
///
/// **Halo CE** hands world-space velocities (world units a second) to
/// DirectSound with `SetDistanceFactor(3.048)` and `SetDopplerFactor(1)`
/// (Sapien `0x50F2F0`; ce-listener-velocity.md), which computes the shift
/// itself ([`dsound_doppler_ratio`]): `C3dObject::UpdateDoppler`
/// `0x180017DE0` takes the **relative** radial speed `GetRelativeVelocity`
/// `0x180078FE0` = `dot(p_s − p_l, v_s − v_l) / |p_s − p_l|` (positive
/// receding), scales it by the distance factor, `1000` and the Doppler
/// factor (millimeters a second), and `GetDopplerShift` `0x180078E78`
/// clamps it to `±179830` and gives `f · 359660 / (359660 + v)`: a speed
/// of sound of **359.66 m/s** (118.00 world units a second) and a ratio
/// in `[2/3, 2]`. DirectSound skips the shift when both velocities are
/// zero or the factor is `≤ 0`. The device then truncates the frequency
/// to whole hertz; the cents here are the unrounded ratio's. A CE class
/// factor (1 where none is authored) multiplies DirectSound's.
/// Zero when source and listener coincide. Non-spatial and first-person
/// voices get none, nor does a voice without the `3d` playback bit (a
/// sound or loop flagged `fake spatialization with distance`; reach-moving-
/// loop.md "A cleared Doppler flag bypasses it", Ares
/// `sound_manager.cpp:3779`): [`spatialize_selected`] skips the call (Ares
/// `sound_manager.cpp:4388`).
pub fn doppler_cents(game: GameId, listener: &ListenerState, emitter: &Emitter, class: Option<&SoundClass>) -> f32 {
    if game == GameId::HaloCe {
        let factor = class.map(|c| c.doppler_factor).filter(|f| f.is_finite()).unwrap_or(1.0);
        let ratio = dsound_doppler_ratio(listener.position, finite3(listener.velocity), emitter.position, finite3(emitter.velocity), METERS_PER_WORLD_UNIT, factor);
        let cents = 1200.0 * ratio.log2();
        return if cents.is_finite() { cents } else { 0.0 };
    }
    let Some(u) = normalized(sub(emitter.position, listener.position)) else {
        return 0.0;
    };
    let listener_speed = dot(u, finite3(listener.velocity));
    let source_speed = dot(u, finite3(emitter.velocity));
    let ratio = (SPEED_OF_SOUND + listener_speed) / (SPEED_OF_SOUND + source_speed).max(0.001);
    if !ratio.is_finite() {
        return 0.0;
    }
    let factor = class.map(|c| c.doppler_factor).filter(|f| f.is_finite()).unwrap_or(1.0);
    let cents = 1200.0 * ratio.clamp(0.125, 4.0).log2() * factor;
    if cents.is_finite() { cents } else { 0.0 }
}

/// The pitch terms of one voice, kept apart for the trace
/// (ce-listener-velocity.md: "Keep the listener and emitter velocities,
/// authored playback pitch, distance factor and Doppler factor separate in
/// the trace"). [`VoiceSpatial::pitch_cents`] is their sum.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DopplerTrace {
    /// World units a second (the listener's from its step-to-step motion,
    /// zeroed on a teleport or a discontinuity).
    pub listener_velocity: [f32; 3],
    pub emitter_velocity: [f32; 3],
    /// The world units a meter is measured in: Halo CE hands DirectSound
    /// `SetDistanceFactor(3.048)` (Sapien `0x50F2F0`); the later titles
    /// convert at the same 3.048 m a world unit through
    /// [`SPEED_OF_SOUND`].
    pub distance_factor: f32,
    /// The class's `doppler factor` (1 where a title has none; Halo CE
    /// `SetDopplerFactor(1)`).
    pub doppler_factor: f32,
    /// The Doppler term ([`doppler_cents`]); 0 for a voice that takes none.
    pub doppler_cents: f32,
    /// The scale modifiers' pitch term ([`scale_modifiers`]).
    pub scale_pitch_cents: f32,
}

/// Meters a world unit (ce-listener-velocity.md: CE `SetDistanceFactor(3.048)`;
/// [`SPEED_OF_SOUND`] is 340 m/s at the same factor).
pub const METERS_PER_WORLD_UNIT: f32 = 3.048;

/// Gain in dB and pitch in cents a `scale` gives through a sound's scale
/// modifiers (Ares `game_sound_definitions.cpp:48–104`).
///
/// Gain is the `intensity` interpolation: both dB endpoints to amplitude,
/// interpolated linearly, back to dB through Ares `real_gain_to_decibels`,
/// which pins to `[-64, 0]` dB (a positive endpoint therefore caps at
/// unity, as in the engine). Pitch interpolates the cents linearly
/// (`sound_manager_internals.inl:226–253`); Halo CE's ratio pair
/// interpolates the ratio. `scale` is clamped to `0..=1`.
/// No scale block: `(0, 0)`.
pub fn scale_modifiers(sound: &SoundDefinition, scale: f32) -> (f32, f32) {
    let modifiers = &sound.scale;
    if !modifiers.present {
        return (0.0, 0.0);
    }
    let t = if scale.is_finite() { scale.clamp(0.0, 1.0) } else { 0.0 };
    let (lower_db, upper_db) = (finite_or_zero(modifiers.gain_modifier_db.0), finite_or_zero(modifiers.gain_modifier_db.1));
    let amplitude = lerp(decibels_to_gain(lower_db), decibels_to_gain(upper_db), t);
    let gain_db = gain_to_decibels(amplitude);
    if let Some((lower, upper)) = modifiers.pitch_modifier_ratio {
        // Halo CE: the pitch multiplier is interpolated as a ratio, then
        // expressed in cents (audit producers #4).
        let ratio = lerp(lower, upper, t);
        let cents = if ratio > 0.0 && ratio.is_finite() { 1200.0 * ratio.log2() } else { 0.0 };
        return (gain_db, cents);
    }
    let (lower_cents, upper_cents) = (f32::from(modifiers.pitch_modifier_cents.0), f32::from(modifiers.pitch_modifier_cents.1));
    (gain_db, lerp(lower_cents, upper_cents, t))
}

/// Everything about one voice this step: gain (distance × cone × class ×
/// scale), listener-space direction, distance, Doppler + scale pitch,
/// whether it is positional, its room send and occlusion. `audible` is
/// false beyond the maximum distance (the world may virtualize it).
///
/// - Positional (panned) only when none of `inputs.nonspatial`,
///   `inputs.first_person` and the class's `nonspatial` holds. A first-
///   person or class-nonspatial voice takes no distance, cone or Doppler
///   term and is always audible. A voice marked `inputs.nonspatial` (a
///   stereo bed placed in the world) is not panned but still attenuates by
///   distance and takes Doppler (reach-moving-loop.md: the stereo
///   `water_light_lapping` loop reaches zero gain at its 8-unit cutoff and
///   publishes Doppler); at the listener (distance 0: a background bed)
///   that is unity.
/// - The distance curve takes the sound's [`DistanceEnvelope`]
///   ([`distance_gain_with`]). [`SpatialInputs::invert_rolloff`] inverts
///   Halo 2's and ODST's `cone·distance` product, and Reach's points.
/// - Halo 2, Halo 3 and ODST reject a voice whose combined gain is at or
///   below −64 dB before allocation (object-cues.md: −64 rejected, −63.99
///   admitted): it is not `audible`.
/// - dB terms: class gain, the scale's gain, and the sound's `first person
///   gain` (first person) or `positional gain` (positional).
/// - Wet: `inputs.wet` × the class's room gain; occlusion as given; both
///   clamped to `0..=1`.
/// - Never NaN: a source at the listener points forward at distance 0.
pub fn spatialize(game: GameId, sound: &SoundDefinition, class: Option<&SoundClass>, emitter: &Emitter, listener: &ListenerState, inputs: &SpatialInputs) -> (VoiceSpatial, bool) {
    let (spatial, audible, _) = spatialize_traced(game, sound, class, emitter, listener, inputs);
    (spatial, audible)
}

/// [`spatialize`], with the pitch terms apart ([`DopplerTrace`]) for the
/// world's trace. The voice's selection is the sound's own rule
/// ([`VoiceSelection::default`]); [`spatialize_selected`] takes the pitch
/// range and the `3d` bit.
pub fn spatialize_traced(game: GameId, sound: &SoundDefinition, class: Option<&SoundClass>, emitter: &Emitter, listener: &ListenerState, inputs: &SpatialInputs) -> (VoiceSpatial, bool, DopplerTrace) {
    spatialize_selected(game, sound, class, emitter, listener, inputs, &VoiceSelection::default())
}

/// [`spatialize_traced`] for a voice whose pitch range and `3d` playback
/// bit the caller knows ([`VoiceSelection`]):
///
/// - Reach and later resolve distances through [`reach_distance_parameters`]
///   (class → definition → `selection.pitch_range` → placement, each
///   nonzero field independently); earlier titles through
///   [`sound_distance_bounds`].
/// - Without the `3d` bit ([`VoiceSelection::playback_3d`], else
///   [`playback_3d`]) the voice is not panned and takes no Doppler, but
///   still fades with distance (`fake spatialization with distance`).
pub fn spatialize_selected(game: GameId, sound: &SoundDefinition, class: Option<&SoundClass>, emitter: &Emitter, listener: &ListenerState, inputs: &SpatialInputs, selection: &VoiceSelection) -> (VoiceSpatial, bool, DopplerTrace) {
    let (direction, distance) = listener_direction(listener, emitter.position);
    // The Wwise titles' ray distance is divided by the listener's scale;
    // the direction (and so every angle) is not (h2amp-motion-impulses.md,
    // H2AMP listener setter `0x1413ed450`, ray input `0x14139ae00`:
    // `distance / (a3 · listener[+36])`; Halo 4's ray input `0x14139D750`
    // is the same code [traced: 2026-12-18]).
    let distance = if matches!(game, GameId::Halo4 | GameId::Halo2Amp) { crate::sound::sound_commands::listener_ray_distance(distance, listener.scale) } else { distance };
    let class_nonspatial = class.is_some_and(|c| c.nonspatial);
    // CE allocates stereo to the 2D channels even for an absolute source
    // (tag test 0x882FA0, 0x8875E0). It still tests the source's distance.
    let ce = game == GameId::HaloCe;
    let three_d = selection.playback_3d.unwrap_or_else(|| playback_3d(sound)) && !(ce && sound.encoding == Some(1));
    let spatialized = !inputs.nonspatial && !inputs.first_person && !class_nonspatial && three_d;
    // A stereo bed placed away from the listener, or a voice without the
    // `3d` bit, still attenuates.
    let attenuated = spatialized || ((inputs.nonspatial || !three_d) && !inputs.first_person && !class_nonspatial && (distance > 0.0 || (ce && !inputs.nonspatial)));

    let (scale_gain_db, scale_pitch_cents) = match inputs.scale {
        Some(scale) => scale_modifiers(sound, scale),
        None => (0.0, 0.0),
    };
    // A loop's track bends to its scale at its own rate.
    let scale_pitch_cents = selection.track.map_or(scale_pitch_cents, |track| track.pitch_cents);
    let class_gain_db = class.map(|c| finite_or_zero(c.gain_db)).unwrap_or(0.0);
    // Halo 2 to Halo 4 interpolate the class's `gain bounds` with the
    // sound's scale gain modifiers ([`scaled_class_gain_db`]).
    let (class_gain_db, scale_gain_db) = match (inputs.scale, class) {
        (Some(scale), Some(c)) if class_gain_bounds_scale(game) => (scaled_class_gain_db(sound, c, scale), 0.0),
        _ => (class_gain_db, scale_gain_db),
    };
    let point_of_view_db = if inputs.first_person {
        finite_or_zero(sound.playback.first_person_gain_db)
    } else if spatialized {
        finite_or_zero(sound.playback.positional_gain_db)
    } else {
        0.0
    };

    // The placement's cone and (Reach on) distance-parameter overrides.
    let mut playback = inputs.placement.map_or(sound.playback, |p| p.apply(game, &sound.playback));
    let (geometric_gain, audible, doppler) = if attenuated {
        let bounds = if is_reach_family(game) {
            let (bounds, envelope) = reach_distance_parameters(sound, class, selection.pitch_range, inputs.placement.as_ref());
            playback.envelope = envelope;
            bounds
        } else {
            sound_distance_bounds(game, sound, class, inputs.placement.and_then(|p| p.distance_bounds()))
        };
        let distance_factor = if ce && spatialized {
            // The CE manager's maximum is an audibility gate. Both track
            // and impulse 3D buffers receive FLT_MAX (0x886E60, 0x886C50).
            let device_bounds = DistanceBounds { maximum: f32::MAX, ..bounds };
            distance_gain(game, distance, &device_bounds)
        } else if ce {
            // An absolute source on a 2D channel gets this linear scalar
            // in 0x8875E0. The recording keeps its original stereo image.
            distance_shape(bounds.minimum.min(bounds.maximum), bounds.maximum, distance)
        } else {
            distance_gain_with(game, distance, &bounds, &playback.envelope, inputs.invert_rolloff && is_reach_family(game))
        };
        let cone = if spatialized { cone_gain(game, &playback, emitter, listener.position) } else { 1.0 };
        let audible = match game {
            // An unresolved maximum attenuates nothing there (see `distance_gain`).
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 if bounds.maximum <= 0.0 => true,
            _ => distance <= bounds.maximum,
        };
        // The `3d` bit gates Doppler (Ares `sound_manager.cpp:3779–3791`).
        let doppler = if three_d { doppler_cents(game, listener, emitter, class) } else { 0.0 };
        // Halo 2 / ODST invert the whole product, unclamped (H2
        // `0x431D10`, ODST `0x14033BEC0`: `g = cone·dist; flags & 0x200 ?
        // 1 − g : g`; research wave 9 g5:40).
        let geometric = distance_factor * cone;
        let geometric = if inputs.invert_rolloff && matches!(game, GameId::Halo2 | GameId::Halo3Odst) { 1.0 - geometric } else { geometric };
        (geometric, audible, doppler)
    } else {
        (1.0, true, 0.0)
    };

    // The direct path: the class's direct path gain plus the global one
    // through `real_gain_to_decibels`, unpinned (Ares
    // `channel_properties_initialize_from_sound` `0x1801B6C00`,
    // `sound_manager.cpp:2005–2016`). Both are 0 dB unless authored / set.
    let (global_room_gain, global_direct_gain) = inputs.global_gains.unwrap_or((1.0, 1.0));
    let direct_db = class.map_or(0.0, |c| finite_or_zero(c.direct_gain_db)) + gain_to_decibels(global_direct_gain);
    let buffer_gain = decibels_to_gain(class_gain_db + scale_gain_db + point_of_view_db + direct_db);
    let gain = geometric_gain * buffer_gain;
    // Halo CE hands DirectSound the buffer volume and the 3D position
    // separately: the buffer volume is `2000·log10 g` mB (`0x880740`,
    // floored at −10000), the 3D object adds its own `−500 + 2000·log10
    // (distance·cone)` mB, and the device quantises the sum
    // ([`dsound_3d_volume_mb`], [`dsound_amplitude`]). So every 3D voice
    // sits 5 dB under its buffer volume.
    let gain = if game == GameId::HaloCe && spatialized {
        let buffer_mb = if buffer_gain.is_nan() || buffer_gain <= 0.0 { DSOUND_VOLUME_MINIMUM_MB } else { ((2000.0 * f64::from(buffer_gain).log10()) as i32).max(DSOUND_VOLUME_MINIMUM_MB) };
        if geometric_gain <= 0.0 { 0.0 } else { dsound_amplitude(buffer_mb.saturating_add(dsound_3d_volume_mb(geometric_gain))) }
    } else {
        gain
    };
    // The pre-allocation gate (H2 / H3 / ODST): −64 dB or less never starts.
    let audible = audible && !(matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst) && gain_to_decibels_unclamped(gain) <= MINIMUM_GAIN_DB);
    // An overlapping range's level is the sound's own gain, not its
    // source's, which the gate above tests.
    let gain = selection.track.map_or(gain, |track| gain * decibels_to_gain(track.gain_db));
    // Room send (acoustic-dsp.md #17, #24): the class's reverb gain plus
    // the global room gain through `real_gain_to_decibels` (pinned to
    // [−64, 0], zero → −64), the sum not pinned again (Ares
    // `sound_manager.cpp:2005–2016`, a plain `real_decibel` add). H3 / ODST
    // cap the coefficient at one; Reach does not (acoustic-dsp.md #19).
    let room = decibels_to_gain(class.map_or(0.0, |c| finite_or_zero(c.room_gain_db)) + gain_to_decibels(global_room_gain));
    let wet = finite_or_zero(inputs.wet) * room;
    let wet = if is_reach_family(game) { wet.max(0.0) } else { wet.clamp(0.0, 1.0) };
    let spatial = VoiceSpatial {
        gain: if gain.is_finite() { gain.max(0.0) } else { 0.0 },
        direction,
        distance,
        pitch_cents: finite_or_zero(doppler + scale_pitch_cents),
        spatialized,
        wet,
        occlusion: finite_or_zero(inputs.occlusion).clamp(0.0, 1.0),
        // The world fills obstruction and the emitter's facing in `place()`.
        obstruction: 0.0,
        facing: [0.0; 3],
        lfe: class.map_or_else(crate::sound::sound_commands::LfeRoute::default, |c| crate::sound::sound_commands::LfeRoute {
            send_to_lfe: c.send_to_lfe,
            bypass_lfe: c.bypass_lfe,
            gain: if c.send_to_lfe_gain_db.is_finite() { decibels_to_gain(c.send_to_lfe_gain_db) } else { 1.0 },
        }),
        speakers: None,
    };
    let trace = DopplerTrace {
        listener_velocity: finite3(listener.velocity),
        emitter_velocity: finite3(emitter.velocity),
        distance_factor: METERS_PER_WORLD_UNIT,
        doppler_factor: class.map(|c| c.doppler_factor).filter(|f| f.is_finite()).unwrap_or(1.0),
        doppler_cents: finite_or_zero(doppler),
        scale_pitch_cents: finite_or_zero(scale_pitch_cents),
    };
    (spatial, audible, trace)
}

/// The travel delay of an impulse at `distance`, milliseconds (classic.md
/// §4: truncated `distance · 8.96470642` unless instantaneous).
///
/// The engines start a short delay immediately: Halo CE
/// (`haloce_mcc_tag_test` `0x883D20`, `sound_manager.c`) delays only past
/// 250 ms; Ares (`sound_manager.cpp:2774`) only past 100 ms, used for every
/// later title (Reach 360 `0x82D2FEF8` confirms the gate and the
/// multiply/truncate shape; Halo 2 `halo2_tag_test` `0x42FBA0` gates at
/// 100 ms too). Below the gate this returns 0. A sound flagged `infinite
/// speed of sound`, an impulse flagged to ignore it
/// ([`detail_ignores_travel`]), or one without a listener is the caller's
/// to zero.
pub fn impulse_travel_ms(game: GameId, distance: f32) -> f32 {
    if !distance.is_finite() || distance <= 0.0 {
        return 0.0;
    }
    let travel = (distance * MILLISECONDS_PER_WORLD_UNIT).trunc();
    let gate = if game == GameId::HaloCe { 250.0 } else { 100.0 };
    if travel > gate { travel } else { 0.0 }
}

/// Whether a loop's detail impulse is flagged to ignore the speed of
/// sound (no travel delay), from whether its loop is listener-relative
/// (not attached to an object: the background bed).
///
/// - Halo 3 (Ares `detail_sound_build_impulse_definition`,
///   `looping_sound_manager.cpp:2223–2267`): a detail of an absolute
///   (object-attached) loop sits at the loop's point plus its offset and
///   travels like any impulse (valid flags without
///   `_sound_impulse_valid_ignore_speed_of_sound_bit`); a detail of a loop
///   that is not absolute sits at a random listener plus its offset and is
///   flagged, so `sound_impulse_new` (`sound_manager.cpp:2688`) skips the
///   delay. ODST shares the Halo 3 code (not read separately).
/// - Reach (`reach_tag_test` `0x14026F6A0`): the same split. The
///   `don't apply random spatialization to details` path and the absolute
///   path set valid mask `47`; the listener path sets `0x402F`, whose
///   `0x4000` the start skips. Halo 4, H2AMP and later titles follow
///   Reach's lineage (not read).
/// - Halo 2 (`halo2_tag_test` `0x4F1440`, masks `47` / `7`) and Halo CE
///   (`haloce_mcc_tag_test` `0x881F60` → `0x883D20`) have no such flag:
///   every detail travels by its distance (CE delays past 250 ms, Halo 2
///   past 100 ms unless the source carries flag `0x100` or `0x800`,
///   `0x42FBA0`; a detail copies its loop's source flags, and the preview
///   models neither flag).
pub fn detail_ignores_travel(game: GameId, listener_relative: bool) -> bool {
    listener_relative && (matches!(game, GameId::Halo3 | GameId::Halo3Odst) || is_reach_family(game))
}

/// DirectSound's minimum distance on a fresh 3D buffer
/// (`DS3D_DEFAULTMINDISTANCE`; `C3dObject::C3dObject` `0x180014D98`).
pub const DS3D_DEFAULT_MINIMUM_DISTANCE: f32 = 1.0;

/// DirectSound's maximum distance on a fresh 3D buffer
/// (`DS3D_DEFAULTMAXDISTANCE`, `0x4E6E6B28`; `0x180014D98`).
pub const DS3D_DEFAULT_MAXIMUM_DISTANCE: f32 = 1.0e9;

/// The level every DirectSound 3D voice sits under its buffer volume,
/// millibels: `CMultiPan3dObject::CalculateVolume` `0x1800184A8` returns
/// `−500 + trunc(2000·log10 g)` ([`dsound_3d_volume_mb`]).
pub const DSOUND_3D_VOLUME_OFFSET_MB: i32 = -500;

/// DirectSound's silence, millibels (`DSBVOLUME_MIN`).
pub const DSOUND_VOLUME_MINIMUM_MB: i32 = -10_000;

/// DirectSound's speed of sound, millimeters a second (`GetDopplerShift`
/// `0x180078E78`, `0x48AF9D80`): 359.66 m/s.
pub const DSOUND_SPEED_OF_SOUND_MM: f32 = 359_660.0;

/// DirectSound's clamp on the scaled radial speed, millimeters a second
/// (`0x180078E78`, `0x482F9D80`): half the speed of sound.
pub const DSOUND_DOPPLER_CLAMP_MM: f32 = 179_830.0;

/// DirectSound's distance attenuation, a linear factor
/// (`CSw3dObject::UpdatePositionAttenuation` `0x180018120`): the distance
/// is first clamped to `maximum` (the buffer is then "at max distance",
/// which mutes it only with `DSBCAPS_MUTE3DATMAXDISTANCE`, a flag Halo CE's
/// `0x180B4` buffers lack: `CSw3dObject::IsAtMaxDistance` `0x180015D30`);
/// at or inside `minimum`, or with a rolloff factor `≤ 0`, the factor is 1;
/// otherwise `minimum / ((d − minimum)·rolloff + minimum)`. With
/// `minimum > maximum` it is 1 everywhere. Positive bounds are the
/// caller's (DirectSound's setters refuse the rest).
pub fn dsound_distance_attenuation(minimum: f32, maximum: f32, rolloff: f32, distance: f32) -> f32 {
    let d = if distance < maximum { distance } else { maximum };
    if d <= minimum || rolloff <= 0.0 {
        1.0
    } else {
        let gain = minimum / ((d - minimum) * rolloff + minimum);
        if gain.is_finite() { gain } else { 0.0 }
    }
}

/// DirectSound's cone factor (`CSw3dObject::UpdateConeAttenuation`
/// `0x180017C40`) for whole-degree cone widths, an outside volume in
/// millibels and `cosine`, the cosine of the angle between the cone
/// orientation and the direction from the source to the listener.
///
/// Widths DirectSound would refuse (outside below inside, or either above
/// 360: `IsValidDs3dBufferConeAngles` `0x180010F60`) leave the fresh
/// buffer's 360/360. An inside width of 360 or more is no cone. Each width
/// is halved as a real (`deg · 0.0087266` rad, `0x3C0EFA35`); inside the
/// inner half-angle (`cosine > cos(inside/2)`) the factor is 1, outside
/// the outer one (`cosine ≤ cos(outside/2)`) `t = 1`, between them `t` is
/// **linear in the cosine**, `(cos(inside/2) − cosine) / (cos(inside/2) −
/// cos(outside/2))`. The factor is `2^(t · mB · 0.0016667)` — DirectSound's
/// own 6-dB-a-halving reading of millibels (`0x3ADA740E` = 1/600), so
/// −2000 mB outside is 0.0992, not 0.1.
pub fn dsound_cone_attenuation(inside_degrees: u32, outside_degrees: u32, outside_mb: i32, cosine: f32) -> f32 {
    const HALF_DEGREE_RADIANS: f32 = 0.008_726_646;
    const MILLIBELS_PER_OCTAVE_RECIPROCAL: f32 = 0.001_666_666_7;
    let (inside, outside) = if outside_degrees < inside_degrees || inside_degrees > 360 || outside_degrees > 360 { (360, 360) } else { (inside_degrees, outside_degrees) };
    if inside >= 360 || !cosine.is_finite() {
        return 1.0;
    }
    let cos_inside = f64::from(inside as f32 * HALF_DEGREE_RADIANS).cos() as f32;
    if cosine > cos_inside {
        return 1.0;
    }
    let cos_outside = f64::from(outside as f32 * HALF_DEGREE_RADIANS).cos() as f32;
    let t = if cosine > cos_outside { (cos_inside - cosine) / (cos_inside - cos_outside) } else { 1.0 };
    let exponent = t * outside_mb as f32 * MILLIBELS_PER_OCTAVE_RECIPROCAL;
    let gain = 2.0_f64.powf(f64::from(exponent)) as f32;
    if gain.is_finite() { gain } else { 1.0 }
}

/// The DirectSound 3D volume, millibels, of a voice whose distance and
/// cone factors multiply to `linear` (`CMultiPan3dObject::CalculateVolume`
/// `0x1800184A8`): `−500 − trunc(ln(g) · −868.588964)`, i.e. `−500 +
/// trunc(2000·log10 g)`, and −10000 for `g ≤ 0` (or a voice at its
/// maximum distance with the mute flag, which Halo CE does not set). It is
/// not clamped here; the device adds the buffer volume
/// (`CMultiPan3dObject::Commit3dChanges` `0x180018540`, which mutes at
/// `≤ −10000`) and [`dsound_amplitude`] floors it.
pub fn dsound_3d_volume_mb(linear: f32) -> i32 {
    if linear.is_nan() || linear <= 0.0 {
        return DSOUND_VOLUME_MINIMUM_MB;
    }
    DSOUND_3D_VOLUME_OFFSET_MB - (f64::from(linear).ln() * -868.588_964) as i32
}

/// DirectSound's amplitude for a level in millibels (`DBToAmpFactor`
/// `0x180074A78` over `tblDBTenthsToAmpFactor` `0x1800E4240`, applied by
/// `CLeapSecondaryRenderWaveBuffer::SetAllChannelAttenuations`
/// `0x180052CA0` as `factor / 65536`): `0` or louder is `65535/65536`;
/// otherwise the level is rounded to tenths of a decibel
/// (`(mB + 5) / 10`, truncating), clamped to `[−96.4, −0.1]` dB, and the
/// table holds `floor(65536 · 10^(dB/20))` (checked against all 964
/// entries), so −96.4 dB and below is silence.
pub fn dsound_amplitude(millibels: i32) -> f32 {
    if millibels >= 0 {
        return 65_535.0 / 65_536.0;
    }
    let tenths = ((i64::from(millibels) + 5) / 10).clamp(-964, -1);
    ((65_536.0 * 10.0_f64.powf(tenths as f64 / 200.0)).floor() / 65_536.0) as f32
}

/// DirectSound's Doppler frequency ratio (`C3dObject::UpdateDoppler`
/// `0x180017DE0`): positions in DirectSound units, velocities in units a
/// second, `distance_factor` meters a unit, `doppler_factor` the
/// listener's. 1 when the factor is `≤ 0` or both velocities are zero.
/// The radial relative speed `dot(p_s − p_l, v_s − v_l) / |p_s − p_l|`
/// (`GetRelativeVelocity` `0x180078FE0`; 0 at the listener), times the
/// distance factor, `1000` and the Doppler factor, clamped to
/// [`DSOUND_DOPPLER_CLAMP_MM`], gives `c / (c + v)` with
/// [`DSOUND_SPEED_OF_SOUND_MM`] (`GetDopplerShift` `0x180078E78`):
/// receding lowers the pitch, the ratio stays in `[2/3, 2]`.
pub fn dsound_doppler_ratio(listener_position: [f32; 3], listener_velocity: [f32; 3], source_position: [f32; 3], source_velocity: [f32; 3], distance_factor: f32, doppler_factor: f32) -> f32 {
    if doppler_factor.is_nan() || doppler_factor <= 0.0 || (listener_velocity == [0.0; 3] && source_velocity == [0.0; 3]) {
        return 1.0;
    }
    let offset = sub(source_position, listener_position);
    let radial = if offset == [0.0; 3] { 0.0 } else { dot(offset, sub(source_velocity, listener_velocity)) / length(offset) };
    let scaled = f64::from(radial) * f64::from(distance_factor) * 1000.0 * f64::from(doppler_factor);
    let scaled = scaled.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
    if !scaled.is_finite() {
        return 1.0;
    }
    let v = scaled.clamp(-DSOUND_DOPPLER_CLAMP_MM, DSOUND_DOPPLER_CLAMP_MM);
    DSOUND_SPEED_OF_SOUND_MM / (v + DSOUND_SPEED_OF_SOUND_MM)
}

/// The LFE's azimuth in DirectSound's speaker tables: a sentinel no
/// direction comes near, so the LFE is never one of the two speakers a
/// source pans between.
const DSOUND_LFE_AZIMUTH: f64 = 42.0;

/// DirectSound's speaker azimuths, radians, clockwise from the front
/// (negative left), for a device channel mask, in channel order
/// (`CMultiPan3dListener::SetSpeakerConfigFromChannelMask` `0x180018A28`;
/// the tables `m_adStereoSpeakers` `0x1800E89E0`, `m_adQuadSpeakers`
/// `0x1800E89A0`, `m_adSurroundSpeakers` `0x1800E89C0`,
/// `m_ad5Point1BackSpeakers` `0x1800E8970`, `m_ad5Point1SurroundSpeakers`
/// `0x1800E8940`, `m_ad7Point1SurroundSpeakers` `0x1800E88C0`,
/// `m_ad7Point1WideSpeakers` `0x1800E8900`; the values are binary32 angles
/// widened). `None` for mono (`0x4`), no speakers, or a mask DirectSound
/// refuses.
pub fn dsound_speaker_azimuths(channel_mask: u32) -> Option<&'static [f64]> {
    const L90: f64 = -1.570_796_370_506_286_6;
    const R90: f64 = 1.570_796_370_506_286_6;
    const L45: f64 = -0.785_398_185_253_143_3;
    const R45: f64 = 0.785_398_185_253_143_3;
    const L135: f64 = -2.356_194_496_154_785;
    const R135: f64 = 2.356_194_496_154_785;
    const L22: f64 = -0.392_699_092_626_571_66;
    const R22: f64 = 0.392_699_092_626_571_66;
    const BACK: f64 = 3.141_592_741_012_573_2;
    const LFE: f64 = DSOUND_LFE_AZIMUTH;
    static STEREO: [f64; 2] = [L90, R90];
    static QUAD: [f64; 4] = [L45, R45, L135, R135];
    static SURROUND: [f64; 4] = [L45, R45, 0.0, BACK];
    static FIVE_ONE_BACK: [f64; 6] = [L45, R45, 0.0, LFE, L135, R135];
    static FIVE_ONE_SIDE: [f64; 6] = [L45, R45, 0.0, LFE, L90, R90];
    static SEVEN_ONE: [f64; 8] = [L45, R45, 0.0, LFE, L135, R135, L90, R90];
    static SEVEN_ONE_WIDE: [f64; 8] = [L45, R45, 0.0, LFE, L135, R135, L22, R22];
    match channel_mask {
        0x3 => Some(&STEREO),
        0x33 => Some(&QUAD),
        0x107 => Some(&SURROUND),
        0x3F => Some(&FIVE_ONE_BACK),
        0x60F => Some(&FIVE_ONE_SIDE),
        0x63F => Some(&SEVEN_ONE),
        0xFF => Some(&SEVEN_ONE_WIDE),
        _ => None,
    }
}

/// The `KSAUDIO_SPEAKER_*` mask DirectSound would see for a device with
/// `channels` outputs when no mask is known: mono `0x4`, stereo `0x3`,
/// quad `0x33`, 5.1 `0x3F` (back surrounds; a device reporting
/// `0x60F`, side surrounds, should pass that instead), 7.1 `0x63F`; any
/// other count `0`.
pub fn dsound_channel_mask(channels: usize) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        4 => 0x33,
        6 => 0x3F,
        8 => 0x63F,
        _ => 0,
    }
}

/// The channel count of a mask DirectSound's 3D panner accepts.
fn dsound_mask_channels(channel_mask: u32) -> usize {
    match channel_mask {
        0x4 => 1,
        _ => dsound_speaker_azimuths(channel_mask).map_or(0, <[f64]>::len),
    }
}

/// `CMultiPan3dObject::DistributeSignal` `0x1800186B8`: adds `power` at
/// `azimuth` to the two speakers either side of it. The first is the
/// nearest whose azimuth is at or clockwise of the source (difference
/// `≤ 0`, wrapped once into `(−π, π]` with binary32 π), the second the
/// nearest counter-clockwise (`≥ 0`); the split is
/// `t = tan(a₁ · (π/2) / (a₁ + a₂))`, `power / (1 + t)` to the first and
/// `t · power / (1 + t)` to the second (all to one when its distance is
/// under `1e-5`).
fn dsound_distribute(power: f64, azimuth: f64, speakers: &[f64], weights: &mut [f64]) {
    const PI: f64 = std::f32::consts::PI as f64;
    const TWO_PI: f64 = std::f32::consts::TAU as f64;
    const HALF_PI: f64 = std::f32::consts::FRAC_PI_2 as f64;
    let (mut clockwise, mut first) = (-4.0_f64, None);
    let (mut counter, mut second) = (4.0_f64, None);
    for (index, &speaker) in speakers.iter().enumerate() {
        let mut difference = azimuth - speaker;
        if difference > PI {
            difference -= TWO_PI;
        } else if difference < -PI {
            difference += TWO_PI;
        }
        if difference > 0.0 || difference <= clockwise {
            if difference >= 0.0 && difference < counter {
                second = Some(index);
                counter = difference;
            }
        } else {
            first = Some(index);
            clockwise = difference;
        }
    }
    // "Couldn't find the two closest speakers!": both fall back to 0.
    let (first, second) = match (first, second) {
        (Some(a), Some(b)) => (a, b),
        _ => (0, 0),
    };
    let (a1, a2) = (clockwise.abs(), counter.abs());
    let (Some(_), Some(_)) = (weights.get(first), weights.get(second)) else {
        return;
    };
    if a1 < 0.000_01 {
        weights[first] += power;
    } else if a2 < 0.000_01 {
        weights[second] += power;
    } else {
        let t = (a1 * HALF_PI / (a2 + a1)).tan();
        let share = power / (t + 1.0);
        weights[first] += share;
        weights[second] += t * share;
    }
}

/// Halo CE's speaker law: DirectSound's per-channel pan levels, millibels,
/// for a mono 3D source at `listener_local` (the source relative to the
/// listener in listener space, world units: x forward, y left, z up — the
/// head-relative vector `CSw3dObject::UpdateHrp` `0x180017F90` builds;
/// CE's Y/Z swap keeps left and right, ce-cone-boundary.md) on a device
/// with `channel_mask` (`CMultiPan3dObject::CalculatePanValues`
/// `0x180018290`).
///
/// Every algorithm GUID becomes this multichannel panner (module docs);
/// there is no HRTF and **elevation is ignored**: the azimuth is
/// `atan2(right, forward)`. A source within `1e-5` of the listener's
/// vertical axis gives every channel, the LFE included, `1/n` of the
/// power. Within 2.5 units horizontally (`|right|`, `|forward|` and
/// `√(right² + forward²)` all below 2.5) `w = r/5 + 0.5` of the power goes
/// to the azimuth and `1 − w` to the opposite one, otherwise all of it to
/// the azimuth; each share is split between the two nearest speakers by
/// `dsound_distribute` (the tangent law above, power-preserving). A
/// channel's level is `trunc(1000·log10 w)` mB (powers: `434.294488·ln`),
/// −10000 for none. One channel or fewer: 0 mB (`Commit3dChanges`
/// `0x180018540`).
pub fn dsound_pan_millibels(listener_local: [f32; 3], channel_mask: u32) -> Vec<i32> {
    dsound_pan_levels(listener_local, channel_mask).collect()
}

fn dsound_pan_levels(listener_local: [f32; 3], channel_mask: u32) -> impl Iterator<Item = i32> {
    let channels = dsound_mask_channels(channel_mask);
    // All DirectSound layouts have at most eight channels. Pan twice per
    // voice per mix block without allocating temporary weights or levels.
    let mut weights = [0.0_f64; 8];
    if let Some(speakers) = dsound_speaker_azimuths(channel_mask) {
        dsound_pan_weights(listener_local, speakers, &mut weights[..channels]);
    } else if channels == 1 {
        weights[0] = 1.0;
    }
    weights.into_iter().take(channels).map(|w| if w == 0.0 { DSOUND_VOLUME_MINIMUM_MB } else { (w.ln() * 434.294_488) as i32 })
}

fn dsound_pan_weights(listener_local: [f32; 3], speakers: &[f64], weights: &mut [f64]) {
    let local = finite3(listener_local);
    let (right, forward) = (-local[1], local[0]);
    let azimuth = f64::from(right).atan2(f64::from(forward));
    let (x, z) = (right.abs(), forward.abs());
    if x < 0.000_01 && z < 0.000_01 {
        weights.fill(1.0 / speakers.len() as f64);
    } else {
        let radius = f64::from(z * z + x * x).sqrt();
        if x >= 2.5 || z >= 2.5 || radius >= 2.5 {
            dsound_distribute(1.0, azimuth, speakers, weights);
        } else {
            let near = radius / 5.0 + 0.5;
            dsound_distribute(near, azimuth, speakers, weights);
            dsound_distribute(1.0 - near, azimuth + std::f32::consts::PI as f64, speakers, weights);
        }
    }
}

/// [`dsound_pan_millibels`] as DirectSound's per-channel amplitudes
/// ([`dsound_amplitude`]): the speaker gains of Halo CE's 3D voices, to be
/// multiplied by the voice's level (`dsound_amplitude(buffer volume +
/// dsound_3d_volume_mb(distance · cone))`).
pub fn dsound_pan_gains(listener_local: [f32; 3], channel_mask: u32) -> Vec<f32> {
    dsound_pan_gains_iter(listener_local, channel_mask).collect()
}

/// Allocation-free [`dsound_pan_gains`] for the mixer.
pub fn dsound_pan_gains_iter(listener_local: [f32; 3], channel_mask: u32) -> impl Iterator<Item = f32> {
    dsound_pan_levels(listener_local, channel_mask).map(dsound_amplitude)
}

/// Listener-space direction of `position`: x forward, y left, z up.
///
/// The basis is the listener's forward and up re-orthonormalized
/// (`left = up × forward`, `up = forward × left`); a degenerate forward
/// falls back to +x and an up parallel to forward to the nearest world
/// axis. Returns the unit direction and the distance; at the listener the
/// direction is forward.
pub fn listener_direction(listener: &ListenerState, position: [f32; 3]) -> ([f32; 3], f32) {
    let (forward, left, up) = listener_basis(listener);
    let relative = sub(finite3(position), finite3(listener.position));
    let distance = length(relative);
    if !distance.is_finite() || distance * distance < DIRECTION_EPSILON_SQUARED {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    let direction = [dot(relative, forward) / distance, dot(relative, left) / distance, dot(relative, up) / distance];
    (direction, distance)
}

/// Halo 2's four positional speakers in listener space (x forward, y
/// left, z up): front left, front right, back left, back right
/// (`halo2_tag_test` `0xC35968`, the first four of its five
/// `k_speaker_positions`; the fifth, the center, is not used for four).
pub const HALO2_SPEAKER_POSITIONS: [[f32; 3]; 4] = [
    [std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0],
    [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, 0.0],
    [-std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0],
    [-std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, 0.0],
];

/// Halo 2's positional speaker gains for a listener-space position
/// (`0x4EB8B0` → `0x4EB960` with the squared law, `speaker_count` 4): each
/// speaker `1 − clamp(|(v − s)/2|², 0, 1)`. The caller decides whether `v`
/// is normalized (the combined loop normalizes it only beyond the minimum
/// distance, [`halo2_combined_contribution`]).
pub fn halo2_speaker_gains(local: [f32; 3]) -> [f32; 4] {
    let v = finite3(local);
    HALO2_SPEAKER_POSITIONS.map(|s| {
        let d = [(v[0] - s[0]) * 0.5, (v[1] - s[1]) * 0.5, (v[2] - s[2]) * 0.5];
        let q = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        1.0 - if q >= 0.0 { q.min(1.0) } else { 0.0 }
    })
}

/// One instance's share of a Halo 2 `combine all 3d playback` loop's
/// speaker levels (the loop dispatcher `0x4F3B30`, its combined branch):
/// the instance at `distance` with listener-space `direction` (unit),
/// under the loop's `minimum`/`maximum`:
///
/// 1. the attenuation `a` is [`distance_gain`]'s Halo 2 curve
///    (`0x4EB650` with `max(minimum, 0.001)`);
/// 2. the listener-space position is normalized only beyond that
///    minimum; nearer, the raw position (shorter than the minimum) goes to
///    [`halo2_speaker_gains`], which spreads it over all four speakers;
/// 3. with `p = Σ (gᵢ·a)²`, each speaker adds `gᵢ·a·(p > 1 ? 1/p : 1)`.
///
/// `None` when the instance is beyond the maximum (`0x433370` finds no
/// listener: it adds nothing).
pub fn halo2_combined_contribution(direction: [f32; 3], distance: f32, minimum: f32, maximum: f32) -> Option<[f32; 4]> {
    let d = if distance.is_finite() { distance.max(0.0) } else { return None };
    if !(maximum.is_finite() && d <= maximum) {
        return None;
    }
    let floor = minimum.max(H2_MINIMUM_FLOOR);
    let attenuation = distance_gain(GameId::Halo2, d, &DistanceBounds { minimum, maximum, minimum_source: "loop", maximum_source: "loop" });
    let dir = finite3(direction);
    let local = if d > floor { dir } else { [dir[0] * d, dir[1] * d, dir[2] * d] };
    let gains = halo2_speaker_gains(local);
    let power: f32 = gains.iter().map(|g| (g * attenuation) * (g * attenuation)).sum();
    let normalize = if power > 1.0 { 1.0 / power } else { 1.0 };
    Some(gains.map(|g| g * attenuation * normalize))
}

/// The listener's orthonormal forward, left and up.
fn listener_basis(listener: &ListenerState) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let forward = normalized(finite3(listener.forward)).unwrap_or([1.0, 0.0, 0.0]);
    let up_hint = finite3(listener.up);
    let left = normalized(cross(up_hint, forward))
        .or_else(|| normalized(cross([0.0, 0.0, 1.0], forward)))
        .or_else(|| normalized(cross([0.0, 1.0, 0.0], forward)))
        .unwrap_or([0.0, 1.0, 0.0]);
    let up = cross(forward, left);
    (forward, left, up)
}

/// Whether `game` resolves bounds the Reach way.
pub(crate) fn is_reach_family(game: GameId) -> bool {
    matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5)
}

/// Whether `game` brackets a sound's scale gain with its class's `gain
/// bounds` ([`scaled_class_gain_db`]): Halo 2, Halo 3, ODST, Reach and
/// Halo 4.
pub(crate) fn class_gain_bounds_scale(game: GameId) -> bool {
    matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4)
}

/// The scale gain of `sound` of `class` at `scale`, dB, as Reach's
/// `sound_definition_map_gain_db` adds it (360 `0x82D2C8A8`, MCC
/// `0x1400CA960`; Halo 4 360 `0x82C830A8`): the lower bound is the class's
/// lower `gain bounds` plus the sound's lower scale gain modifier
/// (`sound_definition_get_scale_gain_lower_bound` `0x83251858`, MCC
/// `0x140264010`: class `+92` plus sound `+104`), the upper bound the
/// upper pair (`0x832518B8`, MCC `0x140264040`: `+96`, `+108`), and the
/// two are interpolated in amplitude (`real_decibel_interpolate` mode 1,
/// `0x8322F670`: `real_gain_to_decibels(lerp(gain(lo), gain(hi), t))`).
/// The class's master gain the same function adds
/// (`sound_manager_master_gain_db`) is its runtime modifiers and ducking,
/// 0 in the preview. `scale` is clamped to `[0, 1]` as
/// [`scale_modifiers`] clamps it [traced: the addresses above].
///
/// Halo 3 and ODST follow the same rule [traced: Halo 3 360
/// `sound_definition_map_gain_db` `0x8289D428` (lower `0x82C68B60`, upper
/// `0x82C68BD0`, master gain `0x8289F528`); ODST `0x140338550` (lower
/// `0x140567410`: class `+0x48` + sound `+0x54`; upper `0x140567440`:
/// class `+0x4C` + sound `+0x58`)].
///
/// Halo 2 as well \[traced: `halo2_tag_test` `0x42EDC0`: `gain +
/// 0x430B70(sound) + 0x4E2630(1, 0x4E7F00, 0x4E7F70, scale)`; the lower
/// bound `0x4E7F00` is class `+32` plus sound `+80`, the upper `0x4E7F70`
/// class `+36` plus sound `+84` (the class's `gain bounds` and the
/// sound's `gain modifier`); mode 1 of `0x4E2630` is the amplitude lerp;
/// `0x430B70` is the runtime class gain (`0x4ECBE0`: class state `+4`)
/// and the ducking (`0x4ECA50`), not the bounds\].
pub fn scaled_class_gain_db(sound: &SoundDefinition, class: &SoundClass, scale: f32) -> f32 {
    let t = if scale.is_finite() { scale.clamp(0.0, 1.0) } else { 0.0 };
    let (sound_lower, sound_upper) = if sound.scale.present { (finite_or_zero(sound.scale.gain_modifier_db.0), finite_or_zero(sound.scale.gain_modifier_db.1)) } else { (0.0, 0.0) };
    let lower = finite_or_zero(class.gain_lower_db) + sound_lower;
    let upper = finite_or_zero(class.gain_db) + sound_upper;
    gain_to_decibels(lerp(decibels_to_gain(lower), decibels_to_gain(upper), t))
}

/// `20·log10(gain)` without the engine's pinning (`-inf` at zero).
fn gain_to_decibels_unclamped(gain: f32) -> f32 {
    if gain.is_finite() && gain > 0.0 { 20.0 * gain.log10() } else { f32::NEG_INFINITY }
}

/// Reach `0x14025A940`: `exp(db/20 · ln 10)`.
pub fn decibels_to_gain(db: f32) -> f32 {
    if db.is_finite() { 10.0_f32.powf(db / 20.0) } else { 0.0 }
}

/// Ares `real_gain_to_decibels` (`game_sound_definitions.cpp`): pinned to
/// `[-64, 0]` dB; nonpositive gain is −64.
pub fn gain_to_decibels(gain: f32) -> f32 {
    if gain.is_finite() && gain > 0.0 {
        (20.0 * gain.min(1.0).log10()).clamp(MINIMUM_GAIN_DB, MAXIMUM_GAIN_DB)
    } else {
        MINIMUM_GAIN_DB
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn finite3(v: [f32; 3]) -> [f32; 3] {
    [finite_or_zero(v[0]), finite_or_zero(v[1]), finite_or_zero(v[2])]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// `a / |a|`, or `None` for a (near) zero or non-finite vector.
fn normalized(a: [f32; 3]) -> Option<[f32; 3]> {
    let squared = dot(a, a);
    if !squared.is_finite() || squared < DIRECTION_EPSILON_SQUARED {
        return None;
    }
    let inverse = 1.0 / squared.sqrt();
    Some([a[0] * inverse, a[1] * inverse, a[2] * inverse])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::looping_sound_definitions::{LoopDetail, LoopFlags, LoopTrack};
    use crate::sound::sound_definitions::SoundScale;
    use std::sync::Arc;

    fn close(a: f32, b: f32, tolerance: f32) -> bool {
        (a - b).abs() <= tolerance
    }

    fn sound(game: GameId, min: Option<f32>, max: Option<f32>) -> SoundDefinition {
        let mut s = SoundDefinition::empty("test", game);
        s.playback.minimum_distance = min;
        s.playback.maximum_distance = max;
        s
    }

    fn bounds(min: f32, max: f32) -> DistanceBounds {
        DistanceBounds { minimum: min, maximum: max, minimum_source: "sound", maximum_source: "sound" }
    }

    #[test]
    fn ce_bounds_fall_back_independently_and_zero_survives() {
        let class = SoundClass::unlimited(0, "c", 1.4, 8.0);
        let b = sound_distance_bounds(GameId::HaloCe, &sound(GameId::HaloCe, None, Some(20.0)), Some(&class), None);
        assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (1.4, 20.0, "class", "sound"));
        let zero = SoundClass::unlimited(31, "z", 0.0, 0.0);
        let b = sound_distance_bounds(GameId::HaloCe, &sound(GameId::HaloCe, None, None), Some(&zero), None);
        assert_eq!((b.minimum, b.maximum, b.minimum_source), (0.0, 0.0, "class"));
    }

    #[test]
    fn ce_stereo_reaches_zero_at_the_upper_bound_even_if_the_bounds_coincide() {
        let game = GameId::HaloCe;
        for minimum in [5.0, 10.0] {
            let mut definition = sound(game, Some(minimum), Some(5.0));
            definition.encoding = Some(1);
            for (distance, expected) in [(4.0, 1.0), (5.0, 0.0), (6.0, 0.0)] {
                let listener = ListenerState { position: [distance, 0.0, 0.0], ..ListenerState::default() };
                let (voice, audible) = spatialize(game, &definition, None, &Emitter::default(), &listener, &SpatialInputs::default());
                assert_eq!(voice.gain, expected);
                assert_eq!(audible, distance <= 5.0);
                assert!(!voice.spatialized);
            }
        }
    }

    #[test]
    fn h2_and_h3_flags_select_the_class() {
        let class = SoundClass::unlimited(0, "c", 1.0, 8.0);
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            let mut s = sound(game, Some(3.0), Some(30.0));
            s.flags.use_class_minimum_distance = true;
            let b = sound_distance_bounds(game, &s, Some(&class), None);
            assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (1.0, 30.0, "class", "sound"));
        }
        // Reach does not read those selections.
        let mut s = sound(GameId::HaloReach, Some(3.0), Some(30.0));
        s.flags.use_class_minimum_distance = true;
        let b = sound_distance_bounds(GameId::HaloReach, &s, Some(&class), None);
        assert_eq!(b.minimum_source, "sound");
    }

    #[test]
    fn reach_falls_back_and_clamps_min_to_max() {
        let class = SoundClass::unlimited(0, "c", 10.0, 50.0);
        let b = sound_distance_bounds(GameId::HaloReach, &sound(GameId::HaloReach, None, Some(4.0)), Some(&class), None);
        assert_eq!((b.minimum, b.maximum, b.minimum_source), (4.0, 4.0, "class"));
    }

    #[test]
    fn override_wins_with_a_one_sided_minimum() {
        let b = sound_distance_bounds(GameId::Halo3, &sound(GameId::Halo3, Some(1.0), Some(10.0)), None, Some((0.0, 25.0)));
        assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (1.0, 25.0, "sound", "override"));
        let b = sound_distance_bounds(GameId::HaloReach, &sound(GameId::HaloReach, Some(1.0), Some(10.0)), None, Some((3.0, 8.0)));
        assert_eq!((b.minimum, b.maximum, b.minimum_source), (3.0, 8.0, "override"));
    }

    #[test]
    fn h3_curve_matches_the_native_points() {
        let b = bounds(1.0, 10.0);
        assert!(close(distance_gain(GameId::Halo3, 2.0, &b), 4.0 / 9.0, 1e-6));
        assert!(close(distance_gain(GameId::Halo3, 5.0, &b), 1.0 / 9.0, 1e-6));
        assert_eq!(distance_gain(GameId::Halo3, 10.0, &b), 0.0);
        assert_eq!(distance_gain(GameId::Halo3, 0.5, &b), 1.0);
        assert_eq!(distance_gain(GameId::Halo3Odst, 40.0, &b), 0.0);
    }

    #[test]
    fn h2_and_reach_match_their_traces() {
        // h2-cue-distance.md: class bounds 1 / 8.
        let b = bounds(1.0, 8.0);
        assert!(close(distance_gain(GameId::Halo2, 2.0, &b), 3.0 / 7.0, 1e-6));
        assert!(close(distance_gain(GameId::Halo2, 5.0, &b), 0.085714, 1e-5));
        assert_eq!(distance_gain(GameId::Halo2, 8.0, &b), 0.0);
        // reach-moving-loop.md: 3 / 8, 0.6 at four units, 0 at eight.
        let b = bounds(3.0, 8.0);
        assert!(close(distance_gain(GameId::HaloReach, 4.0, &b), 0.6, 1e-6));
        assert_eq!(distance_gain(GameId::HaloReach, 8.0, &b), 0.0);
        assert_eq!(distance_gain(GameId::HaloReach, 2.0, &b), 1.0);
        // An empty envelope is unity.
        assert_eq!(distance_gain(GameId::HaloReach, 100.0, &bounds(0.0, 0.0)), 1.0);
    }

    #[test]
    fn gain_is_monotonic_and_unity_inside_the_minimum() {
        let b = bounds(2.0, 30.0);
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            assert_eq!(distance_gain(game, 0.0, &b), 1.0, "{game:?}");
            assert_eq!(distance_gain(game, 2.0, &b), 1.0, "{game:?}");
            let mut previous = 1.0;
            for step in 0..=80 {
                let g = distance_gain(game, step as f32 * 0.5, &b);
                assert!(g <= previous + 1e-6 && g.is_finite(), "{game:?} at {step}");
                previous = g;
            }
        }
        // CE: DirectSound holds min/max past the maximum.
        assert!(close(distance_gain(GameId::HaloCe, 100.0, &b), 2.0 / 30.0, 1e-6));
        assert!(close(distance_gain(GameId::HaloCe, 4.0, &b), 0.5, 1e-6));
    }

    #[test]
    fn ce_distance_follows_directsound() {
        // dsound.dll 0x180018120: min / ((min(d, max) − min)·r + min).
        let b = bounds(2.0, 30.0);
        for (d, expected) in [(0.0, 1.0), (2.0, 1.0), (3.0, 2.0 / 3.0), (8.0, 0.25), (30.0, 2.0 / 30.0), (1.0e6, 2.0 / 30.0)] {
            assert!(close(distance_gain(GameId::HaloCe, d, &b), expected, 1e-7), "{d}");
        }
        assert!(close(dsound_distance_attenuation(2.0, 30.0, 0.5, 10.0), 2.0 / 6.0, 1e-7));
        assert_eq!(dsound_distance_attenuation(2.0, 30.0, 0.0, 10.0), 1.0);
        assert_eq!(dsound_distance_attenuation(5.0, 3.0, 1.0, 10.0), 1.0, "min past max");
        // Non-positive bounds are refused: the fresh buffer's 1 and 1e9.
        assert!(close(distance_gain(GameId::HaloCe, 4.0, &bounds(0.0, 30.0)), 0.25, 1e-7));
        assert!(close(distance_gain(GameId::HaloCe, 1000.0, &bounds(2.0, 0.0)), 0.002, 1e-7));
        assert!(close(distance_gain(GameId::HaloCe, 8.0, &bounds(0.0, 0.0)), 0.125, 1e-7));
    }

    #[test]
    fn ce_volume_and_amplitude_follow_the_directsound_tables() {
        // 0x1800184A8: −500 + trunc(2000·log10 g).
        assert_eq!(dsound_3d_volume_mb(1.0), -500);
        assert_eq!(dsound_3d_volume_mb(0.5), -1102);
        assert_eq!(dsound_3d_volume_mb(0.0), -10_000);
        // 0x180074A78: tenths of a dB, floor(65536·10^(dB/20)) / 65536.
        assert_eq!(dsound_amplitude(0), 65_535.0 / 65_536.0);
        assert_eq!(dsound_amplitude(-500), 37_280.0 / 65_536.0);
        assert_eq!(dsound_amplitude(-301), 46_933.0 / 65_536.0);
        // (mB + 5) / 10 truncates: −9645 is still −96.4 dB → 0, −9640
        // reads −96.3 dB → 1/65536.
        assert_eq!(dsound_amplitude(-9_645), 0.0);
        assert_eq!(dsound_amplitude(-9_640), 1.0 / 65_536.0);
        assert_eq!(dsound_amplitude(-10_000), 0.0);
        assert_eq!(dsound_amplitude(-9_630), 1.0 / 65_536.0);
    }

    #[test]
    fn ce_doppler_follows_directsound() {
        // dsound.dll 0x180017DE0 / 0x180078E78: c = 359660 mm/s, the
        // relative radial speed · 3.048 · 1000, clamped to ±179830.
        let listener = ListenerState::default();
        let at = |position: [f32; 3], velocity: [f32; 3]| Emitter { position, velocity, ..Emitter::default() };
        let approaching = doppler_cents(GameId::HaloCe, &listener, &at([4.0, 0.0, 0.0], [-8.0, 0.0, 0.0]), None);
        assert!(close(approaching, 121.541, 0.01), "{approaching}");
        // Only the relative velocity counts: the listener chasing a parked
        // source is the same shift.
        let chasing = ListenerState { velocity: [8.0, 0.0, 0.0], ..ListenerState::default() };
        assert!(close(doppler_cents(GameId::HaloCe, &chasing, &at([4.0, 0.0, 0.0], [0.0; 3]), None), approaching, 1e-3));
        // Clamped at half the speed of sound: ×2 and ×2/3.
        assert!(close(doppler_cents(GameId::HaloCe, &listener, &at([4.0, 0.0, 0.0], [-100.0, 0.0, 0.0]), None), 1200.0, 1e-3));
        assert!(close(doppler_cents(GameId::HaloCe, &listener, &at([4.0, 0.0, 0.0], [100.0, 0.0, 0.0]), None), -701.955, 1e-2));
        // Tangential, coincident, still, and a zero factor: none.
        assert_eq!(doppler_cents(GameId::HaloCe, &listener, &at([4.0, 0.0, 0.0], [0.0, 8.0, 0.0]), None), 0.0);
        assert_eq!(doppler_cents(GameId::HaloCe, &listener, &at([0.0; 3], [8.0, 0.0, 0.0]), None), 0.0);
        assert_eq!(dsound_doppler_ratio([0.0; 3], [0.0; 3], [4.0, 0.0, 0.0], [0.0; 3], 3.048, 1.0), 1.0);
        assert_eq!(dsound_doppler_ratio([0.0; 3], [0.0; 3], [4.0, 0.0, 0.0], [-8.0, 0.0, 0.0], 3.048, 0.0), 1.0);
    }

    #[test]
    fn ce_pans_between_the_two_nearest_speakers() {
        // dsound.dll 0x180018290 / 0x1800186B8; listener space x forward,
        // y left. Stereo: left −90°, right +90°.
        assert_eq!(dsound_pan_millibels([10.0, 0.0, 0.0], 0x3), vec![-301, -301], "front");
        assert_eq!(dsound_pan_millibels([-10.0, 0.0, 0.0], 0x3), vec![-301, -301], "behind");
        assert_eq!(dsound_pan_millibels([0.0, -10.0, 0.0], 0x3), vec![-10_000, 0], "right");
        assert_eq!(dsound_pan_millibels([0.0, 10.0, 0.0], 0x3), vec![0, -10_000], "left");
        // 45° right: tan(π/8) split, power 0.2929 / 0.7071.
        assert_eq!(dsound_pan_millibels([10.0, -10.0, 0.0], 0x3), vec![-533, -150]);
        // Elevation is ignored; overhead is everywhere at 1/n.
        assert_eq!(dsound_pan_millibels([10.0, 0.0, 50.0], 0x3), vec![-301, -301]);
        assert_eq!(dsound_pan_millibels([0.0, 0.0, 3.0], 0x3F), vec![-778; 6]);
        // Near field: r = 1 puts 0.7 forward and 0.3 behind — still even.
        assert_eq!(dsound_pan_millibels([1.0, 0.0, 0.0], 0x3), vec![-301, -301]);
        // Near field off-axis: 1 unit right gives 0.7 right, 0.3 left.
        assert_eq!(dsound_pan_millibels([0.0, -1.0, 0.0], 0x3), vec![-522, -154]);
        // 5.1: front is the center alone; behind splits the back pair; the
        // LFE gets nothing.
        assert_eq!(dsound_pan_millibels([10.0, 0.0, 0.0], 0x3F), vec![-10_000, -10_000, 0, -10_000, -10_000, -10_000]);
        assert_eq!(dsound_pan_millibels([-10.0, 0.0, 0.0], 0x3F), vec![-10_000, -10_000, -10_000, -10_000, -301, -301]);
        // Mono and unknown layouts.
        assert_eq!(dsound_pan_millibels([0.0, -10.0, 0.0], 0x4), vec![0]);
        assert!(dsound_pan_millibels([0.0, -10.0, 0.0], 0x7).is_empty());
        assert_eq!(dsound_pan_gains([0.0, -10.0, 0.0], 0x3), vec![0.0, 65_535.0 / 65_536.0]);
        assert_eq!(dsound_channel_mask(6), 0x3F);
    }

    #[test]
    fn doppler_matches_reach_and_approach_is_positive() {
        let listener = ListenerState::default();
        let at = |position: [f32; 3], velocity: [f32; 3]| Emitter { position, velocity, ..Emitter::default() };
        // Listener approaching at 8 wu/s, 4 units away.
        let moving = ListenerState { velocity: [8.0, 0.0, 0.0], ..ListenerState::default() };
        let cents = doppler_cents(GameId::HaloReach, &moving, &at([4.0, 0.0, 0.0], [0.0; 3]), None);
        assert!(close(cents, 119.910, 0.01), "{cents}");
        // Source approaching a fixed camera.
        let cents = doppler_cents(GameId::HaloReach, &listener, &at([4.0, 0.0, 0.0], [-8.0, 0.0, 0.0]), None);
        assert!(close(cents, 128.837, 0.01), "{cents}");
        // Receding is negative; tangential and coincident are zero.
        assert!(doppler_cents(GameId::Halo3, &listener, &at([4.0, 0.0, 0.0], [8.0, 0.0, 0.0]), None) < 0.0);
        assert_eq!(doppler_cents(GameId::Halo3, &listener, &at([4.0, 0.0, 0.0], [0.0, 8.0, 0.0]), None), 0.0);
        assert_eq!(doppler_cents(GameId::Halo3, &listener, &at([0.0; 3], [8.0, 0.0, 0.0]), None), 0.0);
        // A zero class factor removes it.
        let mut class = SoundClass::unlimited(0, "hot_metal", 0.9, 5.0);
        class.doppler_factor = 0.0;
        assert_eq!(doppler_cents(GameId::HaloReach, &listener, &at([4.0, 0.0, 0.0], [-8.0, 0.0, 0.0]), Some(&class)), 0.0);
    }

    /// h2amp-motion-impulses.md: listener scale 2 halves H2AMP's ray
    /// distance and leaves the direction alone; the classic titles ignore it.
    #[test]
    fn listener_scale_divides_the_wwise_ray_distance() {
        let emitter = Emitter { position: [0.0, 8.0, 0.0], ..Emitter::default() };
        let inputs = SpatialInputs::default();
        let one = ListenerState::default();
        let two = ListenerState { scale: 2.0, ..ListenerState::default() };
        let (a, _) = spatialize(GameId::Halo2Amp, &sound(GameId::Halo2Amp, None, None), None, &emitter, &one, &inputs);
        let (b, _) = spatialize(GameId::Halo2Amp, &sound(GameId::Halo2Amp, None, None), None, &emitter, &two, &inputs);
        assert!(close(a.distance, 8.0, 1e-5) && close(b.distance, 4.0, 1e-5), "{} {}", a.distance, b.distance);
        assert_eq!(a.direction, b.direction);
        let (c, _) = spatialize(GameId::Halo3, &sound(GameId::Halo3, Some(1.0), Some(50.0)), None, &emitter, &two, &inputs);
        assert!(close(c.distance, 8.0, 1e-5));
        assert_eq!(crate::sound::sound_commands::listener_ray_distance(8.0, 0.0), 8.0);
        assert_eq!(crate::sound::sound_commands::listener_ray_distance(8.0, f32::NAN), 8.0);
    }

    #[test]
    fn direction_maps_to_listener_space() {
        let listener = ListenerState::default();
        let (d, r) = listener_direction(&listener, [0.0, 3.0, 0.0]);
        assert_eq!(r, 3.0);
        assert!(close(d[0], 0.0, 1e-6) && close(d[1], 1.0, 1e-6) && close(d[2], 0.0, 1e-6));
        let (d, _) = listener_direction(&listener, [0.0, 0.0, 2.0]);
        assert!(close(d[2], 1.0, 1e-6));
        // Facing +y: a source on +y is ahead, one on +x is to the right.
        let turned = ListenerState { forward: [0.0, 1.0, 0.0], ..ListenerState::default() };
        let (d, _) = listener_direction(&turned, [0.0, 5.0, 0.0]);
        assert!(close(d[0], 1.0, 1e-6));
        let (d, _) = listener_direction(&turned, [5.0, 0.0, 0.0]);
        assert!(close(d[1], -1.0, 1e-6));
        // Degenerate inputs stay finite.
        let broken = ListenerState { forward: [0.0; 3], up: [0.0; 3], ..ListenerState::default() };
        let (d, r) = listener_direction(&broken, [0.0; 3]);
        assert_eq!((d, r), ([1.0, 0.0, 0.0], 0.0));
        let parallel = ListenerState { forward: [0.0, 0.0, 1.0], up: [0.0, 0.0, 1.0], ..ListenerState::default() };
        let (d, _) = listener_direction(&parallel, [1.0, 2.0, 3.0]);
        assert!(d.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn scale_modifiers_interpolate_amplitude_and_cents() {
        let mut s = SoundDefinition::empty("t", GameId::Halo3);
        assert_eq!(scale_modifiers(&s, 0.5), (0.0, 0.0));
        s.scale.present = true;
        s.scale.gain_modifier_db = (-6.020_6, 0.0);
        s.scale.pitch_modifier_cents = (-100, 300);
        let (gain, pitch) = scale_modifiers(&s, 0.5);
        assert!(close(gain, 20.0 * 0.75_f32.log10(), 1e-3), "{gain}");
        assert!(close(pitch, 100.0, 1e-6));
        let (gain, pitch) = scale_modifiers(&s, 2.0);
        assert!(close(gain, 0.0, 1e-6) && close(pitch, 300.0, 1e-6));
    }

    #[test]
    fn impulse_travel_gates_per_title() {
        assert_eq!(impulse_travel_ms(GameId::Halo3, 10.0), 0.0); // 89 ms
        assert_eq!(impulse_travel_ms(GameId::Halo3, 20.0), 179.0);
        assert_eq!(impulse_travel_ms(GameId::HaloCe, 20.0), 0.0); // 179 ≤ 250
        assert_eq!(impulse_travel_ms(GameId::HaloCe, 30.0), 268.0);
        assert_eq!(impulse_travel_ms(GameId::HaloReach, f32::NAN), 0.0);
    }

    #[test]
    fn loop_aggregate_uses_the_track_roles() {
        let sounds: Vec<(&str, f32, f32)> = vec![("in", 1.0, 50.0), ("loop", 4.0, 20.0), ("alt", 2.0, 10.0), ("detail", 0.5, 5.0), ("trans", 0.1, 99.0)];
        let lookup = |path: &str| -> Option<Arc<SoundDefinition>> {
            sounds.iter().find(|(p, _, _)| *p == path).map(|(p, min, max)| {
                let mut s = SoundDefinition::empty(p, GameId::HaloReach);
                s.playback.minimum_distance = Some(*min);
                s.playback.maximum_distance = Some(*max);
                Arc::new(s)
            })
        };
        let no_class = |_: Option<u16>| -> Option<SoundClass> { None };
        let track = LoopTrack {
            r#in: Some("in".into()),
            r#loop: Some("loop".into()),
            alt_loop: Some("alt".into()),
            alt_trans_in: Some("trans".into()),
            ..LoopTrack::default()
        };
        let looping = LoopingSoundDefinition {
            path: "l".into(),
            game: GameId::HaloReach,
            flags: LoopFlags::default(),
            music_time_s: 0.0,
            distance_bounds: (0.0, 0.0),
            sound_class: None,
            tracks: vec![track],
            details: vec![LoopDetail { sound: Some("detail".into()), ..LoopDetail::default() }],
            remastered: None,
            wwise: false,
            maximum_radius: None,
            notes: Vec::new(),
        };
        let b = loop_distance_bounds(GameId::HaloReach, &looping, &lookup, &no_class).expect("bounds");
        assert_eq!((b.minimum, b.maximum, b.minimum_source), (0.5, 50.0, "loop"));

        let empty = LoopingSoundDefinition { tracks: Vec::new(), details: Vec::new(), ..looping };
        assert!(loop_distance_bounds(GameId::HaloReach, &empty, &lookup, &no_class).is_none());
    }

    #[test]
    fn halo3_class_gain_bounds_follow_the_scale() {
        let s = sound(GameId::Halo3, Some(1.0), Some(10.0));
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.gain_lower_db = -30.0;
        class.gain_db = -12.0;
        let listener = ListenerState::default();
        let emitter = Emitter { position: [11.0, 0.0, 0.0], ..Emitter::default() };
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let at = |scale: f32| SpatialInputs { first_person: true, scale: Some(scale), ..SpatialInputs::default() };
            let (quiet, _) = spatialize(game, &s, Some(&class), &emitter, &listener, &at(0.0));
            assert!(close(quiet.gain, decibels_to_gain(-30.0), 1e-5), "scale 0 takes the class's lower bound: {}", quiet.gain);
            let (loud, _) = spatialize(game, &s, Some(&class), &emitter, &listener, &at(1.0));
            assert!(close(loud.gain, decibels_to_gain(-12.0), 1e-5), "scale 1 takes its upper bound: {}", loud.gain);
            let (half, _) = spatialize(game, &s, Some(&class), &emitter, &listener, &at(0.5));
            let expected = 0.5 * (decibels_to_gain(-30.0) + decibels_to_gain(-12.0));
            assert!(close(half.gain, expected, 1e-5), "intensity interpolation: {}", half.gain);
        }
        // The sound's own bounds add to the class's at each end.
        let mut scaled = s;
        scaled.scale.present = true;
        scaled.scale.gain_modifier_db = (-6.0, 0.0);
        assert!(close(scaled_class_gain_db(&scaled, &class, 0.0), -36.0, 1e-3));
        assert!(close(scaled_class_gain_db(&scaled, &class, 1.0), -12.0, 1e-3));
    }

    #[test]
    fn spatialize_combines_terms_and_never_nans() {
        let mut s = sound(GameId::Halo3, Some(1.0), Some(10.0));
        s.playback.positional_gain_db = 0.0;
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.gain_db = -6.020_6;
        class.room_gain_db = -6.020_6;
        let listener = ListenerState::default();
        let emitter = Emitter { position: [2.0, 0.0, 0.0], ..Emitter::default() };
        let inputs = SpatialInputs { wet: 1.0, ..SpatialInputs::default() };
        let (v, audible) = spatialize(GameId::Halo3, &s, Some(&class), &emitter, &listener, &inputs);
        assert!(audible && v.spatialized);
        assert!(close(v.gain, 4.0 / 9.0 * 0.5, 1e-4), "{}", v.gain);
        assert!(close(v.wet, 0.5, 1e-4));

        let far = Emitter { position: [11.0, 0.0, 0.0], ..Emitter::default() };
        let (v, audible) = spatialize(GameId::Halo3, &s, Some(&class), &far, &listener, &inputs);
        assert!(!audible && v.gain == 0.0);

        let first_person = SpatialInputs { first_person: true, ..SpatialInputs::default() };
        let (v, audible) = spatialize(GameId::Halo3, &s, None, &far, &listener, &first_person);
        assert!(audible && !v.spatialized && v.gain == 1.0 && v.pitch_cents == 0.0);

        let coincident = Emitter { forward: [0.0; 3], ..Emitter::default() };
        s.playback.has_cone = true;
        s.playback.outer_cone_angle = 1.0;
        s.playback.outer_cone_gain_db = -12.0;
        let (v, _) = spatialize(GameId::Halo3, &s, None, &coincident, &listener, &SpatialInputs::default());
        assert!(v.gain.is_finite() && v.direction.iter().all(|c| c.is_finite()) && v.pitch_cents.is_finite());
    }

    #[test]
    fn cone_attenuates_behind_the_source() {
        let playback = crate::sound::sound_definitions::SoundPlayback {
            has_cone: true,
            inner_cone_angle: 0.5,
            outer_cone_angle: 1.5,
            outer_cone_gain_db: -6.020_6,
            ..Default::default()
        };
        // Source at origin facing +x; listener in front then behind.
        let emitter = Emitter::default();
        assert_eq!(cone_gain(GameId::Halo3, &playback, &emitter, [5.0, 0.0, 0.0]), 1.0);
        assert!(close(cone_gain(GameId::Halo3, &playback, &emitter, [-5.0, 0.0, 0.0]), 0.5, 1e-4));
        // CE: 1.5 rad is an 85° width, 42.5° half: 90° off-axis is outside,
        // −602 mB read by DirectSound as 2^(−602/600).
        assert!(close(cone_gain(GameId::HaloCe, &playback, &emitter, [0.0, 5.0, 0.0]), 0.498_846, 1e-5));
    }

    #[test]
    fn h3_mirrors_below_the_attack_distance() {
        // spatial.md: below attack, S(M−a, M−s, M−d), all three mirrored.
        let b = bounds(4.0, 20.0);
        let envelope = DistanceEnvelope { dont_play: 1.0, attack: 3.0, ..DistanceEnvelope::default() };
        assert_eq!(distance_gain_with(GameId::Halo3, 1.0, &b, &envelope, false), 0.0, "silent at the don't-play distance");
        let mid = distance_gain_with(GameId::Halo3, 2.0, &b, &envelope, false);
        assert!(close(mid, simple_distance_attenuation(17.0, 19.0, 18.0), 1e-6), "{mid}");
        assert_eq!(distance_gain_with(GameId::Halo3, 3.0, &b, &envelope, false), 1.0, "full at attack");
        // No attack: the simple curve.
        assert_eq!(distance_gain_with(GameId::Halo3, 2.0, &b, &DistanceEnvelope::default(), false), 1.0);
    }

    #[test]
    fn reach_builds_every_point_and_inverts() {
        let b = bounds(2.0, 10.0);
        let envelope = DistanceEnvelope { dont_play: 0.5, attack: 1.0, sustain_begin: 4.0, sustain_end: 6.0, sustain_db: -6.020_6, ..DistanceEnvelope::default() };
        let points = envelope_points(&b, &envelope, false);
        assert_eq!(points.len(), 6);
        assert!(close(distance_gain_with(GameId::HaloReach, 5.0, &b, &envelope, false), 0.5, 1e-3), "held at the sustain level");
        assert_eq!(distance_gain_with(GameId::HaloReach, 0.25, &b, &envelope, false), 0.0, "below don't play");
        assert_eq!(distance_gain_with(GameId::HaloReach, 0.25, &b, &envelope, true), 1.0, "the inversion complements the points");
        // Points at zero are dropped.
        assert_eq!(envelope_points(&b, &DistanceEnvelope::default(), false), vec![(2.0, 1.0), (10.0, 0.0)]);
    }

    #[test]
    fn reach_takes_a_lone_minimum_override() {
        let b = sound_distance_bounds(GameId::HaloReach, &sound(GameId::HaloReach, Some(1.0), Some(10.0)), None, Some((3.0, 0.0)));
        assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (3.0, 10.0, "override", "sound"));
        // Halo 3 too (Ares `game_sound.cpp:3094–3151`); Halo 2 needs a
        // positive maximum for the override to apply.
        let b = sound_distance_bounds(GameId::Halo3, &sound(GameId::Halo3, Some(1.0), Some(10.0)), None, Some((3.0, 0.0)));
        assert_eq!(b.minimum_source, "override");
        let b = sound_distance_bounds(GameId::Halo2, &sound(GameId::Halo2, Some(1.0), Some(10.0)), None, Some((3.0, 0.0)));
        assert_eq!(b.minimum_source, "sound");
    }

    #[test]
    fn placement_overrides_cone_and_reach_distance_fields_independently() {
        let mut s = sound(GameId::HaloReach, Some(1.0), Some(10.0));
        s.playback.envelope.sustain_begin = 3.0;
        // Only the cone and the sustain end override; the rest stays.
        let over = PlacementOverride {
            inner_cone_angle: 0.2,
            outer_cone_angle: 0.8,
            outer_cone_gain_db: -12.0,
            envelope: DistanceEnvelope { sustain_end: 6.0, sustain_db: -3.0, ..DistanceEnvelope::default() },
            ..PlacementOverride::default()
        };
        assert!(!over.is_empty());
        assert_eq!(over.distance_bounds(), None);
        let p = over.apply(GameId::HaloReach, &s.playback);
        assert!(p.has_cone, "a cone override turns the cone on");
        assert_eq!((p.inner_cone_angle, p.outer_cone_angle, p.outer_cone_gain_db), (0.2, 0.8, -12.0));
        assert_eq!((p.envelope.sustain_begin, p.envelope.sustain_end, p.envelope.sustain_db), (3.0, 6.0, -3.0));
        // Halo 3 takes the cone but has no per-field distance parameters.
        let h3 = over.apply(GameId::Halo3, &s.playback);
        assert_eq!(h3.envelope, s.playback.envelope);
        assert_eq!(h3.outer_cone_angle, 0.8);
        // A 0 dB (or positive) outer gain does not override.
        let loud = PlacementOverride { outer_cone_gain_db: 3.0, ..PlacementOverride::default() };
        assert!(loud.is_empty());
        let mut coned = s.playback;
        coned.outer_cone_gain_db = -6.0;
        assert_eq!(loud.apply(GameId::HaloReach, &coned).outer_cone_gain_db, -6.0);
        // Spatialize uses the override's cone: behind the source it is quieter.
        let listener = ListenerState { position: [-5.0, 0.0, 0.0], ..ListenerState::default() };
        let with = SpatialInputs { placement: Some(over), ..SpatialInputs::default() };
        let (a, _) = spatialize(GameId::Halo3, &sound(GameId::Halo3, Some(1.0), Some(100.0)), None, &Emitter::default(), &listener, &SpatialInputs::default());
        let (b, _) = spatialize(GameId::Halo3, &sound(GameId::Halo3, Some(1.0), Some(100.0)), None, &Emitter::default(), &listener, &with);
        assert!(close(b.gain, a.gain * decibels_to_gain(-12.0), 1e-5), "{} {}", a.gain, b.gain);
    }

    #[test]
    fn placement_distance_follows_the_title_rule() {
        let base = Some((2.0, 30.0));
        assert_eq!(placement_distance(GameId::Halo3, base, Some((5.0, 0.0))), Some(((5.0, 30.0), true)));
        assert_eq!(placement_distance(GameId::Halo2, base, Some((5.0, 0.0))), Some(((2.0, 30.0), false)));
        assert_eq!(placement_distance(GameId::HaloReach, base, Some((50.0, 0.0))), Some(((30.0, 30.0), true)));
        assert_eq!(placement_distance(GameId::Halo3, None, Some((5.0, 0.0))), None);
        assert_eq!(placement_distance(GameId::Halo2, None, Some((1.0, 8.0))), Some(((1.0, 8.0), true)));
    }

    #[test]
    fn ce_cone_interpolates_in_the_cosine_with_real_half_widths() {
        // dsound.dll 0x180017C40. 0.5 rad → 28°, half 14°; 1.5 rad → 85°,
        // half 42.5° (a real halving); −20 dB → −2000 mB.
        let playback = crate::sound::sound_definitions::SoundPlayback { has_cone: true, inner_cone_angle: 0.5, outer_cone_angle: 1.5, outer_cone_gain_db: -20.0, ..Default::default() };
        let emitter = Emitter::default();
        let at = |degrees: f32| [degrees.to_radians().cos() * 5.0, degrees.to_radians().sin() * 5.0, 0.0];
        assert_eq!(cone_gain(GameId::HaloCe, &playback, &emitter, at(10.0)), 1.0);
        // t = (cos 14° − cos θ) / (cos 14° − cos 42.5°), level 2^(t·−2000/600).
        for (degrees, expected) in [(20.0, 0.738_271), (28.0, 0.420_589), (42.0, 0.105_156)] {
            let g = cone_gain(GameId::HaloCe, &playback, &emitter, at(degrees));
            assert!(close(g, expected, 1e-5), "{degrees}°: {g}");
        }
        // Outside the outer half-angle: 2^(−2000/600), not 10^(−1).
        for degrees in [42.6, 60.0, 180.0] {
            assert!(close(cone_gain(GameId::HaloCe, &playback, &emitter, at(degrees)), 0.099_212_55, 1e-6));
        }
        // The gen3 reading interpolates amplitude instead.
        let h3 = cone_gain(GameId::Halo3, &playback, &emitter, at((0.5_f32.to_degrees() + 1.5_f32.to_degrees()) * 0.5));
        assert!(close(h3, 1.0 + (decibels_to_gain(-20.0) - 1.0) * 0.5, 1e-3), "{h3}");
    }

    #[test]
    fn ce_cone_keeps_odd_degrees_and_refuses_what_directsound_refuses() {
        // 37.5° → 37 (half 18.5°); 89.5° → 89 (half 44.5°): no integer
        // halving, no equal-halves bump.
        let rad = |deg: f32| (deg + 0.5).to_radians();
        let playback = crate::sound::sound_definitions::SoundPlayback { has_cone: true, inner_cone_angle: rad(37.0), outer_cone_angle: rad(89.0), outer_cone_gain_db: -20.0, ..Default::default() };
        let emitter = Emitter::default();
        let at = |degrees: f32| [degrees.to_radians().cos() * 5.0, degrees.to_radians().sin() * 5.0, 0.0];
        assert_eq!(cone_gain(GameId::HaloCe, &playback, &emitter, at(18.4)), 1.0, "inside 18.5°");
        assert!(close(cone_gain(GameId::HaloCe, &playback, &emitter, at(19.0)), 0.972_806, 1e-5));
        assert!(close(cone_gain(GameId::HaloCe, &playback, &emitter, at(30.0)), 0.445_350, 1e-5));
        assert!(close(cone_gain(GameId::HaloCe, &playback, &emitter, at(44.0)), 0.105_332, 1e-5));
        assert!(close(cone_gain(GameId::HaloCe, &playback, &emitter, at(44.6)), 0.099_212_55, 1e-6));
        // Outside narrower than inside: refused, the fresh 360/360 stays.
        let inverted = crate::sound::sound_definitions::SoundPlayback { inner_cone_angle: rad(89.0), outer_cone_angle: rad(37.0), ..playback };
        assert_eq!(cone_gain(GameId::HaloCe, &inverted, &emitter, at(180.0)), 1.0);
        // An inside width of 360 is no cone.
        assert_eq!(dsound_cone_attenuation(360, 360, -2000, -1.0), 1.0);
        assert_eq!(dsound_cone_attenuation(10, 400, -2000, -1.0), 1.0, "over 360 refused");
        // At the source: no direction, no cone.
        assert_eq!(cone_gain(GameId::HaloCe, &playback, &emitter, [0.0; 3]), 1.0);
    }

    #[test]
    fn h2_and_odst_invert_the_cone_distance_product() {
        // Behind a −20 dB cone, halfway through the distance curve.
        let b = bounds(1.0, 9.0);
        for game in [GameId::Halo2, GameId::Halo3Odst] {
            let plain = distance_gain_with(game, 5.0, &b, &DistanceEnvelope::default(), false);
            let flagged = distance_gain_with(game, 5.0, &b, &DistanceEnvelope::default(), true);
            assert_eq!(plain, flagged, "{game:?}: the distance curve alone is never inverted");
        }
        let mut s = sound(GameId::Halo3Odst, Some(1.0), Some(9.0));
        s.playback.positional_gain_db = 0.0;
        s.playback.has_cone = true;
        s.playback.inner_cone_angle = 0.2;
        s.playback.outer_cone_angle = 0.4;
        s.playback.outer_cone_gain_db = -20.0;
        let listener = ListenerState::default();
        // The emitter faces away from the listener at 5 units.
        let emitter = Emitter { position: [5.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], ..Emitter::default() };
        for game in [GameId::Halo2, GameId::Halo3Odst] {
            s.game = game;
            let plain_inputs = SpatialInputs::default();
            let (plain, _) = spatialize(game, &s, None, &emitter, &listener, &plain_inputs);
            let (inverted, _) = spatialize(game, &s, None, &emitter, &listener, &SpatialInputs { invert_rolloff: true, ..plain_inputs });
            let product = plain.gain;
            assert!(product > 0.0 && product < 0.5, "{game:?}: cone and distance both reduce it ({product})");
            assert!(close(inverted.gain, 1.0 - product, 1e-4), "{game:?}: 1 − cone·distance, got {} for {product}", inverted.gain);
        }
    }

    #[test]
    fn global_gains_add_to_the_class_sends_in_decibels() {
        let mut class = SoundClass::unlimited(0, "c", 0.0, 0.0);
        class.room_gain_db = -6.0;
        class.direct_gain_db = -3.0;
        let s = SoundDefinition::empty("t", GameId::Halo3);
        let listener = ListenerState::default();
        let first_person = SpatialInputs { wet: 1.0, first_person: true, ..SpatialInputs::default() };
        let (base, _) = spatialize(GameId::Halo3, &s, Some(&class), &Emitter::default(), &listener, &first_person);
        assert!(close(base.wet, decibels_to_gain(-6.0), 1e-5));
        assert!(close(base.gain, decibels_to_gain(-3.0), 1e-5));
        // Script globals at half: −6.02 dB each, added.
        let halved = SpatialInputs { global_gains: Some((0.5, 0.5)), ..first_person };
        let (v, _) = spatialize(GameId::Halo3, &s, Some(&class), &Emitter::default(), &listener, &halved);
        assert!(close(v.wet, decibels_to_gain(-6.0) * 0.5, 1e-4), "{}", v.wet);
        assert!(close(v.gain, decibels_to_gain(-3.0) * 0.5, 1e-4), "{}", v.gain);
        // A zero global is −64 dB, not silence.
        let zero = SpatialInputs { global_gains: Some((0.0, 1.0)), ..first_person };
        let (v, _) = spatialize(GameId::Halo3, &s, Some(&class), &Emitter::default(), &listener, &zero);
        assert!(close(v.wet, decibels_to_gain(-70.0), 1e-7), "{}", v.wet);
    }

    #[test]
    fn the_trace_keeps_the_pitch_terms_apart() {
        let s = sound(GameId::HaloReach, Some(1.0), Some(100.0));
        let listener = ListenerState { velocity: [2.0, 0.0, 0.0], ..ListenerState::default() };
        let emitter = Emitter { position: [10.0, 0.0, 0.0], velocity: [-4.0, 0.0, 0.0], ..Emitter::default() };
        let (v, _, trace) = spatialize_traced(GameId::HaloReach, &s, None, &emitter, &listener, &SpatialInputs::default());
        assert_eq!(trace.listener_velocity, [2.0, 0.0, 0.0]);
        assert_eq!(trace.emitter_velocity, [-4.0, 0.0, 0.0]);
        assert_eq!((trace.distance_factor, trace.doppler_factor), (METERS_PER_WORLD_UNIT, 1.0));
        assert!(trace.doppler_cents > 0.0, "approaching");
        assert!(close(v.pitch_cents, trace.doppler_cents + trace.scale_pitch_cents, 1e-4));
    }

    #[test]
    fn ce_cone_floor_is_minus_100_db() {
        // −9000 mB passes CE's [−10000, 0] clamp; DirectSound reads it as
        // 2^(−9000/600) = 2^−15.
        let playback = crate::sound::sound_definitions::SoundPlayback { has_cone: true, inner_cone_angle: 0.0, outer_cone_angle: 0.5, outer_cone_gain_db: -90.0, ..Default::default() };
        let behind = cone_gain(GameId::HaloCe, &playback, &Emitter::default(), [-5.0, 0.0, 0.0]);
        assert!(close(behind, 2.0_f32.powi(-15), 1e-9), "{behind}");
        let floor = crate::sound::sound_definitions::SoundPlayback { outer_cone_gain_db: -150.0, ..playback };
        let behind = cone_gain(GameId::HaloCe, &floor, &Emitter::default(), [-5.0, 0.0, 0.0]);
        assert!(close(behind, 2.0_f32.powf(-10_000.0 / 600.0), 1e-9), "{behind}");
        let h3 = cone_gain(GameId::Halo3, &playback, &Emitter::default(), [-5.0, 0.0, 0.0]);
        assert!(close(h3, decibels_to_gain(-64.0), 1e-7));
    }

    #[test]
    fn ce_pitch_interpolates_the_ratio() {
        let mut s = SoundDefinition::empty("t", GameId::HaloCe);
        s.scale.present = true;
        s.scale.pitch_modifier_ratio = Some((1.0, 2.0));
        let (_, cents) = scale_modifiers(&s, 0.5);
        assert!(close(cents, 1200.0 * 1.5_f32.log2(), 1e-3), "{cents}");
    }

    #[test]
    fn a_stereo_bed_in_the_world_still_attenuates() {
        // reach-moving-loop.md: the stereo loop reaches zero at its cutoff.
        let s = sound(GameId::HaloReach, Some(3.0), Some(8.0));
        let listener = ListenerState::default();
        let bed = SpatialInputs { nonspatial: true, ..SpatialInputs::default() };
        let (v, _) = spatialize(GameId::HaloReach, &s, None, &Emitter { position: [4.0, 0.0, 0.0], ..Emitter::default() }, &listener, &bed);
        assert!(!v.spatialized && close(v.gain, 0.6, 1e-5), "{}", v.gain);
        let (v, audible) = spatialize(GameId::HaloReach, &s, None, &Emitter { position: [9.0, 0.0, 0.0], ..Emitter::default() }, &listener, &bed);
        assert!(!audible && v.gain == 0.0);
        // At the listener (a background bed): unity.
        let (v, audible) = spatialize(GameId::HaloReach, &s, None, &Emitter::default(), &listener, &bed);
        assert!(audible && v.gain == 1.0);
    }

    #[test]
    fn reach_interpolates_the_class_gain_bounds_by_the_scale() {
        // Reach `sound_definition_map_gain_db` (360 0x82D2C8A8, MCC
        // 0x1400CA960): lerp in amplitude between (class lower + sound
        // lower) and (class upper + sound upper) dB.
        let mut s = sound(GameId::HaloReach, Some(1.0), Some(10.0));
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.gain_lower_db = -12.0;
        class.gain_db = -6.0;
        assert!(close(scaled_class_gain_db(&s, &class, 0.0), -12.0, 1e-4));
        assert!(close(scaled_class_gain_db(&s, &class, 1.0), -6.0, 1e-4));
        let mid = 20.0 * ((decibels_to_gain(-12.0) + decibels_to_gain(-6.0)) / 2.0).log10();
        assert!(close(scaled_class_gain_db(&s, &class, 0.5), mid, 1e-4));
        s.scale.present = true;
        s.scale.gain_modifier_db = (-6.0, 0.0);
        assert!(close(scaled_class_gain_db(&s, &class, 0.0), -18.0, 1e-4), "the sound's lower modifier adds to the class's lower bound");
        // Through the voice: a first-person voice at scale 0 takes the lower bounds.
        let inputs = SpatialInputs { first_person: true, scale: Some(0.0), ..SpatialInputs::default() };
        let (v, _) = spatialize(GameId::HaloReach, &s, Some(&class), &Emitter::default(), &ListenerState::default(), &inputs);
        assert!(close(v.gain, decibels_to_gain(-18.0), 1e-4), "{}", v.gain);
        // Halo 3 follows the same rule (360 0x8289D428, ODST 0x140338550).
        let (v, _) = spatialize(GameId::Halo3, &s, Some(&class), &Emitter::default(), &ListenerState::default(), &inputs);
        assert!(close(v.gain, decibels_to_gain(-18.0), 1e-4), "{}", v.gain);
        // Halo 2 too (halo2_tag_test 0x42EDC0: class +32 / +36 plus sound
        // +80 / +84, interpolated by the scale).
        let (v, _) = spatialize(GameId::Halo2, &s, Some(&class), &Emitter::default(), &ListenerState::default(), &inputs);
        assert!(close(v.gain, decibels_to_gain(-18.0), 1e-4), "{}", v.gain);
        // Control: Halo CE's classes have no gain bounds to interpolate,
        // so the class gain and the sound's own scale gain simply add.
        let (v, _) = spatialize(GameId::HaloCe, &s, Some(&class), &Emitter::default(), &ListenerState::default(), &inputs);
        assert!(close(v.gain, decibels_to_gain(-12.0), 1e-4), "{}", v.gain);
    }

    #[test]
    fn h3_rejects_minus_64_db_before_allocation() {
        let s = sound(GameId::Halo3, Some(1.0), Some(10.0));
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.gain_db = -64.5;
        let (_, audible) = spatialize(GameId::Halo3, &s, Some(&class), &Emitter { position: [0.5, 0.0, 0.0], ..Emitter::default() }, &ListenerState::default(), &SpatialInputs::default());
        assert!(!audible);
        class.gain_db = -63.99;
        let (_, audible) = spatialize(GameId::Halo3, &s, Some(&class), &Emitter { position: [0.5, 0.0, 0.0], ..Emitter::default() }, &ListenerState::default(), &SpatialInputs::default());
        assert!(audible);
    }

    #[test]
    fn object_scale_moves_no_distance_in_any_title() {
        // IDA (CE 0x886950, H2 0x431CA0, H3 0x1800ABCEC, Reach 0x1400CECB0):
        // bounds and distance are unscaled.
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::HaloReach] {
            let s = sound(game, Some(1.0), Some(10.0));
            let unit = Emitter { position: [5.0, 0.0, 0.0], ..Emitter::default() };
            let scaled = Emitter { scale: 4.0, ..unit };
            let a = spatialize(game, &s, None, &unit, &ListenerState::default(), &SpatialInputs::default());
            let b = spatialize(game, &s, None, &scaled, &ListenerState::default(), &SpatialInputs::default());
            assert_eq!(a, b, "{game:?}");
        }
    }

    #[test]
    fn a_cleared_3d_bit_bypasses_doppler_but_keeps_distance_gain() {
        // reach-moving-loop.md: "A cleared Doppler flag bypasses it."
        let listener = ListenerState::default();
        let approaching = Emitter { position: [4.0, 0.0, 0.0], velocity: [-8.0, 0.0, 0.0], ..Emitter::default() };
        let inputs = SpatialInputs::default();
        let plain = sound(GameId::HaloReach, Some(3.0), Some(8.0));
        let (v, audible, trace) = spatialize_traced(GameId::HaloReach, &plain, None, &approaching, &listener, &inputs);
        assert!(audible && v.spatialized && close(trace.doppler_cents, 128.837, 0.01), "{}", trace.doppler_cents);
        assert!(close(v.gain, 0.6, 1e-5));

        // The sound's `fake spatialization with distance` clears a one-shot's 3d bit.
        let mut fake = plain;
        fake.flags.fake_spatialization_with_distance = true;
        assert!(!playback_3d(&fake));
        let (v, audible, trace) = spatialize_traced(GameId::HaloReach, &fake, None, &approaching, &listener, &inputs);
        assert!(audible && !v.spatialized);
        assert_eq!((v.pitch_cents, trace.doppler_cents), (0.0, 0.0));
        assert!(close(v.gain, 0.6, 1e-5), "still fades with distance: {}", v.gain);

        // A loop's component takes the loop's bit, not the sound's.
        let loop_3d = VoiceSelection { playback_3d: Some(true), ..VoiceSelection::default() };
        let (_, _, trace) = spatialize_selected(GameId::HaloReach, &fake, None, &approaching, &listener, &inputs, &loop_3d);
        assert!(close(trace.doppler_cents, 128.837, 0.01));
        let loop_fake = VoiceSelection { playback_3d: Some(false), ..VoiceSelection::default() };
        let (v, _, _) = spatialize_selected(GameId::Halo3, &sound(GameId::Halo3, Some(1.0), Some(10.0)), None, &approaching, &listener, &inputs, &loop_fake);
        assert_eq!(v.pitch_cents, 0.0);
        assert!(!v.spatialized && v.gain > 0.0);
    }

    /// A loop track's pitch takes the place of the scale's and leaves
    /// Doppler alone. Its range's level is on top of the gain, and never
    /// makes the voice inaudible.
    #[test]
    fn a_track_voice_bends_and_fades_apart_from_its_source() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let mut s = sound(game, Some(2.0), Some(8.0));
            s.scale = SoundScale { pitch_modifier_cents: (0, 1200), present: true, ..SoundScale::default() };
            let emitter = Emitter { position: [4.0, 0.0, 0.0], velocity: [-2.0, 0.0, 0.0], ..Emitter::default() };
            let (listener, inputs) = (ListenerState::default(), SpatialInputs { scale: Some(0.5), ..SpatialInputs::default() });
            let (plain, plain_audible, _) = spatialize_traced(game, &s, None, &emitter, &listener, &inputs);
            let selection = VoiceSelection { track: Some(TrackVoice { pitch_cents: 100.0, gain_db: -60.0 }), ..VoiceSelection::default() };
            let (v, audible, _) = spatialize_selected(game, &s, None, &emitter, &listener, &inputs, &selection);
            assert!(close(plain.pitch_cents - v.pitch_cents, 500.0, 1e-2), "{game:?}: {} and {}", plain.pitch_cents, v.pitch_cents);
            assert!(plain.gain > 0.0 && close(v.gain, plain.gain * 0.001, 1e-6), "{game:?}: {} and {}", plain.gain, v.gain);
            assert!(plain_audible && audible, "{game:?}");
        }
    }

    #[test]
    fn reach_resolves_class_definition_pitch_range_then_source() {
        let mut class = SoundClass::unlimited(0, "c", 10.0, 50.0);
        class.default_envelope.dont_obstruct = 1.5;
        class.default_envelope.sustain_db = -3.0;
        let mut s = sound(GameId::HaloReach, None, Some(20.0));
        s.playback.envelope.sustain_db = -6.0;
        s.pitch_range_distances = vec![DistanceParameters::default(), DistanceParameters { minimum: 3.0, envelope: DistanceEnvelope { attack: 0.5, ..DistanceEnvelope::default() }, ..DistanceParameters::default() }];

        // No pitch range: class minimum, definition maximum.
        let (b, e) = reach_distance_parameters(&s, Some(&class), None, None);
        assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (10.0, 20.0, "class", "sound"));
        assert_eq!((e.dont_obstruct, e.sustain_db, e.attack), (1.5, -6.0, 0.0));

        // The selected range overlays its nonzero fields; range 0 is empty.
        let (b, e) = reach_distance_parameters(&s, Some(&class), Some(1), None);
        assert_eq!((b.minimum, b.minimum_source, e.attack), (3.0, "pitch range", 0.5));
        assert_eq!(reach_distance_parameters(&s, Some(&class), Some(0), None).0.minimum_source, "class");

        // A one-sided source override: the maximum alone, then the minimum alone.
        let max_only = PlacementOverride { maximum: 8.0, ..PlacementOverride::default() };
        let (b, _) = reach_distance_parameters(&s, Some(&class), Some(1), Some(&max_only));
        assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (3.0, 8.0, "pitch range", "override"));
        let min_only = PlacementOverride { minimum: 4.0, ..PlacementOverride::default() };
        let (b, _) = reach_distance_parameters(&s, Some(&class), Some(1), Some(&min_only));
        assert_eq!((b.minimum, b.maximum, b.minimum_source, b.maximum_source), (4.0, 20.0, "override", "sound"));
        // An override minimum past the maximum is clamped to it.
        let past = PlacementOverride { minimum: 40.0, ..PlacementOverride::default() };
        assert_eq!(reach_distance_parameters(&s, Some(&class), None, Some(&past)).0.minimum, 20.0);

        // The voice uses the chain: 3 / 8 bounds give 0.6 at four units
        // (reach-moving-loop.md) with the pitch range selected.
        let mut plain = sound(GameId::HaloReach, None, Some(20.0));
        plain.pitch_range_distances = vec![DistanceParameters::default(), DistanceParameters { minimum: 3.0, ..DistanceParameters::default() }];
        let inputs = SpatialInputs { placement: Some(max_only), ..SpatialInputs::default() };
        let at_four = Emitter { position: [4.0, 0.0, 0.0], ..Emitter::default() };
        let with_range = VoiceSelection { pitch_range: Some(1), ..VoiceSelection::default() };
        let (v, _, _) = spatialize_selected(GameId::HaloReach, &plain, None, &at_four, &ListenerState::default(), &inputs, &with_range);
        assert!(close(v.gain, 0.6, 1e-4), "{}", v.gain);
    }

    #[test]
    fn wwise_loops_floor_the_maximum_radius_at_seven() {
        assert_eq!(wwise_loop_maximum_radius(0.0), 7.0);
        assert_eq!(wwise_loop_maximum_radius(0.099), 7.0);
        assert_eq!(wwise_loop_maximum_radius(-3.0), 7.0);
        assert_eq!(wwise_loop_maximum_radius(f32::NAN), 7.0);
        assert_eq!(wwise_loop_maximum_radius(0.1), 0.1);
        assert_eq!(wwise_loop_maximum_radius(25.0), 25.0);

        let empty = LoopingSoundDefinition {
            path: "l".into(),
            game: GameId::Halo4,
            flags: LoopFlags::default(),
            music_time_s: 0.0,
            distance_bounds: (0.0, 0.0),
            sound_class: None,
            tracks: Vec::new(),
            details: Vec::new(),
            remastered: None,
            wwise: true,
            maximum_radius: None,
            notes: Vec::new(),
        };
        let none = |_: &str| -> Option<Arc<SoundDefinition>> { None };
        let no_class = |_: Option<u16>| -> Option<SoundClass> { None };
        let b = loop_distance_bounds_with_radius(GameId::Halo4, &empty, Some(0.0), &none, &no_class).expect("the radius stands in");
        assert_eq!((b.minimum, b.maximum, b.maximum_source), (0.0, 7.0, "radius"));
        let b = loop_distance_bounds_with_radius(GameId::Halo2Amp, &empty, Some(12.0), &none, &no_class).expect("radius");
        assert_eq!(b.maximum, 12.0);
        // Runtime bounds win over the radius; other titles ignore it.
        let bounded = LoopingSoundDefinition { distance_bounds: (1.0, 30.0), ..empty.clone() };
        assert_eq!(loop_distance_bounds_with_radius(GameId::Halo4, &bounded, Some(0.0), &none, &no_class).map(|b| b.maximum), Some(30.0));
        assert!(loop_distance_bounds_with_radius(GameId::HaloReach, &empty, Some(5.0), &none, &no_class).is_none());
        assert!(loop_distance_bounds(GameId::Halo4, &empty, &none, &no_class).is_none());
        // The general resolver takes the definition's postprocessed radius
        // (native.md §2: every H4 / H2AMP loop, not only sound scenery).
        let radius = LoopingSoundDefinition { maximum_radius: Some(wwise_loop_maximum_radius(0.05)), ..empty };
        assert_eq!(loop_distance_bounds(GameId::Halo4, &radius, &none, &no_class).map(|b| b.maximum), Some(7.0));
    }
}
