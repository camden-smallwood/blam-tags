//! Channel mapping onto the session's output layout (spec §8.2): mono
//! spatial sources pan by direction, stereo beds keep their two channels
//! (balanced, never split into two positional emitters) on the front pair,
//! wider sources keep their own speakers where the layout has them.
//!
//! On the stereo reference output wider sources fold to stereo with fixed
//! coefficients and no LFE ([`fold_coefficients`]). On quad, 5.1 and 7.1
//! ([`route`], [`route_with`]) a mono spatial source pans over the layout's
//! speakers by the title's law ([`PanLaw`]):
//!
//! - **Halo 4, H2AMP (Wwise):** Wwise's own surround panner, read from the
//!   statically linked middleware ([`wwise_speaker_gains`]): a tangent-law
//!   table between the default speaker angles, the spread fan and the
//!   center % blend; nothing on the LFE.
//! - **Halo 3:** the four diagonal speakers (`spatial.md`); the dry matrix's
//!   center and LFE rows are zeroed on the spatial path (`halo3.dll`
//!   `0x1801D513F` / `0x1801D5144`).
//! - **Reach:** X3DAudio computes the matrix (`reach_tag_test`
//!   `0x1405BB790` calls it through a pointer, so its ring law is not in the
//!   executable); the game asks for a zero center always and redirects to
//!   the LFE only for `send (mono) to lfe` ([`PanLaw::ReachX3dAudio`]).
//! - **Halo 2:** Miles computes the spatial levels (`0x5D1EF0` calls
//!   `AIL_calculate_3D_channel_levels`); the game then sets the LFE level
//!   itself: 0.1, 0 for `bypass lfe`, the LFE alone for `send to lfe`
//!   ([`PanLaw::Halo2Miles`]).
//! - **Halo CE:** DirectSound's MultiPan3D panner, including on stereo
//!   ([`PanLaw::DirectSound`]).
//! - **ODST and anything unnamed:** equal-power pairwise panning
//!   around the ring, no center, no LFE.
//!
//! The ring law where the native one lives outside the game's executable
//! and has not been traced (Reach's X3DAudio, Halo 2's Miles `mss32.dll`)
//! stays equal-power pairwise.
//!
//! # Halo CE and Halo 2: where the speaker matrix is made
//!
//! - **Halo CE (DirectSound).** The game hands each 3D voice to an
//!   `IDirectSound3DBuffer` (`haloce_mcc_tag_test` `0x880BB0` sets the
//!   minimum and maximum distance, the cone angles and the outside-cone
//!   volume; `0x87D0F0` initializes the DirectSound path: `spatial.md`
//!   "CE"). DirectSound has no per-speaker gain call: a 3D buffer's speaker
//!   gains are made inside `dsound.dll` from the listener and buffer
//!   positions and the speaker configuration, and a 2D buffer has only
//!   `SetPan` (stereo). The preview uses the MultiPan3D gains traced in
//!   `dsound.dll` ([`directsound_speaker_gains`]).
//! - **Halo 2 (Miles).** Not entirely inside `mss32.dll`. `halo2_tag_test`
//!   `0x5D1EF0` asks Miles for the eight levels of a positioned voice
//!   (`AIL_calculate_3D_channel_levels`, the listener and voice positions;
//!   that law is Miles's own and unmeasured), keeps them at voice `+156`,
//!   and `0x5D3510` sends them with `AIL_set_sample_channel_levels`
//!   after overwriting the LFE on a 6- or 8-speaker output: `0` when the
//!   class's `bypass lfe` is set, all other speakers silent
//!   and the LFE `1` for its `send (mono) to lfe` (the two may not
//!   both be set: the assert at `sound_dsound_pc.cpp:1976`), else `0.1`
//!   (`0x3DCCCCCD`) (`0x48FF70` picks the mode from the class `+10` flags).
//!   Its non-spatial modes are fixed: the front pair from Miles' levels, the
//!   center alone (`1`, or `0.7071` a side without a center speaker), or
//!   one pair.
use blam_sim::sound::sound_commands::VoiceSpatial;
use blam_tags::game::GameId;

use super::layout::{OutputLayout, Speaker};
use crate::MAX_MIX_CHANNELS;

/// `float32(1/√2)`: the fold coefficient for center and surround channels
/// (research `device-output.md`, "Stereo coefficients": the measured Wwise
/// stereo bus fold of H4 / H2AMP; the classic titles' own folds are not
/// measured, so the coverage label for them is an approximation).
pub const FOLD_K: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// The left and right coefficients each source channel folds with, in the
/// WAVEFORMATEXTENSIBLE order the decoders produce (FL, FR, FC, LFE, BL, BR,
/// SL, SR). LFE folds to nothing (`device-output.md`: "It drops LFE";
/// spec §8.2: do not fold LFE unconditionally). Channels past eight are
/// dropped.
pub fn fold_coefficients(channels: u16) -> [(f32, f32); 8] {
    const FL: (f32, f32) = (1.0, 0.0);
    const FR: (f32, f32) = (0.0, 1.0);
    const FC: (f32, f32) = (FOLD_K, FOLD_K);
    const LFE: (f32, f32) = (0.0, 0.0);
    const BL: (f32, f32) = (FOLD_K, 0.0);
    const BR: (f32, f32) = (0.0, FOLD_K);
    const NONE: (f32, f32) = (0.0, 0.0);
    match channels {
        // Mono and stereo are not folded here; the table is still sensible.
        0 | 1 => [FC, NONE, NONE, NONE, NONE, NONE, NONE, NONE],
        2 => [FL, FR, NONE, NONE, NONE, NONE, NONE, NONE],
        3 => [FL, FR, FC, NONE, NONE, NONE, NONE, NONE],
        // Quad: FL FR BL BR (the ODST quad route's layout).
        4 => [FL, FR, BL, BR, NONE, NONE, NONE, NONE],
        // 5.0: FL FR FC BL BR.
        5 => [FL, FR, FC, BL, BR, NONE, NONE, NONE],
        6 => [FL, FR, FC, LFE, BL, BR, NONE, NONE],
        // 6.1 has a back center: fold it like a centered surround.
        7 => [FL, FR, FC, LFE, (0.5, 0.5), BL, BR, NONE],
        _ => [FL, FR, FC, LFE, BL, BR, BL, BR],
    }
}

/// The listener-space azimuth of a direction, radians: `0` ahead, positive
/// to the left (x forward, y left). A zero vector is ahead.
pub fn azimuth(direction: [f32; 3]) -> f32 {
    let [x, y, _] = direction;
    if !(x.is_finite() && y.is_finite()) || (x == 0.0 && y == 0.0) {
        return 0.0;
    }
    y.atan2(x)
}

/// The stereo position of a direction, `-1` right … `+1` left: the sine of
/// the azimuth, so front and back mirror (a stereo output has no rear).
pub fn position(direction: [f32; 3]) -> f32 {
    azimuth(direction).sin().clamp(-1.0, 1.0)
}

/// Equal-power pan of a mono source at stereo position `p` (`+1` left):
/// `(cos θ, sin θ)` with `θ = (1 − p)·π/4`. Centered is `1/√2` a side.
pub fn equal_power(p: f32) -> [f32; 2] {
    let theta = (1.0 - p.clamp(-1.0, 1.0)) * std::f32::consts::FRAC_PI_4;
    [theta.cos(), theta.sin()]
}

/// The balance of a stereo source at position `p`: the equal-power gains
/// scaled so the center is unity in both channels, each capped at unity.
/// Hard left keeps the left channel and silences the right.
pub fn balance(p: f32) -> [f32; 2] {
    let [l, r] = equal_power(p);
    let s = std::f32::consts::SQRT_2;
    [(l * s).min(1.0), (r * s).min(1.0)]
}

/// The Wwise stereo panner's gains `[left, right]` for a mono source in
/// `direction` (listener space, x forward, y left), as H2AMP's native
/// panner computes them (`0x1413DCE80` / `0x1413DBA50`;
/// h2amp-motion-impulses.md, `verify_h2amp_motion_impulses.py` `pan`): the
/// azimuth (positive to the right) quantized onto a 512-step table,
/// `angle = trunc(f32(512 − az·81.487328) + 0.5)`,
/// `index = (angle + 128) & 511`,
/// `power = sin²(⌊min(index, 512 − index)/2⌋·π/256)`, gains
/// `(√power, √(1 − power))`. Linear in azimuth (45° left gives
/// 0.923880 / 0.382683), front and back mirrored, straight ahead or a zero
/// vector centered. H4 shares the middleware (its routines are H2AMP's plus
/// `0x2950`).
pub fn wwise_stereo_gains(direction: [f32; 3]) -> [f32; 2] {
    let az_right = -azimuth(direction);
    let angle = ((512.0f32 - az_right * 81.487_33) + 0.5) as i32;
    let index = (angle + 128) & 511;
    let step = index.min(512 - index) / 2;
    let power = (step as f64 * std::f64::consts::PI / 256.0).sin().powi(2);
    [power.sqrt() as f32, (1.0 - power).max(0.0).sqrt() as f32]
}

/// A direction the equal-power law of [`matrix`] maps to the Wwise
/// panner's gains ([`wwise_stereo_gains`]) for a mono source: the session
/// hands Wwise voices this direction so the voice's pan matches the
/// measured law. Stereo and wider sources (balanced, not panned) are not
/// measured on the Wwise path and keep the classic balance of it.
pub fn wwise_pan_direction(direction: [f32; 3]) -> [f32; 3] {
    let [l, _] = wwise_stereo_gains(direction);
    let theta = l.clamp(0.0, 1.0).acos();
    let p = (1.0 - theta / std::f32::consts::FRAC_PI_4).clamp(-1.0, 1.0);
    [(1.0 - p * p).max(0.0).sqrt(), p, 0.0]
}

/// The per-channel output gains of a voice whose (folded) source has
/// `source_channels` channels: `[left, right]` applied to the mono sample
/// (mono) or to the left and right folded samples (stereo and wider).
pub fn matrix(source_channels: u16, spatial: &VoiceSpatial) -> [f32; 2] {
    if let Some(levels) = speaker_levels(spatial) {
        return override_stereo(levels);
    }
    let p = if spatial.spatialized { position(spatial.direction) } else { 0.0 };
    if source_channels <= 1 {
        equal_power(p)
    } else if spatial.spatialized {
        balance(p)
    } else {
        [1.0, 1.0]
    }
}

/// How a title pans a mono spatial source. The stereo reference uses
/// [`matrix`] except for DirectSound; Wwise voices
/// reach [`matrix`] through [`wwise_pan_direction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PanLaw {
    /// Equal-power panning between the two ring speakers either side of
    /// the source (constant total power; no center, no LFE). The classic
    /// titles whose own law was not traced to its output.
    #[default]
    EqualPower,
    /// Halo 3's speaker gains (`spatial.md`, H3 MCC `0x180181ED4`, speaker
    /// vectors `0x180796318`): four speakers on the diagonals
    /// `(±1/√2, ±1/√2, 0)` in front-left, front-right, back-left,
    /// back-right order, each at `1 − clamp(|(v − s)/2|², 0, 1)` for the
    /// normalized listener-space direction `v`. They drive the front pair
    /// and the back pair; center and LFE stay silent, as the platform matrix
    /// builder writes them (`halo3.dll` `0x1801D4E54`, its spatial branch
    /// `0x1801D5025`: speakers 0, 1, 4, 5 from the four directional gains,
    /// speakers 2 and 3 cleared at `0x1801D513F` / `0x1801D5144`).
    Halo3Diagonal,
    /// Halo 2: the speakers are Miles' 3D levels (`0x5D1EF0`,
    /// `AIL_calculate_3D_channel_levels`, inside `mss32.dll`: equal-power
    /// pairwise stands in for them), and the game sets the LFE of every
    /// mono voice on a 6- or 8-speaker output (`0x5D3510`): `0.1`, `0` for
    /// the class's "bypass lfe", the LFE alone at `1` for its "send to lfe"
    /// ([`PanInputs::bypass_lfe`], [`PanInputs::send_to_lfe`]).
    Halo2Miles,
    /// Halo CE: DirectSound's software 3D panner, which every 3D buffer
    /// becomes whatever algorithm the game asks for (`dsound.dll`
    /// `Create3dObject` `0x180050E80`, "Replaced unsupported 3D algorithm
    /// … with MultiPan3D"; the game has no per-speaker call of its own,
    /// `0x880BB0`). The azimuth uses a tangent law between the device's
    /// speaker angles; within 2.5 units horizontally part of the power goes
    /// to the opposite side
    /// (blam-sim [`dsound_pan_gains`](blam_sim::sound::game_sound_spatialization::dsound_pan_gains)).
    DirectSound,
    /// Reach: X3DAudio's matrix (`0x1405BB790` fills the emitter and calls
    /// `X3DAudioCalculate` through a pointer, so the ring law lives in the
    /// XAudio2 redistributable: equal-power pairwise stands in). The game's
    /// flags are measured: `X3DAUDIO_CALCULATE_ZEROCENTER` always (flags
    /// `0x1003D`), so the center stays silent; `REDIRECT_TO_LFE` with a
    /// constant-1 LFE curve (`off_141769F70`) only when the voice update's
    /// bit 1 (the class's `send (mono) to lfe`: `0x1400C4B80`) or bit 0
    /// (the playing sound's forced-LFE runtime flag, below) is set, else the constant-0
    /// curve (`off_141769F90`). The LFE coefficient is then scaled by the
    /// class's `send to lfe gain` (`0x1405BB9D0`: `10^(dB/20)` of source
    /// state `+108`, which `source_update_properties` fills from the
    /// channel properties' `+0x28`, the class's `+0xC4`;
    /// [`PanInputs::lfe_gain`]).
    ReachX3dAudio,
    /// Halo 4 and H2AMP (Wwise): the room send keeps the measured stereo
    /// panner ([`wwise_stereo_gains`]); the speakers take Wwise's surround
    /// panner ([`wwise_speaker_gains`], H4 `0x1413DF7D0` / `0x1413DE3A0`,
    /// H2AMP `0x1413DCE80` / `0x1413DBA50`) with the voice's center % and
    /// spread ([`PanInputs`]), and the speaker-matrix callback's rear gain
    /// scales the rear pair (Wwise output slots 3 and 4:
    /// `crate::wwise::runtime::VoiceSpatialMix::rear_gain`).
    Wwise,
}

impl PanLaw {
    /// The law of a title's classic voices. ODST's routine `0x14056F3A0`
    /// has Halo 3's branch beside an exponential one, and which runs was
    /// not traced (`spatial.md`), so ODST keeps equal power; Halo CE's law
    /// is DirectSound's (see the module documentation).
    pub fn for_game(game: Option<GameId>) -> Self {
        match game {
            Some(GameId::HaloCe) => PanLaw::DirectSound,
            Some(GameId::Halo3) => PanLaw::Halo3Diagonal,
            Some(GameId::Halo2) => PanLaw::Halo2Miles,
            Some(GameId::HaloReach) => PanLaw::ReachX3dAudio,
            Some(GameId::Halo4 | GameId::Halo2Amp) => PanLaw::Wwise,
            _ => PanLaw::EqualPower,
        }
    }
}

/// What a voice's speaker routing reads beyond its direction and law. The
/// default is neutral: no center %, no spread, no LFE flag, unity LFE gain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanInputs {
    /// Wwise: the positioning's center %, as a fraction `0..=1` (H4
    /// `0x1413ED890` reads the voice's `+448` times `0.01`; `0x1413B9550`
    /// fills it from property `0x0D` of the node that owns the positioning,
    /// `0` when absent). Blends the front pair toward the center speaker.
    pub center: f32,
    /// Wwise: the spread, percent (`0..=100`): the attenuation's spread
    /// curve at the horizontal distance (`0x1413ED890` evaluates it at
    /// `cos(elevation) × distance`; [`horizontal_distance`]).
    pub spread: f32,
    /// Classic: the class's `send (mono) to lfe` (Halo 2, Reach). Reach
    /// also forces it per sound with a runtime flag no tag carries: the
    /// impulse request asks for it and sound start (`0x1400CBBD0`) records
    /// it on the playing sound; which callers ask was not traced (none of
    /// the start paths two levels up does), so it is not modelled.
    pub send_to_lfe: bool,
    /// Halo 2: the class's `bypass lfe`.
    pub bypass_lfe: bool,
    /// Reach: the extra gain on the LFE coefficient (the class's `send to
    /// lfe gain` as amplitude, `0x1405BB9D0`); `1` when not known.
    pub lfe_gain: f32,
}

impl Default for PanInputs {
    fn default() -> Self {
        PanInputs { center: 0.0, spread: 0.0, send_to_lfe: false, bypass_lfe: false, lfe_gain: 1.0 }
    }
}

/// The distance a Wwise voice's spread curve is read at: `cos(elevation) ×
/// distance` (`0x1413ED890`: `cosf(ray + 8) × ray[0]`), the elevation that
/// of `direction` (listener space, z up). A zero direction counts as level.
pub fn horizontal_distance(distance: f32, direction: [f32; 3]) -> f32 {
    let [x, y, z] = direction;
    let n = (x * x + y * y + z * z).sqrt();
    if !(n.is_finite() && n > 1e-9 && distance.is_finite()) {
        return if distance.is_finite() { distance.max(0.0) } else { 0.0 };
    }
    distance.max(0.0) * ((x * x + y * y).sqrt() / n)
}

/// Halo 2's LFE level on a 6- or 8-speaker output (`0x5D3510`, its last
/// argument chosen by `0x48FF70` from the class flags): `0` with "bypass
/// lfe", `1` with "send to lfe" (every other speaker then silent), else
/// `0.1` (`0x3DCCCCCD`).
pub const H2_LFE_LEVEL: f32 = 0.1;

/// Wwise's eight output slots, the order its panner writes a voice's
/// 8-float row (`0x1413ED890`'s non-spatial fill: mask bit `0x1` → slot 0,
/// `0x2` → 1, `0x4` → 2, `0x10` → 3, `0x20` → 4, `0x200` → 5, `0x400` → 6,
/// the LFE input → 7).
const WWISE_SLOTS: [Speaker; 8] = [
    Speaker::FrontLeft,
    Speaker::FrontRight,
    Speaker::FrontCenter,
    Speaker::BackLeft,
    Speaker::BackRight,
    Speaker::SideLeft,
    Speaker::SideRight,
    Speaker::LowFrequency,
];

/// Wwise's default speaker angles for an output mask, degrees off the
/// front (H4 `0x1413DECB0`, H2AMP `0x1413DC360`; neither game calls
/// `SetSpeakerAngles`, which only data references reach): front 30°, rear
/// 110°, a third 142°; with side speakers (`0x600`) the second is 90°; an
/// output of front speakers only (mask `& !7 == 0`) puts the front at 45°.
fn wwise_speaker_angles(mask: u32) -> [f32; 3] {
    let mut a = [30.0, 110.0, 142.0];
    if mask & 0x600 != 0 {
        a[1] = 90.0;
    }
    if mask & !7 == 0 {
        a[0] = 45.0;
    }
    a
}

/// The angles in table units, 512 to the turn (`0x1413DFBC0`:
/// `trunc(degrees × 1.4222223 + 0.5)`): 30° → 43, 90° → 128, 110° → 156,
/// 142° → 202.
fn wwise_angle_units(mask: u32) -> [i32; 3] {
    wwise_speaker_angles(mask).map(|d| (d * 1.422_222_3 + 0.5) as i32)
}

/// The spread fan's resolution (`0x1413DFBC0` stores `1 / w` at panner
/// `+52`): `w` the narrowest of the front half-gap, each gap between
/// speakers and twice the rear half-gap. 43 for the default angles.
fn wwise_resolution(units: [i32; 3]) -> f32 {
    let mut w = units[0];
    for pair in units.windows(2) {
        if let [lo, hi] = pair {
            w = w.min(hi - lo);
        }
    }
    w = w.min(2 * (256 - units[2]));
    1.0 / w.max(1) as f32
}

/// One entry of Wwise's speaker-pair table (H4 `0x1413DE830`, H2AMP
/// `0x1413DBEE0`): the powers `[lower, upper]` of the two speakers either
/// side of table index `n` (`0..=256`, the angle off the front in units),
/// the lower one the speaker nearer the front. Between speakers at half-gap
/// `α` around a midpoint `m`, with `φ = n·π/256 − m`, the powers are
/// `sin²(α ∓ φ)` normalized to sum to one (the tangent law). The segments:
/// the front pair across 0 (`α = A0`, `m = 0`; with a center speaker the
/// center–front pair, `α = m = A0/2`), each gap between `A[i−1]` and `A[i]`,
/// and the rear pair across 180° (`m = π`). `pairs` is the number of
/// speaker pairs besides the center (2 for quad and 5.1, 3 for 7.1). The
/// native builds the table by a float sine recurrence; this evaluates the
/// same law directly (they agree to about 1e-6).
fn wwise_pair_power(units: [i32; 3], pairs: usize, with_center: bool, n: i32) -> [f32; 2] {
    let delta = std::f64::consts::PI / 256.0;
    let pairs = pairs.clamp(1, units.len());
    let a0 = units[0];
    let (alpha, mid) = if n <= a0 {
        if with_center { (f64::from(a0) * delta / 2.0, f64::from(a0) * delta / 2.0) } else { (f64::from(a0) * delta, 0.0) }
    } else if let Some(i) = (1..pairs).find(|&i| n <= units[i]) {
        let (lo, hi) = (units[i - 1], units[i]);
        let half = f64::from(hi - lo) * delta / 2.0;
        (half, f64::from(lo) * delta + half)
    } else {
        let last = units[pairs - 1];
        if last <= 128 {
            // Side speakers at or before 90°: the gap behind plays on them
            // alone, then mirrors the front (`0x1413DE830`'s fill and copy).
            if n < 256 - last {
                return [1.0, 0.0];
            }
            let [lower, upper] = wwise_pair_power(units, pairs, with_center, 256 - n);
            return [upper, lower];
        }
        (f64::from(256 - last) * delta, std::f64::consts::PI)
    };
    let phi = f64::from(n) * delta - mid;
    let lower = (alpha - phi).sin().powi(2);
    let upper = (alpha + phi).sin().powi(2);
    let sum = lower + upper;
    if sum > 0.0 && sum.is_finite() { [(lower / sum) as f32, (upper / sum) as f32] } else { [0.5, 0.5] }
}

/// One point of Wwise's surround panner (H4 `0x1413DE3A0`, H2AMP
/// `0x1413DBA50`): adds the speaker powers of table angle `index` (512 to
/// the turn, `0` ahead, growing to the left) to `rows` (Wwise slots). The
/// angle `n1 = index & 511` is on the left up to 256; `n2` is its distance
/// from the front. The pair is chosen by `n2` against the speaker angles:
/// the front pair up to `A0`; then on 5.1 and quad the front and back of
/// the source's side up to `A1`, else the back pair; on 7.1 front and side
/// up to `A1`, side and back up to `A2`, else the back pair. With a center
/// speaker, a center % `c > 0` and `n2 < A0`, the front pair's powers are
/// scaled by `1 − c` and `c` of the center–front table added (the center
/// and the near front speaker).
fn wwise_point(index: i32, center: f32, mask: u32, units: [i32; 3], rows: &mut [f32; 8]) {
    const FL: usize = 0;
    const FR: usize = 1;
    const C: usize = 2;
    const BL: usize = 3;
    const BR: usize = 4;
    const SL: usize = 5;
    const SR: usize = 6;
    let n1 = index.rem_euclid(512);
    let n2 = if n1 <= 256 { n1 } else { 512 - n1 };
    let left = n1 <= 256;
    let side = |l: usize, r: usize| if left { l } else { r };
    let speakers = mask & !0x4 & !0x8;
    let pairs = (speakers.count_ones() / 2) as usize;
    // (lower, upper): the lower is nearer the front.
    let (lower, upper) = if speakers == 0x633 {
        if n2 > units[2] {
            (side(BL, BR), side(BR, BL))
        } else if n2 > units[1] {
            (side(SL, SR), side(BL, BR))
        } else if n2 > units[0] {
            (side(FL, FR), side(SL, SR))
        } else {
            (side(FR, FL), side(FL, FR))
        }
    } else if speakers == 0x33 && n2 > units[1] {
        (side(BL, BR), side(BR, BL))
    } else if speakers == 0x33 && n2 > units[0] {
        (side(FL, FR), side(BL, BR))
    } else {
        (side(FR, FL), side(FL, FR))
    };
    let [pl, pu] = wwise_pair_power(units, pairs, false, n2);
    if mask & 0x4 != 0 && n2 < units[0] && center > 0.0 {
        let [cl, cu] = wwise_pair_power(units, pairs, true, n2);
        rows[C] += center * cl;
        rows[lower] += (1.0 - center) * pl;
        rows[upper] += (1.0 - center) * pu + center * cu;
    } else {
        rows[lower] += pl;
        rows[upper] += pu;
    }
}

/// Wwise's speaker gains for a mono 3D voice in `direction` on a quad, 5.1
/// or 7.1 output (H4 `0x1413DF7D0`, H2AMP `0x1413DCE80`; called from the
/// spatial stage `0x1413ED890` with the ray's azimuth, the voice's center
/// % and the spread curve's value): the spread `s` percent fans the voice
/// over `±s·2.56` table units (`s = 100` is the whole circle) in `N =
/// trunc(2.56·s / w + 1) + 1` points (`1/w` the resolution,
/// [`wwise_resolution`]; an even `N` is shifted half a step so the fan
/// stays centered), each point's powers summed ([`wwise_point`]) and each
/// speaker's gain the square root of the mean power. With no spread every
/// point is the voice's own direction. The LFE takes nothing (the panner
/// writes slots 0–6 only; `0x1413ED890` writes slot 7 only for an LFE input
/// channel). Stereo outputs keep [`wwise_stereo_gains`]. Elevation is not
/// read (the azimuth alone).
pub fn wwise_speaker_gains(layout: OutputLayout, direction: [f32; 3], center: f32, spread: f32) -> [f32; MAX_MIX_CHANNELS] {
    let mut gains = [0.0; MAX_MIX_CHANNELS];
    if layout == OutputLayout::Stereo {
        let [l, r] = wwise_stereo_gains(direction);
        gains[0] = l;
        gains[1] = r;
        return gains;
    }
    let mask = layout.mask() & !0x8;
    let units = wwise_angle_units(layout.mask());
    let resolution = wwise_resolution(units);
    let center = if center.is_finite() { center.clamp(0.0, 1.0) } else { 0.0 };
    let spread = if spread.is_finite() { spread.clamp(0.0, 100.0) } else { 0.0 };
    // `0x1413DF7D0` for one input channel (k = 1): `v19 = spread·2.56`,
    // `v20 = −az·81.487328`, all in f32 as the native computes them.
    let az_right = -azimuth(direction);
    let fan = spread * 2.56;
    let mut start = -(az_right * 81.487_33);
    let points = ((fan * resolution + 1.0) as i32 + 1).max(1);
    let step_half = fan / points as f32;
    if points % 2 == 0 {
        start -= step_half;
    }
    let step = step_half + step_half;
    let mut at = ((points >> 1) as f32 * step + 512.0) + start;
    let mut rows = [0.0f32; 8];
    for _ in 0..points {
        wwise_point((at + 0.5) as i32, center, mask, units, &mut rows);
        at -= step;
    }
    let mean = 1.0 / points as f32;
    for (slot, power) in WWISE_SLOTS.iter().zip(rows) {
        if let Some(g) = layout.index(*slot).and_then(|i| gains.get_mut(i)) {
            *g = (power * mean).max(0.0).sqrt();
        }
    }
    gains
}

/// Where a voice's output goes: the session's layout and the voice's law.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VoiceOutput {
    pub layout: OutputLayout,
    pub law: PanLaw,
}

/// The ring of speakers a spatial source pans around in `layout`: each
/// speaker's interleaved index and azimuth (degrees, positive to the
/// left), sorted by azimuth. Quad at ±45° / ±135°; 5.1 at ±30° / ±110°
/// (ITU-R BS.775); 7.1 at ±30°, sides ±90°, backs ±150°. The center and the
/// LFE are not on the ring. Stereo: the front pair at ±90° (unused: stereo
/// keeps [`equal_power`] of the azimuth's sine).
fn ring(layout: OutputLayout) -> &'static [(usize, f32)] {
    match layout {
        OutputLayout::Stereo => &[(1, -90.0), (0, 90.0)],
        OutputLayout::Quad => &[(3, -135.0), (1, -45.0), (0, 45.0), (2, 135.0)],
        OutputLayout::Surround51 => &[(5, -110.0), (1, -30.0), (0, 30.0), (4, 110.0)],
        OutputLayout::Surround71 => &[(5, -150.0), (7, -90.0), (1, -30.0), (0, 30.0), (6, 90.0), (4, 150.0)],
    }
}

/// Equal-power pairwise gains of a source in `direction` over `layout`'s
/// ring: the two speakers either side of its azimuth take
/// `(cos θ, sin θ)`, `θ = fraction · π/2` of the way between them, so the
/// gains' squares sum to one. Elevation is ignored (a source straight
/// above is ahead).
pub fn pairwise_gains(layout: OutputLayout, direction: [f32; 3]) -> [f32; MAX_MIX_CHANNELS] {
    let mut gains = [0.0; MAX_MIX_CHANNELS];
    let speakers = ring(layout);
    let n = speakers.len();
    let a = azimuth(direction).to_degrees();
    for i in 0..n {
        let (Some(&(lo, lo_az)), Some(&(hi, hi_az))) = (speakers.get(i), speakers.get((i + 1) % n)) else { continue };
        let span = if i + 1 == n { hi_az + 360.0 - lo_az } else { hi_az - lo_az };
        let d = (a - lo_az).rem_euclid(360.0);
        if d <= span {
            let theta = (d / span).clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
            if let Some(g) = gains.get_mut(lo) {
                *g = theta.cos();
            }
            if let Some(g) = gains.get_mut(hi) {
                *g += theta.sin();
            }
            break;
        }
    }
    gains
}

/// Halo 3's four diagonal speaker gains `[front left, front right, back
/// left, back right]` for a source in `direction` (listener space, x
/// forward, y left): `1 − clamp(|(v − s)/2|², 0, 1)` per speaker vector
/// `s` (`spatial.md`, `0x180181ED4`). A zero or non-finite direction is
/// ahead. At a speaker's own direction it is 1, its neighbours 0.5 and the
/// opposite speaker 0.
pub fn halo3_diagonal_gains(direction: [f32; 3]) -> [f32; 4] {
    let [x, y, z] = direction;
    let n = (x * x + y * y + z * z).sqrt();
    let v = if n.is_finite() && n > 1e-9 { [x / n, y / n, z / n] } else { [1.0, 0.0, 0.0] };
    let k = FOLD_K;
    let speakers = [[k, k], [k, -k], [-k, k], [-k, -k]];
    speakers.map(|[sx, sy]| {
        let (dx, dy, dz) = (v[0] - sx, v[1] - sy, v[2]);
        1.0 - ((dx * dx + dy * dy + dz * dz) / 4.0).clamp(0.0, 1.0)
    })
}

/// The speaker gains of a mono source in `direction` on `layout` under
/// `law`, with neutral [`PanInputs`] ([`speaker_gains_with`]).
pub fn speaker_gains(layout: OutputLayout, law: PanLaw, direction: [f32; 3]) -> [f32; MAX_MIX_CHANNELS] {
    speaker_gains_with(layout, law, direction, &PanInputs::default())
}

/// The speaker gains of a mono spatial source in `direction` on `layout`
/// under `law`. Stereo: [`equal_power`] of the azimuth's sine for every law
/// (the session warps a Wwise voice's direction so it gives the measured
/// Wwise stereo gains: [`wwise_pan_direction`]). Quad and wider:
///
/// - [`PanLaw::Wwise`]: [`wwise_speaker_gains`] with the voice's center %
///   and spread; no LFE.
/// - [`PanLaw::Halo3Diagonal`]: [`halo3_diagonal_gains`] on the four
///   corners; center and LFE zero (`halo3.dll` `0x1801D5025`–`0x1801D5151`:
///   the spatial branch writes speakers 0, 1, 4, 5 and clears 2 and 3).
/// - [`PanLaw::ReachX3dAudio`]: [`pairwise_gains`] (X3DAudio's ring law is
///   not in the executable), center zero (`ZEROCENTER`), the LFE at
///   [`PanInputs::lfe_gain`] when [`PanInputs::send_to_lfe`] (the
///   `REDIRECT_TO_LFE` constant-1 curve with a one-channel emitter: the
///   documented "equal mix of all source channels" of one channel), else 0.
/// - [`PanLaw::Halo2Miles`]: [`pairwise_gains`] (Miles' law is in
///   `mss32.dll`), then the game's LFE rule ([`halo2_lfe`]).
/// - [`PanLaw::EqualPower`]: [`pairwise_gains`]; no center, no LFE.
pub fn speaker_gains_with(layout: OutputLayout, law: PanLaw, direction: [f32; 3], inputs: &PanInputs) -> [f32; MAX_MIX_CHANNELS] {
    let mut gains = [0.0; MAX_MIX_CHANNELS];
    match (layout, law) {
        // No distance here: a source far enough to skip the near split.
        (_, PanLaw::DirectSound) => gains = directsound_speaker_gains(layout, direction, f32::INFINITY),
        (OutputLayout::Stereo, _) => {
            let [l, r] = equal_power(position(direction));
            gains[0] = l;
            gains[1] = r;
        }
        (_, PanLaw::Wwise) => gains = wwise_speaker_gains(layout, direction, inputs.center, inputs.spread),
        (_, PanLaw::Halo3Diagonal) => {
            let corners = halo3_diagonal_gains(direction);
            for (speaker, g) in [Speaker::FrontLeft, Speaker::FrontRight, Speaker::BackLeft, Speaker::BackRight].into_iter().zip(corners) {
                if let Some(slot) = layout.index(speaker).and_then(|i| gains.get_mut(i)) {
                    *slot = g;
                }
            }
        }
        (_, PanLaw::ReachX3dAudio) => {
            gains = pairwise_gains(layout, direction);
            if inputs.send_to_lfe
                && let Some(g) = layout.lfe().and_then(|i| gains.get_mut(i))
            {
                *g = if inputs.lfe_gain.is_finite() { inputs.lfe_gain.max(0.0) } else { 1.0 };
            }
        }
        (_, PanLaw::Halo2Miles) => {
            gains = pairwise_gains(layout, direction);
            halo2_lfe(layout, inputs, &mut gains);
        }
        (_, PanLaw::EqualPower) => gains = pairwise_gains(layout, direction),
    }
    gains
}

/// DirectSound's MultiPan3D speaker gains for a source `distance` world
/// units along the listener-space `direction` (Halo CE: [`PanLaw::DirectSound`]),
/// in the layout's channel order, which is the device's
/// WAVEFORMATEXTENSIBLE order for the matching channel mask.
pub fn directsound_speaker_gains(layout: OutputLayout, direction: [f32; 3], distance: f32) -> [f32; MAX_MIX_CHANNELS] {
    use blam_sim::sound::game_sound_spatialization::dsound_pan_gains_iter;
    let mask = match layout {
        OutputLayout::Stereo => 0x3,
        OutputLayout::Quad => 0x33,
        OutputLayout::Surround51 => 0x3F,
        OutputLayout::Surround71 => 0x63F,
    };
    // Far beyond the near split when the distance is not known.
    let d = if distance.is_finite() && distance >= 0.0 { distance } else { 1.0e6 };
    let local = [direction[0] * d, direction[1] * d, direction[2] * d];
    let mut gains = [0.0; MAX_MIX_CHANNELS];
    for (slot, g) in gains.iter_mut().zip(dsound_pan_gains_iter(local, mask)) {
        *slot = g;
    }
    gains
}

/// The stereo reference's gains, including Halo CE's mono 3D buffers.
pub(crate) fn stereo_matrix(law: PanLaw, channels: u16, spatial: &VoiceSpatial) -> [f32; 2] {
    if law == PanLaw::DirectSound && channels == 1 && spatial.spatialized && speaker_levels(spatial).is_none() {
        let [left, right, ..] = directsound_speaker_gains(OutputLayout::Stereo, spatial.direction, spatial.distance);
        [left, right]
    } else {
        matrix(channels, spatial)
    }
}

/// Halo 2's LFE rule on a mono voice's speaker gains (`0x5D3510`, its mode
/// from `0x48FF70`): on a 6- or 8-speaker output the LFE is
/// [`H2_LFE_LEVEL`], `0` with [`PanInputs::bypass_lfe`], and with
/// [`PanInputs::send_to_lfe`] every speaker is silenced and the LFE is `1`.
/// Quad and stereo are left alone (the native tests the output's speaker
/// count, 6 or 8).
pub fn halo2_lfe(layout: OutputLayout, inputs: &PanInputs, gains: &mut [f32; MAX_MIX_CHANNELS]) {
    let Some(lfe) = layout.lfe() else { return };
    if inputs.send_to_lfe {
        *gains = [0.0; MAX_MIX_CHANNELS];
    }
    if let Some(g) = gains.get_mut(lfe) {
        *g = if inputs.send_to_lfe {
            1.0
        } else if inputs.bypass_lfe {
            0.0
        } else {
            H2_LFE_LEVEL
        };
    }
}

/// The speaker of source channel `c` of a `channels`-channel recording, in
/// the WAVEFORMATEXTENSIBLE order the decoders produce (the order
/// [`fold_coefficients`] reads; quad is FL FR BL BR, the ODST quad route's
/// layout: `odst-quad-route.md`).
fn source_speaker(channels: u16, c: usize) -> Option<Speaker> {
    use Speaker::*;
    let order: &[Speaker] = match channels {
        0 | 1 => &[FrontCenter],
        2 => &[FrontLeft, FrontRight],
        3 => &[FrontLeft, FrontRight, FrontCenter],
        4 => &[FrontLeft, FrontRight, BackLeft, BackRight],
        5 => &[FrontLeft, FrontRight, FrontCenter, BackLeft, BackRight],
        6 => &[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackLeft, BackRight],
        7 => &[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackCenter, BackLeft, BackRight],
        _ => &[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackLeft, BackRight, SideLeft, SideRight],
    };
    order.get(c).copied()
}

/// Where a source speaker plays on `layout`: on itself when the layout has
/// it; a speaker the layout lacks folds onto its nearest pair or side at
/// the measured fold constant [`FOLD_K`] (`device-output.md`: center to
/// both fronts, each surround to its own side; a side to the back of its
/// side; a back center to both backs); the LFE plays only on an LFE
/// speaker (`device-output.md`: the stereo route drops it). Each entry is
/// `(index, gain, side)`, side `-1` left, `1` right, `0` middle.
fn placements(layout: OutputLayout, speaker: Speaker) -> [Option<(usize, f32, i8)>; 2] {
    use Speaker::*;
    let side = |s: Speaker| match s {
        FrontLeft | BackLeft | SideLeft => -1,
        FrontRight | BackRight | SideRight => 1,
        _ => 0,
    };
    let at = |s: Speaker, g: f32| layout.index(s).map(|i| (i, g, side(s)));
    if layout.index(speaker).is_some() {
        return [at(speaker, 1.0), None];
    }
    match speaker {
        FrontCenter => [at(FrontLeft, FOLD_K), at(FrontRight, FOLD_K)],
        SideLeft => [at(BackLeft, FOLD_K).or(at(FrontLeft, FOLD_K)), None],
        SideRight => [at(BackRight, FOLD_K).or(at(FrontRight, FOLD_K)), None],
        BackLeft => [at(SideLeft, FOLD_K).or(at(FrontLeft, FOLD_K)), None],
        BackRight => [at(SideRight, FOLD_K).or(at(FrontRight, FOLD_K)), None],
        BackCenter => [at(BackLeft, FOLD_K), at(BackRight, FOLD_K)],
        LowFrequency | FrontLeft | FrontRight => [None, None],
    }
}

/// A voice's own speaker levels ([`VoiceSpatial::speakers`]: front left,
/// front right, back left, back right), each pinned to `[0, 1]` as the
/// engine's `real_gain_to_decibels` pins the summed level (Halo 2
/// `0x4E2870` → `[−64, 0]` dB, used by the loop tracker `0x4F0D70`); `None`
/// when the voice has none or a level is not finite.
pub fn speaker_levels(spatial: &VoiceSpatial) -> Option<[f32; 4]> {
    let levels = spatial.speakers?;
    levels.iter().all(|g| g.is_finite()).then(|| levels.map(|g| g.clamp(0.0, 1.0)))
}

/// The stereo pair of four speaker levels: each side's front and back
/// at equal power, `√(front² + back²)`. **\[inferred\]** How Halo 2 hands
/// four override levels to a stereo device was not traced (its
/// `AIL_set_sample_channel_levels` path, `0x5D3510`, was read for the LFE
/// only); folding each side's two speakers by power keeps the side's
/// energy.
pub fn override_stereo(levels: [f32; 4]) -> [f32; 2] {
    let [fl, fr, bl, br] = levels;
    [(fl * fl + bl * bl).sqrt(), (fr * fr + br * br).sqrt()]
}

/// The speakers of a voice with its own speaker levels on a layout with
/// rear speakers: each of the four corner speakers plays the source at its
/// level (a mono source on all four; a stereo source's left lane on the
/// left pair and its right lane on the right pair), nothing on the center;
/// Halo 2's LFE rule still applies to a mono voice ([`halo2_lfe`]). A
/// wider source keeps its own speakers (unpanned) scaled by the level of
/// the corner each sits on, the center by the front pair's mean, the LFE
/// unscaled **[inferred]**: no `combine all 3d playback` loop plays a
/// source wider than stereo.
fn override_speakers(output: VoiceOutput, channels: u16, levels: [f32; 4], inputs: &PanInputs, r: &mut Route) {
    let layout = output.layout;
    let corners = [Speaker::FrontLeft, Speaker::FrontRight, Speaker::BackLeft, Speaker::BackRight];
    match channels {
        1 => {
            let mut gains = [0.0; MAX_MIX_CHANNELS];
            if layout == OutputLayout::Stereo {
                let [l, rr] = override_stereo(levels);
                gains[0] = l;
                gains[1] = rr;
            } else {
                for (speaker, g) in corners.into_iter().zip(levels) {
                    if let Some(slot) = layout.index(speaker).and_then(|i| gains.get_mut(i)) {
                        *slot = g;
                    }
                }
                if output.law == PanLaw::Halo2Miles {
                    halo2_lfe(layout, inputs, &mut gains);
                }
            }
            for (row, g) in r.dry.iter_mut().zip(gains) {
                row[0] = g;
            }
        }
        2 => {
            let [l, rr] = override_stereo(levels);
            for (lane, pairs) in [[(Speaker::FrontLeft, levels[0]), (Speaker::BackLeft, levels[2])], [(Speaker::FrontRight, levels[1]), (Speaker::BackRight, levels[3])]].into_iter().enumerate() {
                if layout == OutputLayout::Stereo {
                    r.dry[lane][lane] = if lane == 0 { l } else { rr };
                    continue;
                }
                for (speaker, g) in pairs {
                    if let Some(row) = layout.index(speaker).and_then(|i| r.dry.get_mut(i)) {
                        row[lane] = g;
                    }
                }
            }
        }
        _ => {
            let lanes = usize::from(channels).min(MAX_MIX_CHANNELS);
            let level = |speaker: Speaker| match speaker {
                Speaker::FrontLeft => levels[0],
                Speaker::FrontRight => levels[1],
                Speaker::BackLeft | Speaker::SideLeft => levels[2],
                Speaker::BackRight | Speaker::SideRight => levels[3],
                Speaker::FrontCenter => 0.5 * (levels[0] + levels[1]),
                Speaker::BackCenter => 0.5 * (levels[2] + levels[3]),
                Speaker::LowFrequency => 1.0,
            };
            for p in 0..lanes {
                let Some(speaker) = source_speaker(channels, p) else { continue };
                for (index, gain, _) in placements(layout, speaker).into_iter().flatten() {
                    if let Some(row) = r.dry.get_mut(index) {
                        row[p] += gain * level(speaker);
                    }
                }
            }
        }
    }
}

/// A voice's routing on a layout with rear speakers: its lanes are the
/// source's own channels (at most eight), unpanned; the room send takes a
/// stereo mix of them and the speakers another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    /// Lanes (source channels) in use.
    pub lanes: usize,
    /// The stereo room send from each lane, `send[side][lane]`: the same
    /// gains the stereo reference applies ([`matrix`], [`fold_coefficients`];
    /// the Wwise stereo panner for Wwise voices), so the rooms hear a voice
    /// the same on every layout.
    pub send: [[f32; MAX_MIX_CHANNELS]; 2],
    /// Each speaker's gain from each lane, `dry[speaker][lane]`.
    pub dry: [[f32; MAX_MIX_CHANNELS]; MAX_MIX_CHANNELS],
}

impl Route {
    /// The straight line between `a` and `b` at `t`.
    #[inline]
    pub fn lerp(a: &Route, b: &Route, t: f32, speakers: usize) -> Route {
        let mut r = *b;
        let lanes = b.lanes.min(MAX_MIX_CHANNELS);
        let line = |out: &mut [f32; MAX_MIX_CHANNELS], from: &[f32; MAX_MIX_CHANNELS], to: &[f32; MAX_MIX_CHANNELS]| {
            for ((x, &f), &g) in out.iter_mut().zip(from).zip(to).take(lanes) {
                *x = f + (g - f) * t;
            }
        };
        for (rs, (sa, sb)) in r.send.iter_mut().zip(a.send.iter().zip(&b.send)) {
            line(rs, sa, sb);
        }
        for (rd, (da, db)) in r.dry.iter_mut().zip(a.dry.iter().zip(&b.dry)).take(speakers.min(MAX_MIX_CHANNELS)) {
            line(rd, da, db);
        }
        r
    }
}

/// The [`Route`] of a voice with neutral [`PanInputs`] ([`route_with`]).
pub fn route(output: VoiceOutput, source_channels: u16, spatial: &VoiceSpatial, rear_gain: f32) -> Route {
    route_with(output, source_channels, spatial, rear_gain, &PanInputs::default())
}

/// The [`Route`] of a voice whose source has `source_channels` channels on
/// `output`, for its spatial values, its Wwise rear gain (`1` for the
/// classic titles) and its [`PanInputs`].
///
/// - Mono: the speakers take [`speaker_gains_with`] when spatialized, the
///   front pair at equal power when not (a first-person or interface sound
///   stays ahead); a Halo 2 voice keeps its LFE rule either way
///   ([`halo2_lfe`]: `0x5D3510` overwrites the LFE in every mode).
/// - Stereo: left on front left, right on front right (a bed is never split
///   into positional emitters); spatialized, [`balance`] scales each side.
/// - Wider: each channel on its own speaker ([`placements`]); spatialized,
///   each side takes its balance and the middle the two sides' power mean.
///   The ODST quad route is this: a quad recording's four lanes on 5.1
///   speakers 0, 1, 4, 5 at unity, nothing on the center or LFE
///   (`odst-quad-route.md`, `0x1407865f0`).
///
/// The rear gain multiplies the back pair (Wwise output slots 3 and 4;
/// `crate::wwise::runtime::VoiceSpatialMix::rear_gain`).
pub fn route_with(output: VoiceOutput, source_channels: u16, spatial: &VoiceSpatial, rear_gain: f32, inputs: &PanInputs) -> Route {
    let layout = output.layout;
    // The class's LFE routing (`VoiceSpatial::lfe`) joins the voice's own.
    let merged = PanInputs {
        send_to_lfe: inputs.send_to_lfe || spatial.lfe.send_to_lfe,
        bypass_lfe: inputs.bypass_lfe || spatial.lfe.bypass_lfe,
        lfe_gain: inputs.lfe_gain * if spatial.lfe.gain.is_finite() { spatial.lfe.gain.max(0.0) } else { 1.0 },
        ..*inputs
    };
    let inputs = &merged;
    let channels = source_channels.max(1);
    let lanes = usize::from(channels).min(MAX_MIX_CHANNELS);
    let mut r = Route { lanes, send: [[0.0; MAX_MIX_CHANNELS]; 2], dry: [[0.0; MAX_MIX_CHANNELS]; MAX_MIX_CHANNELS] };
    // The room send: the stereo reference's gains.
    let m = if channels == 1 && spatial.spatialized && output.law == PanLaw::Wwise {
        wwise_stereo_gains(spatial.direction)
    } else {
        stereo_matrix(output.law, channels, spatial)
    };
    match channels {
        1 => {
            r.send[0][0] = m[0];
            r.send[1][0] = m[1];
        }
        2 => {
            r.send[0][0] = m[0];
            r.send[1][1] = m[1];
        }
        _ => {
            for (p, &(cl, cr)) in fold_coefficients(channels).iter().enumerate().take(lanes) {
                r.send[0][p] = cl * m[0];
                r.send[1][p] = cr * m[1];
            }
        }
    }
    // The speakers.
    if let Some(levels) = speaker_levels(spatial) {
        override_speakers(output, channels, levels, inputs, &mut r);
    } else if channels == 1 {
        let gains = if spatial.spatialized && output.law == PanLaw::DirectSound {
            directsound_speaker_gains(layout, spatial.direction, spatial.distance)
        } else if spatial.spatialized {
            speaker_gains_with(layout, output.law, spatial.direction, inputs)
        } else {
            let mut ahead = speaker_gains(layout, PanLaw::EqualPower, [1.0, 0.0, 0.0]);
            if output.law == PanLaw::Halo2Miles {
                halo2_lfe(layout, inputs, &mut ahead);
            }
            ahead
        };
        for (row, g) in r.dry.iter_mut().zip(gains) {
            row[0] = g;
        }
    } else {
        let [bl, br] = if spatial.spatialized { balance(position(spatial.direction)) } else { [1.0, 1.0] };
        let middle = ((bl * bl + br * br) * 0.5).sqrt();
        for p in 0..lanes {
            let Some(speaker) = source_speaker(channels, p) else { continue };
            for (index, gain, side) in placements(layout, speaker).into_iter().flatten() {
                let b = match side {
                    -1 => bl,
                    1 => br,
                    _ => middle,
                };
                if let Some(row) = r.dry.get_mut(index) {
                    row[p] += gain * b;
                }
            }
        }
    }
    let rear = if rear_gain.is_finite() { rear_gain.max(0.0) } else { 1.0 };
    if rear != 1.0 {
        for speaker in [Speaker::BackLeft, Speaker::BackRight] {
            if let Some(row) = layout.index(speaker).and_then(|i| r.dry.get_mut(i)) {
                for g in row.iter_mut() {
                    *g *= rear;
                }
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spatial_at(direction: [f32; 3]) -> VoiceSpatial {
        VoiceSpatial { spatialized: true, direction, ..VoiceSpatial::default() }
    }

    fn energy(gains: &[f32]) -> f32 {
        gains.iter().map(|g| g * g).sum()
    }

    /// Pairwise panning keeps the power at every azimuth on every
    /// surround layout, and a source on a speaker plays on it alone.
    #[test]
    fn pairwise_panning_keeps_the_power() {
        for layout in [OutputLayout::Quad, OutputLayout::Surround51, OutputLayout::Surround71] {
            for step in 0..72 {
                let a = (step as f32 * 5.0 - 180.0).to_radians();
                let g = pairwise_gains(layout, [a.cos(), a.sin(), 0.0]);
                assert!((energy(&g) - 1.0).abs() < 1e-5, "{layout:?} at {}°: {g:?}", step * 5);
                if let Some(c) = layout.index(Speaker::FrontCenter) {
                    assert_eq!(g[c], 0.0, "no spatial source on the center");
                }
                if let Some(c) = layout.lfe() {
                    assert_eq!(g[c], 0.0, "no spatial source on the LFE");
                }
            }
        }
        // Behind on 5.1: the back pair alone, equally.
        let g = pairwise_gains(OutputLayout::Surround51, [-1.0, 0.0, 0.0]);
        assert!((g[4] - FOLD_K).abs() < 1e-5 && (g[5] - FOLD_K).abs() < 1e-5, "{g:?}");
        assert!(g[0].abs() < 1e-6 && g[1].abs() < 1e-6);
        // On the 7.1 left side speaker.
        let g = pairwise_gains(OutputLayout::Surround71, [0.0, 1.0, 0.0]);
        assert!((g[6] - 1.0).abs() < 1e-5, "{g:?}");
        // Quad front left at 45°.
        let g = pairwise_gains(OutputLayout::Quad, [1.0, 1.0, 0.0]);
        assert!((g[0] - 1.0).abs() < 1e-5, "{g:?}");
    }

    /// spatial.md (`0x180181ED4`): a source on a diagonal gives 1 there,
    /// 0.5 on both neighbours and 0 opposite; on 5.1 the corners are
    /// speakers 0, 1, 4 and 5 and the center and LFE stay silent.
    #[test]
    fn halo3_lane_gains_land_on_the_51_corners() {
        let d = [1.0, 1.0, 0.0];
        let [fl, fr, bl, br] = halo3_diagonal_gains(d);
        assert!((fl - 1.0).abs() < 1e-6 && (fr - 0.5).abs() < 1e-6 && (bl - 0.5).abs() < 1e-6 && br.abs() < 1e-6);
        let g = speaker_gains(OutputLayout::Surround51, PanLaw::Halo3Diagonal, d);
        assert_eq!(&g[..6], &[fl, fr, 0.0, 0.0, bl, br]);
        let g = speaker_gains(OutputLayout::Quad, PanLaw::Halo3Diagonal, [-1.0, -1.0, 0.0]);
        assert!((g[3] - 1.0).abs() < 1e-6 && g[0].abs() < 1e-6, "{g:?}");
        // Straight ahead: each front speaker 1 − (2 − √2)/4, each back
        // one 1 − (2 + √2)/4.
        let [fl, fr, bl, br] = halo3_diagonal_gains([1.0, 0.0, 0.0]);
        let front = 1.0 - (2.0 - std::f32::consts::SQRT_2) / 4.0;
        let back = 1.0 - (2.0 + std::f32::consts::SQRT_2) / 4.0;
        assert!((fl - front).abs() < 1e-6 && (fr - front).abs() < 1e-6);
        assert!((bl - back).abs() < 1e-6 && (br - back).abs() < 1e-6);
        // The stereo reference is unchanged by the law.
        assert_eq!(speaker_gains(OutputLayout::Stereo, PanLaw::Halo3Diagonal, d), speaker_gains(OutputLayout::Stereo, PanLaw::EqualPower, d));
    }

    /// odst-quad-route.md: a quad recording's four lanes reach the 5.1
    /// speakers 0, 1, 4 and 5 at unity, nothing else; on quad, its own.
    #[test]
    fn a_quad_source_keeps_its_four_lanes() {
        let output = VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::EqualPower };
        let r = route(output, 4, &VoiceSpatial::default(), 1.0);
        assert_eq!(r.lanes, 4);
        for (speaker, lane) in [(0usize, 0usize), (1, 1), (4, 2), (5, 3)] {
            assert_eq!(r.dry[speaker][lane], 1.0);
        }
        let total: f32 = r.dry.iter().flat_map(|row| row.iter()).sum();
        assert_eq!(total, 4.0, "nothing on center or LFE");
        let q = route(VoiceOutput { layout: OutputLayout::Quad, law: PanLaw::EqualPower }, 4, &VoiceSpatial::default(), 1.0);
        for (lane, row) in q.dry.iter().enumerate().take(4) {
            assert_eq!(row[lane], 1.0);
        }
        // A 5.1 source on quad: center to both fronts at K, LFE dropped.
        let f = route(VoiceOutput { layout: OutputLayout::Quad, law: PanLaw::EqualPower }, 6, &VoiceSpatial::default(), 1.0);
        assert_eq!(f.dry[0][2], FOLD_K);
        assert_eq!(f.dry[1][2], FOLD_K);
        assert!(f.dry.iter().all(|row| row[3] == 0.0));
        assert_eq!(f.dry[2][4], 1.0);
        // A 5.1 source on 5.1 keeps its LFE on the LFE speaker.
        let s = route(output, 6, &VoiceSpatial::default(), 1.0);
        assert_eq!(s.dry[3][3], 1.0);
    }

    /// A stereo bed stays on the front pair; a mono voice's speakers keep
    /// the power; the room send matches the stereo reference's gains.
    #[test]
    fn routes_keep_beds_in_front_and_the_send_as_stereo() {
        for layout in [OutputLayout::Quad, OutputLayout::Surround51, OutputLayout::Surround71] {
            let output = VoiceOutput { layout, law: PanLaw::EqualPower };
            let bed = route(output, 2, &VoiceSpatial::default(), 1.0);
            assert_eq!(bed.dry[0][0], 1.0);
            assert_eq!(bed.dry[1][1], 1.0);
            assert_eq!(bed.dry.iter().map(|row| row[0] + row[1]).sum::<f32>(), 2.0);
            for d in [[1.0, 0.3, 0.0], [-0.2, -1.0, 0.0], [-1.0, 0.1, 0.5]] {
                let spatial = spatial_at(d);
                let r = route(output, 1, &spatial, 1.0);
                let speakers: Vec<f32> = r.dry.iter().map(|row| row[0]).collect();
                assert!((energy(&speakers) - 1.0).abs() < 1e-5, "{layout:?} {d:?}");
                let m = matrix(1, &spatial);
                assert_eq!([r.send[0][0], r.send[1][0]], m);
            }
            // Not spatialized: ahead.
            let r = route(output, 1, &VoiceSpatial::default(), 1.0);
            assert!((r.dry[0][0] - FOLD_K).abs() < 1e-6 && (r.dry[1][0] - FOLD_K).abs() < 1e-6);
        }
    }

    /// The Wwise speaker-matrix callback's rear gain (0.7, research wave 9
    /// g0:44) scales the back pair only; the Wwise send keeps the measured
    /// stereo panner.
    #[test]
    fn the_wwise_rear_gain_scales_the_back_pair() {
        let output = VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::Wwise };
        let spatial = spatial_at([-1.0, 0.2, 0.0]);
        let plain = route(output, 1, &spatial, 1.0);
        let scaled = route(output, 1, &spatial, 0.7);
        for speaker in 0..6 {
            let want = if speaker >= 4 { plain.dry[speaker][0] * 0.7 } else { plain.dry[speaker][0] };
            assert!((scaled.dry[speaker][0] - want).abs() < 1e-6, "speaker {speaker}");
        }
        assert!(plain.dry[4][0] > 0.5, "behind and left: mostly back left");
        assert_eq!([plain.send[0][0], plain.send[1][0]], wwise_stereo_gains([-1.0, 0.2, 0.0]));
    }

    /// Wwise's default speaker angles in table units and the spread
    /// resolution (`0x1413DECB0`, `0x1413DFBC0`).
    #[test]
    fn wwise_speaker_angles_are_the_defaults() {
        assert_eq!(wwise_angle_units(OutputLayout::Quad.mask()), [43, 156, 202]);
        assert_eq!(wwise_angle_units(OutputLayout::Surround51.mask()), [43, 156, 202]);
        assert_eq!(wwise_angle_units(OutputLayout::Surround71.mask()), [43, 128, 202]);
        assert_eq!(wwise_angle_units(0x3), [64, 156, 202]);
        assert_eq!(wwise_resolution([43, 156, 202]), 1.0 / 43.0);
        assert_eq!(wwise_resolution([43, 128, 202]), 1.0 / 43.0);
        // The table's ends: a speaker's own angle plays on it alone; the
        // middle of the front pair splits evenly.
        assert_eq!(wwise_pair_power([43, 156, 202], 2, false, 0), [0.5, 0.5]);
        let [lo, hi] = wwise_pair_power([43, 156, 202], 2, false, 43);
        assert!(lo.abs() < 1e-6 && (hi - 1.0).abs() < 1e-6);
        let [c, f] = wwise_pair_power([43, 156, 202], 2, true, 0);
        assert!((c - 1.0).abs() < 1e-6 && f.abs() < 1e-6, "{c} {f}");
    }

    /// The measured Wwise surround law at fixed azimuths, center % and
    /// spreads: the expected gains come from a float32 port of H4's
    /// `0x1413DE830` (table by its sine recurrence), `0x1413DE3A0` and
    /// `0x1413DF7D0`, in Wwise slot order mapped to the layout. Each
    /// speaker set keeps unit power; the LFE stays silent.
    #[test]
    fn wwise_surround_panner_matches_the_native_law() {
        use OutputLayout::{Quad, Surround51 as S51, Surround71 as S71};
        let at = |deg: f32| {
            let a = deg.to_radians();
            [a.cos(), a.sin(), 0.0]
        };
        // (layout, degrees left, center, spread, gains in layout order)
        let cases: [(OutputLayout, f32, f32, f32, &[f32]); 14] = [
            (S51, 0.0, 0.0, 0.0, &[FOLD_K, FOLD_K, 0.0, 0.0, 0.0, 0.0]),
            (S51, 0.0, 0.5, 0.0, &[0.5, 0.5, FOLD_K, 0.0, 0.0, 0.0]),
            (S51, 0.0, 1.0, 0.0, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            (S51, 45.0, 0.0, 0.0, &[0.962479, 0.0, 0.0, 0.0, 0.271357, 0.0]),
            (S51, 45.0, 1.0, 0.0, &[0.962479, 0.0, 0.0, 0.0, 0.271357, 0.0]),
            (S51, 135.0, 0.0, 0.0, &[0.0, 0.0, 0.0, 0.0, 0.903993, 0.427548]),
            (S51, -60.0, 0.0, 0.0, &[0.0, 0.840680, 0.0, 0.0, 0.0, 0.541532]),
            (S51, 0.0, 0.0, 50.0, &[0.622816, 0.622816, 0.0, 0.0, 0.334814, 0.334814]),
            (S51, 90.0, 0.0, 50.0, &[0.617210, 0.083372, 0.0, 0.0, 0.722519, 0.300111]),
            (S71, 45.0, 0.0, 0.0, &[0.940756, 0.0, 0.0, 0.0, 0.0, 0.0, 0.339083, 0.0]),
            (S71, 135.0, 0.0, 0.0, &[0.0, 0.0, 0.0, 0.0, 0.985337, 0.0, 0.170620, 0.0]),
            (S71, 0.0, 0.0, 100.0, &[0.422730, 0.422730, 0.0, 0.0, 0.397594, 0.397594, 0.404003, 0.404003]),
            (Quad, 90.0, 0.0, 0.0, &[0.363363, 0.0, 0.931648, 0.0]),
            (Quad, 0.0, 1.0, 0.0, &[FOLD_K, FOLD_K, 0.0, 0.0]),
        ];
        for (layout, deg, center, spread, want) in cases {
            let g = wwise_speaker_gains(layout, at(deg), center, spread);
            for (i, &w) in want.iter().enumerate() {
                assert!((g[i] - w).abs() < 2e-4, "{layout:?} {deg}° c{center} s{spread}: speaker {i} {} vs {w} ({g:?})", g[i]);
            }
            assert!(g[want.len()..].iter().all(|&x| x == 0.0));
        }
        for layout in [Quad, S51, S71] {
            for step in 0..72 {
                for (center, spread) in [(0.0, 0.0), (0.5, 0.0), (1.0, 30.0), (0.0, 100.0)] {
                    let g = wwise_speaker_gains(layout, at(step as f32 * 5.0 - 180.0), center, spread);
                    assert!((energy(&g) - 1.0).abs() < 1e-4, "{layout:?} {}° {center} {spread}: {g:?}", step * 5);
                    if let Some(l) = layout.lfe() {
                        assert_eq!(g[l], 0.0, "no LFE from the panner");
                    }
                }
            }
        }
    }

    /// A Wwise voice's route carries the panner and the callback's rear
    /// gain on its speakers, the measured stereo panner on its send.
    #[test]
    fn a_wwise_route_uses_the_surround_panner() {
        let output = VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::Wwise };
        let spatial = spatial_at([1.0, 0.0, 0.0]);
        let inputs = PanInputs { center: 1.0, ..PanInputs::default() };
        let r = route_with(output, 1, &spatial, 1.0, &inputs);
        assert!((r.dry[2][0] - 1.0).abs() < 1e-6 && r.dry[0][0].abs() < 1e-6 && r.dry[1][0].abs() < 1e-6);
        assert_eq!([r.send[0][0], r.send[1][0]], wwise_stereo_gains([1.0, 0.0, 0.0]));
        // The neutral route is the center-less front pair.
        let plain = route(output, 1, &spatial, 1.0);
        assert!((plain.dry[0][0] - FOLD_K).abs() < 1e-5 && plain.dry[2][0] == 0.0);
    }

    /// Halo 3's spatial matrix leaves the center and LFE silent
    /// (`0x1801D513F` / `0x1801D5144`) whatever the class flags.
    #[test]
    fn halo3_spatial_voices_skip_the_center_and_lfe() {
        let inputs = PanInputs { send_to_lfe: true, center: 1.0, ..PanInputs::default() };
        for d in [[1.0, 0.0, 0.0], [0.3, -1.0, 0.2], [-1.0, 0.5, 0.0]] {
            let g = speaker_gains_with(OutputLayout::Surround51, PanLaw::Halo3Diagonal, d, &inputs);
            assert_eq!((g[2], g[3]), (0.0, 0.0), "{g:?}");
        }
    }

    /// Reach: ZEROCENTER always; the LFE only with "send (mono) to lfe"
    /// (REDIRECT_TO_LFE, constant-1 curve), times the class's `send to lfe
    /// gain`.
    #[test]
    fn reach_redirects_to_the_lfe_only_when_asked() {
        let d = [0.2, 1.0, 0.0];
        let plain = speaker_gains_with(OutputLayout::Surround51, PanLaw::ReachX3dAudio, d, &PanInputs::default());
        assert_eq!(plain, pairwise_gains(OutputLayout::Surround51, d));
        assert_eq!((plain[2], plain[3]), (0.0, 0.0));
        let lfe = speaker_gains_with(OutputLayout::Surround71, PanLaw::ReachX3dAudio, d, &PanInputs { send_to_lfe: true, lfe_gain: 0.5, ..PanInputs::default() });
        assert_eq!((lfe[2], lfe[3]), (0.0, 0.5));
        let ring: Vec<f32> = lfe.iter().enumerate().filter(|&(i, _)| i != 3).map(|(_, &g)| g).collect();
        assert!((energy(&ring) - 1.0).abs() < 1e-5);
        // Quad has no LFE to redirect to.
        let q = speaker_gains_with(OutputLayout::Quad, PanLaw::ReachX3dAudio, d, &PanInputs { send_to_lfe: true, ..PanInputs::default() });
        assert_eq!(q, pairwise_gains(OutputLayout::Quad, d));
    }

    /// Halo 2 (`0x5D3510`): a mono voice's LFE is 0.1 on 5.1 and 7.1, 0
    /// with "bypass lfe", the LFE alone at 1 with "send to lfe"; spatial or
    /// not; quad untouched.
    #[test]
    fn halo2_sets_the_lfe_itself() {
        let d = [-0.4, -1.0, 0.0];
        for layout in [OutputLayout::Surround51, OutputLayout::Surround71] {
            let output = VoiceOutput { layout, law: PanLaw::Halo2Miles };
            for spatial in [spatial_at(d), VoiceSpatial::default()] {
                let speakers = |inputs: PanInputs| -> Vec<f32> { route_with(output, 1, &spatial, 1.0, &inputs).dry.iter().map(|row| row[0]).collect() };
                let plain = speakers(PanInputs::default());
                assert_eq!(plain[3], H2_LFE_LEVEL);
                assert_eq!(plain[2], 0.0);
                let ring: Vec<f32> = plain.iter().enumerate().filter(|&(i, _)| i != 3).map(|(_, &g)| g).collect();
                assert!((energy(&ring) - 1.0).abs() < 1e-5);
                assert_eq!(speakers(PanInputs { bypass_lfe: true, ..PanInputs::default() })[3], 0.0);
                let only = speakers(PanInputs { send_to_lfe: true, ..PanInputs::default() });
                assert_eq!(only[3], 1.0);
                assert_eq!(energy(&only), 1.0, "{only:?}");
            }
        }
        let q = speaker_gains_with(OutputLayout::Quad, PanLaw::Halo2Miles, d, &PanInputs { send_to_lfe: true, ..PanInputs::default() });
        assert_eq!(q, pairwise_gains(OutputLayout::Quad, d));
    }

    #[test]
    fn a_class_that_sends_to_the_lfe_reaches_it() {
        // Reach: `send (mono) to lfe` with `send to lfe gain` −12 dB puts the
        // LFE at that gain; Halo 2's `bypass lfe` silences its 0.1 share.
        let out = |law| VoiceOutput { layout: OutputLayout::Surround51, law };
        let lfe = OutputLayout::Surround51.lfe().unwrap();
        let mut spatial = spatial_at([0.0, -1.0, 0.0]);
        let g = 10f32.powf(-12.0 / 20.0);
        spatial.lfe = blam_sim::sound::sound_commands::LfeRoute { send_to_lfe: true, bypass_lfe: false, gain: g };
        let r = route_with(out(PanLaw::ReachX3dAudio), 1, &spatial, 1.0, &PanInputs::default());
        assert!((r.dry[lfe][0] - g).abs() < 1e-6, "{:?}", r.dry);
        let plain = route_with(out(PanLaw::ReachX3dAudio), 1, &spatial_at([0.0, -1.0, 0.0]), 1.0, &PanInputs::default());
        assert_eq!(plain.dry[lfe][0], 0.0);
        let mut bypass = spatial_at([0.0, -1.0, 0.0]);
        bypass.lfe.bypass_lfe = true;
        assert_eq!(route_with(out(PanLaw::Halo2Miles), 1, &bypass, 1.0, &PanInputs::default()).dry[lfe][0], 0.0);
        assert_eq!(route_with(out(PanLaw::Halo2Miles), 1, &spatial_at([0.0, -1.0, 0.0]), 1.0, &PanInputs::default()).dry[lfe][0], H2_LFE_LEVEL);
    }

    #[test]
    fn halo_ce_pans_on_directsound_measured_stereo_levels() {
        // dsound.dll MultiPan3D on stereo (speakers at ±90°): straight ahead
        // is −301 mB on each side; 45° right is L −533 / R −150 mB.
        // Through the device's tenth-of-a-dB volume table.
        let mb = |m: f32| blam_sim::sound::game_sound_spatialization::dsound_amplitude(m as i32);
        let ahead = directsound_speaker_gains(OutputLayout::Stereo, [1.0, 0.0, 0.0], 10.0);
        assert!((ahead[0] - mb(-301.0)).abs() < 1e-5 && (ahead[1] - mb(-301.0)).abs() < 1e-5, "{ahead:?}");
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let right = directsound_speaker_gains(OutputLayout::Stereo, [h, -h, 0.0], 10.0);
        assert!((right[0] - mb(-533.0)).abs() < 1e-5 && (right[1] - mb(-150.0)).abs() < 1e-5, "{right:?}");
        // The LFE is never picked.
        let wide = directsound_speaker_gains(OutputLayout::Surround51, [h, -h, 0.0], 10.0);
        assert_eq!(wide[OutputLayout::Surround51.lfe().unwrap()], 0.0);
    }

    #[test]
    fn titles_pick_their_laws_and_the_spread_reads_level_distance() {
        assert_eq!(PanLaw::for_game(Some(GameId::Halo2)), PanLaw::Halo2Miles);
        assert_eq!(PanLaw::for_game(Some(GameId::HaloReach)), PanLaw::ReachX3dAudio);
        assert_eq!(PanLaw::for_game(Some(GameId::Halo3)), PanLaw::Halo3Diagonal);
        assert_eq!(PanLaw::for_game(Some(GameId::Halo2Amp)), PanLaw::Wwise);
        assert_eq!(PanLaw::for_game(Some(GameId::HaloCe)), PanLaw::DirectSound);
        assert_eq!(PanLaw::for_game(Some(GameId::Halo3Odst)), PanLaw::EqualPower);
        assert!((horizontal_distance(10.0, [1.0, 0.0, 1.0]) - 10.0 * FOLD_K).abs() < 1e-5);
        assert_eq!(horizontal_distance(4.0, [0.0, 0.0, 0.0]), 4.0);
        assert_eq!(horizontal_distance(4.0, [0.0, 0.0, 1.0]), 0.0);
    }

    #[test]
    fn equal_power_keeps_power() {
        for i in -10..=10 {
            let [l, r] = equal_power(i as f32 / 10.0);
            assert!((l * l + r * r - 1.0).abs() < 1e-5);
        }
        let [l, r] = equal_power(1.0);
        assert!((l - 1.0).abs() < 1e-6 && r.abs() < 1e-6);
    }

    #[test]
    fn left_is_positive_y() {
        assert!(position([0.0, 1.0, 0.0]) > 0.99);
        assert!(position([0.0, -1.0, 0.0]) < -0.99);
        assert!(position([1.0, 0.0, 0.0]).abs() < 1e-6);
    }

    #[test]
    fn stereo_balance_is_unity_centered() {
        let [l, r] = balance(0.0);
        assert!((l - 1.0).abs() < 1e-6 && (r - 1.0).abs() < 1e-6);
        let [l, r] = balance(1.0);
        assert!((l - 1.0).abs() < 1e-6);
        assert!(r.abs() < 1e-6);
    }

    /// h2amp-motion-impulses.md: a source 45° to the left gives
    /// 0.923880 / 0.382683; turning 180° swaps them; ahead, behind and
    /// straight above are centered. The warped direction reproduces them
    /// through the equal-power law.
    #[test]
    fn wwise_panner_is_linear_in_azimuth() {
        let left45 = [1.0, 1.0, 0.0];
        let [l, r] = wwise_stereo_gains(left45);
        assert!((l - 0.923_880).abs() < 1e-5 && (r - 0.382_683).abs() < 1e-5, "{l} {r}");
        let [l2, r2] = wwise_stereo_gains([-1.0, -1.0, 0.0]);
        assert!((l2 - r).abs() < 1e-5 && (r2 - l).abs() < 1e-5);
        for d in [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
            let [l, r] = wwise_stereo_gains(d);
            assert!((l - r).abs() < 1e-6);
        }
        let mut spatial = VoiceSpatial { spatialized: true, direction: wwise_pan_direction(left45), ..VoiceSpatial::default() };
        let [ml, mr] = matrix(1, &spatial);
        assert!((ml - 0.923_880).abs() < 1e-4 && (mr - 0.382_683).abs() < 1e-4, "{ml} {mr}");
        spatial.direction = wwise_pan_direction([0.0, -1.0, 0.0]);
        let [ml, mr] = matrix(1, &spatial);
        assert!(ml.abs() < 1e-3 && (mr - 1.0).abs() < 1e-3);
    }

    #[test]
    fn surround_drops_lfe() {
        let fold = fold_coefficients(6);
        assert_eq!(fold[3], (0.0, 0.0));
        assert_eq!(fold[2], (FOLD_K, FOLD_K));
    }

    /// A voice with its own speaker levels (a Halo 2 combined loop,
    /// `0x4F0D70`) plays them on the four corners, pinned to `[0, 1]`,
    /// whatever its direction; the stereo reference folds each side's pair
    /// by power; Halo 2's LFE rule still applies on 5.1.
    #[test]
    fn speaker_levels_replace_panning() {
        let levels = [0.25, 0.5, 1.5, 0.0];
        let spatial = VoiceSpatial { spatialized: false, direction: [0.0, 1.0, 0.0], speakers: Some(levels), ..VoiceSpatial::default() };
        let quad = route(VoiceOutput { layout: OutputLayout::Quad, law: PanLaw::Halo2Miles }, 1, &spatial, 1.0);
        let at = |layout: OutputLayout, speaker: Speaker, r: &Route| r.dry[layout.index(speaker).expect("speaker")][0];
        assert_eq!(at(OutputLayout::Quad, Speaker::FrontLeft, &quad), 0.25);
        assert_eq!(at(OutputLayout::Quad, Speaker::FrontRight, &quad), 0.5);
        assert_eq!(at(OutputLayout::Quad, Speaker::BackLeft, &quad), 1.0, "pinned at 0 dB");
        assert_eq!(at(OutputLayout::Quad, Speaker::BackRight, &quad), 0.0);
        let five = route(VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::Halo2Miles }, 1, &spatial, 1.0);
        assert_eq!(at(OutputLayout::Surround51, Speaker::FrontCenter, &five), 0.0);
        assert_eq!(at(OutputLayout::Surround51, Speaker::LowFrequency, &five), H2_LFE_LEVEL);
        let [l, r] = matrix(1, &spatial);
        assert!((l - (0.25f32 * 0.25 + 1.0).sqrt()).abs() < 1e-6 && (r - 0.5).abs() < 1e-6, "{l} {r}");
        // A stereo source: each lane on its side's pair.
        let stereo = route(VoiceOutput { layout: OutputLayout::Quad, law: PanLaw::Halo2Miles }, 2, &spatial, 1.0);
        let row = |speaker: Speaker| stereo.dry[OutputLayout::Quad.index(speaker).expect("speaker")];
        assert_eq!((row(Speaker::FrontLeft)[0], row(Speaker::FrontLeft)[1]), (0.25, 0.0));
        assert_eq!((row(Speaker::BackRight)[0], row(Speaker::BackRight)[1]), (0.0, 0.0));
        assert_eq!((row(Speaker::FrontRight)[0], row(Speaker::FrontRight)[1]), (0.0, 0.5));
    }
}
