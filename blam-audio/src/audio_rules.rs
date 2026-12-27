//! What differs between the games' mixers, one row per game.
//!
//! The code that carries out a rule reads its field and never asks which
//! game it plays for. Each field says where the rule was read in the games;
//! a row only says who has it. What the sound world decides (admission,
//! distances, which recording plays) is `blam-sim`'s and not in here.

use blam_tags::game::GameId;

use crate::mix::pan::PanLaw;
use crate::session::{Exhaustion, H2_PLATFORM_SOURCES, H2_SOUND_SOURCES, H3_STOP_RAMP_MS, PhysicalPolicy};

/// What differs between the games' mixers.
#[derive(Clone, Copy, Debug)]
pub struct AudioRules {
    /// What a ready request does when no physical source is free.
    ///
    /// - Halo 3: the PC DLL's 44 / 44 / 21 / 14 sources (123;
    ///   h3-capacity.md, the platform source builder `0x1801D95E0`); "five
    ///   additional equal challengers, one per type, were refused with
    ///   reason 7".
    /// - ODST: retry, pools unmeasured (voice-onset.md).
    /// - Halo 2: stop, with the tag-test build's 128 / 100 / 28 Miles
    ///   sources for mono / stereo / quad ([`H2_PLATFORM_SOURCES`], init
    ///   `0x48EE30`, search `0x42BAE0`) and its 384-datum sound pool
    ///   ([`H2_SOUND_SOURCES`], [`PhysicalPolicy::sources`]).
    /// - Reach: stop, pools unmeasured (the tested ranges were fixture
    ///   inputs, `[30, 33)`), so only its logical admission in blam-sim
    ///   limits it; over the host slots it virtualizes.
    /// - The others have no measured rule.
    pub physical: PhysicalPolicy,
    /// A looping request keeps the fade of its body from one queued
    /// permutation to the next: Halo CE promotes the next buffer on the same
    /// channel, and Halo 2 keeps its fade across linked permutations
    /// (`0x432530` restarts it).
    pub body_fade: bool,
    /// How long a started voice fades when it is stopped, milliseconds; 0: it
    /// stops at once ([`H3_STOP_RAMP_MS`]). The other games' stops were not
    /// read for this rule.
    pub stop_ramp_ms: f32,
    /// Starts are taken in at the scans of the game's sound update, every 33
    /// ms, not on their own frame (`0x40B4A0`,
    /// [`ce_scan_frame`](crate::session::ce_scan_frame)).
    pub scan_frame: bool,
    /// Halo 2 Anniversary's differences from Halo 4 inside the Wwise
    /// runtime: its speaker-matrix callback (`0x1403496A0`) scales the
    /// user-defined aux send as well as the game-defined one, where Halo 4's
    /// (`0x14034C500`) scales the game-defined one only.
    pub h2amp: bool,
    /// A change of the master gain moves `(2 * (i / 4) + i mod 4) / 1024` of
    /// the way in its first block, not in a straight line (control-pcm.md:
    /// the M10 master fade matched the submitted samples within 3.4e-6).
    pub master_ramp: bool,
    /// How a classic voice is laid onto the speakers. ODST's routine
    /// `0x14056F3A0` has Halo 3's branch beside an exponential one, and which
    /// of them runs was not traced (spatial.md), so ODST keeps equal power;
    /// Halo CE's law is DirectSound's.
    pub pan: PanLaw,
    pub reverb: ReverbRules,
}

/// What differs between the games' rooms.
#[derive(Clone, Copy, Debug)]
pub struct ReverbRules {
    /// The backend takes levels in whole hundredths of a decibel, delays in
    /// whole milliseconds, diffusion in fifteenths and density in percent
    /// (ODST `0x140788610` to `0x1407878F0`, the 57-byte parameter
    /// structure; 37 of 37 environments).
    pub hundredths: bool,
    /// The backend takes the room and reflections levels as controls from 0
    /// to 1 (Halo 2 `0x48DB60`, slice `0x48E35D` to `0x48E4A6`, 175 weighted
    /// pairs from all 35 environments).
    pub normalized: bool,
    /// A room that already sounds moves to new levels over the
    /// environment's transition time; elsewhere it takes them at once.
    pub slews: bool,
    /// The gains of a room's lanes are constant per update and step at it
    /// (h3-guardian-wet.md: the wet output matched the room buffers times
    /// the native gains with zero error); elsewhere they move over the step.
    pub steps_lanes: bool,
    /// A room is heard from the directions its slot names. Halo 2 writes the
    /// azimuth image (`0x44FFC0` to `0x430E40`, stored by `0x48F310`), but
    /// nothing in the MCC build reads it: its backend drives one master
    /// reverb, so its rooms are heard all around.
    pub directional: bool,
}

/// No rule of its own: rooms as the crate maps them, equal power, a straight
/// master ramp, and silent voices instead of refused ones.
const NEUTRAL: AudioRules = AudioRules {
    physical: PhysicalPolicy { exhaustion: Exhaustion::Virtualize, pools: None, sources: None },
    body_fade: false,
    stop_ramp_ms: 0.0,
    scan_frame: false,
    h2amp: false,
    master_ramp: false,
    pan: PanLaw::EqualPower,
    reverb: ReverbRules { hundredths: false, normalized: false, slews: false, steps_lanes: false, directional: true },
};

static NEUTRAL_RULES: AudioRules = NEUTRAL;

static HALO_CE: AudioRules = AudioRules { body_fade: true, scan_frame: true, pan: PanLaw::DirectSound, ..NEUTRAL };

static HALO_2: AudioRules = AudioRules {
    physical: PhysicalPolicy { exhaustion: Exhaustion::Stop, pools: Some(H2_PLATFORM_SOURCES), sources: Some(H2_SOUND_SOURCES) },
    body_fade: true,
    pan: PanLaw::Halo2Miles,
    reverb: ReverbRules { normalized: true, directional: false, ..NEUTRAL.reverb },
    ..NEUTRAL
};

static HALO_3: AudioRules = AudioRules {
    physical: PhysicalPolicy { exhaustion: Exhaustion::Stop, pools: Some([44, 44, 21, 14]), sources: None },
    stop_ramp_ms: H3_STOP_RAMP_MS,
    pan: PanLaw::Halo3Diagonal,
    reverb: ReverbRules { steps_lanes: true, ..NEUTRAL.reverb },
    ..NEUTRAL
};

static HALO_3_ODST: AudioRules = AudioRules {
    physical: PhysicalPolicy { exhaustion: Exhaustion::Retry, pools: None, sources: None },
    reverb: ReverbRules { hundredths: true, ..NEUTRAL.reverb },
    ..NEUTRAL
};

static HALO_REACH: AudioRules = AudioRules {
    physical: PhysicalPolicy { exhaustion: Exhaustion::Stop, pools: None, sources: None },
    pan: PanLaw::ReachX3dAudio,
    reverb: ReverbRules { slews: true, ..NEUTRAL.reverb },
    ..NEUTRAL
};

static HALO_4: AudioRules = AudioRules { master_ramp: true, pan: PanLaw::Wwise, ..NEUTRAL };

static HALO_2_AMP: AudioRules = AudioRules { h2amp: true, pan: PanLaw::Wwise, ..NEUTRAL };

impl AudioRules {
    /// The rules of `game`. `None`: a world whose game is not named keeps
    /// the neutral behavior. Campaign Evolved and Halo 5 have no sound world
    /// here and no measured rule either.
    pub fn of(game: Option<GameId>) -> &'static AudioRules {
        match game {
            Some(GameId::HaloCe) => &HALO_CE,
            Some(GameId::Halo2) => &HALO_2,
            Some(GameId::Halo2Amp) => &HALO_2_AMP,
            Some(GameId::Halo3) => &HALO_3,
            Some(GameId::Halo3Odst) => &HALO_3_ODST,
            Some(GameId::HaloReach) => &HALO_REACH,
            Some(GameId::Halo4) => &HALO_4,
            Some(GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => &NEUTRAL_RULES,
        }
    }
}
