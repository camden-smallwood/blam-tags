//! Typed, version-checked Wwise HIRC records (SoundBank version 88: Halo 4).
//!
//! [`super::hirc`] keeps one object per id and follows Play actions only,
//! which is enough to audition media. A runtime needs the whole record: action
//! scope, delay and fade, container modes and playlists, switch packages,
//! layer curves, the actor-mixer and bus ancestry with their properties,
//! state groups and RTPC curves, and the music hierarchy. This module reads
//! every field of those records, by field, and keeps every copy of an object
//! with the bank it came from.
//!
//! # Layouts
//!
//! Ported from the research reader `docs/preview-audio-research/bank88.py`
//! (actor-mixer branches) and `music88.py` (types 10–13), whose layouts were
//! cross-checked against wwiser 9412b38 (`wparser.py`, `wdefs.py`) and the
//! native `halo4_tag_test` readers (`wwise-runtime.md`, `music-runtime.md`).
//! The other layouts here (state, bus, auxiliary and feedback bus, effect
//! share sets and custom effects, and every action kind except Seek) were
//! measured the same way: on the H4 MCC shared + English (US) packages, all
//! 617 version-88 banks, every record of those types is consumed to its exact
//! end. A record whose fields do not end exactly at its size is reported and
//! kept as [`HircObject::Unparsed`], never half-trusted.
//!
//! # Versions
//!
//! Only version 88 is read ([`SUPPORTED_BANK_VERSION`]). Other versions are
//! refused with [`HircDiagnosticKind::UnsupportedVersion`] rather than read
//! with the wrong widths (a v150 Campaign Evolved bank read as v88 is silent,
//! not loud; see [`super::hirc`]). Halo 2 Anniversary's bank version is not
//! established: the research had no H2AMP packages (`wwise.md`, "H2AMP asset
//! limit"), so a bank from it is read only if it really is version 88.
//!
//! Every node record ends with a feedback bus id that Wwise writes only when
//! the bank header's feedback flag is set. All 617 H4 banks set it (`BKHD`
//! +12 is 1), so it is always read; a bank without it would report every node
//! as [`HircDiagnosticKind::TrailingBytes`], not misread silently.

use std::collections::{HashMap, HashSet};
use std::fmt;

/// The one SoundBank version these layouts are verified for (Halo 4).
pub const SUPPORTED_BANK_VERSION: u32 = 88;

/// Declare a fieldless enum read from a stored integer, with an `Unknown`
/// variant that keeps any value outside the documented set.
macro_rules! raw_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident: $repr:ty {
            $( $(#[$vmeta:meta])* $variant:ident = $value:literal, )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $( $(#[$vmeta])* $variant, )+
            /// A value outside the documented set, kept as read.
            Unknown($repr),
        }

        impl $name {
            /// The variant for a stored value; anything else is `Unknown`.
            pub fn from_raw(raw: $repr) -> Self {
                match raw {
                    $( $value => Self::$variant, )+
                    other => Self::Unknown(other),
                }
            }

            /// The stored value.
            pub fn raw(self) -> $repr {
                match self {
                    $( Self::$variant => $value, )+
                    Self::Unknown(other) => other,
                }
            }
        }
    };
}

raw_enum! {
    /// The HIRC object type byte, as numbered in v88 banks (wwiser `wdefs.py`).
    pub enum HircType: u8 {
        State = 1,
        Sound = 2,
        Action = 3,
        Event = 4,
        RandomSequence = 5,
        Switch = 6,
        ActorMixer = 7,
        Bus = 8,
        Layer = 9,
        MusicSegment = 10,
        MusicTrack = 11,
        MusicSwitch = 12,
        MusicRandomSequence = 13,
        Attenuation = 14,
        DialogueEvent = 15,
        FeedbackBus = 16,
        FeedbackNode = 17,
        FxShareSet = 18,
        FxCustom = 19,
        AuxiliaryBus = 20,
        Lfo = 21,
        Envelope = 22,
    }
}

raw_enum! {
    /// A curve segment's shape, used by RTPC, attenuation and automation
    /// graph points and by fade curves. Evaluation: `wwise-runtime.md` §5
    /// (`0x1413802E0`); the left key's shape applies, 9 holds, 4 is linear.
    pub enum CurveShape: u32 {
        Log3 = 0,
        Sine = 1,
        Log1 = 2,
        InvSCurve = 3,
        Linear = 4,
        SCurve = 5,
        Exp1 = 6,
        SineRecip = 7,
        Exp3 = 8,
        Constant = 9,
    }
}

raw_enum! {
    /// How a curve's Y values are scaled. Attenuation volume tables are
    /// converted once at load by this value (`wwise-runtime.md` §5).
    pub enum CurveScaling: u8 {
        None = 0,
        Unsupported = 1,
        Db = 2,
        Log = 3,
        DbToLinear = 4,
    }
}

raw_enum! {
    /// Where a source's media lives (`AkBankSourceData` stream type).
    pub enum StreamType: u32 {
        /// In a bank's `DATA` chunk, indexed by `DIDX`.
        Embedded = 0,
        /// A loose `.wem` in the stream package.
        Streamed = 1,
        /// Streamed, with a prefix held in memory.
        PrefetchStreamed = 2,
    }
}

raw_enum! {
    /// The plugin type: the low four bits of a plugin id.
    pub enum PluginType: u8 {
        None = 0,
        Codec = 1,
        Source = 2,
        Effect = 3,
        MotionDevice = 4,
        MotionSource = 5,
    }
}

raw_enum! {
    /// A codec plugin's id: the high 16 bits of a codec plugin id. H4 uses
    /// Vorbis (`0x00040001`), PCM (`0x00010001`) and external sources
    /// (`0x00080001`).
    pub enum Codec: u16 {
        Pcm = 1,
        Adpcm = 2,
        Xma = 3,
        Vorbis = 4,
        WiiAdpcm = 5,
        PcmEx = 7,
        ExternalSource = 8,
        Xwma = 9,
        Aac = 10,
    }
}

raw_enum! {
    /// What an action does: the high byte of its 16-bit action type.
    pub enum ActionKind: u8 {
        Stop = 0x01,
        Pause = 0x02,
        Resume = 0x03,
        Play = 0x04,
        PlayAndContinue = 0x05,
        Mute = 0x06,
        Unmute = 0x07,
        SetPitch = 0x08,
        ResetPitch = 0x09,
        SetVolume = 0x0A,
        ResetVolume = 0x0B,
        SetBusVolume = 0x0C,
        ResetBusVolume = 0x0D,
        SetLpf = 0x0E,
        ResetLpf = 0x0F,
        UseState = 0x10,
        UnuseState = 0x11,
        SetState = 0x12,
        SetGameParameter = 0x13,
        ResetGameParameter = 0x14,
        StopEvent = 0x15,
        PauseEvent = 0x16,
        ResumeEvent = 0x17,
        Duck = 0x18,
        SetSwitch = 0x19,
        BypassFx = 0x1A,
        ResetBypassFx = 0x1B,
        Break = 0x1C,
        Trigger = 0x1D,
        Seek = 0x1E,
    }
}

raw_enum! {
    /// Which objects an action selects: its scope byte without the
    /// game-object bit. `0x0103` stops the target on the posting emitter,
    /// `0x0102` everywhere, `0x0105` everything on the emitter and `0x0108`
    /// everything except a list (`wwise-runtime.md` §6).
    pub enum ScopeSelection: u8 {
        /// No element (switch, trigger and similar actions).
        None = 0,
        /// The action's target.
        Target = 2,
        /// Every object.
        All = 4,
        /// Every object except the action's exception list.
        AllExcept = 8,
    }
}

raw_enum! {
    /// How a Set action's value combines with the target's own.
    pub enum ValueMeaning: u8 {
        Default = 0,
        Independent = 1,
        Offset = 2,
    }
}

raw_enum! {
    /// A random/sequence container's play mode.
    pub enum PlayMode: u8 {
        Random = 0,
        Sequence = 1,
    }
}

raw_enum! {
    /// A random container's pick rule (`wwise-runtime.md` §1).
    pub enum RandomMode: u8 {
        Standard = 0,
        Shuffle = 1,
    }
}

raw_enum! {
    /// How a continuous container moves to its next child
    /// (`wwise-runtime.md` §2, "Container interval").
    pub enum TransitionMode: u8 {
        Disabled = 0,
        CrossFadeAmplitude = 1,
        CrossFadePower = 2,
        Delay = 3,
        SampleAccurate = 4,
        TriggerRate = 5,
    }
}

raw_enum! {
    /// Whether a switch container follows a switch group or a state group.
    pub enum SwitchGroupType: u32 {
        Switch = 0,
        State = 1,
    }
}

raw_enum! {
    /// What a continuous switch does with an outgoing child.
    pub enum OnSwitchMode: u32 {
        PlayToEnd = 0,
        Stop = 1,
    }
}

raw_enum! {
    /// Where a virtual voice resumes when it becomes audible again.
    pub enum VirtualQueueBehavior: u8 {
        FromBeginning = 0,
        FromElapsedTime = 1,
        Resume = 2,
    }
}

raw_enum! {
    /// What happens to a voice below the volume threshold.
    pub enum BelowThresholdBehavior: u8 {
        ContinueToPlay = 0,
        KillVoice = 1,
        SetAsVirtualVoice = 2,
        KillIfOneShotElseVirtual = 3,
    }
}

raw_enum! {
    /// A music synchronization point (`music-runtime.md`, "Synchronization
    /// boundaries").
    pub enum SyncType: u32 {
        Immediate = 0,
        NextGrid = 1,
        NextBar = 2,
        NextBeat = 3,
        NextMarker = 4,
        NextUserMarker = 5,
        EntryMarker = 6,
        ExitMarker = 7,
    }
}

raw_enum! {
    /// Where a music transition enters its destination (`music-runtime.md`,
    /// destination modes 0–3).
    pub enum EntryType: u16 {
        EntryMarker = 0,
        SameTime = 1,
        RandomMarker = 2,
        RandomUserMarker = 3,
    }
}

raw_enum! {
    /// How a music track picks its subtrack (`music-runtime.md` step 3).
    pub enum MusicTrackType: u32 {
        Normal = 0,
        Random = 1,
        Sequence = 2,
        Switch = 3,
    }
}

raw_enum! {
    /// A music clip automation lane (`stingers-automation.md`, "Clip
    /// automation").
    pub enum AutomationKind: u32 {
        Volume = 0,
        LowPass = 1,
        FadeIn = 2,
        FadeOut = 3,
    }
}

raw_enum! {
    /// A music playlist group's mode (`music-runtime.md`, "Playlist cursor":
    /// 0/1 advance a sequence cursor, 2/3 pick at random).
    pub enum MusicPlaylistType: u32 {
        ContinuousSequence = 0,
        StepSequence = 1,
        ContinuousRandom = 2,
        StepRandom = 3,
    }
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

/// A property id in an `AkPropBundle` (v88 numbering).
///
/// Named ids are the ones the research and the corpus pin down: the int-typed
/// set (Loop, DelayTime, TransitionTime, DialogueMode) is what `bank88.py`
/// reads as integers, and the observed values fit the names (Volume dB,
/// Pitch cents, LPF 0–100, Priority 0–100, panning ±100, MakeUpGain dB on
/// sounds). Ids 0x1A–0x20 appear only on buses and are left unnamed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PropId(pub u8);

impl PropId {
    pub const VOLUME: Self = Self(0x00);
    pub const LFE: Self = Self(0x01);
    pub const PITCH: Self = Self(0x02);
    pub const LPF: Self = Self(0x03);
    pub const BUS_VOLUME: Self = Self(0x04);
    pub const PRIORITY: Self = Self(0x05);
    pub const PRIORITY_DISTANCE_OFFSET: Self = Self(0x06);
    /// Loop count: 0 loops forever, absent plays once.
    pub const LOOP: Self = Self(0x07);
    pub const FEEDBACK_VOLUME: Self = Self(0x08);
    pub const FEEDBACK_LPF: Self = Self(0x09);
    pub const MUTE_RATIO: Self = Self(0x0A);
    pub const PAN_LR: Self = Self(0x0B);
    pub const PAN_FR: Self = Self(0x0C);
    pub const CENTER_PERCENT: Self = Self(0x0D);
    /// Action delay in milliseconds (`wwise-runtime.md` §2, property 14).
    pub const DELAY_TIME: Self = Self(0x0E);
    /// Action fade in milliseconds (property 15).
    pub const TRANSITION_TIME: Self = Self(0x0F);
    pub const PROBABILITY: Self = Self(0x10);
    pub const DIALOGUE_MODE: Self = Self(0x11);
    pub const USER_AUX_SEND_VOLUME_0: Self = Self(0x12);
    pub const USER_AUX_SEND_VOLUME_1: Self = Self(0x13);
    pub const USER_AUX_SEND_VOLUME_2: Self = Self(0x14);
    pub const USER_AUX_SEND_VOLUME_3: Self = Self(0x15);
    pub const GAME_AUX_SEND_VOLUME: Self = Self(0x16);
    pub const OUTPUT_BUS_VOLUME: Self = Self(0x17);
    pub const OUTPUT_BUS_LPF: Self = Self(0x18);
    /// Node initial delay in seconds (property 25, `wwise-runtime.md` §2).
    pub const INITIAL_DELAY: Self = Self(0x19);
    pub const MAKE_UP_GAIN: Self = Self(0x21);

    /// Whether the value is stored as a signed integer rather than a float
    /// (`bank88.py`: ids 7, 14, 15 and 17).
    pub fn is_integer(self) -> bool {
        matches!(self.0, 0x07 | 0x0E | 0x0F | 0x11)
    }

    /// How [`HircRecords::effective_props`] resolves this property along a
    /// node's ancestry.
    pub fn inheritance(self) -> PropInheritance {
        match self {
            Self::VOLUME | Self::LFE | Self::PITCH | Self::LPF | Self::MAKE_UP_GAIN => PropInheritance::Additive,
            Self::PRIORITY | Self::PRIORITY_DISTANCE_OFFSET => PropInheritance::Priority,
            Self::USER_AUX_SEND_VOLUME_0
            | Self::USER_AUX_SEND_VOLUME_1
            | Self::USER_AUX_SEND_VOLUME_2
            | Self::USER_AUX_SEND_VOLUME_3 => PropInheritance::UserAuxSend,
            Self::GAME_AUX_SEND_VOLUME => PropInheritance::GameAuxSend,
            Self::OUTPUT_BUS_VOLUME | Self::OUTPUT_BUS_LPF => PropInheritance::OutputBus,
            _ => PropInheritance::Own,
        }
    }
}

/// How a property is resolved along a node's actor ancestry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropInheritance {
    /// Relative: the node's value plus every ancestor's (dB, cents, LPF).
    Additive,
    /// Taken from the nearest node that overrides its parent's priority, or
    /// the topmost reached (`wwise-runtime.md` §6, `0x1413B9FC0`).
    Priority,
    /// Taken from the nearest node overriding the user auxiliary sends.
    UserAuxSend,
    /// Taken from the nearest node overriding the game auxiliary sends.
    GameAuxSend,
    /// Taken from the nearest node that sets its own output bus.
    OutputBus,
    /// The node's own value only.
    Own,
}

/// A property value: a float, or a signed integer for [`PropId::is_integer`] ids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropValue {
    Float(f32),
    Int(i32),
}

impl PropValue {
    /// The value as a float (integers convert).
    pub fn as_f32(self) -> f32 {
        match self {
            Self::Float(v) => v,
            Self::Int(v) => v as f32,
        }
    }

    /// The value as an integer (floats truncate toward zero).
    pub fn as_i32(self) -> i32 {
        match self {
            Self::Float(v) => v as i32,
            Self::Int(v) => v,
        }
    }

    fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Self::Int(a.saturating_add(b)),
            (a, b) => Self::Float(a.as_f32() + b.as_f32()),
        }
    }
}

/// A property bundle: values, and the random ranges (min and max offsets)
/// some properties carry, in stored order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Props {
    pub values: Vec<(PropId, PropValue)>,
    pub ranges: Vec<(PropId, PropValue, PropValue)>,
}

impl Props {
    /// A property's value, if the bundle carries it.
    pub fn get(&self, id: PropId) -> Option<PropValue> {
        self.values.iter().find(|(key, _)| *key == id).map(|&(_, value)| value)
    }

    /// A property's value as a float.
    pub fn float(&self, id: PropId) -> Option<f32> {
        self.get(id).map(PropValue::as_f32)
    }

    /// A property's value as an integer.
    pub fn int(&self, id: PropId) -> Option<i32> {
        self.get(id).map(PropValue::as_i32)
    }

    /// A property's random range `(min, max)`, if the bundle carries one.
    pub fn range(&self, id: PropId) -> Option<(PropValue, PropValue)> {
        self.ranges.iter().find(|(key, _, _)| *key == id).map(|&(_, min, max)| (min, max))
    }

    /// Set a value, replacing any earlier one.
    pub fn set(&mut self, id: PropId, value: PropValue) {
        match self.values.iter_mut().find(|(key, _)| *key == id) {
            Some(slot) => slot.1 = value,
            None => self.values.push((id, value)),
        }
    }

    fn add(&mut self, id: PropId, value: PropValue) {
        let summed = self.get(id).map_or(value, |current| current.plus(value));
        self.set(id, summed);
    }
}

/// How many times a sound plays (`Loop` property).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopCount {
    /// Stored 0: loops until stopped.
    Infinite,
    /// Plays this many times; an absent property plays once.
    Plays(i32),
}

fn loop_count_of(props: &Props) -> LoopCount {
    match props.int(PropId::LOOP) {
        Some(0) => LoopCount::Infinite,
        Some(n) => LoopCount::Plays(n),
        None => LoopCount::Plays(1),
    }
}

// ---------------------------------------------------------------------------
// Shared node pieces
// ---------------------------------------------------------------------------

/// One key of a curve: `(x, y)` and the shape of the segment to its right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphPoint {
    pub from: f32,
    pub to: f32,
    pub interpolation: CurveShape,
}

/// The property an RTPC drives (`AkRTPC_ParameterID`, a u32 in v88).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RtpcParameter(pub u32);

impl RtpcParameter {
    pub const VOLUME: Self = Self(0);
    pub const LFE: Self = Self(1);
    pub const PITCH: Self = Self(2);
    pub const LPF: Self = Self(3);
    pub const BUS_VOLUME: Self = Self(4);
    /// A container's transition time, in seconds (`wwise-runtime.md` §2,
    /// "RTPC parameter 5 multiplied by 1,000").
    pub const TRANSITION_TIME: Self = Self(5);
    /// A node's initial delay (`wwise-runtime.md` §2, "RTPC 6").
    pub const INITIAL_DELAY: Self = Self(6);
}

/// One RTPC binding: a game parameter drives a property through a curve.
#[derive(Debug, Clone, PartialEq)]
pub struct Rtpc {
    pub game_parameter_id: u32,
    pub parameter: RtpcParameter,
    pub curve_id: u32,
    pub scaling: CurveScaling,
    pub points: Vec<GraphPoint>,
}

/// One effect slot on a node or bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FxSlot {
    pub index: u8,
    pub fx_id: u32,
    pub is_share_set: bool,
    pub is_rendered: bool,
}

/// A node's effect chain.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeFx {
    pub override_parent: bool,
    /// Bypass bits, present only when the chain has effects.
    pub bypass_bits: u8,
    pub effects: Vec<FxSlot>,
}

/// One vertex of a user-defined 3D path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub duration_ms: i32,
}

/// One path of a user-defined 3D positioning playlist. Stored as two arrays
/// (all offsets, then all ranges), checked on the H4 corpus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathPlaylistItem {
    pub vertices_offset: u32,
    pub vertex_count: u32,
    pub x_range: f32,
    pub y_range: f32,
}

/// User-defined (path) 3D positioning.
#[derive(Debug, Clone, PartialEq)]
pub struct PathPositioning {
    pub path_mode: u32,
    pub looping: bool,
    pub transition_time_ms: i32,
    pub follow_orientation: bool,
    pub vertices: Vec<PathVertex>,
    pub playlist: Vec<PathPlaylistItem>,
}

/// How 3D positions are supplied.
#[derive(Debug, Clone, PartialEq)]
pub enum Positioning3dMode {
    /// From the game's emitters (positioning type `& 3 == 1`).
    GameDefined { dynamic: bool },
    /// From an authored path.
    UserDefined(PathPositioning),
}

/// 3D positioning: the attenuation and position source.
#[derive(Debug, Clone, PartialEq)]
pub struct Positioning3d {
    pub positioning_type: u32,
    /// Attenuation object id; 0 selects none (`wwise-runtime.md` §5).
    pub attenuation_id: u32,
    pub spatialized: bool,
    pub mode: Positioning3dMode,
}

/// A node's own positioning, present when it overrides its parent's.
#[derive(Debug, Clone, PartialEq)]
pub struct Positioning {
    /// `Some(panner enabled)` when 2D positioning is available.
    pub panner_2d: Option<bool>,
    /// Present when 3D positioning is available.
    pub three_d: Option<Positioning3d>,
}

/// Auxiliary sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxSends {
    pub override_game_aux_sends: bool,
    pub use_game_aux_sends: bool,
    pub override_user_aux_sends: bool,
    /// The four user auxiliary bus ids, when the node has them.
    pub user_aux_bus_ids: Option<[u32; 4]>,
}

/// Playback limits and virtual voice settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdvancedSettings {
    pub virtual_queue_behavior: VirtualQueueBehavior,
    pub kill_newest: bool,
    pub use_virtual_behavior: bool,
    /// 0 is unlimited. Real caps include 20 and 30; no classic `[1, 16]`
    /// clamp applies (`wwise-runtime.md` §6).
    pub max_instances: u16,
    pub is_global_limit: bool,
    pub below_threshold_behavior: BelowThresholdBehavior,
    pub max_instances_override_parent: bool,
    pub virtual_voice_override_parent: bool,
    pub override_hdr_envelope: bool,
    pub override_analysis: bool,
    pub normalize_loudness: bool,
    pub enable_envelope: bool,
}

/// One state of a state group and the property instance it selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateAssignment {
    pub state_id: u32,
    pub state_instance_id: u32,
}

/// A state group a node follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateGroupChunk {
    pub group_id: u32,
    pub sync_type: u8,
    pub states: Vec<StateAssignment>,
}

/// The parameters every actor and music node carries (`NodeBaseParams`),
/// in stored order.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeBaseParams {
    pub fx: NodeFx,
    /// The node's own output bus; 0 inherits the parent's.
    pub override_bus_id: u32,
    /// The actor-mixer hierarchy parent; 0 at the top.
    pub parent_id: u32,
    pub priority_override_parent: bool,
    pub priority_apply_distance_factor: bool,
    pub props: Props,
    /// The positioning bits byte; bit 0 is "override parent".
    pub positioning_bits: u8,
    /// Present when bit 0 of `positioning_bits` is set; absent positioning
    /// inherits through the parents (`wwise-runtime.md` §5).
    pub positioning: Option<Positioning>,
    pub aux: AuxSends,
    pub advanced: AdvancedSettings,
    pub state_groups: Vec<StateGroupChunk>,
    pub rtpcs: Vec<Rtpc>,
    pub feedback_bus_id: u32,
}

/// A source's media reference (`AkBankSourceData`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankSource {
    pub plugin_id: u32,
    pub stream_type: StreamType,
    /// The `.wem` id.
    pub source_id: u32,
    pub file_id: u32,
    /// Present unless streamed.
    pub file_offset: Option<u32>,
    /// Embedded size, or the prefetch size; present unless streamed.
    pub in_memory_size: Option<u32>,
    pub source_bits: u8,
    /// Source-plugin parameters (plugin types 2 and 5).
    pub plugin_params: Option<Vec<u8>>,
}

/// Where a source's bytes are found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaLocation {
    /// In a bank's `DATA` chunk, `DIDX` entry `source_id`.
    Embedded { in_memory_size: u32 },
    /// A loose `.wem` in the stream package.
    Streamed,
    /// In the stream package, with a `prefetch_size` prefix held in a bank.
    Prefetch { prefetch_size: u32 },
    /// A stream type outside the documented set.
    Unknown(u32),
}

impl BankSource {
    pub fn plugin_type(&self) -> PluginType {
        PluginType::from_raw((self.plugin_id & 0xF) as u8)
    }

    /// The codec, for a codec plugin.
    pub fn codec(&self) -> Option<Codec> {
        (self.plugin_type() == PluginType::Codec).then(|| Codec::from_raw((self.plugin_id >> 16) as u16))
    }

    pub fn location(&self) -> MediaLocation {
        let size = self.in_memory_size.unwrap_or(0);
        match self.stream_type {
            StreamType::Embedded => MediaLocation::Embedded { in_memory_size: size },
            StreamType::Streamed => MediaLocation::Streamed,
            StreamType::PrefetchStreamed => MediaLocation::Prefetch { prefetch_size: size },
            StreamType::Unknown(raw) => MediaLocation::Unknown(raw),
        }
    }
}

// ---------------------------------------------------------------------------
// Objects
// ---------------------------------------------------------------------------

/// A state's property values (type 1).
#[derive(Debug, Clone, PartialEq)]
pub struct StateObject {
    pub id: u32,
    pub props: Props,
}

/// A sound (type 2).
#[derive(Debug, Clone, PartialEq)]
pub struct Sound {
    pub id: u32,
    pub source: BankSource,
    pub base: NodeBaseParams,
}

impl Sound {
    /// The sound's own loop count (a node's loop is not inherited).
    pub fn loop_count(&self) -> LoopCount {
        loop_count_of(&self.base.props)
    }

    /// The sound's own initial delay in seconds (property 25), 0 if absent.
    pub fn initial_delay_seconds(&self) -> f32 {
        self.base.props.float(PropId::INITIAL_DELAY).unwrap_or(0.0)
    }
}

/// An action's scope byte: bit 0 binds the posting game object, the rest is
/// a [`ScopeSelection`] (`wwise-runtime.md` §6, `0x1413D7F00`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActionScope(pub u8);

impl ActionScope {
    /// Whether the action applies only to the posting game object.
    pub fn game_object(self) -> bool {
        self.0 & 1 != 0
    }

    pub fn selection(self) -> ScopeSelection {
        ScopeSelection::from_raw(self.0 & !1)
    }
}

/// An object an "all except" action leaves alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionException {
    pub id: u32,
    pub is_bus: bool,
}

/// The kind-specific tail of an action.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionParams {
    Play { fade_curve: CurveShape, bank_id: u32 },
    Stop { fade_curve: CurveShape, exceptions: Vec<ActionException> },
    /// Mute and Unmute.
    Mute { fade_curve: CurveShape, exceptions: Vec<ActionException> },
    Pause { fade_curve: CurveShape, include_pending_resume: bool, exceptions: Vec<ActionException> },
    Resume { fade_curve: CurveShape, master_resume: bool, exceptions: Vec<ActionException> },
    /// Set and Reset of Pitch, Volume, BusVolume, LPF and game parameters:
    /// `base` plus a random offset in `[min, max]`.
    SetValue {
        fade_curve: CurveShape,
        value_meaning: ValueMeaning,
        base: f32,
        min: f32,
        max: f32,
        exceptions: Vec<ActionException>,
    },
    SetState { group_id: u32, state_id: u32 },
    SetSwitch { group_id: u32, switch_id: u32 },
    /// BypassFx and ResetBypassFx.
    BypassFx { bypass: bool, target_mask: u8, exceptions: Vec<ActionException> },
    /// wwiser's v88 Seek layout. No H4 bank has a Seek action, so it is kept
    /// only when it ends exactly at the record end.
    Seek {
        relative_to_duration: bool,
        base: f32,
        min: f32,
        max: f32,
        snap_to_nearest_marker: bool,
        exceptions: Vec<ActionException>,
    },
    /// Break and Trigger carry nothing beyond the common fields.
    None,
    /// A kind whose layout is not verified on v88 banks, kept as bytes and
    /// reported as [`HircDiagnosticKind::UnverifiedActionLayout`].
    Unparsed(Vec<u8>),
}

/// An action (type 3).
#[derive(Debug, Clone, PartialEq)]
pub struct Action {
    pub id: u32,
    /// The 16-bit type: kind in the high byte, scope in the low.
    pub action_type: u16,
    pub target_id: u32,
    pub target_is_bus: bool,
    /// Delay (14), fade (15), probability (16) and their random ranges.
    pub props: Props,
    pub params: ActionParams,
}

impl Action {
    pub fn kind(&self) -> ActionKind {
        ActionKind::from_raw((self.action_type >> 8) as u8)
    }

    pub fn scope(&self) -> ActionScope {
        ActionScope((self.action_type & 0xFF) as u8)
    }

    /// The authored delay in milliseconds (0 if absent). The native loader
    /// converts it to frames with integer `rate / 1000` (`wwise-runtime.md` §2).
    pub fn delay_ms(&self) -> i32 {
        self.props.int(PropId::DELAY_TIME).unwrap_or(0)
    }

    /// The delay's random range `(min, max)` offsets in milliseconds.
    pub fn delay_range_ms(&self) -> (i32, i32) {
        self.int_range(PropId::DELAY_TIME)
    }

    /// The fade duration in milliseconds (0 if absent).
    pub fn transition_ms(&self) -> i32 {
        self.props.int(PropId::TRANSITION_TIME).unwrap_or(0)
    }

    /// The fade's random range `(min, max)` offsets in milliseconds.
    pub fn transition_range_ms(&self) -> (i32, i32) {
        self.int_range(PropId::TRANSITION_TIME)
    }

    /// The play probability in percent, if authored.
    pub fn probability(&self) -> Option<f32> {
        self.props.float(PropId::PROBABILITY)
    }

    /// The fade curve, for kinds that carry one.
    pub fn fade_curve(&self) -> Option<CurveShape> {
        match &self.params {
            ActionParams::Play { fade_curve, .. }
            | ActionParams::Stop { fade_curve, .. }
            | ActionParams::Mute { fade_curve, .. }
            | ActionParams::Pause { fade_curve, .. }
            | ActionParams::Resume { fade_curve, .. }
            | ActionParams::SetValue { fade_curve, .. } => Some(*fade_curve),
            _ => None,
        }
    }

    /// The exception list, for kinds that carry one.
    pub fn exceptions(&self) -> &[ActionException] {
        match &self.params {
            ActionParams::Stop { exceptions, .. }
            | ActionParams::Mute { exceptions, .. }
            | ActionParams::Pause { exceptions, .. }
            | ActionParams::Resume { exceptions, .. }
            | ActionParams::SetValue { exceptions, .. }
            | ActionParams::BypassFx { exceptions, .. }
            | ActionParams::Seek { exceptions, .. } => exceptions,
            _ => &[],
        }
    }

    fn int_range(&self, id: PropId) -> (i32, i32) {
        self.props.range(id).map_or((0, 0), |(min, max)| (min.as_i32(), max.as_i32()))
    }
}

/// An event (type 4): its actions, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub id: u32,
    pub action_ids: Vec<u32>,
}

/// One random/sequence playlist entry, in authored order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaylistEntry {
    pub node_id: u32,
    pub weight: i32,
}

/// A random/sequence container (type 5).
#[derive(Debug, Clone, PartialEq)]
pub struct RandomSequenceContainer {
    pub id: u32,
    pub base: NodeBaseParams,
    /// 0 loops forever, 1 is one pass.
    pub loop_count: u16,
    pub loop_mod_min: i16,
    pub loop_mod_max: i16,
    pub transition_time_ms: f32,
    pub transition_mod_min_ms: f32,
    pub transition_mod_max_ms: f32,
    pub avoid_repeat_count: u16,
    pub transition_mode: TransitionMode,
    pub random_mode: RandomMode,
    pub mode: PlayMode,
    /// The stored weight flag; zero in every H4 definition, see
    /// [`Self::uses_weights`].
    pub is_using_weight: bool,
    pub reset_playlist_at_each_play: bool,
    pub restart_backward: bool,
    pub continuous: bool,
    pub global: bool,
    /// Registered children; not the play order.
    pub children: Vec<u32>,
    /// The play order. May name ids outside `children` or absent from every
    /// bank; keep them (`wwise-runtime.md`, "Read the fields").
    pub playlist: Vec<PlaylistEntry>,
}

impl RandomSequenceContainer {
    /// Whether picks are weighted: the loader enables weights when any entry
    /// differs from 50,000, whatever the stored flag (`wwise-runtime.md` §1).
    pub fn uses_weights(&self) -> bool {
        self.playlist.iter().any(|entry| entry.weight != 50_000)
    }
}

/// A switch package: the nodes one switch or state value plays. Empty
/// packages are intentional silence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchPackage {
    pub switch_id: u32,
    pub node_ids: Vec<u32>,
}

/// A switch container's per-child behavior on a switch change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwitchChildParams {
    pub node_id: u32,
    pub first_only: bool,
    pub continue_playback: bool,
    pub on_switch_mode: OnSwitchMode,
    pub fade_out_ms: i32,
    pub fade_in_ms: i32,
}

/// A switch container (type 6).
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchContainer {
    pub id: u32,
    pub base: NodeBaseParams,
    pub group_type: SwitchGroupType,
    pub group_id: u32,
    pub default_switch: u32,
    pub continuous_validation: bool,
    pub children: Vec<u32>,
    pub packages: Vec<SwitchPackage>,
    pub child_params: Vec<SwitchChildParams>,
}

impl SwitchContainer {
    /// The package for a switch value: `None` when no package matches (the
    /// caller then tries the default, only then), `Some(&[])` for an
    /// explicitly empty one (`wwise-runtime.md` §3).
    pub fn package(&self, switch_id: u32) -> Option<&[u32]> {
        self.packages
            .iter()
            .find(|package| package.switch_id == switch_id)
            .map(|package| package.node_ids.as_slice())
    }
}

/// An actor-mixer (type 7).
#[derive(Debug, Clone, PartialEq)]
pub struct ActorMixer {
    pub id: u32,
    pub base: NodeBaseParams,
    pub children: Vec<u32>,
}

/// One layer child's crossfade curve.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerAssociation {
    pub child_id: u32,
    pub points: Vec<GraphPoint>,
}

/// One layer of a layer container.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub id: u32,
    pub rtpcs: Vec<Rtpc>,
    /// The game parameter driving the associations' crossfade curves.
    pub crossfade_parameter_id: u32,
    /// May name children outside the container; never a playback list.
    pub associations: Vec<LayerAssociation>,
}

/// A layer (blend) container (type 9): every child plays, in parallel
/// (`wwise-runtime.md` §4).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerContainer {
    pub id: u32,
    pub base: NodeBaseParams,
    pub children: Vec<u32>,
    pub layers: Vec<Layer>,
}

/// Which bus record a [`Bus`] came from; all three share one layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusKind {
    /// Type 8.
    Audio,
    /// Type 20.
    Auxiliary,
    /// Type 16.
    Feedback,
}

/// A duck one bus applies to another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Duck {
    pub target_bus_id: u32,
    pub volume_db: f32,
    pub fade_out_ms: i32,
    pub fade_in_ms: i32,
    pub fade_curve: CurveShape,
    pub target_prop: PropId,
}

/// An audio, auxiliary or feedback bus (types 8, 20, 16).
///
/// Layout measured on the H4 corpus (350 records, exact ends). The fields
/// between the property bundle and the recovery time are named after
/// wwiser's layout of this era; in H4 the two positioning flags and
/// `is_hdr_bus` are always 0, and `hdr_release_mode_exponential` is 1 on
/// every audio bus and 0 on every auxiliary and feedback bus. Nothing here
/// depends on those four.
#[derive(Debug, Clone, PartialEq)]
pub struct Bus {
    pub id: u32,
    pub kind: BusKind,
    /// 0 at the master bus.
    pub parent_bus_id: u32,
    /// Values only (buses carry no ranges). Bus volume is property 4.
    pub props: Props,
    pub positioning_enabled: bool,
    pub panner_enabled: bool,
    pub kill_newest: bool,
    pub use_virtual_behavior: bool,
    pub max_instances: u16,
    pub max_instances_override_parent: bool,
    pub channel_config: u32,
    pub is_hdr_bus: bool,
    pub hdr_release_mode_exponential: bool,
    pub recovery_time_ms: i32,
    pub max_duck_volume_db: f32,
    pub ducks: Vec<Duck>,
    pub fx: NodeFx,
    pub rtpcs: Vec<Rtpc>,
    pub state_groups: Vec<StateGroupChunk>,
    pub feedback_bus_id: u32,
}

/// A music node's tempo and grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Meter {
    pub grid_period_ms: f64,
    pub grid_offset_ms: f64,
    pub tempo_bpm: f32,
    pub beats_per_bar: u8,
    pub beat_unit: u8,
    /// Whether this node's meter applies; otherwise walk the parents
    /// (`music-runtime.md`, "Resolve the meter").
    pub override_parent: bool,
}

/// A stinger declaration (24 bytes; `stingers-automation.md`, "Definition").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stinger {
    pub trigger_id: u32,
    pub segment_id: u32,
    pub sync_play_at: SyncType,
    pub cue_filter_hash: u32,
    pub dont_repeat_ms: i32,
    /// Permission to try the next window, not milliseconds.
    pub segment_lookahead: u32,
}

/// The parameters segments, music switches and playlists share.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicNodeParams {
    pub base: NodeBaseParams,
    pub children: Vec<u32>,
    pub meter: Meter,
    pub stingers: Vec<Stinger>,
}

/// A segment marker; keep stored order even at equal positions.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicMarker {
    pub id: u32,
    pub position_ms: f64,
    pub name: String,
}

/// A music segment (type 10).
#[derive(Debug, Clone, PartialEq)]
pub struct MusicSegment {
    pub id: u32,
    pub node: MusicNodeParams,
    pub duration_ms: f64,
    pub markers: Vec<MusicMarker>,
}

/// One clip on a music track's timeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackClip {
    pub subtrack: u32,
    /// May be 0 (a deliberately silent clip; `music-runtime.md` step 3).
    pub source_id: u32,
    pub play_at_ms: f64,
    pub begin_trim_ms: f64,
    pub end_trim_ms: f64,
    pub source_duration_ms: f64,
}

/// A clip automation curve. Key X values are in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipAutomation {
    pub clip_index: u32,
    pub kind: AutomationKind,
    pub points: Vec<GraphPoint>,
}

/// A music track (type 11).
#[derive(Debug, Clone, PartialEq)]
pub struct MusicTrack {
    pub id: u32,
    pub sources: Vec<BankSource>,
    pub clips: Vec<TrackClip>,
    /// Stored only when the track has clips.
    pub subtrack_count: Option<u32>,
    pub automation: Vec<ClipAutomation>,
    pub base: NodeBaseParams,
    pub track_type: MusicTrackType,
    pub lookahead_ms: i32,
}

/// A music fade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicFade {
    pub time_ms: i32,
    pub curve: CurveShape,
    pub offset_ms: i32,
}

/// A transition rule's bridging segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransitionObject {
    pub segment_id: u32,
    pub fade_in: MusicFade,
    pub fade_out: MusicFade,
    pub play_pre_entry: bool,
    pub play_post_exit: bool,
}

/// A music transition rule. Rules are matched last to first; `0xFFFFFFFF`
/// is Any and 0 is distinct (`music-runtime.md`, "Rule selection").
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionRule {
    pub source_ids: Vec<u32>,
    pub destination_ids: Vec<u32>,
    pub source_fade: MusicFade,
    pub sync: SyncType,
    pub source_cue_filter_hash: u32,
    pub play_post_exit: bool,
    pub destination_fade: MusicFade,
    pub destination_cue_filter_hash: u32,
    pub jump_to_id: u32,
    pub entry: EntryType,
    pub play_pre_entry: bool,
    pub match_source_cue_name: bool,
    pub transition_object: Option<TransitionObject>,
}

/// A music switch argument: one switch or state group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwitchArgument {
    pub group_id: u32,
    pub group_type: SwitchGroupType,
}

/// What a decision tree node points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionTarget {
    /// A leaf: an audio node id (at full depth, or when the packed child
    /// range runs past the tree, as wwiser decodes the union).
    AudioNode(u32),
    /// Children at `first..first + count` in the tree array.
    Children { first: u16, count: u16 },
}

/// One node of a music switch's decision tree, in stored (array) order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionNode {
    pub key: u32,
    pub weight: u16,
    pub probability: u16,
    pub target: DecisionTarget,
}

/// A music switch container (type 12).
#[derive(Debug, Clone, PartialEq)]
pub struct MusicSwitch {
    pub id: u32,
    pub node: MusicNodeParams,
    pub rules: Vec<TransitionRule>,
    pub continue_playback: bool,
    pub arguments: Vec<SwitchArgument>,
    pub tree_mode: u8,
    pub tree: Vec<DecisionNode>,
}

/// One item of a music playlist: a preorder tree where `child_count` is the
/// immediate-child count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicPlaylistItem {
    pub segment_id: u32,
    pub item_id: u32,
    pub child_count: u32,
    pub playlist_type: MusicPlaylistType,
    /// 0 is unbounded.
    pub loop_count: i16,
    pub weight: u32,
    pub avoid_repeat_count: u16,
    pub is_using_weight: bool,
    pub is_shuffle: bool,
}

/// A music playlist container (type 13).
#[derive(Debug, Clone, PartialEq)]
pub struct MusicRandomSequence {
    pub id: u32,
    pub node: MusicNodeParams,
    pub rules: Vec<TransitionRule>,
    pub playlist: Vec<MusicPlaylistItem>,
}

/// An attenuation cone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cone {
    pub inside_degrees: f32,
    pub outside_degrees: f32,
    pub outside_volume_db: f32,
    pub low_pass: f32,
}

/// An attenuation curve, as stored (before the load-time conversion of
/// `wwise-runtime.md` §5).
#[derive(Debug, Clone, PartialEq)]
pub struct ScaledCurve {
    pub scaling: CurveScaling,
    pub points: Vec<GraphPoint>,
}

/// An attenuation (type 14).
#[derive(Debug, Clone, PartialEq)]
pub struct Attenuation {
    pub id: u32,
    pub cone: Option<Cone>,
    /// Five indices into `curves`; −1 is no curve (not the last one). Slots
    /// may alias one curve.
    pub curve_to_use: [i8; 5],
    pub curves: Vec<ScaledCurve>,
    pub rtpcs: Vec<Rtpc>,
}

impl Attenuation {
    /// The curve a slot uses, `None` for −1 or an index past the list.
    pub fn curve(&self, slot: usize) -> Option<&ScaledCurve> {
        let index = usize::try_from(*self.curve_to_use.get(slot)?).ok()?;
        self.curves.get(index)
    }
}

/// An effect share set or custom effect (types 18, 19).
#[derive(Debug, Clone, PartialEq)]
pub struct FxObject {
    pub id: u32,
    pub plugin_id: u32,
    /// Plugin-specific parameter block.
    pub params: Vec<u8>,
    /// `(index, source id)` media the effect loads from banks.
    pub media: Vec<(u8, u32)>,
    pub rtpcs: Vec<Rtpc>,
}

/// Effect plug-in ids (`company << 16 | effect << 4 | type`, type 3 for an
/// effect) found in the Halo 4 v88 packages (effect-chains.md "All
/// type-18/19 plugin families").
pub mod fx_plugin {
    /// Wwise Parametric EQ (56-byte block).
    pub const PARAMETRIC_EQ: u32 = 0x0069_0003;
    /// Wwise Peak Limiter (22-byte block).
    pub const PEAK_LIMITER: u32 = 0x006E_0003;
    /// McDSP ML1 (20-byte block).
    pub const MCDSP_ML1: u32 = 0x0067_1003;
    /// McDSP FutzBox (139-byte block).
    pub const MCDSP_FUTZBOX: u32 = 0x006E_1003;
    /// Wwise Matrix Reverb (29 or 93 bytes).
    pub const MATRIX_REVERB: u32 = 0x0073_0003;
    /// Wwise RoomVerb (186 bytes).
    pub const ROOMVERB: u32 = 0x0076_0003;
    /// Wwise Flanger (59 bytes).
    pub const FLANGER: u32 = 0x007D_0003;
    /// Wwise Convolution Reverb (48 bytes; not registered by the H4 / H2AMP
    /// tag-test builds: convolution.md).
    pub const CONVOLUTION_REVERB: u32 = 0x007F_0003;
    /// Wwise Meter (25 bytes).
    pub const METER: u32 = 0x0081_0003;
    /// Wwise Gain (8 bytes).
    pub const GAIN: u32 = 0x008B_0003;
    /// iZotope Trash Delay (40 bytes).
    pub const TRASH_DELAY: u32 = 0x0004_1033;

    /// A display name for a plug-in id.
    pub fn name(plugin_id: u32) -> &'static str {
        match plugin_id {
            PARAMETRIC_EQ => "Parametric EQ",
            PEAK_LIMITER => "Peak Limiter",
            MCDSP_ML1 => "McDSP ML1",
            MCDSP_FUTZBOX => "McDSP FutzBox",
            MATRIX_REVERB => "Matrix Reverb",
            ROOMVERB => "RoomVerb",
            FLANGER => "Flanger",
            CONVOLUTION_REVERB => "Convolution Reverb",
            METER => "Meter",
            GAIN => "Gain",
            TRASH_DELAY => "iZotope Trash Delay",
            0x0065_0002 => "Silence",
            0x0066_0002 => "Tone Generator",
            _ => "unknown plug-in",
        }
    }
}

raw_enum! {
    /// A Parametric EQ band's filter (`AkFilterType`). The H4 / H2AMP
    /// coefficient designs measured are `HighPass` (Butterworth) and
    /// `PeakingEq` (wwise-dsp.md §3, `verify_inserts.py` `check_eq`).
    pub enum EqFilterKind: u32 {
        LowPass = 0,
        HighPass = 1,
        BandPass = 2,
        Notch = 3,
        LowShelf = 4,
        HighShelf = 5,
        PeakingEq = 6,
    }
}

/// One Parametric EQ band (`IfffB`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqBand {
    pub kind: EqFilterKind,
    pub gain_db: f32,
    pub frequency_hz: f32,
    pub q: f32,
    pub enabled: bool,
}

/// Parametric EQ (`0x00690003`): three bands, output level and LFE flag
/// (`effect_chains.py`: `IfffB` × 3 + `fB`, 56 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParametricEqParams {
    pub bands: [EqBand; 3],
    pub output_db: f32,
    pub process_lfe: bool,
}

/// Peak Limiter (`0x006E0003`, `5fBB`): threshold dB, ratio, lookahead and
/// release in seconds, output dB, LFE and channel-link flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakLimiterParams {
    pub threshold_db: f32,
    pub ratio: f32,
    pub lookahead_s: f32,
    pub release_s: f32,
    pub output_db: f32,
    pub process_lfe: bool,
    pub channel_link: bool,
}

/// McDSP ML1 (`0x00671003`, `4fI`, master-effects.md "ML1 controls").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ml1Params {
    pub ceiling_db: f32,
    pub threshold_db: f32,
    pub knee_percent: f32,
    pub release_ms: f32,
    /// Kept numeric: the mode names are not confirmed.
    pub mode: u32,
}

/// Flanger (`0x007D0003`, `6fI3fI3f3B`, 59 bytes; flanger.md). Depth,
/// smoothing and pulse width are percentages as stored (the loader turns
/// them into fractions); the wet/dry mix stays a percentage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlangerParams {
    pub delay_ms: f32,
    pub dry: f32,
    pub feedforward: f32,
    pub feedback: f32,
    pub mod_depth_percent: f32,
    pub lfo_hz: f32,
    /// `0` is the sine (the only waveform measured).
    pub waveform: u32,
    pub smooth_percent: f32,
    pub pulse_width_percent: f32,
    pub phase_offset_deg: f32,
    pub phase_mode: u32,
    pub phase_spread_deg: f32,
    pub output_db: f32,
    pub wet_dry_percent: f32,
    pub enable_lfo: bool,
    pub process_center: bool,
    pub process_lfe: bool,
}

/// Meter (`0x00810003`, `5fBI`; meter-ducking.md §1): attack, release and
/// hold in seconds (seconds per 10 dB for attack and release), the range in
/// dB, the detector mode (0 peak, 1 RMS) and the game parameter it writes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterParams {
    pub attack_s: f32,
    pub release_s: f32,
    pub min_db: f32,
    pub max_db: f32,
    pub hold_s: f32,
    pub mode: u8,
    pub game_parameter: u32,
}

/// An effect's parameter block read by its plug-in's layout
/// ([`FxObject::decode`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FxParams {
    ParametricEq(ParametricEqParams),
    PeakLimiter(PeakLimiterParams),
    Ml1(Ml1Params),
    Flanger(FlangerParams),
    Meter(MeterParams),
}

/// Little-endian field reads over an effect block; `None` past its end.
struct FxBytes<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl FxBytes<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let b = self.bytes.get(self.at..self.at + N)?;
        self.at += N;
        <[u8; N]>::try_from(b).ok()
    }
    fn f(&mut self) -> Option<f32> {
        self.take::<4>().map(f32::from_le_bytes)
    }
    fn u(&mut self) -> Option<u32> {
        self.take::<4>().map(u32::from_le_bytes)
    }
    fn b(&mut self) -> Option<u8> {
        self.take::<1>().map(|[v]| v)
    }
}

impl FxObject {
    /// The parameter block read by the plug-in's serialized layout
    /// (`effect_chains.py` `EFFECTS`, cross-checked against the native
    /// loaders in master-effects.md, flanger.md, meter-ducking.md and
    /// wwise-dsp.md). `None` for plug-ins without a typed layout here, or a
    /// block shorter than its layout.
    pub fn decode(&self) -> Option<FxParams> {
        let mut r = FxBytes { bytes: &self.params, at: 0 };
        match self.plugin_id {
            fx_plugin::PARAMETRIC_EQ => {
                let mut band = || Some(EqBand { kind: EqFilterKind::from_raw(r.u()?), gain_db: r.f()?, frequency_hz: r.f()?, q: r.f()?, enabled: r.b()? != 0 });
                let bands = [band()?, band()?, band()?];
                Some(FxParams::ParametricEq(ParametricEqParams { bands, output_db: r.f()?, process_lfe: r.b()? != 0 }))
            }
            fx_plugin::PEAK_LIMITER => Some(FxParams::PeakLimiter(PeakLimiterParams {
                threshold_db: r.f()?,
                ratio: r.f()?,
                lookahead_s: r.f()?,
                release_s: r.f()?,
                output_db: r.f()?,
                process_lfe: r.b()? != 0,
                channel_link: r.b()? != 0,
            })),
            fx_plugin::MCDSP_ML1 => Some(FxParams::Ml1(Ml1Params { ceiling_db: r.f()?, threshold_db: r.f()?, knee_percent: r.f()?, release_ms: r.f()?, mode: r.u()? })),
            fx_plugin::FLANGER => Some(FxParams::Flanger(FlangerParams {
                delay_ms: r.f()?,
                dry: r.f()?,
                feedforward: r.f()?,
                feedback: r.f()?,
                mod_depth_percent: r.f()?,
                lfo_hz: r.f()?,
                waveform: r.u()?,
                smooth_percent: r.f()?,
                pulse_width_percent: r.f()?,
                phase_offset_deg: r.f()?,
                phase_mode: r.u()?,
                phase_spread_deg: r.f()?,
                output_db: r.f()?,
                wet_dry_percent: r.f()?,
                enable_lfo: r.b()? != 0,
                process_center: r.b()? != 0,
                process_lfe: r.b()? != 0,
            })),
            fx_plugin::METER => Some(FxParams::Meter(MeterParams { attack_s: r.f()?, release_s: r.f()?, min_db: r.f()?, max_db: r.f()?, hold_s: r.f()?, mode: r.b()?, game_parameter: r.u()? })),
            _ => None,
        }
    }
}

/// A record kept as bytes: an unknown type, or one whose fields did not end
/// at its size. Its diagnostic says which.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnparsedObject {
    pub id: u32,
    pub type_code: u8,
    /// The record body, id included.
    pub body: Vec<u8>,
}

/// One HIRC record.
#[derive(Debug, Clone, PartialEq)]
pub enum HircObject {
    State(StateObject),
    Sound(Sound),
    Action(Action),
    Event(Event),
    RandomSequence(RandomSequenceContainer),
    Switch(SwitchContainer),
    ActorMixer(ActorMixer),
    Bus(Bus),
    Layer(LayerContainer),
    MusicSegment(MusicSegment),
    MusicTrack(MusicTrack),
    MusicSwitch(MusicSwitch),
    MusicRandomSequence(MusicRandomSequence),
    Attenuation(Attenuation),
    FxShareSet(FxObject),
    FxCustom(FxObject),
    Unparsed(UnparsedObject),
}

impl HircObject {
    pub fn id(&self) -> u32 {
        match self {
            Self::State(o) => o.id,
            Self::Sound(o) => o.id,
            Self::Action(o) => o.id,
            Self::Event(o) => o.id,
            Self::RandomSequence(o) => o.id,
            Self::Switch(o) => o.id,
            Self::ActorMixer(o) => o.id,
            Self::Bus(o) => o.id,
            Self::Layer(o) => o.id,
            Self::MusicSegment(o) => o.id,
            Self::MusicTrack(o) => o.id,
            Self::MusicSwitch(o) => o.id,
            Self::MusicRandomSequence(o) => o.id,
            Self::Attenuation(o) => o.id,
            Self::FxShareSet(o) | Self::FxCustom(o) => o.id,
            Self::Unparsed(o) => o.id,
        }
    }

    /// The record's type.
    pub fn hirc_type(&self) -> HircType {
        match self {
            Self::State(_) => HircType::State,
            Self::Sound(_) => HircType::Sound,
            Self::Action(_) => HircType::Action,
            Self::Event(_) => HircType::Event,
            Self::RandomSequence(_) => HircType::RandomSequence,
            Self::Switch(_) => HircType::Switch,
            Self::ActorMixer(_) => HircType::ActorMixer,
            Self::Bus(bus) => match bus.kind {
                BusKind::Audio => HircType::Bus,
                BusKind::Auxiliary => HircType::AuxiliaryBus,
                BusKind::Feedback => HircType::FeedbackBus,
            },
            Self::Layer(_) => HircType::Layer,
            Self::MusicSegment(_) => HircType::MusicSegment,
            Self::MusicTrack(_) => HircType::MusicTrack,
            Self::MusicSwitch(_) => HircType::MusicSwitch,
            Self::MusicRandomSequence(_) => HircType::MusicRandomSequence,
            Self::Attenuation(_) => HircType::Attenuation,
            Self::FxShareSet(_) => HircType::FxShareSet,
            Self::FxCustom(_) => HircType::FxCustom,
            Self::Unparsed(o) => HircType::from_raw(o.type_code),
        }
    }

    /// The node parameters of an actor or music node.
    pub fn node_base(&self) -> Option<&NodeBaseParams> {
        match self {
            Self::Sound(o) => Some(&o.base),
            Self::RandomSequence(o) => Some(&o.base),
            Self::Switch(o) => Some(&o.base),
            Self::ActorMixer(o) => Some(&o.base),
            Self::Layer(o) => Some(&o.base),
            Self::MusicSegment(o) => Some(&o.node.base),
            Self::MusicTrack(o) => Some(&o.base),
            Self::MusicSwitch(o) => Some(&o.node.base),
            Self::MusicRandomSequence(o) => Some(&o.node.base),
            _ => None,
        }
    }

    /// The registered children of a container, actor-mixer or music node.
    pub fn children(&self) -> Option<&[u32]> {
        match self {
            Self::RandomSequence(o) => Some(&o.children),
            Self::Switch(o) => Some(&o.children),
            Self::ActorMixer(o) => Some(&o.children),
            Self::Layer(o) => Some(&o.children),
            Self::MusicSegment(o) => Some(&o.node.children),
            Self::MusicSwitch(o) => Some(&o.node.children),
            Self::MusicRandomSequence(o) => Some(&o.node.children),
            _ => None,
        }
    }

    pub fn as_event(&self) -> Option<&Event> {
        match self {
            Self::Event(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_action(&self) -> Option<&Action> {
        match self {
            Self::Action(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_sound(&self) -> Option<&Sound> {
        match self {
            Self::Sound(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_random_sequence(&self) -> Option<&RandomSequenceContainer> {
        match self {
            Self::RandomSequence(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_switch(&self) -> Option<&SwitchContainer> {
        match self {
            Self::Switch(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_actor_mixer(&self) -> Option<&ActorMixer> {
        match self {
            Self::ActorMixer(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_layer(&self) -> Option<&LayerContainer> {
        match self {
            Self::Layer(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_bus(&self) -> Option<&Bus> {
        match self {
            Self::Bus(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_music_segment(&self) -> Option<&MusicSegment> {
        match self {
            Self::MusicSegment(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_music_track(&self) -> Option<&MusicTrack> {
        match self {
            Self::MusicTrack(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_music_switch(&self) -> Option<&MusicSwitch> {
        match self {
            Self::MusicSwitch(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_music_random_sequence(&self) -> Option<&MusicRandomSequence> {
        match self {
            Self::MusicRandomSequence(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_attenuation(&self) -> Option<&Attenuation> {
        match self {
            Self::Attenuation(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_state(&self) -> Option<&StateObject> {
        match self {
            Self::State(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_fx(&self) -> Option<&FxObject> {
        match self {
            Self::FxShareSet(o) | Self::FxCustom(o) => Some(o),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// What went wrong with a bank or a record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HircDiagnosticKind {
    /// The bank is not version 88; nothing in it was read.
    UnsupportedVersion { version: u32 },
    /// The HIRC chunk ran out reading its count or a record header; the
    /// records after this point were not read.
    ChunkTruncated { field: &'static str },
    /// A record's size runs past the chunk; it and the rest were not read.
    RecordOverrunsChunk { size: u32 },
    /// Bytes after the last counted record.
    TrailingChunkBytes { bytes: usize },
    /// A type this reader does not lay out; kept as [`HircObject::Unparsed`].
    UnknownObjectType,
    /// The record ended reading `field` at body offset `at`; kept unparsed.
    Truncated { field: &'static str, at: usize },
    /// The fields ended before the record did; kept unparsed.
    TrailingBytes { consumed: usize, size: usize },
    /// A field held a value its layout cannot have; kept unparsed.
    InvalidValue { field: &'static str, value: u64 },
    /// An action kind whose tail layout is not verified on v88 banks; the
    /// action is kept with [`ActionParams::Unparsed`].
    UnverifiedActionLayout { action_type: u16 },
}

/// A problem found while adding a bank, with where it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HircDiagnostic {
    pub bank_id: u32,
    /// The record's id, when its header and id were readable.
    pub object_id: Option<u32>,
    /// The record's type byte, when readable.
    pub object_type: Option<u8>,
    /// Byte offset of the record (its type byte) in the HIRC chunk body.
    pub offset: usize,
    pub kind: HircDiagnosticKind,
}

impl fmt::Display for HircDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bank {} HIRC +{}", self.bank_id, self.offset)?;
        if let Some(object_type) = self.object_type {
            write!(f, " type {object_type}")?;
        }
        if let Some(id) = self.object_id {
            write!(f, " object {id}")?;
        }
        match &self.kind {
            HircDiagnosticKind::UnsupportedVersion { version } => {
                write!(f, ": bank version {version} is not {SUPPORTED_BANK_VERSION}; not read")
            }
            HircDiagnosticKind::ChunkTruncated { field } => write!(f, ": chunk ends reading {field}"),
            HircDiagnosticKind::RecordOverrunsChunk { size } => write!(f, ": {size}-byte record runs past the chunk"),
            HircDiagnosticKind::TrailingChunkBytes { bytes } => write!(f, ": {bytes} bytes after the last record"),
            HircDiagnosticKind::UnknownObjectType => write!(f, ": unknown object type, kept unparsed"),
            HircDiagnosticKind::Truncated { field, at } => write!(f, ": record ends reading {field} at +{at}"),
            HircDiagnosticKind::TrailingBytes { consumed, size } => {
                write!(f, ": fields end at {consumed} of {size} bytes, kept unparsed")
            }
            HircDiagnosticKind::InvalidValue { field, value } => write!(f, ": invalid {field} {value}"),
            HircDiagnosticKind::UnverifiedActionLayout { action_type } => {
                write!(f, ": action type {action_type:#06x} has no verified layout; parameters kept as bytes")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The record set
// ---------------------------------------------------------------------------

/// One record and where it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct HircEntry {
    pub bank_id: u32,
    /// The bank's position in load order.
    pub bank_index: usize,
    /// Byte offset of the record in its bank's HIRC chunk body.
    pub offset: usize,
    pub object: HircObject,
}

/// An event's action, resolved preferring the event's own bank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventAction<'a> {
    pub action_id: u32,
    /// `None` when no loaded bank has an Action with this id.
    pub action: Option<&'a Action>,
    /// The bank the action came from.
    pub bank_id: Option<u32>,
}

/// Typed HIRC records from one or more banks, every copy kept with its bank.
///
/// Ids repeat across banks (8,133 repeated records in H4) and can even be
/// shared between types (`wwise.md`, "Merger control"), so lookups are by id
/// *and* type: [`Self::object`] is the first copy in load order, the typed
/// getters ([`Self::event`], [`Self::sound`], …) the first copy of that type.
#[derive(Debug, Clone, Default)]
pub struct HircRecords {
    entries: Vec<HircEntry>,
    by_id: HashMap<u32, Vec<usize>>,
    banks: Vec<u32>,
    diagnostics: Vec<HircDiagnostic>,
}

impl HircRecords {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read one bank's `HIRC` chunk body. `version` is the bank's `BKHD`
    /// version; anything but [`SUPPORTED_BANK_VERSION`] is refused whole.
    /// Returns this bank's diagnostics (also kept in [`Self::diagnostics`]).
    pub fn add_bank(&mut self, bank_id: u32, version: u32, hirc: &[u8]) -> Vec<HircDiagnostic> {
        let mut diagnostics = Vec::new();
        if version != SUPPORTED_BANK_VERSION {
            diagnostics.push(HircDiagnostic {
                bank_id,
                object_id: None,
                object_type: None,
                offset: 0,
                kind: HircDiagnosticKind::UnsupportedVersion { version },
            });
            self.diagnostics.extend(diagnostics.iter().cloned());
            return diagnostics;
        }
        let bank_index = self.banks.len();
        self.banks.push(bank_id);

        let chunk_diagnostic = |offset: usize, object_type: Option<u8>, kind: HircDiagnosticKind| HircDiagnostic {
            bank_id,
            object_id: None,
            object_type,
            offset,
            kind,
        };
        let mut chunk = Reader::new(hirc);
        let count = match chunk.u32("object count") {
            Ok(count) => count,
            Err(_) => {
                diagnostics.push(chunk_diagnostic(0, None, HircDiagnosticKind::ChunkTruncated { field: "object count" }));
                self.diagnostics.extend(diagnostics.iter().cloned());
                return diagnostics;
            }
        };
        let mut complete = true;
        for _ in 0..count {
            let offset = chunk.pos;
            let Ok(type_code) = chunk.u8("object type") else {
                diagnostics.push(chunk_diagnostic(offset, None, HircDiagnosticKind::ChunkTruncated { field: "object type" }));
                complete = false;
                break;
            };
            let Ok(size) = chunk.u32("object size") else {
                diagnostics.push(chunk_diagnostic(
                    offset,
                    Some(type_code),
                    HircDiagnosticKind::ChunkTruncated { field: "object size" },
                ));
                complete = false;
                break;
            };
            let Ok(body) = chunk.take(size as usize, "object body") else {
                diagnostics.push(chunk_diagnostic(
                    offset,
                    Some(type_code),
                    HircDiagnosticKind::RecordOverrunsChunk { size },
                ));
                complete = false;
                break;
            };
            let mut id_reader = Reader::new(body);
            let Ok(id) = id_reader.u32("object id") else {
                diagnostics.push(chunk_diagnostic(
                    offset,
                    Some(type_code),
                    HircDiagnosticKind::Truncated { field: "object id", at: 0 },
                ));
                continue;
            };
            let (object, problem) = parse_record(type_code, id, body);
            if let Some(kind) = problem {
                diagnostics.push(HircDiagnostic {
                    bank_id,
                    object_id: Some(id),
                    object_type: Some(type_code),
                    offset,
                    kind,
                });
            }
            let index = self.entries.len();
            self.entries.push(HircEntry {
                bank_id,
                bank_index,
                offset,
                object,
            });
            self.by_id.entry(id).or_default().push(index);
        }
        if complete && chunk.remaining() > 0 {
            diagnostics.push(chunk_diagnostic(
                chunk.pos,
                None,
                HircDiagnosticKind::TrailingChunkBytes { bytes: chunk.remaining() },
            ));
        }
        self.diagnostics.extend(diagnostics.iter().cloned());
        diagnostics
    }

    /// Bank ids in load order (refused banks are not listed).
    pub fn banks(&self) -> &[u32] {
        &self.banks
    }

    /// Every diagnostic of every bank added, in order.
    pub fn diagnostics(&self) -> &[HircDiagnostic] {
        &self.diagnostics
    }

    /// Every record copy, in load order.
    pub fn entries(&self) -> &[HircEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every copy of an id, in load order, whatever its type.
    pub fn entries_for(&self, id: u32) -> impl Iterator<Item = &HircEntry> + '_ {
        self.by_id.get(&id).into_iter().flatten().filter_map(move |&index| self.entries.get(index))
    }

    /// The first copy of an id, with its bank.
    pub fn entry(&self, id: u32) -> Option<&HircEntry> {
        self.entries_for(id).next()
    }

    /// The first copy of an id in load order, whatever its type.
    pub fn object(&self, id: u32) -> Option<&HircObject> {
        self.entry(id).map(|entry| &entry.object)
    }

    /// Every copy of an id, in load order.
    pub fn objects(&self, id: u32) -> impl Iterator<Item = &HircObject> + '_ {
        self.entries_for(id).map(|entry| &entry.object)
    }

    /// An id's copy from one bank.
    pub fn object_in_bank(&self, id: u32, bank_id: u32) -> Option<&HircObject> {
        self.entries_for(id).find(|entry| entry.bank_id == bank_id).map(|entry| &entry.object)
    }

    pub fn event(&self, id: u32) -> Option<&Event> {
        self.objects(id).find_map(HircObject::as_event)
    }

    pub fn action(&self, id: u32) -> Option<&Action> {
        self.objects(id).find_map(HircObject::as_action)
    }

    pub fn sound(&self, id: u32) -> Option<&Sound> {
        self.objects(id).find_map(HircObject::as_sound)
    }

    pub fn random_sequence(&self, id: u32) -> Option<&RandomSequenceContainer> {
        self.objects(id).find_map(HircObject::as_random_sequence)
    }

    pub fn switch_container(&self, id: u32) -> Option<&SwitchContainer> {
        self.objects(id).find_map(HircObject::as_switch)
    }

    pub fn actor_mixer(&self, id: u32) -> Option<&ActorMixer> {
        self.objects(id).find_map(HircObject::as_actor_mixer)
    }

    pub fn layer_container(&self, id: u32) -> Option<&LayerContainer> {
        self.objects(id).find_map(HircObject::as_layer)
    }

    pub fn bus(&self, id: u32) -> Option<&Bus> {
        self.objects(id).find_map(HircObject::as_bus)
    }

    pub fn music_segment(&self, id: u32) -> Option<&MusicSegment> {
        self.objects(id).find_map(HircObject::as_music_segment)
    }

    pub fn music_track(&self, id: u32) -> Option<&MusicTrack> {
        self.objects(id).find_map(HircObject::as_music_track)
    }

    pub fn music_switch(&self, id: u32) -> Option<&MusicSwitch> {
        self.objects(id).find_map(HircObject::as_music_switch)
    }

    pub fn music_random_sequence(&self, id: u32) -> Option<&MusicRandomSequence> {
        self.objects(id).find_map(HircObject::as_music_random_sequence)
    }

    pub fn attenuation(&self, id: u32) -> Option<&Attenuation> {
        self.objects(id).find_map(HircObject::as_attenuation)
    }

    pub fn state(&self, id: u32) -> Option<&StateObject> {
        self.objects(id).find_map(HircObject::as_state)
    }

    pub fn fx(&self, id: u32) -> Option<&FxObject> {
        self.objects(id).find_map(HircObject::as_fx)
    }

    /// The node parameters of the first actor or music node with this id.
    pub fn node(&self, id: u32) -> Option<&NodeBaseParams> {
        self.objects(id).find_map(HircObject::node_base)
    }

    /// An event's actions in order, each resolved preferring a copy from the
    /// event's own bank, else the first in load order. Unresolved ids stay
    /// in the list. `None` when no bank has an Event with this id.
    pub fn event_actions(&self, event_id: u32) -> Option<Vec<EventAction<'_>>> {
        let (event_bank, event) = self
            .entries_for(event_id)
            .find_map(|entry| entry.object.as_event().map(|event| (entry.bank_id, event)))?;
        Some(
            event
                .action_ids
                .iter()
                .map(|&action_id| {
                    let found = self
                        .entries_for(action_id)
                        .filter(|entry| entry.bank_id == event_bank)
                        .find_map(entry_action)
                        .or_else(|| self.entries_for(action_id).find_map(entry_action));
                    EventAction {
                        action_id,
                        action: found.map(|(_, action)| action),
                        bank_id: found.map(|(bank_id, _)| bank_id),
                    }
                })
                .collect(),
        )
    }

    /// Ancestor ids, nearest first: actor-mixer parents for nodes, parent
    /// buses for buses. Ends at 0, at a repeated id, or at a parent no bank
    /// has (which is the last element, so a missing link stays visible).
    pub fn parent_chain(&self, id: u32) -> Vec<u32> {
        let mut chain = Vec::new();
        let mut seen = HashSet::from([id]);
        let mut current = id;
        while let Some(parent) = self.parent_of(current) {
            if parent == 0 || !seen.insert(parent) {
                break;
            }
            chain.push(parent);
            current = parent;
        }
        chain
    }

    /// The registered children of the first container with this id (empty
    /// for anything else). Not the play order: see the playlist, packages
    /// and layers.
    pub fn children(&self, id: u32) -> &[u32] {
        self.objects(id).find_map(HircObject::children).unwrap_or(&[])
    }

    /// A node's properties with its ancestry applied, by
    /// [`PropId::inheritance`]: relative properties summed over the node and
    /// its actor parents, priority from the nearest node overriding its
    /// parent's (or the topmost reached), auxiliary sends from the nearest
    /// node overriding them, output bus volume and LPF from the nearest node
    /// setting its own bus, and everything else the node's own. Ranges are
    /// the node's own. Empty for an id with no node.
    pub fn effective_props(&self, id: u32) -> Props {
        let chain = self.node_chain(id);
        let Some(own) = chain.first() else {
            return Props::default();
        };
        let mut out = Props {
            values: Vec::new(),
            ranges: own.props.ranges.clone(),
        };
        for &(prop, value) in &own.props.values {
            if prop.inheritance() == PropInheritance::Own {
                out.set(prop, value);
            }
        }
        for node in &chain {
            for &(prop, value) in &node.props.values {
                if prop.inheritance() == PropInheritance::Additive {
                    out.add(prop, value);
                }
            }
        }
        let owners: [(PropInheritance, Option<&NodeBaseParams>); 4] = [
            (PropInheritance::Priority, owner(&chain, |n| n.priority_override_parent)),
            (PropInheritance::UserAuxSend, owner(&chain, |n| n.aux.override_user_aux_sends)),
            (PropInheritance::GameAuxSend, owner(&chain, |n| n.aux.override_game_aux_sends)),
            (PropInheritance::OutputBus, owner(&chain, |n| n.override_bus_id != 0)),
        ];
        for (inheritance, node) in owners {
            let Some(node) = node else { continue };
            for &(prop, value) in &node.props.values {
                if prop.inheritance() == inheritance {
                    out.set(prop, value);
                }
            }
        }
        out
    }

    /// The positioning a node uses: its own if it overrides, else the
    /// nearest ancestor's that does (`wwise-runtime.md` §5: absent
    /// positioning resolves through parents).
    pub fn effective_positioning(&self, id: u32) -> Option<&Positioning> {
        self.node_chain(id).into_iter().find_map(|node| node.positioning.as_ref())
    }

    /// The output bus a node routes to: the nearest node (itself first) that
    /// sets one.
    pub fn effective_output_bus(&self, id: u32) -> Option<u32> {
        self.node_chain(id).into_iter().map(|node| node.override_bus_id).find(|&bus| bus != 0)
    }

    /// A node's limit and virtual voice settings: the instance limit group
    /// (max instances, global, kill newest, use virtual behavior) from the
    /// nearest node overriding it, the virtual voice group (below-threshold
    /// and queue behavior) from the nearest node overriding that, each
    /// falling back to the topmost reached (`wwise-runtime.md` §6,
    /// `0x1413A4BD0`).
    pub fn effective_advanced(&self, id: u32) -> Option<AdvancedSettings> {
        let chain = self.node_chain(id);
        let mut out = chain.first()?.advanced;
        if let Some(limit) = owner(&chain, |n| n.advanced.max_instances_override_parent) {
            out.max_instances = limit.advanced.max_instances;
            out.is_global_limit = limit.advanced.is_global_limit;
            out.kill_newest = limit.advanced.kill_newest;
            out.use_virtual_behavior = limit.advanced.use_virtual_behavior;
        }
        if let Some(virtual_voice) = owner(&chain, |n| n.advanced.virtual_voice_override_parent) {
            out.below_threshold_behavior = virtual_voice.advanced.below_threshold_behavior;
            out.virtual_queue_behavior = virtual_voice.advanced.virtual_queue_behavior;
        }
        Some(out)
    }

    fn parent_of(&self, id: u32) -> Option<u32> {
        self.node(id)
            .map(|node| node.parent_id)
            .or_else(|| self.bus(id).map(|bus| bus.parent_bus_id))
    }

    /// The node and its resolvable actor ancestors, nearest first.
    fn node_chain(&self, id: u32) -> Vec<&NodeBaseParams> {
        std::iter::once(id)
            .chain(self.parent_chain(id))
            .map_while(|ancestor| self.node(ancestor))
            .collect()
    }
}

/// An entry's action and bank, for [`HircRecords::event_actions`].
fn entry_action(entry: &HircEntry) -> Option<(u32, &Action)> {
    entry.object.as_action().map(|action| (entry.bank_id, action))
}

/// The nearest node in `chain` for which `overrides` holds, else the topmost.
fn owner<'n>(chain: &[&'n NodeBaseParams], overrides: impl Fn(&NodeBaseParams) -> bool) -> Option<&'n NodeBaseParams> {
    chain.iter().copied().find(|node| overrides(node)).or_else(|| chain.last().copied())
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// Why a record could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ParseError {
    Short { field: &'static str, at: usize },
    Invalid { field: &'static str, value: u64 },
}

impl ParseError {
    fn into_kind(self) -> HircDiagnosticKind {
        match self {
            Self::Short { field, at } => HircDiagnosticKind::Truncated { field, at },
            Self::Invalid { field, value } => HircDiagnosticKind::InvalidValue { field, value },
        }
    }
}

type Parsed<T> = Result<T, ParseError>;

/// A checked little-endian cursor over one record body.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize, field: &'static str) -> Parsed<&'a [u8]> {
        let short = ParseError::Short { field, at: self.pos };
        let end = self.pos.checked_add(len).ok_or_else(|| short.clone())?;
        let bytes = self.data.get(self.pos..end).ok_or(short)?;
        self.pos = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self, field: &'static str) -> Parsed<[u8; N]> {
        let at = self.pos;
        let bytes = self.take(N, field)?;
        <[u8; N]>::try_from(bytes).map_err(|_| ParseError::Short { field, at })
    }

    fn u8(&mut self, field: &'static str) -> Parsed<u8> {
        Ok(u8::from_le_bytes(self.array(field)?))
    }

    fn bool(&mut self, field: &'static str) -> Parsed<bool> {
        Ok(self.u8(field)? != 0)
    }

    fn u16(&mut self, field: &'static str) -> Parsed<u16> {
        Ok(u16::from_le_bytes(self.array(field)?))
    }

    fn i16(&mut self, field: &'static str) -> Parsed<i16> {
        Ok(i16::from_le_bytes(self.array(field)?))
    }

    fn u32(&mut self, field: &'static str) -> Parsed<u32> {
        Ok(u32::from_le_bytes(self.array(field)?))
    }

    fn i32(&mut self, field: &'static str) -> Parsed<i32> {
        Ok(i32::from_le_bytes(self.array(field)?))
    }

    fn f32(&mut self, field: &'static str) -> Parsed<f32> {
        Ok(f32::from_le_bytes(self.array(field)?))
    }

    fn f64(&mut self, field: &'static str) -> Parsed<f64> {
        Ok(f64::from_le_bytes(self.array(field)?))
    }

    /// Accept a stored element count only if that many elements of at least
    /// `min_size` bytes fit in what is left, so a corrupt count can neither
    /// over-allocate nor loop long.
    fn fits(&self, count: usize, min_size: usize, field: &'static str) -> Parsed<usize> {
        if count.saturating_mul(min_size) > self.remaining() {
            return Err(ParseError::Short { field, at: self.pos });
        }
        Ok(count)
    }

    fn count_u8(&mut self, min_size: usize, field: &'static str) -> Parsed<usize> {
        let count = usize::from(self.u8(field)?);
        self.fits(count, min_size, field)
    }

    fn count_u16(&mut self, min_size: usize, field: &'static str) -> Parsed<usize> {
        let count = usize::from(self.u16(field)?);
        self.fits(count, min_size, field)
    }

    fn count_u32(&mut self, min_size: usize, field: &'static str) -> Parsed<usize> {
        let count = self.u32(field)? as usize;
        self.fits(count, min_size, field)
    }

    /// A `u32` count followed by that many `u32` ids.
    fn ids(&mut self, field: &'static str) -> Parsed<Vec<u32>> {
        let count = self.count_u32(4, field)?;
        (0..count).map(|_| self.u32(field)).collect()
    }
}

/// Read one record. Never fails: a record that cannot be read is returned
/// as [`HircObject::Unparsed`] with the reason.
fn parse_record(type_code: u8, id: u32, body: &[u8]) -> (HircObject, Option<HircDiagnosticKind>) {
    let unparsed = || {
        HircObject::Unparsed(UnparsedObject {
            id,
            type_code,
            body: body.to_vec(),
        })
    };
    let mut r = Reader::new(body);
    r.pos = 4; // the id, already read
    let parsed = match HircType::from_raw(type_code) {
        HircType::State => read_props(&mut r, false).map(|props| (HircObject::State(StateObject { id, props }), None)),
        HircType::Sound => read_sound(id, &mut r).map(|o| (HircObject::Sound(o), None)),
        HircType::Action => read_action(id, &mut r).map(|(o, note)| (HircObject::Action(o), note)),
        HircType::Event => r.ids("event action ids").map(|action_ids| (HircObject::Event(Event { id, action_ids }), None)),
        HircType::RandomSequence => read_random_sequence(id, &mut r).map(|o| (HircObject::RandomSequence(o), None)),
        HircType::Switch => read_switch(id, &mut r).map(|o| (HircObject::Switch(o), None)),
        HircType::ActorMixer => read_actor_mixer(id, &mut r).map(|o| (HircObject::ActorMixer(o), None)),
        HircType::Bus => read_bus(id, BusKind::Audio, &mut r).map(|o| (HircObject::Bus(o), None)),
        HircType::AuxiliaryBus => read_bus(id, BusKind::Auxiliary, &mut r).map(|o| (HircObject::Bus(o), None)),
        HircType::FeedbackBus => read_bus(id, BusKind::Feedback, &mut r).map(|o| (HircObject::Bus(o), None)),
        HircType::Layer => read_layer(id, &mut r).map(|o| (HircObject::Layer(o), None)),
        HircType::MusicSegment => read_music_segment(id, &mut r).map(|o| (HircObject::MusicSegment(o), None)),
        HircType::MusicTrack => read_music_track(id, &mut r).map(|o| (HircObject::MusicTrack(o), None)),
        HircType::MusicSwitch => read_music_switch(id, &mut r).map(|o| (HircObject::MusicSwitch(o), None)),
        HircType::MusicRandomSequence => {
            read_music_random_sequence(id, &mut r).map(|o| (HircObject::MusicRandomSequence(o), None))
        }
        HircType::Attenuation => read_attenuation(id, &mut r).map(|o| (HircObject::Attenuation(o), None)),
        HircType::FxShareSet => read_fx(id, &mut r).map(|o| (HircObject::FxShareSet(o), None)),
        HircType::FxCustom => read_fx(id, &mut r).map(|o| (HircObject::FxCustom(o), None)),
        HircType::DialogueEvent
        | HircType::FeedbackNode
        | HircType::Lfo
        | HircType::Envelope
        | HircType::Unknown(_) => return (unparsed(), Some(HircDiagnosticKind::UnknownObjectType)),
    };
    match parsed {
        Ok((object, note)) if r.remaining() == 0 => (object, note),
        Ok(_) => (
            unparsed(),
            Some(HircDiagnosticKind::TrailingBytes {
                consumed: r.pos,
                size: body.len(),
            }),
        ),
        Err(error) => (unparsed(), Some(error.into_kind())),
    }
}

fn read_prop_value(r: &mut Reader, id: PropId) -> Parsed<PropValue> {
    Ok(if id.is_integer() {
        PropValue::Int(r.i32("property value")?)
    } else {
        PropValue::Float(r.f32("property value")?)
    })
}

/// An `AkPropBundle` (count, ids, then values) and, for nodes and actions,
/// the range bundle after it (count, ids, then min/max pairs).
fn read_props(r: &mut Reader, with_ranges: bool) -> Parsed<Props> {
    let count = r.count_u8(5, "property count")?;
    let ids = (0..count).map(|_| r.u8("property id").map(PropId)).collect::<Parsed<Vec<_>>>()?;
    let mut values = Vec::with_capacity(count);
    for id in ids {
        values.push((id, read_prop_value(r, id)?));
    }
    let mut ranges = Vec::new();
    if with_ranges {
        let count = r.count_u8(9, "range count")?;
        let ids = (0..count).map(|_| r.u8("range id").map(PropId)).collect::<Parsed<Vec<_>>>()?;
        for id in ids {
            let min = read_prop_value(r, id)?;
            let max = read_prop_value(r, id)?;
            ranges.push((id, min, max));
        }
    }
    Ok(Props { values, ranges })
}

fn read_points(r: &mut Reader, count: usize) -> Parsed<Vec<GraphPoint>> {
    let mut points = Vec::with_capacity(count);
    for _ in 0..count {
        points.push(GraphPoint {
            from: r.f32("point x")?,
            to: r.f32("point y")?,
            interpolation: CurveShape::from_raw(r.u32("point shape")?),
        });
    }
    Ok(points)
}

fn read_rtpcs(r: &mut Reader) -> Parsed<Vec<Rtpc>> {
    let count = r.count_u16(15, "RTPC count")?;
    (0..count)
        .map(|_| {
            let game_parameter_id = r.u32("RTPC game parameter")?;
            let parameter = RtpcParameter(r.u32("RTPC parameter")?);
            let curve_id = r.u32("RTPC curve id")?;
            let scaling = CurveScaling::from_raw(r.u8("RTPC scaling")?);
            let points = r.count_u16(12, "RTPC point count")?;
            Ok(Rtpc {
                game_parameter_id,
                parameter,
                curve_id,
                scaling,
                points: read_points(r, points)?,
            })
        })
        .collect()
}

/// An effect slot list: count, and when nonzero a bypass byte and the slots.
fn read_fx_slots(r: &mut Reader, override_parent: bool) -> Parsed<NodeFx> {
    let count = r.count_u8(7, "effect count")?;
    if count == 0 {
        return Ok(NodeFx {
            override_parent,
            bypass_bits: 0,
            effects: Vec::new(),
        });
    }
    let bypass_bits = r.u8("effect bypass bits")?;
    let effects = (0..count)
        .map(|_| {
            Ok(FxSlot {
                index: r.u8("effect index")?,
                fx_id: r.u32("effect id")?,
                is_share_set: r.bool("effect share set")?,
                is_rendered: r.bool("effect rendered")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    Ok(NodeFx {
        override_parent,
        bypass_bits,
        effects,
    })
}

fn read_state_groups(r: &mut Reader) -> Parsed<Vec<StateGroupChunk>> {
    let count = r.count_u32(7, "state group count")?;
    (0..count)
        .map(|_| {
            let group_id = r.u32("state group id")?;
            let sync_type = r.u8("state sync type")?;
            let states = r.count_u16(8, "state count")?;
            let states = (0..states)
                .map(|_| {
                    Ok(StateAssignment {
                        state_id: r.u32("state id")?,
                        state_instance_id: r.u32("state instance id")?,
                    })
                })
                .collect::<Parsed<Vec<_>>>()?;
            Ok(StateGroupChunk {
                group_id,
                sync_type,
                states,
            })
        })
        .collect()
}

fn read_positioning(r: &mut Reader) -> Parsed<Positioning> {
    let has_2d = r.bool("2D positioning available")?;
    let has_3d = r.bool("3D positioning available")?;
    let panner_2d = if has_2d { Some(r.bool("2D panner enabled")?) } else { None };
    let three_d = if has_3d {
        let positioning_type = r.u32("3D positioning type")?;
        let attenuation_id = r.u32("attenuation id")?;
        let spatialized = r.bool("spatialized")?;
        // `bank88.py`: type & 3 == 1 is game-defined; every other value
        // carries a path (195 H4 nodes, all type 0).
        let mode = if positioning_type & 3 == 1 {
            Positioning3dMode::GameDefined {
                dynamic: r.bool("dynamic positioning")?,
            }
        } else {
            let path_mode = r.u32("path mode")?;
            let looping = r.bool("path looping")?;
            let transition_time_ms = r.i32("path transition time")?;
            let follow_orientation = r.bool("path follow orientation")?;
            let vertex_count = r.count_u32(16, "path vertex count")?;
            let vertices = (0..vertex_count)
                .map(|_| {
                    Ok(PathVertex {
                        x: r.f32("path vertex x")?,
                        y: r.f32("path vertex y")?,
                        z: r.f32("path vertex z")?,
                        duration_ms: r.i32("path vertex duration")?,
                    })
                })
                .collect::<Parsed<Vec<_>>>()?;
            let item_count = r.count_u32(16, "path playlist count")?;
            let mut playlist = (0..item_count)
                .map(|_| {
                    Ok(PathPlaylistItem {
                        vertices_offset: r.u32("path vertices offset")?,
                        vertex_count: r.u32("path vertex count")?,
                        x_range: 0.0,
                        y_range: 0.0,
                    })
                })
                .collect::<Parsed<Vec<_>>>()?;
            for item in &mut playlist {
                item.x_range = r.f32("path x range")?;
                item.y_range = r.f32("path y range")?;
            }
            Positioning3dMode::UserDefined(PathPositioning {
                path_mode,
                looping,
                transition_time_ms,
                follow_orientation,
                vertices,
                playlist,
            })
        };
        Some(Positioning3d {
            positioning_type,
            attenuation_id,
            spatialized,
            mode,
        })
    } else {
        None
    };
    Ok(Positioning { panner_2d, three_d })
}

fn read_node_base(r: &mut Reader) -> Parsed<NodeBaseParams> {
    let fx_override = r.bool("effect override parent")?;
    let fx = read_fx_slots(r, fx_override)?;
    let override_bus_id = r.u32("override bus id")?;
    let parent_id = r.u32("parent id")?;
    let priority_override_parent = r.bool("priority override parent")?;
    let priority_apply_distance_factor = r.bool("priority distance factor")?;
    let props = read_props(r, true)?;
    let positioning_bits = r.u8("positioning bits")?;
    let positioning = if positioning_bits & 1 != 0 { Some(read_positioning(r)?) } else { None };
    let override_game_aux_sends = r.bool("override game aux sends")?;
    let use_game_aux_sends = r.bool("use game aux sends")?;
    let override_user_aux_sends = r.bool("override user aux sends")?;
    let user_aux_bus_ids = if r.bool("has aux")? {
        Some([
            r.u32("aux bus 0")?,
            r.u32("aux bus 1")?,
            r.u32("aux bus 2")?,
            r.u32("aux bus 3")?,
        ])
    } else {
        None
    };
    let advanced = AdvancedSettings {
        virtual_queue_behavior: VirtualQueueBehavior::from_raw(r.u8("virtual queue behavior")?),
        kill_newest: r.bool("kill newest")?,
        use_virtual_behavior: r.bool("use virtual behavior")?,
        max_instances: r.u16("max instances")?,
        is_global_limit: r.bool("global limit")?,
        below_threshold_behavior: BelowThresholdBehavior::from_raw(r.u8("below threshold behavior")?),
        max_instances_override_parent: r.bool("max instances override parent")?,
        virtual_voice_override_parent: r.bool("virtual voice override parent")?,
        override_hdr_envelope: r.bool("override HDR envelope")?,
        override_analysis: r.bool("override analysis")?,
        normalize_loudness: r.bool("normalize loudness")?,
        enable_envelope: r.bool("enable envelope")?,
    };
    let state_groups = read_state_groups(r)?;
    let rtpcs = read_rtpcs(r)?;
    let feedback_bus_id = r.u32("feedback bus id")?;
    Ok(NodeBaseParams {
        fx,
        override_bus_id,
        parent_id,
        priority_override_parent,
        priority_apply_distance_factor,
        props,
        positioning_bits,
        positioning,
        aux: AuxSends {
            override_game_aux_sends,
            use_game_aux_sends,
            override_user_aux_sends,
            user_aux_bus_ids,
        },
        advanced,
        state_groups,
        rtpcs,
        feedback_bus_id,
    })
}

fn read_bank_source(r: &mut Reader) -> Parsed<BankSource> {
    let plugin_id = r.u32("plugin id")?;
    let stream_raw = r.u32("stream type")?;
    let source_id = r.u32("source id")?;
    let file_id = r.u32("file id")?;
    let (file_offset, in_memory_size) = if stream_raw != 1 {
        (Some(r.u32("file offset")?), Some(r.u32("in-memory size")?))
    } else {
        (None, None)
    };
    let source_bits = r.u8("source bits")?;
    // Source plugins (types 2 and 5) carry their parameter block inline.
    let plugin_params = if matches!(plugin_id & 0xF, 2 | 5) {
        let size = r.u32("plugin parameter size")? as usize;
        Some(r.take(size, "plugin parameters")?.to_vec())
    } else {
        None
    };
    Ok(BankSource {
        plugin_id,
        stream_type: StreamType::from_raw(stream_raw),
        source_id,
        file_id,
        file_offset,
        in_memory_size,
        source_bits,
        plugin_params,
    })
}

fn read_sound(id: u32, r: &mut Reader) -> Parsed<Sound> {
    let source = read_bank_source(r)?;
    let base = read_node_base(r)?;
    Ok(Sound { id, source, base })
}

fn read_exceptions(r: &mut Reader) -> Parsed<Vec<ActionException>> {
    let count = r.count_u32(5, "exception count")?;
    (0..count)
        .map(|_| {
            Ok(ActionException {
                id: r.u32("exception id")?,
                is_bus: r.bool("exception is bus")?,
            })
        })
        .collect()
}

fn read_fade_curve(r: &mut Reader) -> Parsed<CurveShape> {
    Ok(CurveShape::from_raw(u32::from(r.u8("fade curve")?)))
}

fn read_action(id: u32, r: &mut Reader) -> Parsed<(Action, Option<HircDiagnosticKind>)> {
    let action_type = r.u16("action type")?;
    let target_id = r.u32("action target")?;
    let target_is_bus = r.bool("action target is bus")?;
    let props = read_props(r, true)?;
    let kind = ActionKind::from_raw((action_type >> 8) as u8);
    let (params, note) = read_action_params(kind, action_type, r)?;
    Ok((
        Action {
            id,
            action_type,
            target_id,
            target_is_bus,
            props,
            params,
        },
        note,
    ))
}

/// The kind-specific tail. Every layout but Seek's is measured on the H4
/// corpus (exact record ends for each kind present: Stop, Pause, Resume,
/// Play, Mute, Unmute, the Set/Reset value kinds, SetState, SetSwitch,
/// BypassFx, ResetBypassFx, Break and Trigger).
fn read_action_params(
    kind: ActionKind,
    action_type: u16,
    r: &mut Reader,
) -> Parsed<(ActionParams, Option<HircDiagnosticKind>)> {
    use ActionKind as K;
    let params = match kind {
        K::Play => ActionParams::Play {
            fade_curve: read_fade_curve(r)?,
            bank_id: r.u32("play bank id")?,
        },
        K::Stop => ActionParams::Stop {
            fade_curve: read_fade_curve(r)?,
            exceptions: read_exceptions(r)?,
        },
        K::Mute | K::Unmute => ActionParams::Mute {
            fade_curve: read_fade_curve(r)?,
            exceptions: read_exceptions(r)?,
        },
        K::Pause => ActionParams::Pause {
            fade_curve: read_fade_curve(r)?,
            include_pending_resume: r.u8("pause flags")? & 1 != 0,
            exceptions: read_exceptions(r)?,
        },
        K::Resume => ActionParams::Resume {
            fade_curve: read_fade_curve(r)?,
            master_resume: r.u8("resume flags")? & 1 != 0,
            exceptions: read_exceptions(r)?,
        },
        K::SetPitch
        | K::ResetPitch
        | K::SetVolume
        | K::ResetVolume
        | K::SetBusVolume
        | K::ResetBusVolume
        | K::SetLpf
        | K::ResetLpf
        | K::SetGameParameter
        | K::ResetGameParameter => ActionParams::SetValue {
            fade_curve: read_fade_curve(r)?,
            value_meaning: ValueMeaning::from_raw(r.u8("value meaning")?),
            base: r.f32("value")?,
            min: r.f32("value min")?,
            max: r.f32("value max")?,
            exceptions: read_exceptions(r)?,
        },
        K::SetState => ActionParams::SetState {
            group_id: r.u32("state group id")?,
            state_id: r.u32("state id")?,
        },
        K::SetSwitch => ActionParams::SetSwitch {
            group_id: r.u32("switch group id")?,
            switch_id: r.u32("switch id")?,
        },
        K::BypassFx | K::ResetBypassFx => ActionParams::BypassFx {
            bypass: r.bool("bypass")?,
            target_mask: r.u8("bypass target mask")?,
            exceptions: read_exceptions(r)?,
        },
        K::Break | K::Trigger => ActionParams::None,
        K::Seek => {
            let start = r.pos;
            match read_seek(r) {
                Ok(params) if r.remaining() == 0 => params,
                _ => {
                    r.pos = start;
                    return unverified_action(action_type, r);
                }
            }
        }
        K::PlayAndContinue
        | K::UseState
        | K::UnuseState
        | K::StopEvent
        | K::PauseEvent
        | K::ResumeEvent
        | K::Duck
        | K::Unknown(_) => return unverified_action(action_type, r),
    };
    Ok((params, None))
}

fn read_seek(r: &mut Reader) -> Parsed<ActionParams> {
    Ok(ActionParams::Seek {
        relative_to_duration: r.bool("seek relative to duration")?,
        base: r.f32("seek value")?,
        min: r.f32("seek min")?,
        max: r.f32("seek max")?,
        snap_to_nearest_marker: r.bool("seek snap to marker")?,
        exceptions: read_exceptions(r)?,
    })
}

/// Keep the rest of an action whose tail layout is unverified as bytes.
fn unverified_action(action_type: u16, r: &mut Reader) -> Parsed<(ActionParams, Option<HircDiagnosticKind>)> {
    let rest = r.take(r.remaining(), "action parameters")?.to_vec();
    Ok((
        ActionParams::Unparsed(rest),
        Some(HircDiagnosticKind::UnverifiedActionLayout { action_type }),
    ))
}

fn read_random_sequence(id: u32, r: &mut Reader) -> Parsed<RandomSequenceContainer> {
    let base = read_node_base(r)?;
    let loop_count = r.u16("loop count")?;
    let loop_mod_min = r.i16("loop modifier min")?;
    let loop_mod_max = r.i16("loop modifier max")?;
    let transition_time_ms = r.f32("transition time")?;
    let transition_mod_min_ms = r.f32("transition modifier min")?;
    let transition_mod_max_ms = r.f32("transition modifier max")?;
    let avoid_repeat_count = r.u16("avoid repeat count")?;
    let transition_mode = TransitionMode::from_raw(r.u8("transition mode")?);
    let random_mode = RandomMode::from_raw(r.u8("random mode")?);
    let mode = PlayMode::from_raw(r.u8("play mode")?);
    let is_using_weight = r.bool("using weight")?;
    let reset_playlist_at_each_play = r.bool("reset playlist at each play")?;
    let restart_backward = r.bool("restart backward")?;
    let continuous = r.bool("continuous")?;
    let global = r.bool("global")?;
    let children = r.ids("children")?;
    let entries = r.count_u16(8, "playlist count")?;
    let playlist = (0..entries)
        .map(|_| {
            Ok(PlaylistEntry {
                node_id: r.u32("playlist node id")?,
                weight: r.i32("playlist weight")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    Ok(RandomSequenceContainer {
        id,
        base,
        loop_count,
        loop_mod_min,
        loop_mod_max,
        transition_time_ms,
        transition_mod_min_ms,
        transition_mod_max_ms,
        avoid_repeat_count,
        transition_mode,
        random_mode,
        mode,
        is_using_weight,
        reset_playlist_at_each_play,
        restart_backward,
        continuous,
        global,
        children,
        playlist,
    })
}

fn read_switch(id: u32, r: &mut Reader) -> Parsed<SwitchContainer> {
    let base = read_node_base(r)?;
    let group_type = SwitchGroupType::from_raw(r.u32("switch group type")?);
    let group_id = r.u32("switch group id")?;
    let default_switch = r.u32("default switch")?;
    let continuous_validation = r.bool("continuous validation")?;
    let children = r.ids("children")?;
    let packages = r.count_u32(8, "switch package count")?;
    let packages = (0..packages)
        .map(|_| {
            Ok(SwitchPackage {
                switch_id: r.u32("switch package id")?,
                node_ids: r.ids("switch package nodes")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    let params = r.count_u32(18, "switch child parameter count")?;
    let child_params = (0..params)
        .map(|_| {
            Ok(SwitchChildParams {
                node_id: r.u32("switch child id")?,
                first_only: r.bool("switch child first only")?,
                continue_playback: r.bool("switch child continue playback")?,
                on_switch_mode: OnSwitchMode::from_raw(r.u32("switch child on-switch mode")?),
                fade_out_ms: r.i32("switch child fade out")?,
                fade_in_ms: r.i32("switch child fade in")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    Ok(SwitchContainer {
        id,
        base,
        group_type,
        group_id,
        default_switch,
        continuous_validation,
        children,
        packages,
        child_params,
    })
}

fn read_actor_mixer(id: u32, r: &mut Reader) -> Parsed<ActorMixer> {
    let base = read_node_base(r)?;
    let children = r.ids("children")?;
    Ok(ActorMixer { id, base, children })
}

fn read_layer(id: u32, r: &mut Reader) -> Parsed<LayerContainer> {
    let base = read_node_base(r)?;
    let children = r.ids("children")?;
    let layers = r.count_u32(14, "layer count")?;
    let layers = (0..layers)
        .map(|_| {
            let layer_id = r.u32("layer id")?;
            let rtpcs = read_rtpcs(r)?;
            let crossfade_parameter_id = r.u32("layer crossfade parameter")?;
            let associations = r.count_u32(8, "layer association count")?;
            let associations = (0..associations)
                .map(|_| {
                    let child_id = r.u32("layer association child")?;
                    let points = r.count_u32(12, "layer association point count")?;
                    Ok(LayerAssociation {
                        child_id,
                        points: read_points(r, points)?,
                    })
                })
                .collect::<Parsed<Vec<_>>>()?;
            Ok(Layer {
                id: layer_id,
                rtpcs,
                crossfade_parameter_id,
                associations,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    Ok(LayerContainer {
        id,
        base,
        children,
        layers,
    })
}

fn read_bus(id: u32, kind: BusKind, r: &mut Reader) -> Parsed<Bus> {
    let parent_bus_id = r.u32("parent bus id")?;
    let props = read_props(r, false)?;
    let positioning_enabled = r.bool("bus positioning enabled")?;
    let panner_enabled = r.bool("bus panner enabled")?;
    let kill_newest = r.bool("bus kill newest")?;
    let use_virtual_behavior = r.bool("bus use virtual behavior")?;
    let max_instances = r.u16("bus max instances")?;
    let max_instances_override_parent = r.bool("bus max instances override parent")?;
    let channel_config = r.u32("bus channel config")?;
    let is_hdr_bus = r.bool("bus HDR")?;
    let hdr_release_mode_exponential = r.bool("bus HDR release mode")?;
    let recovery_time_ms = r.i32("bus recovery time")?;
    let max_duck_volume_db = r.f32("bus max duck volume")?;
    let ducks = r.count_u32(18, "duck count")?;
    let ducks = (0..ducks)
        .map(|_| {
            Ok(Duck {
                target_bus_id: r.u32("duck target bus")?,
                volume_db: r.f32("duck volume")?,
                fade_out_ms: r.i32("duck fade out")?,
                fade_in_ms: r.i32("duck fade in")?,
                fade_curve: read_fade_curve(r)?,
                target_prop: PropId(r.u8("duck target property")?),
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    let fx = read_fx_slots(r, false)?;
    let rtpcs = read_rtpcs(r)?;
    let state_groups = read_state_groups(r)?;
    let feedback_bus_id = r.u32("feedback bus id")?;
    Ok(Bus {
        id,
        kind,
        parent_bus_id,
        props,
        positioning_enabled,
        panner_enabled,
        kill_newest,
        use_virtual_behavior,
        max_instances,
        max_instances_override_parent,
        channel_config,
        is_hdr_bus,
        hdr_release_mode_exponential,
        recovery_time_ms,
        max_duck_volume_db,
        ducks,
        fx,
        rtpcs,
        state_groups,
        feedback_bus_id,
    })
}

fn read_attenuation(id: u32, r: &mut Reader) -> Parsed<Attenuation> {
    let cone = if r.bool("cone enabled")? {
        Some(Cone {
            inside_degrees: r.f32("cone inside")?,
            outside_degrees: r.f32("cone outside")?,
            outside_volume_db: r.f32("cone outside volume")?,
            low_pass: r.f32("cone low pass")?,
        })
    } else {
        None
    };
    let curve_to_use = r.array::<5>("curve to use")?.map(|index| index as i8);
    let curves = r.count_u8(3, "attenuation curve count")?;
    let curves = (0..curves)
        .map(|_| {
            let scaling = CurveScaling::from_raw(r.u8("attenuation curve scaling")?);
            let points = r.count_u16(12, "attenuation curve point count")?;
            Ok(ScaledCurve {
                scaling,
                points: read_points(r, points)?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    let rtpcs = read_rtpcs(r)?;
    Ok(Attenuation {
        id,
        cone,
        curve_to_use,
        curves,
        rtpcs,
    })
}

fn read_fx(id: u32, r: &mut Reader) -> Parsed<FxObject> {
    let plugin_id = r.u32("effect plugin id")?;
    let size = r.u32("effect parameter size")? as usize;
    let params = r.take(size, "effect parameters")?.to_vec();
    let media = r.count_u8(5, "effect media count")?;
    let media = (0..media)
        .map(|_| Ok((r.u8("effect media index")?, r.u32("effect media source")?)))
        .collect::<Parsed<Vec<_>>>()?;
    let rtpcs = read_rtpcs(r)?;
    Ok(FxObject {
        id,
        plugin_id,
        params,
        media,
        rtpcs,
    })
}

// --- Music (types 10–13; `music88.py`) -------------------------------------

fn read_music_node(r: &mut Reader) -> Parsed<MusicNodeParams> {
    let base = read_node_base(r)?;
    let children = r.ids("music children")?;
    let meter = Meter {
        grid_period_ms: r.f64("grid period")?,
        grid_offset_ms: r.f64("grid offset")?,
        tempo_bpm: r.f32("tempo")?,
        beats_per_bar: r.u8("time signature beats")?,
        beat_unit: r.u8("time signature unit")?,
        override_parent: r.bool("meter override parent")?,
    };
    let stingers = r.count_u32(24, "stinger count")?;
    let stingers = (0..stingers)
        .map(|_| {
            Ok(Stinger {
                trigger_id: r.u32("stinger trigger id")?,
                segment_id: r.u32("stinger segment id")?,
                sync_play_at: SyncType::from_raw(r.u32("stinger sync")?),
                cue_filter_hash: r.u32("stinger cue filter")?,
                dont_repeat_ms: r.i32("stinger don't-repeat time")?,
                segment_lookahead: r.u32("stinger segment lookahead")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    Ok(MusicNodeParams {
        base,
        children,
        meter,
        stingers,
    })
}

fn read_music_segment(id: u32, r: &mut Reader) -> Parsed<MusicSegment> {
    let node = read_music_node(r)?;
    let duration_ms = r.f64("segment duration")?;
    let markers = r.count_u32(16, "marker count")?;
    let markers = (0..markers)
        .map(|_| {
            let marker_id = r.u32("marker id")?;
            let position_ms = r.f64("marker position")?;
            let length = r.u32("marker name length")? as usize;
            let name = r.take(length, "marker name")?;
            let name = name.strip_suffix(&[0]).unwrap_or(name);
            Ok(MusicMarker {
                id: marker_id,
                position_ms,
                name: String::from_utf8_lossy(name).into_owned(),
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    Ok(MusicSegment {
        id,
        node,
        duration_ms,
        markers,
    })
}

fn read_music_track(id: u32, r: &mut Reader) -> Parsed<MusicTrack> {
    let sources = r.count_u32(17, "track source count")?;
    let sources = (0..sources)
        .map(|_| {
            let source = read_bank_source(r)?;
            if let StreamType::Unknown(raw) = source.stream_type {
                return Err(ParseError::Invalid {
                    field: "track source stream type",
                    value: u64::from(raw),
                });
            }
            Ok(source)
        })
        .collect::<Parsed<Vec<_>>>()?;
    let clips = r.count_u32(40, "clip count")?;
    let clips = (0..clips)
        .map(|_| {
            Ok(TrackClip {
                subtrack: r.u32("clip subtrack")?,
                source_id: r.u32("clip source id")?,
                play_at_ms: r.f64("clip play at")?,
                begin_trim_ms: r.f64("clip begin trim")?,
                end_trim_ms: r.f64("clip end trim")?,
                source_duration_ms: r.f64("clip source duration")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    let subtrack_count = if clips.is_empty() { None } else { Some(r.u32("subtrack count")?) };
    let automation = r.count_u32(12, "automation count")?;
    let automation = (0..automation)
        .map(|_| {
            let clip_index = r.u32("automation clip index")?;
            let kind = AutomationKind::from_raw(r.u32("automation kind")?);
            let points = r.count_u32(12, "automation point count")?;
            Ok(ClipAutomation {
                clip_index,
                kind,
                points: read_points(r, points)?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    let base = read_node_base(r)?;
    let track_type = MusicTrackType::from_raw(r.u32("track type")?);
    let lookahead_ms = r.i32("track lookahead")?;
    Ok(MusicTrack {
        id,
        sources,
        clips,
        subtrack_count,
        automation,
        base,
        track_type,
        lookahead_ms,
    })
}

fn read_music_fade(r: &mut Reader) -> Parsed<MusicFade> {
    Ok(MusicFade {
        time_ms: r.i32("fade time")?,
        curve: CurveShape::from_raw(r.u32("fade curve")?),
        offset_ms: r.i32("fade offset")?,
    })
}

/// The smallest transition rule: empty id lists, no transition object.
const MIN_RULE_SIZE: usize = 4 + 4 + 12 + 4 + 4 + 1 + 12 + 4 + 4 + 2 + 1 + 1 + 1;

fn read_rules(r: &mut Reader) -> Parsed<Vec<TransitionRule>> {
    let count = r.count_u32(MIN_RULE_SIZE, "transition rule count")?;
    (0..count)
        .map(|_| {
            let source_ids = r.ids("rule source ids")?;
            let destination_ids = r.ids("rule destination ids")?;
            let source_fade = read_music_fade(r)?;
            let sync = SyncType::from_raw(r.u32("rule sync")?);
            let source_cue_filter_hash = r.u32("rule source cue filter")?;
            let play_post_exit = r.bool("rule play post-exit")?;
            let destination_fade = read_music_fade(r)?;
            let destination_cue_filter_hash = r.u32("rule destination cue filter")?;
            let jump_to_id = r.u32("rule jump to id")?;
            let entry = EntryType::from_raw(r.u16("rule entry type")?);
            let play_pre_entry = r.bool("rule play pre-entry")?;
            let match_source_cue_name = r.bool("rule match source cue")?;
            let transition_object = if r.bool("rule has transition object")? {
                Some(TransitionObject {
                    segment_id: r.u32("transition segment id")?,
                    fade_in: read_music_fade(r)?,
                    fade_out: read_music_fade(r)?,
                    play_pre_entry: r.bool("transition play pre-entry")?,
                    play_post_exit: r.bool("transition play post-exit")?,
                })
            } else {
                None
            };
            Ok(TransitionRule {
                source_ids,
                destination_ids,
                source_fade,
                sync,
                source_cue_filter_hash,
                play_post_exit,
                destination_fade,
                destination_cue_filter_hash,
                jump_to_id,
                entry,
                play_pre_entry,
                match_source_cue_name,
                transition_object,
            })
        })
        .collect()
}

/// One stored decision tree row before the union is decoded.
struct RawTreeNode {
    key: u32,
    target: u32,
    weight: u16,
    probability: u16,
}

/// Decode the packed tree as `music88.py` does: walk from the root; at full
/// depth, or when the packed `(first, count)` runs past the array, the word
/// is an audio node id. A row visited twice or never is an error.
fn decode_tree(rows: &[RawTreeNode], depth: usize) -> Parsed<Vec<DecisionNode>> {
    let mut nodes: Vec<Option<DecisionNode>> = vec![None; rows.len()];
    let mut pending: Vec<(usize, usize)> = if rows.is_empty() { Vec::new() } else { vec![(0, 0)] };
    while let Some((index, level)) = pending.pop() {
        let invalid = ParseError::Invalid {
            field: "decision tree row reused",
            value: index as u64,
        };
        let (Some(row), Some(slot)) = (rows.get(index), nodes.get_mut(index)) else {
            return Err(invalid);
        };
        if slot.is_some() {
            return Err(invalid);
        }
        let first = (row.target & 0xFFFF) as u16;
        let count = (row.target >> 16) as u16;
        let end = usize::from(first) + usize::from(count);
        let target = if level == depth || end > rows.len() {
            DecisionTarget::AudioNode(row.target)
        } else {
            pending.extend((usize::from(first)..end).map(|child| (child, level + 1)));
            DecisionTarget::Children { first, count }
        };
        *slot = Some(DecisionNode {
            key: row.key,
            weight: row.weight,
            probability: row.probability,
            target,
        });
    }
    nodes
        .into_iter()
        .enumerate()
        .map(|(index, node)| {
            node.ok_or(ParseError::Invalid {
                field: "decision tree row unreachable",
                value: index as u64,
            })
        })
        .collect()
}

fn read_music_switch(id: u32, r: &mut Reader) -> Parsed<MusicSwitch> {
    let node = read_music_node(r)?;
    let rules = read_rules(r)?;
    let continue_playback = r.bool("continue playback")?;
    let depth = r.count_u32(5, "decision tree depth")?;
    let group_ids = (0..depth).map(|_| r.u32("argument group id")).collect::<Parsed<Vec<_>>>()?;
    let group_types = (0..depth).map(|_| r.u8("argument group type")).collect::<Parsed<Vec<_>>>()?;
    let arguments = group_ids
        .into_iter()
        .zip(group_types)
        .map(|(group_id, group_type)| SwitchArgument {
            group_id,
            group_type: SwitchGroupType::from_raw(u32::from(group_type)),
        })
        .collect();
    let size = r.u32("decision tree size")?;
    let tree_mode = r.u8("decision tree mode")?;
    if size % 12 != 0 {
        return Err(ParseError::Invalid {
            field: "decision tree size",
            value: u64::from(size),
        });
    }
    let rows = r.fits((size / 12) as usize, 12, "decision tree rows")?;
    let rows = (0..rows)
        .map(|_| {
            Ok(RawTreeNode {
                key: r.u32("decision key")?,
                target: r.u32("decision target")?,
                weight: r.u16("decision weight")?,
                probability: r.u16("decision probability")?,
            })
        })
        .collect::<Parsed<Vec<_>>>()?;
    let tree = decode_tree(&rows, depth)?;
    Ok(MusicSwitch {
        id,
        node,
        rules,
        continue_playback,
        arguments,
        tree_mode,
        tree,
    })
}

fn read_music_random_sequence(id: u32, r: &mut Reader) -> Parsed<MusicRandomSequence> {
    let node = read_music_node(r)?;
    let rules = read_rules(r)?;
    let count = r.count_u32(26, "playlist item count")?;
    let mut playlist = Vec::with_capacity(count);
    // A single preorder tree: `pending` counts items still owed to it.
    let mut pending: i64 = 1;
    for index in 0..count {
        if pending == 0 {
            return Err(ParseError::Invalid {
                field: "playlist item after the tree",
                value: index as u64,
            });
        }
        let item = MusicPlaylistItem {
            segment_id: r.u32("playlist segment id")?,
            item_id: r.u32("playlist item id")?,
            child_count: r.u32("playlist child count")?,
            playlist_type: MusicPlaylistType::from_raw(r.u32("playlist type")?),
            loop_count: r.i16("playlist loop")?,
            weight: r.u32("playlist weight")?,
            avoid_repeat_count: r.u16("playlist avoid repeat")?,
            is_using_weight: r.bool("playlist using weight")?,
            is_shuffle: r.bool("playlist shuffle")?,
        };
        pending += i64::from(item.child_count) - 1;
        playlist.push(item);
    }
    if count > 0 && pending != 0 {
        return Err(ParseError::Invalid {
            field: "playlist tree incomplete",
            value: pending.unsigned_abs(),
        });
    }
    Ok(MusicRandomSequence {
        id,
        node,
        rules,
        playlist,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A little-endian byte builder for synthetic records.
    #[derive(Default)]
    struct W(Vec<u8>);

    impl W {
        fn u8(&mut self, v: u8) -> &mut Self {
            self.0.push(v);
            self
        }
        fn u16(&mut self, v: u16) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn i16(&mut self, v: i16) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn i32(&mut self, v: i32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f32(&mut self, v: f32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f64(&mut self, v: f64) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn bytes(&mut self, v: &[u8]) -> &mut Self {
            self.0.extend_from_slice(v);
            self
        }
        fn ids(&mut self, ids: &[u32]) -> &mut Self {
            self.u32(ids.len() as u32);
            for &id in ids {
                self.u32(id);
            }
            self
        }
        fn prop_value(&mut self, id: u8, v: PropValue) -> &mut Self {
            match v {
                PropValue::Int(i) => {
                    assert!(PropId(id).is_integer());
                    self.i32(i)
                }
                PropValue::Float(f) => self.f32(f),
            }
        }
        /// A property bundle (and, when `ranges` is given, the range bundle).
        fn props(&mut self, values: &[(u8, PropValue)], ranges: Option<&[(u8, PropValue, PropValue)]>) -> &mut Self {
            self.u8(values.len() as u8);
            for (id, _) in values {
                self.u8(*id);
            }
            for &(id, v) in values {
                self.prop_value(id, v);
            }
            if let Some(ranges) = ranges {
                self.u8(ranges.len() as u8);
                for (id, _, _) in ranges {
                    self.u8(*id);
                }
                for &(id, min, max) in ranges {
                    self.prop_value(id, min).prop_value(id, max);
                }
            }
            self
        }
        fn points(&mut self, points: &[(f32, f32, u32)]) -> &mut Self {
            for &(x, y, shape) in points {
                self.f32(x).f32(y).u32(shape);
            }
            self
        }
        fn take(&mut self) -> Vec<u8> {
            std::mem::take(&mut self.0)
        }
    }

    fn f(v: f32) -> PropValue {
        PropValue::Float(v)
    }

    /// A minimal `NodeBaseParams`: no effects, no positioning, no sends,
    /// zeroed limits, no states or RTPCs.
    fn node_base(w: &mut W, parent: u32, priority_override: bool, props: &[(u8, PropValue)]) {
        w.u8(0).u8(0); // effect override, effect count
        w.u32(0).u32(parent).u8(u8::from(priority_override)).u8(0);
        w.props(props, Some(&[]));
        w.u8(0); // positioning bits
        w.u8(0).u8(0).u8(0).u8(0); // aux sends
        w.u8(0).u8(0).u8(0).u16(0).bytes(&[0; 8]); // advanced settings
        w.u32(0); // state groups
        w.u16(0); // RTPCs
        w.u32(0); // feedback bus
    }

    fn record(type_code: u8, body: Vec<u8>) -> (u8, Vec<u8>) {
        (type_code, body)
    }

    fn hirc(records: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut out = (records.len() as u32).to_le_bytes().to_vec();
        for (type_code, body) in records {
            out.push(*type_code);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
        }
        out
    }

    fn sound(id: u32, source: u32, stream: u32, parent: u32, props: &[(u8, PropValue)]) -> (u8, Vec<u8>) {
        let mut w = W::default();
        w.u32(id).u32(0x0004_0001).u32(stream).u32(source).u32(source);
        if stream != 1 {
            w.u32(0).u32(1835);
        }
        w.u8(0);
        node_base(&mut w, parent, false, props);
        record(2, w.take())
    }

    fn play(id: u32, target: u32, fade_ms: i32, curve: u8) -> (u8, Vec<u8>) {
        let mut w = W::default();
        w.u32(id).u16(0x0403).u32(target).u8(0);
        w.props(&[(0x0F, PropValue::Int(fade_ms))], Some(&[(0x0E, PropValue::Int(10), PropValue::Int(20))]));
        w.u8(curve).u32(0xCEDA_81F7);
        record(3, w.take())
    }

    fn event(id: u32, actions: &[u32]) -> (u8, Vec<u8>) {
        let mut w = W::default();
        w.u32(id).ids(actions);
        record(4, w.take())
    }

    fn records_of(records: &[(u8, Vec<u8>)]) -> HircRecords {
        let mut out = HircRecords::new();
        let diagnostics = out.add_bank(1, 88, &hirc(records));
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
        out
    }

    #[test]
    fn other_bank_versions_are_refused_whole() {
        let bytes = hirc(&[event(1, &[])]);
        let mut records = HircRecords::new();
        for version in [87, 112, 150] {
            let diagnostics = records.add_bank(7, version, &bytes);
            assert_eq!(diagnostics.len(), 1);
            assert_eq!(diagnostics[0].kind, HircDiagnosticKind::UnsupportedVersion { version });
            assert_eq!(diagnostics[0].bank_id, 7);
        }
        assert!(records.object(1).is_none());
        assert!(records.banks().is_empty());
        assert_eq!(records.diagnostics().len(), 3);
    }

    #[test]
    fn a_play_event_reaches_its_sound_and_media() {
        let records = records_of(&[
            sound(100, 828_956_482, 1, 0, &[(0x07, PropValue::Int(0)), (0x19, f(0.25))]),
            play(50, 100, 800, 2),
            event(1, &[50]),
        ]);
        let actions = records.event_actions(1).expect("the event");
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].action_id, 50);
        assert_eq!(actions[0].bank_id, Some(1));
        let action = actions[0].action.expect("the action");
        assert_eq!(action.kind(), ActionKind::Play);
        assert!(action.scope().game_object());
        assert_eq!(action.scope().selection(), ScopeSelection::Target);
        assert_eq!(action.transition_ms(), 800);
        assert_eq!(action.delay_ms(), 0);
        assert_eq!(action.delay_range_ms(), (10, 20));
        assert_eq!(action.fade_curve(), Some(CurveShape::Log1));
        assert_eq!(action.params, ActionParams::Play { fade_curve: CurveShape::Log1, bank_id: 0xCEDA_81F7 });

        let sound = records.sound(action.target_id).expect("the sound");
        assert_eq!(sound.source.source_id, 828_956_482);
        assert_eq!(sound.source.stream_type, StreamType::Streamed);
        assert_eq!(sound.source.location(), MediaLocation::Streamed);
        assert_eq!(sound.source.codec(), Some(Codec::Vorbis));
        assert_eq!(sound.loop_count(), LoopCount::Infinite);
        assert_eq!(sound.initial_delay_seconds(), 0.25);
        assert!(records.event_actions(2).is_none(), "no such event");
    }

    #[test]
    fn embedded_and_prefetch_sources_carry_their_sizes() {
        let records = records_of(&[sound(1, 11, 0, 0, &[]), sound(2, 12, 2, 0, &[(0x07, PropValue::Int(3))])]);
        let embedded = records.sound(1).expect("embedded");
        assert_eq!(embedded.source.location(), MediaLocation::Embedded { in_memory_size: 1835 });
        assert_eq!(embedded.loop_count(), LoopCount::Plays(1));
        let prefetch = records.sound(2).expect("prefetch");
        assert_eq!(prefetch.source.location(), MediaLocation::Prefetch { prefetch_size: 1835 });
        assert_eq!(prefetch.loop_count(), LoopCount::Plays(3));
    }

    /// One action of `action_type` with a 1,200 ms fade, then `tail`.
    fn action(id: u32, action_type: u16, target: u32, tail: &[u8]) -> (u8, Vec<u8>) {
        let mut w = W::default();
        w.u32(id).u16(action_type).u32(target).u8(0);
        w.props(&[(0x0F, PropValue::Int(1200))], Some(&[]));
        w.bytes(tail);
        record(3, w.take())
    }

    #[test]
    fn control_actions_read_their_kind_specific_parameters() {
        let mut stop = W::default();
        stop.u8(4).u32(1).u32(77).u8(1);
        let mut set_value = W::default();
        set_value.u8(4).u8(2).f32(0.5).f32(-0.1).f32(0.1).u32(0);
        let mut set_state = W::default();
        set_state.u32(1_907_436_739).u32(2_768_609_814);
        let mut set_switch = W::default();
        set_switch.u32(2_880_364_041).u32(1_069_431_850);
        let mut pause = W::default();
        pause.u8(4).u8(1).u32(0);
        let mut resume = W::default();
        resume.u8(4).u8(0).u32(0);
        let mut bypass = W::default();
        bypass.u8(1).u8(3).u32(0);
        let mut mute = W::default();
        mute.u8(9).u32(0);
        let records = records_of(&[
            action(1, 0x0103, 512_434_505, &stop.take()),
            action(2, 0x1302, 3_175_919_316, &set_value.take()),
            action(3, 0x1204, 0, &set_state.take()),
            action(4, 0x1901, 0, &set_switch.take()),
            action(5, 0x0202, 9, &pause.take()),
            action(6, 0x0304, 0, &resume.take()),
            action(7, 0x1A02, 9, &bypass.take()),
            action(8, 0x0602, 9, &mute.take()),
            action(9, 0x1D02, 3_296_969_611, &[]),
            action(10, 0x1C03, 9, &[]),
        ]);
        let stop = records.action(1).expect("stop");
        assert_eq!(stop.kind(), ActionKind::Stop);
        assert!(stop.scope().game_object());
        assert_eq!(stop.transition_ms(), 1200);
        assert_eq!(stop.fade_curve(), Some(CurveShape::Linear));
        assert_eq!(stop.exceptions(), [ActionException { id: 77, is_bus: true }]);

        let set_value = records.action(2).expect("set game parameter");
        assert_eq!(set_value.kind(), ActionKind::SetGameParameter);
        assert!(!set_value.scope().game_object(), "0x1302 is global");
        assert_eq!(
            set_value.params,
            ActionParams::SetValue {
                fade_curve: CurveShape::Linear,
                value_meaning: ValueMeaning::Offset,
                base: 0.5,
                min: -0.1,
                max: 0.1,
                exceptions: Vec::new(),
            }
        );
        assert_eq!(records.action(3).map(|a| &a.params), Some(&ActionParams::SetState { group_id: 1_907_436_739, state_id: 2_768_609_814 }));
        assert_eq!(records.action(3).map(|a| a.scope().selection()), Some(ScopeSelection::All));
        assert_eq!(records.action(4).map(|a| &a.params), Some(&ActionParams::SetSwitch { group_id: 2_880_364_041, switch_id: 1_069_431_850 }));
        assert_eq!(records.action(4).map(|a| a.scope().selection()), Some(ScopeSelection::None));
        assert!(matches!(records.action(5).map(|a| &a.params), Some(ActionParams::Pause { include_pending_resume: true, .. })));
        assert!(matches!(records.action(6).map(|a| &a.params), Some(ActionParams::Resume { master_resume: false, .. })));
        assert!(matches!(records.action(7).map(|a| &a.params), Some(ActionParams::BypassFx { bypass: true, target_mask: 3, .. })));
        assert_eq!(records.action(8).and_then(Action::fade_curve), Some(CurveShape::Constant));
        assert_eq!(records.action(9).map(|a| (a.kind(), &a.params)), Some((ActionKind::Trigger, &ActionParams::None)));
        assert_eq!(records.action(10).map(|a| a.kind()), Some(ActionKind::Break));
    }

    #[test]
    fn an_action_kind_without_a_verified_layout_is_kept_and_reported() {
        let mut records = HircRecords::new();
        let diagnostics = records.add_bank(3, 88, &hirc(&[action(1, 0x0503, 9, &[4, 1, 2, 3])]));
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].kind, HircDiagnosticKind::UnverifiedActionLayout { action_type: 0x0503 });
        assert_eq!(diagnostics[0].object_id, Some(1));
        let action = records.action(1).expect("kept as an action");
        assert_eq!(action.kind(), ActionKind::PlayAndContinue);
        assert_eq!(action.target_id, 9);
        assert_eq!(action.params, ActionParams::Unparsed(vec![4, 1, 2, 3]));
    }

    #[test]
    fn a_seek_action_is_read_only_when_it_ends_exactly() {
        let mut seek = W::default();
        seek.u8(1).f32(0.5).f32(0.0).f32(0.0).u8(1).u32(0);
        let seek = seek.take();
        let records = records_of(&[action(1, 0x1E03, 9, &seek)]);
        assert!(matches!(records.action(1).map(|a| &a.params), Some(ActionParams::Seek { relative_to_duration: true, snap_to_nearest_marker: true, .. })));

        let mut longer = seek;
        longer.push(0);
        let mut records = HircRecords::new();
        let diagnostics = records.add_bank(1, 88, &hirc(&[action(1, 0x1E03, 9, &longer)]));
        assert_eq!(diagnostics[0].kind, HircDiagnosticKind::UnverifiedActionLayout { action_type: 0x1E03 });
        assert_eq!(records.action(1).map(|a| &a.params), Some(&ActionParams::Unparsed(longer)));
    }

    #[test]
    fn containers_keep_children_playlists_and_packages_apart() {
        let mut ranseq = W::default();
        ranseq.u32(200);
        node_base(&mut ranseq, 300, false, &[(0x00, f(-2.0)), (0x05, f(10.0))]);
        ranseq.u16(0).i16(0).i16(0).f32(1000.0).f32(0.0).f32(0.0).u16(1);
        ranseq.u8(3).u8(1).u8(0).u8(0).u8(1).u8(0).u8(1).u8(1);
        ranseq.ids(&[100, 101]);
        ranseq.u16(3).u32(101).i32(100_000).u32(100).i32(25_000).u32(999).i32(25_000);

        let mut switch = W::default();
        switch.u32(400);
        node_base(&mut switch, 0, false, &[]);
        switch.u32(0).u32(84_004_216).u32(3_111_576_190).u8(0);
        switch.ids(&[100, 101]);
        switch.u32(3);
        switch.u32(3_111_576_190).ids(&[100]);
        switch.u32(2_204_441_813).ids(&[101]);
        switch.u32(748_895_195).ids(&[]);
        switch.u32(1).u32(100).u8(0).u8(1).u32(1).i32(1000).i32(1000);

        let mut layer = W::default();
        layer.u32(500);
        node_base(&mut layer, 0, false, &[]);
        layer.ids(&[100, 101]);
        layer.u32(1).u32(7);
        layer.u16(1).u32(992_560_041).u32(2).u32(5).u8(0).u16(2).points(&[(0.0, -100.0, 4), (1.0, 0.0, 4)]);
        layer.u32(992_560_041);
        layer.u32(2);
        layer.u32(100).u32(2).points(&[(0.7, 1.0, 6), (0.9, 0.0, 4)]);
        layer.u32(101).u32(2).points(&[(0.7, 0.0, 5), (0.9, 1.0, 4)]);

        let mut mixer = W::default();
        mixer.u32(300);
        node_base(&mut mixer, 0, true, &[(0x00, f(-3.0)), (0x02, f(-100.0)), (0x05, f(80.0))]);
        mixer.ids(&[200]);

        let records = records_of(&[
            sound(100, 1, 0, 200, &[(0x00, f(-1.0))]),
            sound(101, 2, 0, 200, &[]),
            record(5, ranseq.take()),
            record(6, switch.take()),
            record(9, layer.take()),
            record(7, mixer.take()),
        ]);

        let ranseq = records.random_sequence(200).expect("random/sequence");
        assert_eq!(ranseq.mode, PlayMode::Random);
        assert_eq!(ranseq.random_mode, RandomMode::Shuffle);
        assert_eq!(ranseq.transition_mode, TransitionMode::Delay);
        assert_eq!(ranseq.avoid_repeat_count, 1);
        assert!(ranseq.continuous && ranseq.global && ranseq.reset_playlist_at_each_play);
        assert!(!ranseq.is_using_weight && ranseq.uses_weights());
        assert_eq!(ranseq.children, [100, 101]);
        let order: Vec<u32> = ranseq.playlist.iter().map(|e| e.node_id).collect();
        assert_eq!(order, [101, 100, 999], "playlist order, with an id outside the children");

        let switch = records.switch_container(400).expect("switch");
        assert_eq!(switch.group_type, SwitchGroupType::Switch);
        assert_eq!(switch.package(2_204_441_813), Some(&[101][..]));
        assert_eq!(switch.package(748_895_195), Some(&[][..]), "an empty package is silence");
        assert_eq!(switch.package(5), None, "no package: the caller tries the default");
        assert_eq!(switch.child_params[0].on_switch_mode, OnSwitchMode::Stop);
        assert!(switch.child_params[0].continue_playback);

        let layer = records.layer_container(500).expect("layer");
        assert_eq!(layer.layers.len(), 1);
        assert_eq!(layer.layers[0].rtpcs[0].parameter, RtpcParameter::PITCH);
        assert_eq!(layer.layers[0].associations[1].points[0].interpolation, CurveShape::SCurve);

        assert_eq!(records.children(200), [100, 101]);
        assert_eq!(records.children(100), [] as [u32; 0]);
        assert_eq!(records.parent_chain(100), [200, 300]);
        let effective = records.effective_props(100);
        assert_eq!(effective.float(PropId::VOLUME), Some(-6.0), "volume adds down the chain");
        assert_eq!(effective.float(PropId::PITCH), Some(-100.0));
        assert_eq!(effective.float(PropId::PRIORITY), Some(80.0), "priority comes from the overriding ancestor");
        assert_eq!(records.effective_props(200).float(PropId::PRIORITY), Some(80.0));
        assert!(records.effective_props(12345).values.is_empty());
    }

    #[test]
    fn node_base_params_read_every_field() {
        let mut w = W::default();
        w.u32(10).u32(0x0004_0001).u32(0).u32(5).u32(5).u32(0).u32(64).u8(0);
        w.u8(1).u8(1).u8(0b10).u8(0).u32(77).u8(1).u8(0); // effects
        w.u32(55).u32(0).u8(1).u8(1); // bus, parent, priority flags
        w.props(&[(0x05, f(60.0))], Some(&[(0x02, f(-50.0), f(50.0))]));
        w.u8(1); // positioning override
        w.u8(1).u8(1).u8(1); // 2D, 3D, panner
        w.u32(0).u32(874_331_550).u8(1); // user-defined, attenuation, spatialized
        w.u32(1).u8(1).i32(100).u8(0); // path mode, looping, transition, follow
        w.u32(2).f32(1.0).f32(0.0).f32(2.0).i32(5000).f32(-1.0).f32(0.0).f32(-2.0).i32(0);
        w.u32(1).u32(0).u32(2).f32(1.5).f32(2.5); // one path; offsets, then ranges
        w.u8(1).u8(1).u8(1).u8(1).u32(11).u32(12).u32(13).u32(14); // aux sends
        w.u8(1).u8(1).u8(1).u16(20).u8(0).u8(2).u8(1).u8(1).bytes(&[0; 4]);
        w.u32(1).u32(1_734_000_326).u8(0).u16(1).u32(4_238_081_526).u32(77);
        w.u16(1).u32(691_497_859).u32(3).u32(9).u8(2).u16(2).points(&[(-48.0, 0.0, 4), (0.0, 41.0, 9)]);
        w.u32(0);
        // An actor-mixer: its id, node base, then its children (none).
        let mut child = W::default();
        child.u32(11);
        node_base(&mut child, 10, false, &[]);
        child.u32(0);
        let records = records_of(&[record(2, w.take()), record(7, child.take())]);

        let sound = records.sound(10).expect("sound");
        assert_eq!(sound.source.file_offset, Some(0));
        assert_eq!(sound.source.in_memory_size, Some(64));
        let base = &sound.base;
        assert!(base.fx.override_parent);
        assert_eq!(base.fx.effects, [FxSlot { index: 0, fx_id: 77, is_share_set: true, is_rendered: false }]);
        assert_eq!(base.override_bus_id, 55);
        assert!(base.priority_override_parent && base.priority_apply_distance_factor);
        assert_eq!(base.props.range(PropId::PITCH), Some((f(-50.0), f(50.0))));
        let positioning = base.positioning.as_ref().expect("positioning");
        assert_eq!(positioning.panner_2d, Some(true));
        let three_d = positioning.three_d.as_ref().expect("3D");
        assert_eq!(three_d.attenuation_id, 874_331_550);
        let Positioning3dMode::UserDefined(path) = &three_d.mode else { panic!("a path") };
        assert_eq!(path.vertices.len(), 2);
        assert_eq!(path.playlist, [PathPlaylistItem { vertices_offset: 0, vertex_count: 2, x_range: 1.5, y_range: 2.5 }]);
        assert_eq!(base.aux.user_aux_bus_ids, Some([11, 12, 13, 14]));
        assert_eq!(base.advanced.virtual_queue_behavior, VirtualQueueBehavior::FromElapsedTime);
        assert_eq!(base.advanced.max_instances, 20);
        assert_eq!(base.advanced.below_threshold_behavior, BelowThresholdBehavior::SetAsVirtualVoice);
        assert_eq!(base.state_groups[0].states, [StateAssignment { state_id: 4_238_081_526, state_instance_id: 77 }]);
        assert_eq!(base.rtpcs[0].scaling, CurveScaling::Db);
        assert_eq!(base.rtpcs[0].points[1].interpolation, CurveShape::Constant);

        assert_eq!(records.parent_chain(11), [10]);
        assert_eq!(records.effective_positioning(11), Some(positioning), "positioning inherits");
        assert_eq!(records.effective_output_bus(11), Some(55));
        let advanced = records.effective_advanced(11).expect("advanced");
        assert_eq!(advanced.max_instances, 20, "the limit comes from the overriding parent");
        assert_eq!(advanced.below_threshold_behavior, BelowThresholdBehavior::SetAsVirtualVoice);
        assert_eq!(records.effective_props(11).float(PropId::PRIORITY), Some(60.0));
    }

    #[test]
    fn buses_states_attenuations_and_effects_parse() {
        let mut bus = W::default();
        bus.u32(3_803_692_087).u32(0).props(&[(0x04, f(-4.0))], None);
        bus.u8(0).u8(0).u8(0).u8(0).u16(0).u8(0).u32(0).u8(0).u8(1);
        bus.i32(1000).f32(-96.3).u32(1).u32(9).f32(-8.0).i32(1000).i32(1000).u8(4).u8(4);
        bus.u8(1).u8(0).u8(0).u32(77).u8(1).u8(0); // one effect
        bus.u16(1).u32(2_115_185_289).u32(4).u32(5).u8(2).u16(2).points(&[(0.0, -1.0, 4), (1.0, 0.0, 4)]);
        bus.u32(0).u32(0);
        let mut aux = W::default();
        aux.u32(5).u32(3_803_692_087).props(&[], None).bytes(&[0; 13]).i32(0).f32(-96.3).u32(0).u8(0).u16(0).u32(0).u32(0);
        let mut state = W::default();
        state.u32(6).props(&[(0x00, f(-3.0))], None);
        let mut attenuation = W::default();
        attenuation.u32(7).u8(1).f32(90.0).f32(180.0).f32(-6.0).f32(10.0).bytes(&[0, 0xFF, 0xFF, 1, 0xFF]);
        attenuation.u8(2).u8(2).u16(1).points(&[(0.0, -1.0, 4)]).u8(0).u16(1).points(&[(0.0, 0.0, 9)]).u16(0);
        let mut fx = W::default();
        fx.u32(8).u32(0x0081_0003).u32(3).bytes(&[1, 2, 3]).u8(1).u8(0).u32(1234).u16(0);
        let records = records_of(&[
            record(8, bus.take()),
            record(20, aux.take()),
            record(1, state.take()),
            record(14, attenuation.take()),
            record(18, fx.take()),
        ]);
        let bus = records.bus(3_803_692_087).expect("bus");
        assert_eq!(bus.kind, BusKind::Audio);
        assert_eq!(bus.props.float(PropId::BUS_VOLUME), Some(-4.0));
        assert!(bus.hdr_release_mode_exponential);
        assert_eq!(bus.ducks[0].target_prop, PropId::BUS_VOLUME);
        assert_eq!(bus.fx.effects.len(), 1);
        assert_eq!(bus.rtpcs[0].parameter, RtpcParameter::BUS_VOLUME);
        let aux = records.bus(5).expect("aux bus");
        assert_eq!(aux.kind, BusKind::Auxiliary);
        assert_eq!(records.object(5).map(HircObject::hirc_type), Some(HircType::AuxiliaryBus));
        assert_eq!(records.parent_chain(5), [3_803_692_087]);
        assert_eq!(records.state(6).and_then(|s| s.props.float(PropId::VOLUME)), Some(-3.0));
        let attenuation = records.attenuation(7).expect("attenuation");
        assert_eq!(attenuation.curve_to_use, [0, -1, -1, 1, -1]);
        assert_eq!(attenuation.curve(0).map(|c| c.scaling), Some(CurveScaling::Db));
        assert!(attenuation.curve(1).is_none(), "-1 is no curve");
        assert_eq!(attenuation.curve(3).map(|c| c.scaling), Some(CurveScaling::None));
        let fx = records.fx(8).expect("effect");
        assert_eq!(fx.params, [1, 2, 3]);
        assert_eq!(fx.media, [(0, 1234)]);
    }

    fn music_node(w: &mut W, children: &[u32]) {
        node_base(w, 0, false, &[]);
        w.ids(children);
        w.f64(500.0).f64(0.0).f32(120.0).u8(4).u8(4).u8(1);
        w.u32(1).u32(2_419_439_030).u32(290_299_956).u32(3).u32(0).i32(0).u32(1);
    }

    fn rule(w: &mut W, transition: bool) {
        w.ids(&[274_016_488]).ids(&[0xFFFF_FFFF]);
        w.i32(3000).u32(4).i32(0).u32(5).u32(1).u8(0);
        w.i32(3000).u32(4).i32(0).u32(0).u32(69_837_849).u16(3).u8(1).u8(0);
        w.u8(u8::from(transition));
        if transition {
            w.u32(759_792_032).i32(100).u32(4).i32(0).i32(200).u32(4).i32(0).u8(1).u8(0);
        }
    }

    #[test]
    fn music_records_parse() {
        let mut segment = W::default();
        segment.u32(797_000_453);
        music_node(&mut segment, &[585_899_496]);
        segment.f64(169_636.0).u32(3);
        segment.u32(43_573_010).f64(0.0).u32(0);
        segment.u32(2).f64(122_181.8).u32(2).bytes(b"2\0");
        segment.u32(1_539_036_744).f64(169_636.0).u32(0);

        let mut track = W::default();
        track.u32(585_899_496).u32(1);
        track.u32(0x0004_0001).u32(2).u32(42).u32(42).u32(0).u32(4096).u8(0);
        track.u32(1).u32(0).u32(42).f64(0.0).f64(0.0).f64(990.0).f64(10.0);
        track.u32(1); // subtrack count
        track.u32(1).u32(0).u32(3).u32(2).points(&[(17.5, 1.0, 4), (17.5, 0.0, 4)]);
        node_base(&mut track, 797_000_453, false, &[]);
        track.u32(1).i32(100);

        let mut switch = W::default();
        switch.u32(920_938_531);
        music_node(&mut switch, &[477_932_304]);
        switch.u32(1);
        rule(&mut switch, false);
        switch.u8(1).u32(1).u32(849_980_954).u8(0).u32(36).u8(0);
        switch.u32(0).u32((2 << 16) | 1).u16(0).u16(100);
        switch.u32(5).u32(477_932_304).u16(0).u16(100);
        switch.u32(0).u32(12_345).u16(0).u16(100);

        let mut playlist = W::default();
        playlist.u32(477_932_304);
        music_node(&mut playlist, &[797_000_453]);
        playlist.u32(1);
        rule(&mut playlist, true);
        playlist.u32(3);
        playlist.u32(0).u32(1).u32(2).u32(0).i16(2).u32(50_000).u16(0).u8(0).u8(0);
        playlist.u32(797_000_453).u32(2).u32(0).u32(0).i16(1).u32(50_000).u16(0).u8(0).u8(0);
        playlist.u32(797_000_453).u32(3).u32(0).u32(0).i16(1).u32(50_000).u16(0).u8(0).u8(0);

        let records = records_of(&[
            record(10, segment.take()),
            record(11, track.take()),
            record(12, switch.take()),
            record(13, playlist.take()),
        ]);
        let segment = records.music_segment(797_000_453).expect("segment");
        assert_eq!(segment.markers.len(), 3);
        assert_eq!(segment.markers[1].name, "2");
        assert_eq!(segment.node.meter.tempo_bpm, 120.0);
        assert_eq!(segment.node.stingers[0].sync_play_at, SyncType::NextBeat);
        assert_eq!(records.children(797_000_453), [585_899_496]);

        let track = records.music_track(585_899_496).expect("track");
        assert_eq!(track.sources[0].location(), MediaLocation::Prefetch { prefetch_size: 4096 });
        assert_eq!(track.clips[0].end_trim_ms, 990.0);
        assert_eq!(track.subtrack_count, Some(1));
        assert_eq!(track.automation[0].kind, AutomationKind::FadeOut);
        assert_eq!(track.track_type, MusicTrackType::Random);
        assert_eq!(records.parent_chain(585_899_496), [797_000_453]);

        let switch = records.music_switch(920_938_531).expect("music switch");
        assert_eq!(switch.rules[0].sync, SyncType::NextUserMarker);
        assert_eq!(switch.rules[0].entry, EntryType::RandomUserMarker);
        assert!(switch.rules[0].transition_object.is_none());
        assert_eq!(switch.arguments, [SwitchArgument { group_id: 849_980_954, group_type: SwitchGroupType::Switch }]);
        assert_eq!(switch.tree[0].target, DecisionTarget::Children { first: 1, count: 2 });
        assert_eq!(switch.tree[1].target, DecisionTarget::AudioNode(477_932_304));
        assert_eq!(switch.tree[2].target, DecisionTarget::AudioNode(12_345));

        let playlist = records.music_random_sequence(477_932_304).expect("playlist");
        assert_eq!(playlist.rules[0].transition_object.map(|t| t.segment_id), Some(759_792_032));
        assert_eq!(playlist.playlist.len(), 3);
        assert_eq!(playlist.playlist[0].child_count, 2);
        assert_eq!(playlist.playlist[0].playlist_type, MusicPlaylistType::ContinuousSequence);
    }

    #[test]
    fn malformed_music_trees_are_reported() {
        // A tree whose root names itself as its child reuses a row.
        let mut switch = W::default();
        switch.u32(1);
        music_node(&mut switch, &[]);
        switch.u32(0).u8(0).u32(1).u32(9).u8(0).u32(12).u8(0);
        switch.u32(0).u32(1 << 16).u16(0).u16(100);
        // A playlist whose root promises two children but has one.
        let mut playlist = W::default();
        playlist.u32(2);
        music_node(&mut playlist, &[]);
        playlist.u32(0).u32(2);
        playlist.u32(0).u32(1).u32(2).u32(0).i16(0).u32(50_000).u16(0).u8(0).u8(0);
        playlist.u32(9).u32(2).u32(0).u32(0).i16(0).u32(50_000).u16(0).u8(0).u8(0);
        // A tree size that is not whole rows.
        let mut uneven = W::default();
        uneven.u32(3);
        music_node(&mut uneven, &[]);
        uneven.u32(0).u8(0).u32(0).u32(13).u8(0).bytes(&[0; 13]);

        let mut records = HircRecords::new();
        let diagnostics =
            records.add_bank(1, 88, &hirc(&[record(12, switch.take()), record(13, playlist.take()), record(12, uneven.take())]));
        let kinds: Vec<_> = diagnostics.iter().map(|d| d.kind.clone()).collect();
        assert_eq!(
            kinds,
            [
                HircDiagnosticKind::InvalidValue { field: "decision tree row reused", value: 0 },
                HircDiagnosticKind::InvalidValue { field: "playlist tree incomplete", value: 1 },
                HircDiagnosticKind::InvalidValue { field: "decision tree size", value: 13 },
            ]
        );
        for id in 1..=3 {
            assert!(matches!(records.object(id), Some(HircObject::Unparsed(_))));
        }
    }

    #[test]
    fn an_unknown_type_is_reported_and_kept() {
        let mut records = HircRecords::new();
        let diagnostics = records.add_bank(4, 88, &hirc(&[event(1, &[]), record(21, vec![9, 0, 0, 0, 1, 2])]));
        assert_eq!(diagnostics.len(), 1);
        let diagnostic = &diagnostics[0];
        assert_eq!(diagnostic.kind, HircDiagnosticKind::UnknownObjectType);
        assert_eq!((diagnostic.object_id, diagnostic.object_type, diagnostic.bank_id), (Some(9), Some(21), 4));
        assert_eq!(diagnostic.offset, 4 + 5 + 8, "the second record's offset in the chunk");
        let Some(HircObject::Unparsed(object)) = records.object(9) else { panic!("kept unparsed") };
        assert_eq!((object.type_code, object.body.len()), (21, 6));
        assert_eq!(records.object(9).map(HircObject::hirc_type), Some(HircType::Lfo));
        assert!(diagnostic.to_string().contains("object 9"));
    }

    #[test]
    fn trailing_bytes_in_a_record_are_reported() {
        let (type_code, mut body) = event(1, &[50]);
        body.push(0);
        let mut records = HircRecords::new();
        let diagnostics = records.add_bank(1, 88, &hirc(&[(type_code, body)]));
        assert_eq!(diagnostics[0].kind, HircDiagnosticKind::TrailingBytes { consumed: 12, size: 13 });
        assert!(records.event(1).is_none());
        assert!(matches!(records.object(1), Some(HircObject::Unparsed(_))));
    }

    #[test]
    fn a_record_cut_short_is_a_diagnostic_never_a_panic() {
        let records = [
            sound(100, 1, 0, 0, &[]),
            play(50, 100, 800, 2),
            event(1, &[50]),
            record(7, {
                let mut w = W::default();
                w.u32(7);
                node_base(&mut w, 0, false, &[(0x00, f(-1.0))]);
                w.ids(&[100]);
                w.take()
            }),
        ];
        // Every record cut at every length inside a whole chunk.
        for (type_code, body) in &records {
            for len in 0..body.len() {
                let cut = body.get(..len).expect("a prefix").to_vec();
                let mut out = HircRecords::new();
                let diagnostics = out.add_bank(1, 88, &hirc(&[(*type_code, cut)]));
                assert_eq!(diagnostics.len(), 1, "type {type_code} cut at {len}: {diagnostics:?}");
                if len >= 4 {
                    assert!(matches!(diagnostics[0].kind, HircDiagnosticKind::Truncated { .. }), "{diagnostics:?}");
                }
            }
        }
        // The chunk cut anywhere.
        let chunk = hirc(&records);
        for len in 0..chunk.len() {
            let mut out = HircRecords::new();
            let _ = out.add_bank(1, 88, chunk.get(..len).expect("a prefix"));
        }
        let mut out = HircRecords::new();
        let diagnostics = out.add_bank(1, 88, chunk.get(..chunk.len() - 1).expect("a prefix"));
        assert!(matches!(diagnostics[..], [HircDiagnostic { kind: HircDiagnosticKind::RecordOverrunsChunk { .. }, .. }]));
        assert_eq!(out.len(), 3, "the records before the cut are kept");
        // A count claiming more elements than the record holds.
        let mut huge = W::default();
        huge.u32(1).u32(u32::MAX);
        let diagnostics = HircRecords::new().add_bank(1, 88, &hirc(&[record(4, huge.take())]));
        assert_eq!(diagnostics[0].kind, HircDiagnosticKind::Truncated { field: "event action ids", at: 8 });
    }

    #[test]
    fn copies_across_banks_keep_their_provenance() {
        let mut records = HircRecords::new();
        assert!(records.add_bank(10, 88, &hirc(&[play(50, 100, 0, 4), event(1, &[50])])).is_empty());
        assert!(records.add_bank(20, 88, &hirc(&[play(50, 200, 0, 4), event(2, &[50, 51])])).is_empty());
        assert_eq!(records.banks(), [10, 20]);
        assert_eq!(records.action(50).map(|a| a.target_id), Some(100), "first in load order");
        assert_eq!(records.objects(50).count(), 2);
        assert_eq!(records.entries_for(50).map(|e| e.bank_id).collect::<Vec<_>>(), [10, 20]);
        assert_eq!(records.object_in_bank(50, 20).and_then(HircObject::as_action).map(|a| a.target_id), Some(200));
        let actions = records.event_actions(2).expect("event 2");
        assert_eq!(actions[0].action.map(|a| a.target_id), Some(200), "the event's own bank first");
        assert_eq!(actions[0].bank_id, Some(20));
        assert_eq!((actions[1].action_id, actions[1].action), (51, None), "a missing action stays listed");
    }

    #[test]
    fn an_id_shared_by_two_types_resolves_by_type() {
        let records = records_of(&[event(5, &[5]), play(5, 100, 0, 4)]);
        assert!(records.event(5).is_some());
        assert_eq!(records.action(5).map(|a| a.target_id), Some(100));
        let actions = records.event_actions(5).expect("the event");
        assert_eq!(actions[0].action.map(|a| a.id), Some(5));
    }

    #[test]
    fn parent_chains_stop_at_cycles_and_missing_parents() {
        let mut a = W::default();
        a.u32(1);
        node_base(&mut a, 2, false, &[]);
        a.ids(&[]);
        let mut b = W::default();
        b.u32(2);
        node_base(&mut b, 1, false, &[]);
        b.ids(&[]);
        let records = records_of(&[record(7, a.take()), record(7, b.take()), sound(3, 1, 0, 99, &[])]);
        assert_eq!(records.parent_chain(1), [2]);
        assert_eq!(records.parent_chain(3), [99], "the missing parent is the last link");
        assert!(records.effective_props(3).values.is_empty());
    }

    // --- Halo 4 kit ---------------------------------------------------------

    /// The bank holding Valhalla's interior AC events (`valhalla-scope.md`).
    const VALHALLA_BANK: u32 = 3_470_426_615;

    fn h4_sfx_records(only_bank: Option<u32>) -> Option<HircRecords> {
        use super::super::bnk::Bnk;
        use super::super::pck::Pck;
        let path = crate::audio::test_support::h4_sfx_pck()?;
        let pck = Pck::open(&path).expect("open sfxbank.pck");
        let mut records = HircRecords::new();
        for entry in pck.banks.iter().filter(|e| only_bank.is_none_or(|id| e.id == id)) {
            let bnk = Bnk::parse(pck.read_entry(entry).expect("read bank")).expect("parse bank");
            let Some(hirc) = bnk.hirc_bytes() else { continue };
            let diagnostics = records.add_bank(bnk.soundbank_id, bnk.version, hirc);
            assert!(diagnostics.is_empty(), "bank {}: {diagnostics:#?}", entry.id);
        }
        Some(records)
    }

    /// `amb_valhalla_ac_int`: the start event plays Sound 512434505, whose
    /// streamed media is WEM 828956482, with an 800 ms curve-2 fade; the
    /// stop event stops the same Sound on the emitter with a 1,200 ms linear
    /// fade (`wwise.md`, "Paired events"; `wwise-runtime.md` §2).
    #[test]
    fn valhalla_ac_events_resolve_to_a_play_and_a_stop() {
        let Some(records) = h4_sfx_records(Some(VALHALLA_BANK)) else { return };
        assert_eq!(records.banks(), [VALHALLA_BANK]);

        let start = records.event_actions(1_846_835_625).expect("play_amb_valhalla_ac_int");
        let play = start
            .iter()
            .filter_map(|a| a.action)
            .find(|a| a.kind() == ActionKind::Play)
            .expect("a Play action");
        assert_eq!(play.target_id, 512_434_505);
        assert!(play.scope().game_object());
        assert_eq!((play.transition_ms(), play.fade_curve()), (800, Some(CurveShape::Log1)));
        let sound = records.sound(play.target_id).expect("the Sound");
        assert_eq!(sound.source.source_id, 828_956_482);
        assert_eq!(sound.source.location(), MediaLocation::Streamed);
        assert_eq!(sound.source.codec(), Some(Codec::Vorbis));

        let stop_event = records.event_actions(3_318_122_759).expect("stop_amb_valhalla_ac_int");
        let stop = stop_event
            .iter()
            .filter_map(|a| a.action)
            .find(|a| a.kind() == ActionKind::Stop)
            .expect("a Stop action");
        assert_eq!(stop.target_id, 512_434_505);
        assert!(stop.scope().game_object());
        assert_eq!(stop.scope().selection(), ScopeSelection::Target);
        assert_eq!((stop.transition_ms(), stop.fade_curve()), (1200, Some(CurveShape::Linear)));
    }

    /// Every record of every bank in `sfxbank.pck` reads to its exact end,
    /// as the research reader does on the same packages.
    #[test]
    fn every_sfxbank_record_parses_without_diagnostics() {
        let Some(records) = h4_sfx_records(None) else { return };
        let unparsed = records.entries().iter().filter(|e| matches!(e.object, HircObject::Unparsed(_))).count();
        eprintln!("{} banks, {} records, {unparsed} unparsed", records.banks().len(), records.len());
        assert_eq!(unparsed, 0);
        assert!(records.len() > 10_000);
    }

    /// The typed plug-in layouts read the authored H4 values in order
    /// (flanger.md: the regeneration preset; master-effects.md: the master
    /// ML1; a two-band EQ; a Meter).
    #[test]
    fn effect_blocks_decode_by_plugin_layout() {
        let fx = |plugin_id: u32, params: Vec<u8>| FxObject { id: 1, plugin_id, params, media: Vec::new(), rtpcs: Vec::new() };
        let floats = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        let mut flanger = floats(&[14.9, 1.0, -1.0, -0.35, 25.3, 0.46]);
        flanger.extend(0u32.to_le_bytes());
        flanger.extend(floats(&[34.0, 59.0, 68.0]));
        flanger.extend(2u32.to_le_bytes());
        flanger.extend(floats(&[115.0, 0.0, 100.0]));
        flanger.extend([1, 1, 0]);
        assert_eq!(flanger.len(), 59);
        let Some(FxParams::Flanger(f)) = fx(fx_plugin::FLANGER, flanger).decode() else { panic!("flanger") };
        assert_eq!((f.delay_ms, f.feedback, f.phase_spread_deg, f.wet_dry_percent, f.enable_lfo, f.process_lfe), (14.9, -0.35, 115.0, 100.0, true, false));
        let mut ml1 = floats(&[-0.1, 0.0, 30.0, 80.0]);
        ml1.extend(3u32.to_le_bytes());
        assert_eq!(fx(fx_plugin::MCDSP_ML1, ml1).decode(), Some(FxParams::Ml1(Ml1Params { ceiling_db: -0.1, threshold_db: 0.0, knee_percent: 30.0, release_ms: 80.0, mode: 3 })));
        let mut eq = Vec::new();
        for (kind, on) in [(1u32, 1u8), (6, 1), (6, 0)] {
            eq.extend(kind.to_le_bytes());
            eq.extend(floats(&[-3.0, 120.0, 0.7]));
            eq.push(on);
        }
        eq.extend(floats(&[0.0]));
        eq.push(0);
        assert_eq!(eq.len(), 56);
        let Some(FxParams::ParametricEq(e)) = fx(fx_plugin::PARAMETRIC_EQ, eq).decode() else { panic!("eq") };
        assert_eq!(e.bands[0].kind, EqFilterKind::HighPass);
        assert_eq!(e.bands[1].kind, EqFilterKind::PeakingEq);
        assert!(!e.bands[2].enabled);
        let mut meter = floats(&[0.02, 0.3, -48.0, 0.0, 0.3]);
        meter.push(1);
        meter.extend(3_900_692_991u32.to_le_bytes());
        assert_eq!(meter.len(), 25);
        let Some(FxParams::Meter(m)) = fx(fx_plugin::METER, meter).decode() else { panic!("meter") };
        assert_eq!((m.mode, m.game_parameter, m.min_db), (1, 3_900_692_991, -48.0));
        // A short block or an untyped plug-in decodes to nothing.
        assert_eq!(fx(fx_plugin::MCDSP_ML1, vec![0; 8]).decode(), None);
        assert_eq!(fx(fx_plugin::CONVOLUTION_REVERB, vec![0; 48]).decode(), None);
    }
}
