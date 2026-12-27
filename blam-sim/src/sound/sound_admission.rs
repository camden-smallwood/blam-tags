//! Ares `sound_manager` (admission): which sound gets a logical channel —
//! the class limits, priority and channel pools of each title, as pure,
//! testable rules. [`AdmissionState`] keeps the occupied channels;
//! [`AdmissionState::admit`] decides for one ready candidate.
//!
//! **Order** (every title): limits first, then a channel of a compatible
//! type — a free one, else the weakest incumbent the challenger beats
//! (h3-channels.md "Decide admission before replacing a playing sound").
//! A sound whose media is pending is not a candidate yet: call `admit` when
//! it is ready (Reach counts only voices with an assigned channel,
//! reach-impulses.md; H3 "a missing or pending recording must not evict a
//! ready incumbent"). The cache-miss policy before that is
//! [`discard_window_ms`].
//!
//! | Title | Pools (logical) | Limits | Priority | Evidence |
//! |---|---|---|---|---|
//! | Halo CE | 26 mono 3D, 4 mono 2D, 4 stereo 22 kHz, 4 stereo 44 kHz | per object, else per tag; the first match in channel order at least `preemption` old and not farther (impulse: by under 1 squared unit; loop: incumbent farther by over 1); speech takes its owner's speech channel and skips the limits; no same-moment rule | class priority, then nearer (no promotion) | `haloce_mcc_tag_test` `0x883930`, `0x87D0F0`, `0x8868F0`, `0x881B80`, `0x882FA0`, `0x8836D0`, `0x884470`, `0x883530` |
//! | Halo 2 | 128 mono, 100 stereo, 28 quad | same-moment refusal; per object (5), else per tag (6): the oldest match at least `preemption` old or any with a lower promotion-rule index, else refused (7); speech takes its owner's speech channel (13); class `test` bypasses | class priority; equal: same definition higher rule then nearer, different definitions nearer (no promotion) | `halo2_tag_test` `0x430320` (prefs `0xE5608C`), `0x42F400`, `0x42E460`, `0x42F800`, `0x431570`, `0x42F210` |
//! | Halo 3, ODST | 38 mono, 38 stereo, 18 quad, 12 5.1 (H3 physical 44/44/21/14) | same-moment refusal; per object (5), per tag (6): oldest at `preemption`, a higher rule or an owned challenger over unowned matches bypasses age (the last such match); speech (13) | proximity promotion unless `0x2000`; equal: same definition higher rule, else strictly nearer | h3-capacity.md, h3-channels.md (`0x1800ac4b8`, `0x1800ac6c8`, `0x1800acce8`, `0x1800acdf8`) |
//! | Reach | 36 mono, 36 stereo, 18 quad, 12 5.1 | one-shots only: duplicate (5), owner+tag (5), speech (16/17), owner+class (6/7), tag (8), class (9); [`reach_victim`] | as Halo 3 (`0x1400c6130`) | reach-channels.md, reach-impulses.md; `reach_tag_test` `0x1400cb0f0`, `0x1400c9200`, `0x1400cb350`; a stored per-tag or per-object-per-tag 0 refuses every play, a class count 0 is ignored |
//! | Halo 4, H2AMP | — (Wwise limits inside the middleware) | — | — | classic.md §4 |
//!
//! Halo 2's three channel types are mono, stereo and quad: its
//! `sound_valid_for_channel` (`halo2_tag_test` `0x433330`, inlined in
//! `0x42e460`, `0x42f210`, `0x42c5e0`) maps the definition's encoding byte
//! (+102) mono 0 → 0, stereo 1 → 1, quad 3 → 2 and never accepts codec (2),
//! so a codec sound gets no channel. Halo CE's 44 kHz channel bit must equal
//! the `sample rate` enum (+6, 1 = 44 kHz; `0x8868F0` called at `0x881E13`).
//!
//! ODST's pools are not measured: it runs Halo 3's engine and takes its
//! counts and limits. Its channel exhaustion differs: a one-shot that finds
//! no channel is not stopped but stays eligible
//! (`SoundRules::exhaustion_keeps_eligible`, [`CHANNEL_WAIT_BUDGET_MS`];
//! voice-onset.md "Exhaustion differs"). Halo CE's EAX hardware path probes its buffers (minimums
//! 16/2/2/2); the software counts are used. The physical-source pools of
//! Halo 3 are reported ([`ChannelPools::physical`]) but never refuse: a
//! spare source cannot raise the logical limit.

use blam_tags::game::GameId;

use crate::sound::sound_classes::{CacheMissMode, SoundClass};
use crate::sound::sound_definitions::SoundDefinition;

/// A discard-mode sound still pending this long after its time is dropped
/// (Halo 3, ODST and Reach survive 250 ms and stop at 251; audio-clock.md).
pub const DISCARD_WINDOW_MS: f32 = 250.0;

/// The proximity promotion's ceiling (h3-channels.md, `0x1800acdf8`;
/// Reach `0x1400c6130`).
pub const PROMOTED_PRIORITY_CAP: i32 = 8;

/// The class's external flag that turns proximity promotion off (`don't
/// promote priority by proximity`, bit 13 of `flags` in Halo 3, ODST and
/// Reach; Reach `0x1400c6130` tests `(class + 14) & 0x2000`).
pub const DONT_PROMOTE_BY_PROXIMITY: u16 = 0x2000;

/// The longest an ODST one-shot refused for channel exhaustion
/// ([`StopReason::NoChannel`]) waits for a channel: unbounded, whatever its
/// class's cache-miss mode. ODST alone keeps such a sound
/// (`SoundRules::exhaustion_keeps_eligible`): on the same exhausted range,
/// Halo 3 (`0x1403cfca0`) and Reach (`0x1400c5280`) issued stop reason 7 and
/// detached the sound; ODST (`0x1403341f0`) returned false without either
/// call, its caller (`0x14033dac3`) skipped to the next channel, and
/// touching the same channel again once capacity was supplied succeeded
/// (voice-onset.md "H3 Sapien, ODST Atlas and Reach tag tests": "Exhaustion
/// differs").
///
/// Why nothing bounds the wait: `0x1403341F0` is `channel_touch` (Ares
/// `sound_manager.cpp:4070`), whose only caller is `touch_channels`
/// (`0x14033D9C0`); on a failed platform-source search it logs and returns
/// false with no `sound_stop` / `channel_stop` (Ares `:4172–4176` stops
/// there), so the sound keeps its logical channel. The channel update
/// (`0x14033B750` → `0x1403338A0`) skips a channel with no source and voice,
/// so the sound does not advance, and `prioritize_sounds` (`0x140334E70`)
/// finds its own channel again each update and starts no timer: its only
/// timed stop is the cache-miss branch (`> 250` ms with no channel), taken
/// only while the permutation is not ready. The sound starts, from its
/// beginning, once a source is free, unless a stronger sound takes its
/// channel or its tracker or refresh stops it.
pub const CHANNEL_WAIT_BUDGET_MS: f32 = f32::INFINITY;

/// Within a millisecond counts as "the same moment" (the ms clocks).
const SAME_MOMENT_MS: f64 = 0.5;

/// A recording's channel layout (`encoding`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Encoding {
    #[default]
    Mono,
    Stereo,
    Quad,
    FivePointOne,
    Codec,
}

impl Encoding {
    /// The encoding a channel pools index names
    /// ([`SoundDefinition::encoding`]: mono 0, stereo 1, quad 2, 5.1 3,
    /// codec 4); `None` for any other index.
    pub fn from_index(index: u8) -> Option<Encoding> {
        match index {
            0 => Some(Encoding::Mono),
            1 => Some(Encoding::Stereo),
            2 => Some(Encoding::Quad),
            3 => Some(Encoding::FivePointOne),
            4 => Some(Encoding::Codec),
            _ => None,
        }
    }
}

/// One logical channel's type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChannelKind {
    /// Halo 2 on: the channel plays this encoding.
    Encoding(Encoding),
    /// Halo CE: mono 22 kHz, positional (type flags 9).
    CeMono3d,
    /// Halo CE: mono 22 kHz, not positional (8).
    CeMono2d,
    /// Halo CE: stereo 22 kHz (10).
    CeStereo22k,
    /// Halo CE: stereo 44 kHz (14).
    CeStereo44k,
}

impl ChannelKind {
    /// Whether a candidate can play on this channel (Halo CE `0x8868F0`:
    /// the 44 kHz bit equals the rate, the stereo bit `encoding != mono`,
    /// and a mono channel's 3D bit the spatialization; later titles compare
    /// the encoding to the channel type directly, h3-channels.md "Where the
    /// DLL differs from Ares" #1).
    pub fn accepts(self, c: &Candidate) -> bool {
        match self {
            ChannelKind::Encoding(e) => e == c.encoding,
            ChannelKind::CeMono3d => c.encoding == Encoding::Mono && !c.high_rate && c.spatialized,
            ChannelKind::CeMono2d => c.encoding == Encoding::Mono && !c.high_rate && !c.spatialized,
            ChannelKind::CeStereo22k => c.encoding != Encoding::Mono && !c.high_rate,
            ChannelKind::CeStereo44k => c.encoding != Encoding::Mono && c.high_rate,
        }
    }
}

/// A title's logical channel pools.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelPools {
    /// Each kind and its logical channel count, in channel index order.
    pub logical: Vec<(ChannelKind, u16)>,
    /// Physical sources per kind where measured (Halo 3: 44/44/21/14).
    pub physical: Vec<(ChannelKind, u16)>,
}

impl ChannelPools {
    /// `game`'s pools; `None` where the middleware admits (Halo 4, H2AMP)
    /// or the title is unknown.
    pub fn of(game: GameId) -> Option<ChannelPools> {
        use ChannelKind::Encoding as E;
        use Encoding::*;
        let pools = |logical: Vec<(ChannelKind, u16)>, physical: Vec<(ChannelKind, u16)>| Some(ChannelPools { logical, physical });
        match game {
            GameId::HaloCe => pools(vec![(ChannelKind::CeMono3d, 26), (ChannelKind::CeMono2d, 4), (ChannelKind::CeStereo22k, 4), (ChannelKind::CeStereo44k, 4)], Vec::new()),
            GameId::Halo2 => pools(vec![(E(Mono), 128), (E(Stereo), 100), (E(Quad), 28)], Vec::new()),
            GameId::Halo3 | GameId::Halo3Odst => pools(
                vec![(E(Mono), 38), (E(Stereo), 38), (E(Quad), 18), (E(FivePointOne), 12)],
                vec![(E(Mono), 44), (E(Stereo), 44), (E(Quad), 21), (E(FivePointOne), 14)],
            ),
            GameId::HaloReach => pools(vec![(E(Mono), 36), (E(Stereo), 36), (E(Quad), 18), (E(FivePointOne), 12)], Vec::new()),
            GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    /// The total logical channel count.
    pub fn total(&self) -> usize {
        self.logical.iter().map(|(_, n)| usize::from(*n)).sum()
    }
}

/// What a class contributes to admission (Halo 2 on: the `sound_classes`
/// tag; Halo CE: the executable's table).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ClassRules {
    pub priority: i16,
    /// False when the class sets [`DONT_PROMOTE_BY_PROXIMITY`] (only Halo 3,
    /// ODST and Reach promote at all).
    pub promote_by_proximity: bool,
    pub max_per_tag: u16,
    pub max_per_object: u16,
    /// Reach: `max sounds per class`.
    pub max_per_class: u16,
    /// Reach: `max sounds per object per class`.
    pub max_per_object_per_class: u16,
    pub preemption_ms: u32,
    /// The class's `is speech` internal flag.
    pub speech: bool,
    /// The `test` class (Halo 2 index 52, Reach 50), which skips the limits.
    pub test: bool,
}

impl ClassRules {
    /// From a read [`SoundClass`] with the three inputs given explicitly
    /// (tests, overrides); [`Self::of`] takes them from the class:
    /// `promote_by_proximity` is `!no_proximity_promotion`, `speech`
    /// `is_speech`, `max_per_class` `max_sounds_per_class`.
    pub fn from_class(class: &SoundClass, promote_by_proximity: bool, speech: bool, max_per_class: u16) -> ClassRules {
        let name = class.name.to_ascii_lowercase();
        ClassRules {
            priority: class.priority,
            promote_by_proximity,
            max_per_tag: class.max_sounds_per_tag,
            max_per_object: class.max_sounds_per_object,
            max_per_class,
            max_per_object_per_class: class.max_sounds_per_object_per_class,
            preemption_ms: class.preemption_time_ms,
            speech,
            test: name == "test",
        }
    }

    /// From a read [`SoundClass`] alone: every input the class carries —
    /// proximity promotion unless `don't promote priority by proximity`
    /// (`0x2000`), `is speech`, and Reach's `max sounds per class`.
    ///
    /// Reach's class postprocess (`reach_tag_test` `0x14026DD20`) sets the
    /// runtime internal flags to the engine's default row's `| 0x671`, so
    /// the `is speech` the game tests (`(class + 12) & 2`, `0x1400c9523`)
    /// is the engine's, not the tag's; the kit's classes carry the same
    /// flag where reach-speech.md looked (19, 45, 46). The counts,
    /// preemption time, flags and priority are used as stored.
    pub fn of(class: &SoundClass) -> ClassRules {
        ClassRules::from_class(class, !class.no_proximity_promotion, class.is_speech, class.max_sounds_per_class)
    }

    /// A sound with no class row (no class, or a class table that could not
    /// be read): no authored counts, so no count limits. Not
    /// [`Self::default`]: Reach compares its two tag counts with no zero
    /// guard ([`AdmissionState::admit`]), where a stored 0 is always full
    /// (an unused class's row, reach-impulses.md "Authored limits"); a
    /// missing row stores nothing and must not refuse every one-shot.
    pub fn without_class() -> ClassRules {
        ClassRules { max_per_tag: u16::MAX, max_per_object: u16::MAX, ..ClassRules::default() }
    }
}

/// A ready sound asking for a channel.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Candidate {
    /// The caller's identity for the voice (a request id).
    pub request: u64,
    /// The owner (object and tracker) identity; `None` is unowned, which
    /// never matches another owner.
    pub owner: Option<u64>,
    /// Reach: the speaker the one-voice speech limit groups by, the root of
    /// the owner's attachment chain (reach-speech.md: the object tracker's
    /// equivalence callback `0x1401ee660` follows the parent at object `+20`
    /// while flag `0x02000000` is set, `0x140d48420`; a child, siblings and
    /// a two-link chain matched their common root, independent roots did
    /// not). `None`: the owner itself ([`Self::speaker_or_owner`]).
    pub speaker: Option<u64>,
    /// The definition's path, any case.
    pub definition: String,
    pub class: Option<u16>,
    pub rules: ClassRules,
    pub encoding: Encoding,
    /// Positional (Halo CE: chooses the 3D mono pool).
    pub spatialized: bool,
    /// Halo CE: a 44 kHz recording.
    pub high_rate: bool,
    /// Listener distance, world units.
    pub distance: f32,
    /// Reach: the sound's `sub priority` (def +124).
    pub subpriority: f32,
    /// The selected promotion rule's signed index (`-1`: none).
    pub promotion_rule: i8,
    /// A persistent loop (Reach sends loops straight to the global search;
    /// Halo 3 / ODST limit one-shots only, as the world did).
    pub looping: bool,
}

impl Candidate {
    /// The speech grouping identity: [`Self::speaker`], else the owner.
    pub fn speaker_or_owner(&self) -> Option<u64> {
        self.speaker.or(self.owner)
    }

    /// A candidate for `definition` with its class's rules (`class`: the
    /// row its `class` index names; `None` gives default rules): the
    /// encoding ([`SoundDefinition::encoding`], mono when unknown), Halo
    /// CE's 44 kHz bit and Reach's `sub priority`. The caller sets the
    /// owner, distance, the request's promotion rule (`-1` until set) and
    /// whether it is a loop or positional.
    pub fn for_definition(request: u64, definition: &SoundDefinition, class: Option<&SoundClass>) -> Candidate {
        Candidate {
            request,
            definition: definition.path.clone(),
            class: definition.class,
            rules: class.map_or_else(ClassRules::without_class, ClassRules::of),
            encoding: definition.encoding.and_then(Encoding::from_index).unwrap_or_default(),
            spatialized: true,
            high_rate: definition.ce_44khz,
            subpriority: definition.sub_priority,
            // The rule is a per-request selection (Reach `0x1400CAA40`,
            // `sound_permutations::PromotionState`); the caller sets it.
            promotion_rule: -1,
            ..Candidate::default()
        }
    }
}

/// Why a sound lost (or was refused) a channel. [`Self::code`] gives the
/// native stop reason where measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// A second start of one definition on one owner at the same moment.
    DuplicateStart,
    /// `max sounds per object` (same owner and definition).
    PerObject,
    /// Reach `max sounds per object per class`.
    PerObjectPerClass,
    /// `max sounds per tag`.
    PerTag,
    /// Reach `max sounds per class`.
    PerClass,
    /// A speaker's new line took the channel.
    Speech,
    /// No channel could be found or freed.
    NoChannel,
    /// Displaced by a stronger sound in the channel search.
    Preempted,
    /// Halo CE: no channel kind plays it (mono 44 kHz).
    UnsupportedFormat,
}

impl StopReason {
    /// The native stop reason (h3-channels.md, reach-impulses.md, the IDA
    /// reads above); `None` where not measured.
    pub fn code(self, game: GameId) -> Option<u8> {
        match game {
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => match self {
                StopReason::DuplicateStart => Some(7),
                // ODST issues no stop on exhaustion ([`CHANNEL_WAIT_BUDGET_MS`]).
                StopReason::NoChannel => (game != GameId::Halo3Odst).then_some(7),
                StopReason::PerObject => Some(5),
                StopReason::PerTag => Some(6),
                StopReason::Preempted => Some(9),
                StopReason::Speech => Some(13),
                StopReason::PerObjectPerClass | StopReason::PerClass | StopReason::UnsupportedFormat => None,
            },
            GameId::HaloReach => match self {
                StopReason::DuplicateStart | StopReason::PerObject => Some(5),
                StopReason::PerObjectPerClass => Some(6),
                StopReason::PerTag => Some(8),
                StopReason::PerClass => Some(9),
                StopReason::Speech => Some(16),
                StopReason::Preempted => Some(12),
                StopReason::NoChannel => Some(0),
                StopReason::UnsupportedFormat => None,
            },
            GameId::HaloCe | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }
}

/// The decision for one candidate.
#[derive(Debug, Clone, PartialEq)]
pub enum Admission {
    /// It holds `channel` now. `evicted` lists the requests it displaced
    /// and why — a limit's victim and, when that victim's channel could not
    /// play it, the channel search's (the caller stops each: a one-shot
    /// ends, a loop goes virtual).
    Admitted { channel: u16, evicted: Vec<(u64, StopReason)> },
    /// It gets no channel (the caller stops a one-shot; a loop stays
    /// virtual and asks again on its next refresh).
    Refused(StopReason),
}

/// An occupied channel.
#[derive(Debug, Clone, PartialEq)]
struct Occupant {
    candidate: Candidate,
    /// Lowercased definition.
    definition: String,
    started_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct Channel {
    kind: ChannelKind,
    occupant: Option<Occupant>,
}

/// The logical channels of one running mix and their occupants.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionState {
    game: GameId,
    /// `None`: no pools (every candidate admitted on channel 0).
    channels: Option<Vec<Channel>>,
}

impl AdmissionState {
    /// Empty channels for `game`'s pools.
    pub fn new(game: GameId) -> Self {
        let channels = ChannelPools::of(game).map(|p| p.logical.iter().flat_map(|&(kind, n)| (0..n).map(move |_| Channel { kind, occupant: None })).collect());
        AdmissionState { game, channels }
    }

    /// The channel `request` holds.
    pub fn channel_of(&self, request: u64) -> Option<u16> {
        let channels = self.channels.as_ref()?;
        channels.iter().position(|c| c.occupant.as_ref().is_some_and(|o| o.candidate.request == request)).and_then(|i| u16::try_from(i).ok())
    }

    /// How many channels are occupied.
    pub fn occupied(&self) -> usize {
        self.channels.as_ref().map_or(0, |c| c.iter().filter(|c| c.occupant.is_some()).count())
    }

    /// Free `request`'s channel (it ended, was cancelled or went virtual).
    /// A stale request (no longer the occupant) frees nothing
    /// (h3-capacity.md: a late stop must not release the new owner).
    pub fn release(&mut self, request: u64) -> bool {
        let Some(channels) = self.channels.as_mut() else { return false };
        for c in channels.iter_mut() {
            if c.occupant.as_ref().is_some_and(|o| o.candidate.request == request) {
                c.occupant = None;
                return true;
            }
        }
        false
    }

    /// Move an occupant's listener distance (incumbents are compared at
    /// their current distance).
    pub fn update_distance(&mut self, request: u64, distance: f32) {
        if let Some(o) = self.channels.as_mut().and_then(|c| c.iter_mut().find_map(|c| c.occupant.as_mut().filter(|o| o.candidate.request == request))) {
            o.candidate.distance = distance;
        }
    }

    /// Decide `candidate` at `now_ms` under `game`'s rules (a state built
    /// for another title is rebuilt empty). The winner occupies its channel;
    /// a displaced incumbent is removed and named in the result.
    pub fn admit(&mut self, game: GameId, candidate: &Candidate, now_ms: f64) -> Admission {
        if game != self.game {
            *self = AdmissionState::new(game);
        }
        if self.channels.is_none() {
            return Admission::Admitted { channel: 0, evicted: Vec::new() };
        }
        if let Some(channel) = self.channel_of(candidate.request) {
            return Admission::Admitted { channel, evicted: Vec::new() };
        }
        let decision = match game {
            GameId::HaloCe => self.admit_halo1(candidate, now_ms),
            GameId::Halo2 => self.admit_halo2(candidate, now_ms),
            GameId::HaloReach => self.admit_reach(candidate, now_ms),
            // The last four have no channels and were answered above.
            GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => self.admit_halo3(candidate, now_ms),
        };
        if let Admission::Admitted { channel, .. } = &decision
            && let Some(slot) = self.channels.as_mut().and_then(|c| c.get_mut(usize::from(*channel)))
        {
            slot.occupant = Some(Occupant { candidate: candidate.clone(), definition: candidate.definition.to_ascii_lowercase(), started_ms: now_ms });
        }
        decision
    }

    fn channels(&self) -> &[Channel] {
        self.channels.as_deref().unwrap_or_default()
    }

    /// Indices of occupied channels whose occupant matches.
    fn matches(&self, keep: impl Fn(&Channel, &Occupant) -> bool) -> Vec<usize> {
        self.channels().iter().enumerate().filter_map(|(i, c)| c.occupant.as_ref().filter(|o| keep(c, o)).map(|_| i)).collect()
    }

    fn evict(&mut self, channel: usize) -> Option<u64> {
        self.channels.as_mut()?.get_mut(channel)?.occupant.take().map(|o| o.candidate.request)
    }

    fn admitted(&mut self, channel: usize, evicted: Option<(usize, StopReason)>) -> Admission {
        let evicted = evicted.and_then(|(i, reason)| self.evict(i).map(|r| (r, reason))).into_iter().collect();
        Admission::Admitted { channel: u16::try_from(channel).unwrap_or(u16::MAX), evicted }
    }

    /// The channel search: the first free compatible channel, else the
    /// weakest compatible incumbent the challenger beats.
    fn search(&mut self, c: &Candidate) -> Admission {
        let game = self.game;
        let compatible: Vec<usize> = self.channels().iter().enumerate().filter(|(_, ch)| ch.kind.accepts(c)).map(|(i, _)| i).collect();
        if compatible.is_empty() {
            return Admission::Refused(if game == GameId::HaloCe { StopReason::UnsupportedFormat } else { StopReason::NoChannel });
        }
        if let Some(&free) = compatible.iter().find(|&&i| self.channels()[i].occupant.is_none()) {
            return self.admitted(free, None);
        }
        let mut weakest: Option<usize> = None;
        for &i in &compatible {
            let Some(inc) = self.channels()[i].occupant.as_ref() else { continue };
            if !beats(game, c, &inc.candidate) {
                continue;
            }
            // Keep the first of equals: replace only a strictly weaker one.
            if weakest.is_none_or(|w| self.channels()[w].occupant.as_ref().is_some_and(|best| beats(game, &best.candidate, &inc.candidate))) {
                weakest = Some(i);
            }
        }
        match weakest {
            Some(i) => self.admitted(i, Some((i, StopReason::Preempted))),
            None => Admission::Refused(StopReason::NoChannel),
        }
    }

    /// Halo 3 and ODST (h3-channels.md "Limits can override free capacity").
    fn admit_halo3(&mut self, c: &Candidate, now_ms: f64) -> Admission {
        if c.looping {
            return self.search(c);
        }
        let definition = c.definition.to_ascii_lowercase();
        let same_owner = |o: &Occupant| c.owner.is_some() && o.candidate.owner == c.owner;
        if self.channels().iter().filter_map(|ch| ch.occupant.as_ref()).any(|o| same_owner(o) && o.definition == definition && (now_ms - o.started_ms).abs() < SAME_MOMENT_MS) {
            return Admission::Refused(StopReason::DuplicateStart);
        }
        if c.rules.speech
            && c.owner.is_some()
            && let Some(&i) = self.matches(|ch, o| o.candidate.rules.speech && same_owner(o) && ch.kind.accepts(c)).first()
        {
            return self.admitted(i, Some((i, StopReason::Speech)));
        }
        let rules: [(StopReason, u16, Vec<usize>); 2] = [
            (StopReason::PerObject, c.rules.max_per_object, self.matches(|_, o| !o.candidate.looping && same_owner(o) && o.definition == definition)),
            (StopReason::PerTag, c.rules.max_per_tag, self.matches(|_, o| !o.candidate.looping && o.definition == definition)),
        ];
        for (reason, limit, matches) in rules {
            if limit == 0 || matches.len() < usize::from(limit) {
                continue;
            }
            // A higher promotion rule, or an owned challenger against
            // unowned matches, bypasses the age: the last such match wins.
            let bypass = matches.iter().rev().copied().find(|&i| {
                self.channels()[i].occupant.as_ref().is_some_and(|o| c.promotion_rule > o.candidate.promotion_rule || (c.owner.is_some() && o.candidate.owner.is_none()))
            });
            let victim = bypass.or_else(|| self.oldest_at_least(&matches, now_ms, c.rules.preemption_ms));
            return match victim {
                Some(i) => self.reuse_or_search(c, i, reason),
                None => Admission::Refused(StopReason::NoChannel),
            };
        }
        self.search(c)
    }

    /// The oldest of `matches` at least `preemption` old (the first of equal
    /// ages).
    fn oldest_at_least(&self, matches: &[usize], now_ms: f64, preemption_ms: u32) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for &i in matches {
            let Some(o) = self.channels()[i].occupant.as_ref() else { continue };
            let age = now_ms - o.started_ms;
            if age >= f64::from(preemption_ms) && best.is_none_or(|(_, b)| o.started_ms < b) {
                best = Some((i, o.started_ms));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Replace the victim on its channel when the challenger can play
    /// there; else stop the victim only if the search finds the challenger
    /// a channel.
    fn reuse_or_search(&mut self, c: &Candidate, victim: usize, reason: StopReason) -> Admission {
        if self.channels()[victim].kind.accepts(c) {
            return self.admitted(victim, Some((victim, reason)));
        }
        let saved = self.clone();
        let evicted = self.evict(victim);
        match self.search(c) {
            Admission::Admitted { channel, evicted: second } => {
                let mut all: Vec<(u64, StopReason)> = evicted.map(|r| (r, reason)).into_iter().collect();
                all.extend(second);
                Admission::Admitted { channel, evicted: all }
            }
            refused => {
                *self = saved;
                refused
            }
        }
    }

    /// Halo 2 (`0x42F400` → `0x42E460` → `0x42F800`).
    fn admit_halo2(&mut self, c: &Candidate, now_ms: f64) -> Admission {
        if c.rules.test {
            return self.search(c);
        }
        let definition = c.definition.to_ascii_lowercase();
        let same_owner = |o: &Occupant| c.owner.is_some() && o.candidate.owner == c.owner;
        if c.rules.speech
            && c.owner.is_some()
            && let Some(&i) = self.matches(|ch, o| o.candidate.rules.speech && same_owner(o) && ch.kind.accepts(c)).first()
        {
            return self.admitted(i, Some((i, StopReason::Speech)));
        }
        // Counted: incumbents of the same definition on a compatible channel.
        let tag = self.matches(|ch, o| ch.kind.accepts(c) && o.definition == definition);
        let owner: Vec<usize> = tag.iter().copied().filter(|&i| self.channels()[i].occupant.as_ref().is_some_and(same_owner)).collect();
        if owner.iter().any(|&i| self.channels()[i].occupant.as_ref().is_some_and(|o| (now_ms - o.started_ms).abs() < SAME_MOMENT_MS)) {
            return Admission::Refused(StopReason::DuplicateStart);
        }
        let full = |limit: u16, list: &Vec<usize>| limit > 0 && list.len() >= usize::from(limit);
        let group = if full(c.rules.max_per_object, &owner) {
            Some((StopReason::PerObject, owner))
        } else if full(c.rules.max_per_tag, &tag) {
            Some((StopReason::PerTag, tag))
        } else {
            None
        };
        let Some((reason, list)) = group else { return self.search(c) };
        // The oldest at least `preemption` old, or any with a lower
        // promotion-rule index than the challenger's.
        let lower_rule: Vec<usize> = list.iter().copied().filter(|&i| self.channels()[i].occupant.as_ref().is_some_and(|o| o.candidate.promotion_rule < c.promotion_rule)).collect();
        let victim = self.oldest_at_least(&list, now_ms, c.rules.preemption_ms).or_else(|| lower_rule.first().copied());
        match victim {
            Some(i) => self.admitted(i, Some((i, reason))),
            None => Admission::Refused(StopReason::NoChannel),
        }
    }

    /// Halo CE (`0x881B80` / `0x882FA0` / `0x8836D0`).
    fn admit_halo1(&mut self, c: &Candidate, now_ms: f64) -> Admission {
        let definition = c.definition.to_ascii_lowercase();
        let same_owner = |o: &Occupant| c.owner.is_some() && o.candidate.owner == c.owner;
        if c.rules.speech && c.owner.is_some() {
            if let Some(&i) = self.matches(|ch, o| o.candidate.rules.speech && same_owner(o) && ch.kind.accepts(c)).first() {
                return self.admitted(i, Some((i, StopReason::Speech)));
            }
            return self.search(c);
        }
        let tag = self.matches(|_, o| o.definition == definition);
        let owner: Vec<usize> = tag.iter().copied().filter(|&i| self.channels()[i].occupant.as_ref().is_some_and(same_owner)).collect();
        let full = |limit: u16, list: &Vec<usize>| limit > 0 && list.len() >= usize::from(limit);
        let group = if full(c.rules.max_per_object, &owner) {
            Some((StopReason::PerObject, owner))
        } else if full(c.rules.max_per_tag, &tag) {
            Some((StopReason::PerTag, tag))
        } else {
            None
        };
        let Some((reason, list)) = group else { return self.search(c) };
        let challenger = squared(c.distance);
        // The first in channel order old enough and not losing on distance.
        let victim = list.into_iter().find(|&i| {
            let Some(o) = self.channels()[i].occupant.as_ref() else { return false };
            let incumbent = squared(o.candidate.distance);
            let old_enough = now_ms - o.started_ms >= f64::from(c.rules.preemption_ms);
            let distance_ok = if c.looping { incumbent - challenger > 1.0 } else { challenger - incumbent < 1.0 };
            old_enough && distance_ok
        });
        match victim {
            Some(i) => self.reuse_or_search(c, i, reason),
            None => Admission::Refused(StopReason::NoChannel),
        }
    }

    /// Reach (`0x1400cb0f0`).
    fn admit_reach(&mut self, c: &Candidate, now_ms: f64) -> Admission {
        if c.looping || c.rules.test {
            return self.search(c);
        }
        let definition = c.definition.to_ascii_lowercase();
        let same_owner = |o: &Occupant| c.owner.is_some() && o.candidate.owner == c.owner;
        let one_shots = |o: &Occupant| !o.candidate.looping;
        let tag = self.matches(|_, o| one_shots(o) && o.definition == definition);
        let owner_tag: Vec<usize> = tag.iter().copied().filter(|&i| self.channels()[i].occupant.as_ref().is_some_and(same_owner)).collect();
        if owner_tag.iter().any(|&i| self.channels()[i].occupant.as_ref().is_some_and(|o| (now_ms - o.started_ms).abs() < SAME_MOMENT_MS)) {
            return Admission::Refused(StopReason::DuplicateStart);
        }
        // A negative subpriority on either side leaves a sound out of both
        // class counts.
        let in_class = |o: &Occupant| c.class.is_some() && o.candidate.class == c.class && c.subpriority >= 0.0 && o.candidate.subpriority >= 0.0;
        let class = self.matches(|_, o| one_shots(o) && in_class(o));
        let owner_class: Vec<usize> = class.iter().copied().filter(|&i| self.channels()[i].occupant.as_ref().is_some_and(same_owner)).collect();
        // Speech groups by speaker (the attachment chain's root,
        // reach-speech.md), not by the exact owner.
        let same_speaker = |o: &Occupant| c.speaker_or_owner().is_some() && o.candidate.speaker_or_owner() == c.speaker_or_owner();
        let speech = self.matches(|_, o| one_shots(o) && c.rules.speech && o.candidate.rules.speech && same_speaker(o));
        // `max sounds per tag` and `max sounds per object per tag` have no
        // zero guard: the collector `0x1400C9200` copies the class's shorts
        // as stored (`+0` @`0x1400c92aa`, `+2` @`0x1400c92b1`; the getter
        // `0x14026CEB0` only asserts ≤ 16), and admission tests `matches >=
        // limit` (`0x1400cb214` per object, `0x1400cb24e` per tag). A stored
        // 0 is therefore always full; with no match to replace,
        // `0x1400CB350` returns NONE (`a3 <= 0` @`0x1400cb3b3`) and the play
        // is refused. The tag's range for both is [1,16]; only unused
        // classes store 0. The two class counts are guarded at both ends
        // (`0x1400c94bc`/`0x1400cb2f2`, `0x1400c94ee`/`0x1400cb283`): zero
        // ignores them, as their fields say.
        let tag_full = tag.len() >= usize::from(c.rules.max_per_tag);
        if owner_tag.len() >= usize::from(c.rules.max_per_object) {
            return self.reach_replace(c, &owner_tag, now_ms, StopReason::PerObject);
        }
        if !speech.is_empty() {
            if tag_full {
                return Admission::Refused(StopReason::Speech);
            }
            return self.reach_replace(c, &speech, now_ms, StopReason::Speech);
        }
        if c.rules.max_per_object_per_class > 0 && owner_class.len() >= usize::from(c.rules.max_per_object_per_class) {
            if tag_full {
                return Admission::Refused(StopReason::PerObjectPerClass);
            }
            return self.reach_replace(c, &owner_class, now_ms, StopReason::PerObjectPerClass);
        }
        if tag_full {
            return self.reach_replace(c, &tag, now_ms, StopReason::PerTag);
        }
        if c.rules.max_per_class > 0 && class.len() >= usize::from(c.rules.max_per_class) {
            return self.reach_replace(c, &class, now_ms, StopReason::PerClass);
        }
        self.search(c)
    }

    fn reach_replace(&mut self, c: &Candidate, matches: &[usize], now_ms: f64, reason: StopReason) -> Admission {
        let victim = {
            let incumbents: Vec<(usize, &Candidate, f64, bool)> = matches
                .iter()
                .filter_map(|&i| {
                    let ch = &self.channels()[i];
                    let o = ch.occupant.as_ref()?;
                    Some((i, &o.candidate, now_ms - o.started_ms, ch.kind.accepts(c)))
                })
                .collect();
            reach_victim(c, &incumbents)
        };
        match victim {
            Some(i) => self.reuse_or_search(c, i, reason),
            None => Admission::Refused(reason),
        }
    }
}

/// Reach's grouped replacement (`0x1400cb350`): walking the matches in
/// channel order, a candidate becomes the pick when (a) the challenger's
/// subpriority is higher, (b) its age is at least the preemption time,
/// above the pick's age so far (from 0) and the subpriorities are equal,
/// (c) the challenger's promotion rule is higher, (d) the challenger is
/// owned and the candidate is not, or (e) the candidate's channel plays the
/// challenger's encoding and the pick's does not. (a), (c) and (d) do not
/// compare with the pick: the last such candidate wins. `incumbents` holds
/// (channel, occupant, age ms, format matches).
pub fn reach_victim(c: &Candidate, incumbents: &[(usize, &Candidate, f64, bool)]) -> Option<usize> {
    let mut pick: Option<(usize, bool)> = None;
    let mut best_age = 0.0f64;
    for &(i, o, age, format) in incumbents {
        let a = c.subpriority > o.subpriority;
        #[allow(clippy::float_cmp)]
        let b = age >= f64::from(c.rules.preemption_ms) && age > best_age && c.subpriority == o.subpriority;
        let cc = c.promotion_rule > o.promotion_rule;
        let d = c.owner.is_some() && o.owner.is_none();
        let e = format && pick.is_some_and(|(_, f)| !f);
        if a || b || cc || d || e {
            pick = Some((i, format));
            best_age = age;
        }
    }
    pick.map(|(i, _)| i)
}

/// Who wins a channel: `challenger` against `incumbent` (strictly; an
/// exact tie keeps the incumbent).
///
/// - Halo CE: higher class priority, else nearer (squared; `0x884470`).
/// - Halo 2: higher class priority; equal with the same definition, the
///   higher promotion rule then nearer; different definitions nearer
///   (`0x431570`).
/// - Halo 3, ODST, Reach: [`promoted_priority`] higher; equal with the same
///   definition, the higher promotion rule; else strictly nearer
///   (h3-channels.md, 1,764 choices; reach-channels.md).
pub fn beats(game: GameId, challenger: &Candidate, incumbent: &Candidate) -> bool {
    let (pc, pi) = (promoted_priority(game, &challenger.rules, challenger.distance), promoted_priority(game, &incumbent.rules, incumbent.distance));
    if pc != pi {
        return pc > pi;
    }
    let same = challenger.definition.eq_ignore_ascii_case(&incumbent.definition);
    if same && game != GameId::HaloCe && challenger.promotion_rule != incumbent.promotion_rule {
        return challenger.promotion_rule > incumbent.promotion_rule;
    }
    squared(challenger.distance) < squared(incumbent.distance)
}

/// A class's priority at `distance`: Halo 3, ODST and Reach promote a base
/// below 8 by 2 within truncated squared distance 4 and by 1 within 100,
/// capped at 8, unless the class sets [`DONT_PROMOTE_BY_PROXIMITY`]; an
/// authored 9 or 10 stays (h3-channels.md, 324 checks; Reach `0x1400c6130`).
/// Halo CE and Halo 2 have no promotion (`0x884470`, `0x431570`).
pub fn promoted_priority(game: GameId, rules: &ClassRules, distance: f32) -> i32 {
    let base = i32::from(rules.priority);
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) || !rules.promote_by_proximity || base >= PROMOTED_PRIORITY_CAP {
        return base;
    }
    let squared = f64::from(distance) * f64::from(distance);
    let squared = if squared.is_finite() { squared.trunc() } else { f64::MAX };
    let promoted = if squared < 4.0 {
        base + 2
    } else if squared < 100.0 {
        base + 1
    } else {
        base
    };
    promoted.min(PROMOTED_PRIORITY_CAP)
}

/// How long a ready-pending one-shot may wait for its media, ms:
/// `postpone` waits (infinite). `discard`: Halo CE and Halo 2 stop it at
/// the first due pending scan (CE `0x881B80`, H2 `0x42C5E0` reason 14 — no
/// ms threshold: one manager update, `update_ms`); Halo 3, ODST, Reach and
/// the Wwise titles' posts 250 ms ([`DISCARD_WINDOW_MS`]).
pub fn discard_window_ms(game: GameId, mode: CacheMissMode, update_ms: f32) -> f32 {
    if mode == CacheMissMode::Postpone {
        return f32::INFINITY;
    }
    match game {
        GameId::HaloCe | GameId::Halo2 => update_ms.max(0.0),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => DISCARD_WINDOW_MS,
    }
}

/// Reach's per-tag cut over persistent loops of one definition: with more
/// than `limit` loops, the cutoff is the first excluded distance (sorted
/// ascending); a loop at or beyond it is culled, so two tied at the cutoff
/// both lose (reach-competition.md, `0x140272c61`). `None`: no cut.
pub fn reach_loop_cutoff(distances: &[f32], limit: usize) -> Option<f32> {
    if limit == 0 || distances.len() <= limit {
        return None;
    }
    let mut sorted = distances.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(sorted[limit])
}

fn squared(d: f32) -> f32 {
    if d.is_finite() { d * d } else { f32::MAX }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_rules::SoundRules;

    /// Audit g2:151: MCC music takes a channel of its own encoding directly
    /// (the channel type compared with the encoding, not Ares's offset
    /// pools: h3-channels.md "Where the DLL differs from Ares" #1).
    #[test]
    fn halo3_music_takes_a_channel_of_its_encoding() {
        let stereo = Candidate { encoding: Encoding::Stereo, ..candidate(1, "music\\theme", Some(1), 0.0) };
        assert!(ChannelKind::Encoding(Encoding::Stereo).accepts(&stereo));
        assert!(!ChannelKind::Encoding(Encoding::Mono).accepts(&stereo));
        assert!(!ChannelKind::Encoding(Encoding::Quad).accepts(&stereo));
        let mut s = AdmissionState::new(GameId::Halo3);
        assert!(matches!(s.admit(GameId::Halo3, &stereo, 0.0), Admission::Admitted { .. }));
        // Halo 3's mono pool is channels 0..38; stereo follows it.
        let channel = s.channel_of(1).expect("a channel");
        assert!((38..76).contains(&channel), "{channel}");
    }

    /// Audit g2:151: Halo 3's `test` class has no limit bypass in
    /// admission, so the same-moment duplicate refusal still applies to it.
    #[test]
    fn halo3_test_class_still_refuses_a_same_moment_duplicate() {
        let test = Candidate { rules: ClassRules { test: true, ..ClassRules::default() }, ..candidate(1, "a", Some(7), 1.0) };
        let mut s = AdmissionState::new(GameId::Halo3);
        assert!(matches!(s.admit(GameId::Halo3, &test, 0.0), Admission::Admitted { .. }));
        assert_eq!(s.admit(GameId::Halo3, &Candidate { request: 2, ..test.clone() }, 0.0), Admission::Refused(StopReason::DuplicateStart));
    }

    /// reach-speech.md: a child's line and its parent's share one speech
    /// voice (the chain's root); an independent root does not.
    #[test]
    fn reach_speech_groups_by_the_attachment_root() {
        let rules = ClassRules { priority: 9, speech: true, preemption_ms: 100, max_per_tag: 4, max_per_object: 4, ..ClassRules::default() };
        let line = |request: u64, definition: &str, owner: u64, speaker: u64| Candidate { rules, class: Some(19), speaker: Some(speaker), ..candidate(request, definition, Some(owner), 3.0) };
        let mut s = AdmissionState::new(GameId::HaloReach);
        assert!(matches!(s.admit(GameId::HaloReach, &line(1, "pain", 10, 10), 5000.0), Admission::Admitted { .. }));
        // The child (owner 11) of root 10: the same speaker, a young incumbent.
        assert_eq!(s.admit(GameId::HaloReach, &line(2, "death", 11, 10), 5099.0), Admission::Refused(StopReason::Speech));
        let replaced = s.admit(GameId::HaloReach, &line(3, "death", 11, 10), 5100.0);
        assert_eq!(evicted(&replaced), Some((1, StopReason::Speech)));
        // Another root speaks alongside.
        assert!(matches!(s.admit(GameId::HaloReach, &line(4, "pain", 20, 20), 5101.0), Admission::Admitted { evicted, .. } if evicted.is_empty()));
    }

    fn candidate(request: u64, definition: &str, owner: Option<u64>, distance: f32) -> Candidate {
        Candidate {
            request,
            owner,
            definition: definition.into(),
            class: Some(0),
            rules: ClassRules { priority: 4, promote_by_proximity: true, ..ClassRules::default() },
            encoding: Encoding::Mono,
            spatialized: true,
            distance,
            promotion_rule: -1,
            ..Candidate::default()
        }
    }

    fn evicted(a: &Admission) -> Option<(u64, StopReason)> {
        match a {
            Admission::Admitted { evicted, .. } => evicted.first().copied(),
            Admission::Refused(_) => None,
        }
    }

    fn fresh(a: &Admission) -> bool {
        matches!(a, Admission::Admitted { evicted, .. } if evicted.is_empty())
    }

    #[test]
    fn pools_per_title() {
        assert_eq!(ChannelPools::of(GameId::Halo3).map(|p| p.total()), Some(106));
        assert_eq!(ChannelPools::of(GameId::Halo3).map(|p| p.physical.iter().map(|(_, n)| usize::from(*n)).sum::<usize>()), Some(123));
        assert_eq!(ChannelPools::of(GameId::HaloReach).map(|p| p.total()), Some(102));
        assert_eq!(ChannelPools::of(GameId::Halo2).map(|p| p.total()), Some(256));
        assert_eq!(ChannelPools::of(GameId::HaloCe).map(|p| p.total()), Some(38));
        assert!(ChannelPools::of(GameId::Halo4).is_none());
    }

    #[test]
    fn promotion_follows_distance_and_the_flag() {
        let impact = ClassRules { priority: 3, promote_by_proximity: true, ..ClassRules::default() };
        let at = |d: f32| promoted_priority(GameId::HaloReach, &impact, d);
        // reach-impulses.md: 5,5,4,4,3 at squared distances 0,3,4,99,100.
        assert_eq!([0.0, 3f32.sqrt(), 2.0, 99f32.sqrt(), 10.0].map(at), [5, 5, 4, 4, 3]);
        let detonation = ClassRules { priority: 7, ..impact };
        assert_eq!(promoted_priority(GameId::HaloReach, &detonation, 0.0), 8, "capped");
        assert_eq!(promoted_priority(GameId::HaloReach, &ClassRules { promote_by_proximity: false, ..impact }, 0.0), 3, "0x2000");
        assert_eq!(promoted_priority(GameId::Halo3, &ClassRules { priority: 9, ..impact }, 0.0), 9);
        assert_eq!(promoted_priority(GameId::Halo2, &impact, 0.0), 3, "Halo 2 does not promote");
    }

    #[test]
    fn halo3_fills_free_channels_then_refuses_an_equal_challenger() {
        let mut s = AdmissionState::new(GameId::Halo3);
        for i in 0..38 {
            assert!(fresh(&s.admit(GameId::Halo3, &candidate(i, &format!("s{i}"), Some(i), 5.0), 0.0)));
        }
        // Equal priority and distance: the incumbent keeps it (reason 7).
        assert_eq!(s.admit(GameId::Halo3, &candidate(100, "x", Some(100), 5.0), 1.0), Admission::Refused(StopReason::NoChannel));
        // A stereo sound still finds a free stereo channel.
        let stereo = Candidate { encoding: Encoding::Stereo, ..candidate(101, "y", None, 5.0) };
        assert!(matches!(s.admit(GameId::Halo3, &stereo, 1.0), Admission::Admitted { channel: 38, .. }));
        // A nearer sound displaces the weakest (farthest) incumbent.
        s.update_distance(7, 9.0);
        let a = s.admit(GameId::Halo3, &candidate(102, "z", Some(102), 4.0), 2.0);
        assert_eq!(evicted(&a), Some((7, StopReason::Preempted)));
        assert_eq!(StopReason::Preempted.code(GameId::Halo3), Some(9));
    }

    #[test]
    fn halo3_limits_replace_the_oldest_after_preemption() {
        let mut s = AdmissionState::new(GameId::Halo3);
        let mut c = candidate(1, "a", Some(1), 3.0);
        c.rules.max_per_tag = 2;
        c.rules.preemption_ms = 100;
        assert!(matches!(s.admit(GameId::Halo3, &c, 0.0), Admission::Admitted { .. }));
        assert!(matches!(s.admit(GameId::Halo3, &Candidate { request: 2, owner: Some(2), ..c.clone() }, 10.0), Admission::Admitted { .. }));
        // h3-channels.md: refused at 99 ms, replaced at 100.
        assert_eq!(s.admit(GameId::Halo3, &Candidate { request: 3, owner: Some(3), ..c.clone() }, 99.0), Admission::Refused(StopReason::NoChannel));
        let a = s.admit(GameId::Halo3, &Candidate { request: 4, owner: Some(4), ..c.clone() }, 100.0);
        assert_eq!(evicted(&a), Some((1, StopReason::PerTag)));
        // Same definition and owner at the same moment: refused.
        assert_eq!(s.admit(GameId::Halo3, &Candidate { request: 5, owner: Some(4), ..c.clone() }, 100.0), Admission::Refused(StopReason::DuplicateStart));
        // A higher promotion rule bypasses the age.
        let a = s.admit(GameId::Halo3, &Candidate { request: 6, owner: Some(6), promotion_rule: 0, ..c.clone() }, 101.0);
        assert!(evicted(&a).is_some());
    }

    #[test]
    fn halo3_speech_takes_the_speakers_channel() {
        let mut s = AdmissionState::new(GameId::Halo3);
        let mut line = candidate(1, "line_a", Some(9), 3.0);
        line.rules.speech = true;
        s.admit(GameId::Halo3, &line, 0.0);
        let a = s.admit(GameId::Halo3, &Candidate { request: 2, definition: "line_b".into(), ..line.clone() }, 5.0);
        assert_eq!(a, Admission::Admitted { channel: 0, evicted: vec![(1, StopReason::Speech)] });
    }

    #[test]
    fn a_late_release_does_not_free_the_new_owner() {
        let mut s = AdmissionState::new(GameId::Halo3);
        s.admit(GameId::Halo3, &candidate(1, "a", None, 1.0), 0.0);
        assert!(s.release(1));
        s.admit(GameId::Halo3, &candidate(2, "b", None, 1.0), 1.0);
        assert!(!s.release(1));
        assert_eq!(s.channel_of(2), Some(0));
    }

    fn reach(request: u64, definition: &str, owner: Option<u64>, class: u16) -> Candidate {
        Candidate { class: Some(class), ..candidate(request, definition, owner, 3.0) }
    }

    #[test]
    fn reach_owner_tag_limit_and_duplicates() {
        let mut s = AdmissionState::new(GameId::HaloReach);
        let mut footstep = reach(1, "run", Some(1), 18);
        footstep.rules = ClassRules { priority: 1, max_per_tag: 4, max_per_object: 2, preemption_ms: 200, ..ClassRules::default() };
        assert!(matches!(s.admit(GameId::HaloReach, &footstep, 5000.0), Admission::Admitted { .. }));
        // Same render millisecond: refused (reason 5) even under the limit.
        assert_eq!(s.admit(GameId::HaloReach, &Candidate { request: 2, ..footstep.clone() }, 5000.0), Admission::Refused(StopReason::DuplicateStart));
        assert!(fresh(&s.admit(GameId::HaloReach, &Candidate { request: 3, ..footstep.clone() }, 5001.0)));
        // Owner full: refused at 199, the oldest replaced at 200.
        assert_eq!(s.admit(GameId::HaloReach, &Candidate { request: 4, ..footstep.clone() }, 5199.0), Admission::Refused(StopReason::PerObject));
        let a = s.admit(GameId::HaloReach, &Candidate { request: 5, ..footstep.clone() }, 5200.0);
        assert_eq!(evicted(&a), Some((1, StopReason::PerObject)));
        assert_eq!(StopReason::PerObject.code(GameId::HaloReach), Some(5));
    }

    #[test]
    fn reach_subpriority_bypasses_age_and_negatives_skip_the_class_count() {
        // reach-impulses.md: class 56, owner+class 1, preemption 200.
        let rules = ClassRules { priority: 7, max_per_tag: 8, max_per_object: 4, max_per_object_per_class: 1, preemption_ms: 200, ..ClassRules::default() };
        let mut s = AdmissionState::new(GameId::HaloReach);
        let low = Candidate { rules, ..reach(1, "fusion_coil", Some(1), 56) };
        let high = Candidate { rules, subpriority: 1.0, ..reach(2, "small_explosion", Some(1), 56) };
        s.admit(GameId::HaloReach, &low, 5000.0);
        assert_eq!(evicted(&s.admit(GameId::HaloReach, &high, 5001.0)), Some((1, StopReason::PerObjectPerClass)));
        // The lower subpriority never wins back by age.
        assert_eq!(s.admit(GameId::HaloReach, &Candidate { request: 3, ..low.clone() }, 5500.0), Admission::Refused(StopReason::PerObjectPerClass));
        // UI class 49: per class 2; a −1 subpriority sound is outside the count.
        let ui = ClassRules { priority: 2, max_per_tag: 4, max_per_object: 1, max_per_class: 2, preemption_ms: 100, ..ClassRules::default() };
        let mut s = AdmissionState::new(GameId::HaloReach);
        s.admit(GameId::HaloReach, &Candidate { rules: ui, ..reach(5, "right_bump", Some(5), 49) }, 5005.0);
        s.admit(GameId::HaloReach, &Candidate { rules: ui, ..reach(6, "left_bump", Some(6), 49) }, 5006.0);
        let negative = Candidate { rules: ui, subpriority: -1.0, ..reach(7, "depot", Some(7), 49) };
        assert!(fresh(&s.admit(GameId::HaloReach, &negative, 5007.0)));
        assert_eq!(s.occupied(), 3);
    }

    #[test]
    fn reach_victim_is_the_last_bypass() {
        let c = Candidate { owner: Some(1), promotion_rule: 1, ..candidate(9, "a", Some(1), 1.0) };
        let o = candidate(1, "a", Some(2), 1.0);
        let incumbents = [(0, &o, 10.0, true), (1, &o, 10.0, true), (2, &o, 10.0, true)];
        assert_eq!(reach_victim(&c, &incumbents), Some(2));
        // Without a bypass: the oldest at the threshold.
        let plain = Candidate { rules: ClassRules { preemption_ms: 100, ..ClassRules::default() }, ..candidate(9, "a", Some(1), 1.0) };
        let aged = [(0, &o, 150.0, true), (1, &o, 300.0, true), (2, &o, 200.0, true)];
        assert_eq!(reach_victim(&plain, &aged), Some(1));
        assert_eq!(reach_victim(&plain, &[(0, &o, 99.0, true)]), None);
    }

    #[test]
    fn reach_zero_tag_limits_refuse_and_zero_class_limits_ignore() {
        // 0x1400cb214 / 0x1400cb24e compare with no zero guard.
        let mut s = AdmissionState::new(GameId::HaloReach);
        let unused = Candidate { rules: ClassRules { priority: 1, max_per_tag: 0, max_per_object: 4, ..ClassRules::default() }, ..reach(1, "a", Some(1), 21) };
        assert_eq!(s.admit(GameId::HaloReach, &unused, 0.0), Admission::Refused(StopReason::PerTag));
        let no_object = Candidate { rules: ClassRules { priority: 1, max_per_tag: 4, max_per_object: 0, ..ClassRules::default() }, ..reach(2, "b", Some(2), 21) };
        assert_eq!(s.admit(GameId::HaloReach, &no_object, 0.0), Admission::Refused(StopReason::PerObject));
        // Class counts at 0 are ignored (0x1400cb2f2, 0x1400cb283).
        let ok = Candidate { rules: ClassRules { priority: 1, max_per_tag: 4, max_per_object: 4, ..ClassRules::default() }, ..reach(3, "c", Some(3), 21) };
        assert!(fresh(&s.admit(GameId::HaloReach, &ok, 0.0)));
        assert!(fresh(&s.admit(GameId::HaloReach, &Candidate { request: 4, owner: Some(4), ..ok.clone() }, 1.0)));
    }

    #[test]
    fn candidates_take_the_definition_and_class_inputs() {
        let mut class = SoundClass::unlimited(14, "particle_impacts", 1.0, 2.0);
        class.priority = 3;
        class.no_proximity_promotion = true;
        class.is_speech = true;
        class.max_sounds_per_class = 2;
        class.max_sounds_per_tag = 4;
        let rules = ClassRules::of(&class);
        assert!(!rules.promote_by_proximity && rules.speech);
        assert_eq!((rules.max_per_class, rules.max_per_tag, rules.priority), (2, 4, 3));
        // 0x2000 keeps the authored priority at distance 0.
        assert_eq!(promoted_priority(GameId::HaloReach, &rules, 0.0), 3);
        assert_eq!(promoted_priority(GameId::HaloReach, &ClassRules::of(&SoundClass { no_proximity_promotion: false, ..class.clone() }), 0.0), 5);

        let mut definition = SoundDefinition::empty("sound\\a", GameId::HaloReach);
        definition.class = Some(14);
        definition.encoding = Some(3);
        definition.sub_priority = -1.0;
        let c = Candidate::for_definition(7, &definition, Some(&class));
        assert_eq!((c.request, c.class, c.encoding, c.subpriority, c.promotion_rule), (7, Some(14), Encoding::FivePointOne, -1.0, -1));
        assert!(!c.rules.promote_by_proximity);
        let mut ce = SoundDefinition::empty("sound\\b", GameId::HaloCe);
        ce.encoding = Some(1);
        ce.ce_44khz = true;
        let c = Candidate::for_definition(8, &ce, None);
        assert_eq!((c.encoding, c.high_rate, c.promotion_rule), (Encoding::Stereo, true, -1));
        assert!(ChannelKind::CeStereo44k.accepts(&c) && !ChannelKind::CeStereo22k.accepts(&c));
        // Halo 2's codec (index 4 here) has no channel type: 0x433330
        // never maps it, so it is refused rather than played on stereo.
        assert_eq!(Encoding::from_index(4), Some(Encoding::Codec));
        assert_eq!(Encoding::from_index(9), None);
        let mut h2 = AdmissionState::new(GameId::Halo2);
        let codec = Candidate { encoding: Encoding::Codec, ..candidate(9, "c", None, 1.0) };
        assert_eq!(h2.admit(GameId::Halo2, &codec, 0.0), Admission::Refused(StopReason::NoChannel));
    }

    #[test]
    fn reach_loops_skip_the_limits() {
        let mut s = AdmissionState::new(GameId::HaloReach);
        let mut water = Candidate { looping: true, ..reach(1, "water", Some(1), 33) };
        water.rules.max_per_object = 1;
        s.admit(GameId::HaloReach, &water, 0.0);
        assert!(fresh(&s.admit(GameId::HaloReach, &Candidate { request: 2, ..water.clone() }, 0.0)));
    }

    #[test]
    fn halo2_limits_and_comparison() {
        let mut s = AdmissionState::new(GameId::Halo2);
        let mut c = candidate(1, "bodythud", Some(1), 2.0);
        c.rules = ClassRules { priority: 4, max_per_tag: 8, max_per_object: 2, preemption_ms: 100, ..ClassRules::default() };
        s.admit(GameId::Halo2, &c, 0.0);
        assert_eq!(s.admit(GameId::Halo2, &Candidate { request: 2, ..c.clone() }, 0.0), Admission::Refused(StopReason::DuplicateStart));
        s.admit(GameId::Halo2, &Candidate { request: 3, ..c.clone() }, 10.0);
        assert_eq!(s.admit(GameId::Halo2, &Candidate { request: 4, ..c.clone() }, 50.0), Admission::Refused(StopReason::NoChannel));
        assert_eq!(evicted(&s.admit(GameId::Halo2, &Candidate { request: 5, ..c.clone() }, 100.0)), Some((1, StopReason::PerObject)));
        // Comparison: priority, then the nearer.
        let far = candidate(10, "x", None, 9.0);
        let near = candidate(11, "y", None, 1.0);
        assert!(beats(GameId::Halo2, &near, &far) && !beats(GameId::Halo2, &far, &near));
        assert!(!beats(GameId::Halo2, &near, &near), "an exact tie keeps the incumbent");
    }

    #[test]
    fn halo1_pools_follow_format_and_limits_need_distance() {
        let mut s = AdmissionState::new(GameId::HaloCe);
        let hi_mono = Candidate { high_rate: true, ..candidate(1, "a", None, 1.0) };
        assert_eq!(s.admit(GameId::HaloCe, &hi_mono, 0.0), Admission::Refused(StopReason::UnsupportedFormat));
        let flat = Candidate { spatialized: false, ..candidate(2, "b", None, 1.0) };
        assert_eq!(s.admit(GameId::HaloCe, &flat, 0.0), Admission::Admitted { channel: 26, evicted: Vec::new() });
        let mut impact = candidate(3, "impact", Some(1), 2.0);
        impact.rules.max_per_object = 1;
        impact.rules.preemption_ms = 100;
        s.admit(GameId::HaloCe, &impact, 0.0);
        // Old enough but farther by a squared unit or more: refused.
        assert_eq!(s.admit(GameId::HaloCe, &Candidate { request: 4, distance: 3.0, ..impact.clone() }, 200.0), Admission::Refused(StopReason::NoChannel));
        assert_eq!(evicted(&s.admit(GameId::HaloCe, &Candidate { request: 5, distance: 2.1, ..impact.clone() }, 200.0)), Some((3, StopReason::PerObject)));
    }

    #[test]
    fn discard_windows() {
        assert_eq!(discard_window_ms(GameId::Halo2, CacheMissMode::Discard, 33.0), 33.0);
        assert_eq!(discard_window_ms(GameId::HaloCe, CacheMissMode::Discard, 33.0), 33.0);
        assert_eq!(discard_window_ms(GameId::HaloReach, CacheMissMode::Discard, 33.0), 250.0);
        assert!(discard_window_ms(GameId::Halo3, CacheMissMode::Postpone, 33.0).is_infinite());
    }

    #[test]
    fn reach_loop_cut_excludes_ties_at_the_cutoff() {
        assert_eq!(reach_loop_cutoff(&[1.0, 5.0, 3.0], 3), None);
        assert_eq!(reach_loop_cutoff(&[4.0, 1.0, 4.0, 2.0], 2), Some(4.0));
        assert_eq!(reach_loop_cutoff(&[1.0, 2.0], 0), None);
    }

    #[test]
    fn wwise_titles_admit_everything() {
        let mut s = AdmissionState::new(GameId::Halo4);
        for i in 0..500 {
            assert!(matches!(s.admit(GameId::Halo4, &candidate(i, "a", Some(1), 1.0), 0.0), Admission::Admitted { .. }));
        }
    }

    /// voice-onset.md "Exhaustion differs": Halo 3 and Reach stop an
    /// exhausted sound (H3 reason 7), ODST keeps it eligible and issues no
    /// stop; its duplicate-start refusal keeps reason 7.
    #[test]
    fn odst_keeps_an_exhausted_sound_eligible() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(SoundRules::of(game).exhaustion_keeps_eligible, game == GameId::Halo3Odst, "{game:?}");
        }
        assert_eq!(StopReason::NoChannel.code(GameId::Halo3), Some(7));
        assert_eq!(StopReason::NoChannel.code(GameId::Halo3Odst), None);
        assert_eq!(StopReason::DuplicateStart.code(GameId::Halo3Odst), Some(7));
        assert_eq!(StopReason::NoChannel.code(GameId::HaloReach), Some(0));
    }
}
