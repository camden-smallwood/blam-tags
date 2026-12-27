//! Choosing what plays (Ares `sound_definitions.cpp:580–630`; classic.md §2):
//! a pitch range for the requested pitch, then a permutation by each game's
//! skip, weight and history rules, from a seeded generator the owning scope
//! holds. A choice is held across a delayed start: a retry is never a fresh
//! draw.
//!
//! Per-title selectors (classic.md §2 table): CE `0x87CCE0` (pending wins
//! once; one drawn slot then a cyclic advance; 16 skip failures), H2
//! `0x4E8520`, H3 `0x180171D98`, ODST `0x140567A80`, Reach `0x1402644C0`
//! (Ares `sound_definition_next_permutation_deterministic`: a slot redrawn
//! per try, `2·N` failures; Reach's in-order branch `0x1000`). Generator:
//! `math::random_math::lcg_step`; slot `((s >> 16) * N) >> 16`; real
//! `(s >> 16) / 65535` (CE: `(s >> 16) × (1/65535)` as a product). A slot is
//! marked *before* its skip is tested; the played mask is reset when
//! exhausted, reserving the previous index when `N > 1`.
//!
//! The selector draws over **every** playable permutation of the range,
//! recording or not (classic.md §2 / audit classic #12): the game picks a
//! permutation whose media is missing and fails silently, so a hit without
//! a recording returns `MissingMedia` after the history and the generator
//! advanced, keeping the random sequence and the silence truthful.
//!
//! Reach's named skip values (the `spk!` table, skip index 0–9 at
//! permutation `+14`, `reach_tag_test` `0x1402644C0`) lie in a tag of the
//! globals: the permutation keeps the row
//! ([`crate::sound::sound_definitions::SkipFraction`]) and the selector
//! takes the fraction out of the [`SoundTables`] it is given, as the game's
//! does. The skip inversion input (`s ≥ 0.5 → 1 − s`, the selector's last
//! argument) is
//! [`SelectionRequest::invert_skip`]. Reach draws the random pitch
//! **before** the permutation (reach-rows.md: "the initial pitch draw
//! consumes a step even with equal bounds"). Halo 2 draws per
//! [`DrawStage`] (research wave 9, g1:269).
//!
//! **Reach promotion** (`reach_tag_test` `0x1400CAA40`, research wave 9
//! g4:151): [`PromotionState`] picks the promotion rule of each request,
//! which fixes the pitch range ([`SelectionRequest::pitch_range`]).
//!
//! **Shared history** (h2-shared.md): Halo 2 shares the played mask of a
//! pitch range across every emitter of the sound, while each voice keeps
//! its own previous choice; the world's
//! [`crate::sound::sound_world::SharedHistories`] lends the masks to a
//! selection made here.

use std::fmt::Write as _;

use blam_tags::game::GameId;

use crate::sound::sound_classes::SoundTables;
use crate::sound::sound_commands::{Piece, PieceChoice, PieceKind, SilenceReason};
use crate::sound::sound_definitions::{PromotionRule, SoundDefinition, SoundPermutation, SoundPitchRange};
use crate::sound::sound_ids::{MediaId, StableHasher};
use crate::sound::sound_pitch_ranges::choose_pitch_range;

/// The selector's generator: the games' LCG, seeded per owning scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoundRandom(pub u32);

impl SoundRandom {
    /// Advance and return the new state.
    pub fn next_state(&mut self) -> u32 {
        self.0 = crate::math::random_math::lcg_step(self.0);
        self.0
    }

    /// A slot in `0..n` (`((s >> 16) * n) >> 16`).
    pub fn slot(&mut self, n: usize) -> usize {
        let s = self.next_state();
        (((s >> 16) as u64 * n as u64) >> 16) as usize
    }

    /// A real in `[0, 1]` (`(s >> 16) / 65535`).
    pub fn real(&mut self) -> f32 {
        crate::math::random_math::high16_over_65535(self.next_state())
    }

    /// A real in `[low, high]`.
    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.real()
    }

    /// A seed derived from an identity (owner slot, role ordinal …), so two
    /// owners of one sound draw independently and a replay repeats.
    pub fn seeded(parts: &[u64]) -> Self {
        let mut h = StableHasher::default();
        for p in parts {
            h.u64(*p);
        }
        let v = h.finish();
        SoundRandom((v ^ (v >> 32)) as u32 | 1)
    }
}

/// What a selection context remembers between draws: the previous index
/// and the played mask, per pitch range (classic.md §2).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PermutationHistory {
    /// Per pitch range: the last permutation chosen.
    pub previous: Vec<Option<u16>>,
    /// Per pitch range: a bit per permutation already played this cycle.
    pub played: Vec<Vec<u64>>,
    /// The pitch range chosen last (kept while the pitch stays inside it).
    pub previous_range: Option<u16>,
    /// A pending permutation that wins once (Halo CE).
    pub pending: Option<(u16, u16)>,
}

/// A chosen permutation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChosenPermutation {
    pub pitch_range: u16,
    pub permutation: u16,
    pub media: MediaId,
    /// The permutation's gain plus the sound's random gain draw, dB.
    pub gain_db: f32,
    /// The pitch to play the recording at relative to its natural pitch,
    /// cents (requested pitch − range natural pitch, plus random pitch).
    pub pitch_cents: f32,
    /// What the selector did, for the trace.
    pub note: String,
}

impl ChosenPermutation {
    /// The piece that plays this choice.
    pub fn piece(&self, seq: u32, kind: PieceKind) -> Piece {
        Piece {
            seq,
            media: self.media,
            kind,
            gain_db: self.gain_db,
            pitch_cents: self.pitch_cents,
            fade_in_ms: 0.0,
            overlap_ms: 0.0,
            start_frame: 0,
            choice: PieceChoice { pitch_range: self.pitch_range, permutation: self.permutation, note: self.note.clone() },
        }
    }
}

/// Which start a selection serves: the titles differ in the draws around
/// the permutation's (Halo 2, `halo2_tag_test`, research wave 9 g1:269).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DrawStage {
    /// An impulse (`0x42F9E0` → `0x42FBA0`).
    #[default]
    Impulse,
    /// A looping track's sound start (`0x4F2010`): the random pitch first
    /// (Halo 2, Halo 3 and ODST pin it to the lower bound but still spend
    /// the draw), then the permutation; no gain draw. The range is picked at
    /// [`SelectionRequest::pitch_cents`] plus that pitch.
    LoopStart,
    /// A later permutation of a playing track (`0x4F4E00`, call
    /// `0x4f56b8`), of the same component or the next: the permutation only.
    /// [`SelectionRequest::pitch_cents`] is the random pitch the sound was
    /// created with.
    LoopWrap,
}

/// What a selection asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionRequest {
    pub game: GameId,
    /// The requested pitch, cents (0: natural).
    pub pitch_cents: f32,
    /// Added to every permutation's skip fraction (the sound's
    /// `skip fraction modifier` and the scale's).
    pub skip_modifier: f32,
    /// Reach: play permutations in order (`0x1000`).
    pub in_order: bool,
    /// The skip inversion input: a skip fraction `s ≥ 0.5` is tested as
    /// `1 − s` (Reach `0x1402644C0`'s last argument; CE `0x54BC50(0x10)`).
    ///
    /// Off for every producer the preview has. The game's one caller that
    /// sets it is the deterministic pick: H3 `0x1801C6AA4` (into the
    /// selector `0x180171D98`), passing the secondary skull IWHBYD
    /// (`sub_180136970(4)`) for deterministic-class sounds with a single
    /// pitch range; ODST `0x1406450A0` (`game_sound_deterministic.cpp`, into
    /// `0x140567A80`), passing `sub_140477C60(4)` (IWHBYD inferred from the
    /// H3 order); Reach `0x1403A9C00` (`sound_deterministic.cpp`, into
    /// `0x1402644C0`), passing campaign skull 13 (`0x14011E240(13)`,
    /// inferred IWHBYD), reached from scripted sounds, deterministic
    /// impulses and AI dialogue. Ordinary impulses and every loop path pass
    /// false (H3 `0x180171C74`, `0x180179D4C`, `0x18017A74C`,
    /// `0x18017AA04`; research wave 9 g0:319). The preview runs no scripts,
    /// dialogue or skulls, so nothing sets it.
    pub invert_skip: bool,
    /// Which start this is ([`DrawStage`]).
    pub stage: DrawStage,
    /// A pitch range fixed by the caller in place of the pitch-based pick:
    /// a loop track's, or Reach's promotion rule (`0x140263E90`, an invalid
    /// index reads as 0; [`PromotionState`]). Out of range falls back to the
    /// pick.
    pub pitch_range: Option<u16>,
}

/// The skip fraction the selector tests: the permutation's plus the
/// request's modifier, inverted when the request asks (`s ≥ 0.5 → 1 − s`,
/// `reach_tag_test` `0x1402644C0`).
fn tested_skip(permutations: &[SoundPermutation], index: usize, test: SkipTest<'_>) -> f32 {
    let skip = permutations.get(index).map_or(0.0, |p| p.skip.value(test.tables)) + test.modifier;
    if test.invert && skip >= 0.5 { 1.0 - skip } else { skip }
}

/// Choose a pitch range and a permutation of `sound` for `request`,
/// updating `history` and drawing from `random`. `tables` are the scene's
/// (Reach's named skips are read from them). `Err` says why nothing can play
/// (`MissingMedia` when no permutation has a recording, `EmptyEvent` for a
/// sound with no permutations).
///
/// The slots are drawn over all of a range's playable permutations, as
/// the engine draws; a chosen permutation without a recording is
/// `MissingMedia` with the history already advanced. Draw order:
///
/// - Halo 2 (`halo2_tag_test`, research wave 9 g1:269), by
///   [`SelectionRequest::stage`]. An impulse (the sound skip is the
///   caller's, [`sound_skipped`], drawn first): the gain variance, one-sided
///   `base + r·variance` (`0x42FBA0`, `0x4E2630` mode 0); the random pitch,
///   always drawn even with equal bounds (`sound_manager_internals.h:527`);
///   the pitch range for the requested plus drawn pitch (`0x4E7600`); then
///   the permutation (`0x4E8520`). A pending permutation (pitch range `+7`)
///   wins once as in Halo CE.
/// - A loop's start and its later permutations, in every title:
///   [`DrawStage::LoopStart`], [`DrawStage::LoopWrap`].
/// - A Reach impulse draws the random pitch first (reach-rows.md,
///   `0x140270d00` start path: one step even with equal bounds), then the
///   permutation, then the gain variance.
/// - Halo 3 and ODST impulses draw the permutation (per title, below), then
///   the gain variance (Ares `sound_definition_random_gain_db`, one real), then the
///   random pitch (Ares `sound_definition_random_pitch_deterministic`, one
///   real). **[research-pending for H3–ODST: the order of the gain and pitch
///   draws relative to the permutation's was not traced in those MCC
///   builds.]**
pub fn choose_permutation(sound: &SoundDefinition, request: &SelectionRequest, history: &mut PermutationHistory, random: &mut SoundRandom, tables: &SoundTables) -> Result<ChosenPermutation, SilenceReason> {
    if sound.pitch_ranges.iter().all(|range| range.playable().is_empty()) {
        return Err(SilenceReason::EmptyEvent);
    }
    let (low, high) = sound.playback.random_pitch_bounds;
    let playback = &sound.playback;
    let halo2 = request.game == GameId::Halo2;
    let loop_stage = request.stage != DrawStage::Impulse;
    // The draws before the permutation's.
    let mut gain_draw = None;
    let early_pitch = match (request.stage, request.game) {
        // A playing track sound keeps the pitch it was created with, across
        // its permutations and its components (Halo CE tag_test `0x886E60`,
        // Halo 2 tag_test `0x4F38B0`, ODST tag_test `0x140572B30`, Reach
        // Sapien `0x140754B10`); the caller gives it.
        (DrawStage::LoopWrap, _) => Some(0.0),
        // CE selects a new track sound's range using a random pitch
        // multiplier times its live scale modifier (0x881A0C–0x881AF1).
        (DrawStage::LoopStart, GameId::HaloCe) => {
            let ratio = random.range((low / 1200.0).exp2(), (high / 1200.0).exp2());
            Some(crate::sound::sound_definitions_halo1::ratio_to_cents(ratio))
        }
        // A draw spent on the lower bound (Halo 2 tag_test `0x4F2010`:
        // `0x497FE0(seed, lo, lo)`; Ares `looping_sound_new_sound`; ODST
        // tag_test `0x140571250`).
        (DrawStage::LoopStart, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst) => Some(random.range(low, low)),
        // Reach: pitch → slots → one skip draw at a start, slots and skip
        // at a wrap (reach-rows.md, reach-unequal.md: 108 + 121 selections
        // matched).
        (DrawStage::LoopStart, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) => Some(random.range(low, high)),
        (DrawStage::Impulse, GameId::Halo2) => {
            // `0x42FBA0`: the gain variance first, one-sided.
            gain_draw = Some(random.real());
            Some(random.range(low, high))
        }
        (DrawStage::Impulse, GameId::HaloReach) => Some(random.range(low, high)),
        (DrawStage::Impulse, GameId::HaloCe | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) => None,
    };
    // Every title passes NONE for a new track sound, even if this definition
    // played on a previous one (CE 0x881AF1). Its permutation history is
    // separate.
    let range_pitch = if halo2 || loop_stage { request.pitch_cents + early_pitch.unwrap_or(0.0) } else { request.pitch_cents };
    let previous = if loop_stage { None } else { history.previous_range };
    let forced = request.pitch_range.map(usize::from).filter(|&r| sound.pitch_ranges.get(r).is_some_and(|range| !range.playable().is_empty()));
    let (range_index, how) = match forced {
        Some(r) => (r, if loop_stage { "the loop's" } else { "promotion rule" }),
        None => choose_pitch_range(sound, range_pitch, previous).ok_or(SilenceReason::MissingMedia)?,
    };
    let range = sound.pitch_ranges.get(range_index).ok_or(SilenceReason::MissingMedia)?;
    let eligible = eligible(range);
    if eligible.is_empty() {
        return Err(SilenceReason::EmptyEvent);
    }
    history.ensure(sound.pitch_ranges.len(), range_index, range.permutations.len());
    let previous = history.previous.get(range_index).copied().flatten().map(usize::from);
    let mut trace = Trace::default();

    let pending = history.pending.filter(|&(pr, perm)| matches!(request.game, GameId::HaloCe | GameId::Halo2) && usize::from(pr) == range_index && eligible.contains(&usize::from(perm)));
    let permutation_index = if let Some((_, perm)) = pending {
        // CE `0x87CCE0`, H2 `0x4E82D0` (the pitch range's pending byte
        // `+7`, `0x4E65F0`): a pending permutation wins once.
        history.pending = None;
        trace.how = "pending";
        usize::from(perm)
    } else {
        let mask = history.played.get_mut(range_index).ok_or(SilenceReason::MissingMedia)?;
        let skip = SkipTest { modifier: request.skip_modifier, invert: request.invert_skip, tables };
        let slot = match request.game {
            GameId::HaloCe => select_halo1(&range.permutations, &eligible, mask, previous, skip, random, &mut trace),
            GameId::HaloReach if request.in_order => select_in_order(&range.permutations, &eligible, mask, previous, skip, random, &mut trace),
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => select_classic(&range.permutations, &eligible, mask, previous, skip, random, &mut trace),
        };
        eligible.get(slot).copied().ok_or(SilenceReason::MissingMedia)?
    };
    let permutation = range.permutations.get(permutation_index).ok_or(SilenceReason::MissingMedia)?;
    if let Some(slot) = history.previous.get_mut(range_index) {
        *slot = Some(index_u16(permutation_index));
    }
    history.previous_range = Some(index_u16(range_index));
    // The game chose it; with no recording in this kit it fails silently.
    let media = permutation.media.ok_or(SilenceReason::MissingMedia)?;

    let mut gain_db = permutation.gain_db + playback.gain_base_db;
    if halo2 {
        // `0x4E2630(0, 0, variance, r)` = `r · variance`: `[base, base +
        // variance]`. Loops take no variance (the track's gain stands).
        if let Some(r) = gain_draw {
            gain_db += r * playback.gain_variance_db;
        }
    } else if !loop_stage && request.game != GameId::HaloCe {
        // A track sound takes the track's gain and draws no variance (Ares
        // `looping_sound_new_sound`, ODST tag_test `0x140571250`, Reach
        // reach-rows.md). Whether Reach impulses draw one was not traced.
        // Ares `sound_validate_gain_bounds` + `sound_definition_random_gain_db`:
        // a gain in `[base − |variance|, base + |variance|]`, from the top.
        let variance = playback.gain_variance_db.abs();
        let r = random.real();
        gain_db += variance - 2.0 * variance * r;
        gain_draw = Some(r);
    }
    let pitch_draw = match early_pitch {
        Some(drawn) => drawn,
        None => random.range(low, high),
    };
    let pitch_cents = request.pitch_cents - range.natural_pitch + pitch_draw;

    let name = if permutation.name.is_empty() { format!("#{permutation_index}") } else { permutation.name.clone() };
    let mut note = format!("pitch range {range_index} ({how}); permutation {permutation_index} {name} ({}", trace.how);
    if !trace.slots.is_empty() {
        let _ = write!(note, "; slots drawn {:?}", trace.slots);
    }
    if trace.rejections > 0 {
        let _ = write!(note, "; {} skip rejections", trace.rejections);
    }
    if trace.resets > 0 {
        let _ = write!(note, "; played mask reset {}x", trace.resets);
    }
    if trace.capped {
        note.push_str("; failure cap reached");
    }
    note.push(')');
    if let Some(r) = gain_draw {
        let _ = write!(note, "; gain {gain_db:.2} dB (variance draw {r:.3})");
    } else {
        let _ = write!(note, "; gain {gain_db:.2} dB");
    }
    let _ = write!(note, "; pitch {pitch_cents:.1} cents (random {pitch_draw:.1})");
    Ok(ChosenPermutation { pitch_range: index_u16(range_index), permutation: index_u16(permutation_index), media, gain_db, pitch_cents, note })
}

/// The sound-level skip fraction of a request at `scale` (Ares
/// `sound_definition_skip_fraction`, `sound_manager_internals.inl:247`, H3
/// `0x1801BF690`): the playback `skip fraction` times the scale's skip
/// modifier interpolated at `scale` (a multiplier pair; a pair stored as two
/// zeros, or no scale block, multiplies by one; no scale at all: the
/// stored fraction). Halo CE keeps its pair as the
/// additive form its reader converts to (`skip × (m − 1)`), so it adds.
///
/// This is the definition-level suppression classic.md §2 keeps distinct
/// from a candidate's skip: Ares `sound_definition_can_start_new_impulse_
/// sound` (`sound_manager.cpp:2985`, H3 `0x1801BBC80`) skips the whole
/// impulse when a real draw is not above it, before any permutation is
/// chosen; the permutation selector (`0x1402644C0`) tests only each
/// permutation's own fraction.
pub fn sound_skip_fraction(sound: &SoundDefinition, scale: Option<f32>) -> f32 {
    let base = sound.playback.skip_fraction_modifier;
    let Some(t) = scale.filter(|s| s.is_finite()).map(|s| s.clamp(0.0, 1.0)) else { return base };
    let (lo, hi) = sound.scale.skip_fraction_modifier;
    if sound.game == GameId::HaloCe {
        return base + lo + (hi - lo) * t;
    }
    if !sound.scale.present || (lo == 0.0 && hi == 0.0) {
        return base;
    }
    base * (lo + (hi - lo) * t)
}

/// Whether an impulse request of `sound` is skipped as a whole: a real
/// draw not above [`sound_skip_fraction`] (Ares `sound_manager.cpp:2985`:
/// it plays when `real > skip`). Nothing is drawn when the fraction is
/// zero or less, except in Halo 2, which always draws (`halo2_tag_test`
/// `0x42E9F0`, `real_random` at `sound_manager.cpp:1641`, research wave 9
/// g1:269: drawn whenever the sound is loaded, even at skip 0, so a draw of
/// exactly 0 still skips). **Preview deviation:** the games other than
/// Halo 2 draw from their non-deterministic `local_real_random`; the
/// preview draws from the owning scope's generator so a replay repeats.
pub fn sound_skipped(sound: &SoundDefinition, scale: Option<f32>, random: &mut SoundRandom) -> bool {
    let skip = sound_skip_fraction(sound, scale);
    if sound.game == GameId::Halo2 {
        return random.real() <= skip;
    }
    skip > 0.0 && random.real() <= skip
}

/// Reach's per-definition promotion state (the sound's `promotion` runtime
/// fields: `runtime timers` one per rule, `runtime active promotion index`,
/// `runtime last promotion time`, `runtime suppression timeout`; all reset
/// to 0 / −1 by the postprocess `0x140264820`). The world owns one per
/// definition for the scene's life (the map's).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotionState {
    pub timers: Vec<i64>,
    pub active: i64,
    pub last_ms: i64,
    pub timeout_ms: i64,
}

impl Default for PromotionState {
    fn default() -> Self {
        PromotionState { timers: Vec::new(), active: -1, last_ms: 0, timeout_ms: 0 }
    }
}

/// What [`PromotionState::select`] decided for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionChoice {
    /// The request plays under rule `j`.
    Promoted(usize),
    /// The request is refused (`promotion_suppressed`, return 2): rule `j`
    /// is not above the active rule while its suppression lasts. Its timers
    /// were counted all the same.
    Suppressed(usize),
}

impl PromotionState {
    /// Select the rule of a request at `now_ms` (the sound manager clock,
    /// ms; `reach_tag_test` `0x1400CAA40`, run by `0x1400CB8D0` after the
    /// admission gate `0x1400CA3B0`):
    ///
    /// 1. a timeout at or before now clears the active rule;
    /// 2. every timer decays by the time since the last request (not below
    ///    0);
    /// 3. walking from rule 0, the rule's timer gains its increment; the
    ///    walk stops at a rule with count ≤ 0, a timer below its threshold,
    ///    or the last rule; otherwise that timer is cleared and the walk
    ///    carries into the next rule;
    /// 4. rule `j` is suppressed when `j ≤ active` and `now < timeout`;
    /// 5. otherwise (and `j ≥ active`) `j` becomes active with timeout `now
    ///    + suppression · 1000`;
    /// 6. the last time is now, always.
    ///
    /// No rules: rule 0, nothing kept.
    pub fn select(&mut self, rules: &[PromotionRule], now_ms: i64) -> PromotionChoice {
        if rules.is_empty() {
            return PromotionChoice::Promoted(0);
        }
        if self.timers.len() != rules.len() {
            self.timers.resize(rules.len(), 0);
        }
        if self.timeout_ms <= now_ms {
            self.active = -1;
            self.timeout_ms = 0;
        }
        let elapsed = now_ms - self.last_ms;
        for timer in &mut self.timers {
            *timer = (*timer - elapsed).max(0);
        }
        let last = rules.len() - 1;
        let mut j = 0;
        loop {
            let rule = &rules[j];
            self.timers[j] += i64::from(rule.increment_ms);
            if rule.maximum_playing_count <= 0 || self.timers[j] < i64::from(rule.threshold_ms) || j == last {
                break;
            }
            self.timers[j] = 0;
            j += 1;
        }
        let index = j as i64;
        let suppressed = index <= self.active && now_ms < self.timeout_ms;
        if !suppressed && index >= self.active {
            self.active = index;
            self.timeout_ms = (now_ms as f64 + f64::from(rules[j].suppression_time_s) * 1000.0) as i64;
        }
        self.last_ms = now_ms;
        if suppressed { PromotionChoice::Suppressed(j) } else { PromotionChoice::Promoted(j) }
    }
}

fn index_u16(index: usize) -> u16 {
    u16::try_from(index).unwrap_or(u16::MAX)
}

/// What a selection did, for the note.
#[derive(Debug, Default)]
struct Trace {
    how: &'static str,
    slots: Vec<usize>,
    rejections: usize,
    resets: usize,
    capped: bool,
}

/// A selection's loop never runs longer than this many draws per eligible
/// permutation: the games' loops end by construction (a reset always leaves
/// a slot open), this only bounds malformed input.
const DRAW_GUARD_PER_PERMUTATION: usize = 1024;

impl PermutationHistory {
    /// Size the history for `ranges` pitch ranges and range `range`'s
    /// `permutations` (a bit each).
    fn ensure(&mut self, ranges: usize, range: usize, permutations: usize) {
        if self.previous.len() < ranges {
            self.previous.resize(ranges, None);
        }
        if self.played.len() < ranges {
            self.played.resize_with(ranges, Vec::new);
        }
        if let Some(mask) = self.played.get_mut(range) {
            let words = permutations.div_ceil(64).max(1);
            if mask.len() < words {
                mask.resize(words, 0);
            }
        }
    }

    /// Take pitch range `range`'s previous index and played mask from
    /// `other`; every other range keeps its own.
    pub(super) fn copy_range(&mut self, other: &PermutationHistory, range: usize) {
        self.ensure(other.previous.len(), range, 0);
        if let (Some(previous), Some(from)) = (self.previous.get_mut(range), other.previous.get(range)) {
            *previous = *from;
        }
        if let (Some(mask), Some(from)) = (self.played.get_mut(range), other.played.get(range)) {
            mask.clone_from(from);
        }
    }
}

fn is_played(mask: &[u64], index: usize) -> bool {
    mask.get(index / 64).is_some_and(|word| word & (1u64 << (index % 64)) != 0)
}

fn mark_played(mask: &mut Vec<u64>, index: usize) {
    let word = index / 64;
    if mask.len() <= word {
        mask.resize(word + 1, 0);
    }
    if let Some(bits) = mask.get_mut(word) {
        *bits |= 1u64 << (index % 64);
    }
}

/// The permutations of `range` a selection draws over: every playable one,
/// with a recording in this kit or not (the game's usable count; a hit
/// without media is reported, not redrawn).
fn eligible(range: &SoundPitchRange) -> Vec<usize> {
    (0..range.playable().len()).collect()
}

/// How a candidate's skip is tested.
#[derive(Debug, Clone, Copy)]
struct SkipTest<'a> {
    modifier: f32,
    invert: bool,
    /// What a named skip stands for.
    tables: &'a SoundTables,
}

/// When every eligible permutation has played, clear the mask, reserving
/// the previous one when there is more than one (Ares
/// `try_to_reset_permutations_manual`, `0x18034BDA0`). `last` is the
/// selection's copy of the previous index; the Ares path clears it after a
/// reset.
fn reset_if_exhausted(mask: &mut Vec<u64>, eligible: &[usize], last: &mut Option<usize>, clear_last: bool) -> bool {
    if !eligible.iter().all(|&index| is_played(mask, index)) {
        return false;
    }
    mask.iter_mut().for_each(|word| *word = 0);
    if eligible.len() > 1
        && let Some(previous) = *last
        && eligible.contains(&previous)
    {
        mark_played(mask, previous);
    }
    if clear_last {
        *last = None;
    }
    true
}

/// Halo 2 through Reach (Ares `sound_definition_next_permutation_deterministic`
/// `0x18034A630`; H2 `0x4E8520`, H3 `0x180171D98`, ODST `0x140567A80`, Reach
/// `0x1402644C0`): draw a slot, reset an exhausted mask, and on a slot not
/// yet played mark it **before** testing its skip; accept when the skip
/// fraction ≤ a real draw. A collision is not a failure; `2·N` failures end
/// the search with the current candidate. Returns a slot into `eligible`.
fn select_classic(
    permutations: &[SoundPermutation],
    eligible: &[usize],
    mask: &mut Vec<u64>,
    previous: Option<usize>,
    skip: SkipTest<'_>,
    random: &mut SoundRandom,
    trace: &mut Trace,
) -> usize {
    trace.how = "drawn";
    let n = eligible.len();
    let maximum_failures = 2 * n;
    let mut last = previous;
    let mut failures = 0;
    let mut slot = 0;
    for _ in 0..DRAW_GUARD_PER_PERMUTATION.saturating_mul(n).saturating_add(DRAW_GUARD_PER_PERMUTATION) {
        slot = random.slot(n);
        trace.slots.push(slot);
        if reset_if_exhausted(mask, eligible, &mut last, true) {
            trace.resets += 1;
        }
        let Some(&index) = eligible.get(slot) else { continue };
        if is_played(mask, index) {
            continue;
        }
        mark_played(mask, index);
        let fraction = tested_skip(permutations, index, skip);
        if fraction <= random.real() {
            return slot;
        }
        failures += 1;
        trace.rejections += 1;
        if failures == maximum_failures {
            trace.capped = true;
            return slot;
        }
    }
    trace.capped = true;
    slot
}

/// Halo CE (haloce_mcc_tag_test `0x87CCE0`): one starting slot, then a
/// cyclic advance past played or rejected slots; the mask is reset
/// (reserving the previous permutation when there is more than one) when
/// exhausted; a slot is marked before its skip is tested, accepted when
/// `(s >> 16) × (1/65535)` ≥ its skip fraction; 16 failures end the search
/// with the current candidate. The skip-inversion input (`0x54BC50(0x10)`)
/// is [`SelectionRequest::invert_skip`]. A linked chain's continuation (split flag with a prior
/// index) is folded into the media's pieces, so it never reaches here.
fn select_halo1(
    permutations: &[SoundPermutation],
    eligible: &[usize],
    mask: &mut Vec<u64>,
    previous: Option<usize>,
    skip: SkipTest<'_>,
    random: &mut SoundRandom,
    trace: &mut Trace,
) -> usize {
    const MAXIMUM_FAILURES: usize = 16;
    trace.how = "drawn, cyclic";
    let n = eligible.len();
    let mut last = previous;
    let mut slot = random.slot(n);
    trace.slots.push(slot);
    let mut failures = 0;
    for _ in 0..DRAW_GUARD_PER_PERMUTATION.saturating_mul(n).saturating_add(DRAW_GUARD_PER_PERMUTATION) {
        // CE keeps its previous index through the call (`+56` is written
        // only on return).
        if reset_if_exhausted(mask, eligible, &mut last, false) {
            trace.resets += 1;
        }
        if let Some(&index) = eligible.get(slot)
            && !is_played(mask, index)
        {
            mark_played(mask, index);
            let fraction = tested_skip(permutations, index, skip);
            let real = crate::math::random_math::high16_times_inverse_65535(random.next_state());
            if real >= fraction {
                return slot;
            }
            failures += 1;
            trace.rejections += 1;
            if failures == MAXIMUM_FAILURES {
                trace.capped = true;
                return slot;
            }
        }
        slot = (slot + 1) % n;
    }
    trace.capped = true;
    slot
}

/// Reach `play permutations in order` (`0x1000`, the branch in
/// `reach_tag_test` `0x1402644C0`): the candidate is the permutation after
/// the previous one (`(previous + 1) % N`), the first drawn at random when
/// there is no previous ("picks the first permutation randomly"). An
/// exhausted mask resets first, reserving the previous index. An unplayed
/// candidate is marked and skip-tested like the random path (one real,
/// accepted when `real ≥ skip`). The native loop recomputes the same
/// candidate after a failed skip and asserts "got a collision picking the
/// next in-order permutation"; that collision ends the search here with the
/// candidate (the native would spin until the mask filled).
fn select_in_order(permutations: &[SoundPermutation], eligible: &[usize], mask: &mut Vec<u64>, previous: Option<usize>, skip: SkipTest<'_>, random: &mut SoundRandom, trace: &mut Trace) -> usize {
    let n = eligible.len();
    let mut last = previous;
    // The reset keeps the caller's previous (`a3` is not cleared natively).
    if reset_if_exhausted(mask, eligible, &mut last, false) {
        trace.resets += 1;
    }
    let slot = match previous.and_then(|p| eligible.iter().position(|&index| index == p)) {
        Some(position) => {
            trace.how = "in order";
            (position + 1) % n
        }
        None => {
            trace.how = "in order, first drawn";
            let slot = random.slot(n);
            trace.slots.push(slot);
            slot
        }
    };
    let Some(&index) = eligible.get(slot) else { return slot };
    if is_played(mask, index) {
        trace.capped = true;
        return slot;
    }
    mark_played(mask, index);
    let fraction = tested_skip(permutations, index, skip);
    if fraction > random.real() {
        // Rejected: the native recomputes this same candidate, now played.
        trace.rejections += 1;
        trace.capped = true;
    }
    slot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_definitions::SkipFraction;

    fn permutation(index: u64, skip: f32, media: bool) -> SoundPermutation {
        SoundPermutation { name: format!("p{index}"), skip: SkipFraction::Fixed(skip), gain_db: 0.0, media: media.then_some(MediaId(index + 1)), next_piece: None, sample_count: None, language_sample_counts: Vec::new() }
    }

    fn range(permutations: Vec<SoundPermutation>, bend: (f32, f32)) -> SoundPitchRange {
        SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: bend,
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: u16::try_from(permutations.len()).unwrap_or(0),
            permutations,
        }
    }

    fn sound(game: GameId, ranges: Vec<SoundPitchRange>) -> SoundDefinition {
        let mut s = SoundDefinition::empty("sound\\test", game);
        s.pitch_ranges = ranges;
        s
    }

    fn plain(game: GameId, n: u64) -> SoundDefinition {
        sound(game, vec![range((0..n).map(|i| permutation(i, 0.0, true)).collect(), (0.0, 0.0))])
    }

    fn request(game: GameId) -> SelectionRequest {
        SelectionRequest { game, pitch_cents: 0.0, skip_modifier: 0.0, in_order: false, invert_skip: false, stage: DrawStage::Impulse, pitch_range: None }
    }

    /// [`choose_permutation`] of a scene whose globals name nothing.
    fn choose(sound: &SoundDefinition, request: &SelectionRequest, history: &mut PermutationHistory, random: &mut SoundRandom) -> Result<ChosenPermutation, SilenceReason> {
        choose_permutation(sound, request, history, random, &SoundTables::empty(request.game))
    }

    fn draw(sound: &SoundDefinition, request: &SelectionRequest, history: &mut PermutationHistory, random: &mut SoundRandom, count: usize) -> Vec<u16> {
        (0..count).map(|_| choose(sound, request, history, random).map(|c| c.permutation).unwrap_or(u16::MAX)).collect()
    }

    #[test]
    fn nothing_to_choose_says_why() {
        let mut history = PermutationHistory::default();
        let mut random = SoundRandom(1);
        let empty = sound(GameId::Halo3, Vec::new());
        assert_eq!(choose(&empty, &request(GameId::Halo3), &mut history, &mut random), Err(SilenceReason::EmptyEvent));
        let no_perms = sound(GameId::Halo3, vec![range(Vec::new(), (0.0, 0.0))]);
        assert_eq!(choose(&no_perms, &request(GameId::Halo3), &mut history, &mut random), Err(SilenceReason::EmptyEvent));
        let silent = sound(GameId::Halo3, vec![range(vec![permutation(0, 0.0, false), permutation(1, 0.0, false)], (0.0, 0.0))]);
        assert_eq!(choose(&silent, &request(GameId::Halo3), &mut history, &mut random), Err(SilenceReason::MissingMedia));
    }

    #[test]
    fn a_seed_repeats_its_sequence() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::HaloReach] {
            let s = plain(game, 5);
            let a = draw(&s, &request(game), &mut PermutationHistory::default(), &mut SoundRandom(1234), 20);
            let b = draw(&s, &request(game), &mut PermutationHistory::default(), &mut SoundRandom(1234), 20);
            assert_eq!(a, b, "{game:?}");
        }
    }

    #[test]
    fn every_permutation_plays_once_per_cycle_and_a_reset_never_repeats_the_last() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3] {
            let n = 4;
            let s = plain(game, n);
            let mut history = PermutationHistory::default();
            let mut random = SoundRandom(99);
            let chosen = draw(&s, &request(game), &mut history, &mut random, 40);
            // The first cycle plays each permutation once.
            let mut first: Vec<u16> = chosen[..4].to_vec();
            first.sort_unstable();
            assert_eq!(first, vec![0, 1, 2, 3], "{game:?}: {chosen:?}");
            // A reset reserves the previous one: no permutation plays twice in a row.
            assert!(chosen.windows(2).all(|w| w[0] != w[1]), "{game:?}: {chosen:?}");
        }
    }

    #[test]
    fn one_permutation_always_plays() {
        for game in [GameId::HaloCe, GameId::Halo3] {
            let s = plain(game, 1);
            let chosen = draw(&s, &request(game), &mut PermutationHistory::default(), &mut SoundRandom(7), 5);
            assert_eq!(chosen, vec![0; 5]);
        }
    }

    #[test]
    fn a_skipped_permutation_gives_way_and_all_skipped_still_ends() {
        let pair = |game| sound(game, vec![range(vec![permutation(0, 1.0, true), permutation(1, 0.0, true)], (0.0, 0.0))]);
        // Halo 3: permutation 0 skips (all but) always; once marked it waits
        // for the reset, and the Ares path forgets the previous index after
        // a reset, so permutation 1 keeps winning.
        let s = pair(GameId::Halo3);
        let chosen = draw(&s, &request(GameId::Halo3), &mut PermutationHistory::default(), &mut SoundRandom(5), 30);
        assert!(chosen.iter().filter(|&&p| p == 1).count() >= 28, "{chosen:?}");
        // Halo CE keeps the previous index reserved through its cyclic
        // search, so after permutation 1 the only open slot is the skipped
        // one, which the 16-failure cap returns.
        let s = pair(GameId::HaloCe);
        let mut history = PermutationHistory::default();
        let mut random = SoundRandom(5);
        for _ in 0..12 {
            let chosen = choose(&s, &request(GameId::HaloCe), &mut history, &mut random).unwrap_or_else(|e| panic!("{e:?}"));
            if chosen.permutation == 0 {
                assert!(chosen.note.contains("failure cap"), "{}", chosen.note);
            }
        }
        // Every permutation skips: the cap still returns one.
        for game in [GameId::HaloCe, GameId::Halo3] {
            let all = sound(game, vec![range(vec![permutation(0, 2.0, true), permutation(1, 2.0, true), permutation(2, 2.0, true)], (0.0, 0.0))]);
            let chosen = choose(&all, &request(game), &mut PermutationHistory::default(), &mut SoundRandom(5));
            assert!(chosen.as_ref().is_ok_and(|c| c.note.contains("failure cap")), "{game:?}: {chosen:?}");
        }
    }

    #[test]
    fn a_permutation_without_media_is_drawn_and_reported() {
        // classic.md §2 / audit classic #12: the draw covers every playable
        // permutation; a hit without a recording is MissingMedia with the
        // history advanced (the game fails it silently).
        let s = sound(GameId::Halo3, vec![range(vec![permutation(0, 0.0, false), permutation(1, 0.0, true), permutation(2, 0.0, false)], (0.0, 0.0))]);
        let mut history = PermutationHistory::default();
        let mut random = SoundRandom(3);
        let mut hits = Vec::new();
        for _ in 0..9 {
            match choose(&s, &request(GameId::Halo3), &mut history, &mut random) {
                Ok(c) => hits.push(Some(c.permutation)),
                Err(reason) => {
                    assert_eq!(reason, SilenceReason::MissingMedia);
                    let previous = history.previous.first().copied().flatten();
                    assert!(matches!(previous, Some(0) | Some(2)), "the history recorded the media-less choice: {previous:?}");
                    hits.push(None);
                }
            }
        }
        assert!(hits.contains(&Some(1)) && hits.contains(&None), "{hits:?}");
        assert!(hits.iter().flatten().all(|&p| p == 1));
    }

    #[test]
    fn reach_draws_the_pitch_before_the_permutation() {
        // reach-rows.md: the initial pitch draw consumes a step even with
        // equal bounds, before the slot draw.
        let s = plain(GameId::HaloReach, 5);
        let mut reach_random = SoundRandom(23);
        let reach = choose(&s, &request(GameId::HaloReach), &mut PermutationHistory::default(), &mut reach_random).unwrap_or_else(|e| panic!("{e:?}"));
        // The same draw with the pitch step consumed first by hand.
        let mut manual = SoundRandom(23);
        manual.next_state();
        let slot = manual.slot(5);
        assert_eq!(usize::from(reach.permutation), slot);
    }

    #[test]
    fn skip_inversion_tests_one_minus_a_high_skip() {
        let tables = SoundTables::empty(GameId::HaloReach);
        let test = |invert| SkipTest { modifier: 0.0, invert, tables: &tables };
        let permutations = vec![permutation(0, 0.9, true)];
        assert!((tested_skip(&permutations, 0, test(true)) - 0.1).abs() < 1e-6);
        assert!((tested_skip(&permutations, 0, test(false)) - 0.9).abs() < 1e-6);
        let low = vec![permutation(0, 0.2, true)];
        assert!((tested_skip(&low, 0, test(true)) - 0.2).abs() < 1e-6, "below 0.5 is kept");
    }

    /// `reach_tag_test` `0x1402644C0` reads the `spk!` table at each pick:
    /// one definition follows whatever the globals say now.
    #[test]
    fn a_named_skip_is_the_globals() {
        let mut s = plain(GameId::HaloReach, 2);
        s.pitch_ranges[0].permutations[0].skip = SkipFraction::Named(3);
        let mut tables = SoundTables::empty(GameId::HaloReach);
        let at = |tables: &SoundTables| tested_skip(&s.pitch_ranges[0].permutations, 0, SkipTest { modifier: 0.0, invert: false, tables });
        assert_eq!(at(&tables), 0.0, "no `spk!` tag: every named skip is 0");
        tables.reach_named_skips[3] = 0.75;
        assert_eq!(at(&tables), 0.75);
    }

    #[test]
    fn reach_in_order_skip_tests_and_resets() {
        // A skipped in-order candidate still marks and is returned (the
        // native collision), and the walk continues after it.
        let s = sound(GameId::HaloReach, vec![range(vec![permutation(0, 0.0, true), permutation(1, 2.0, true), permutation(2, 0.0, true)], (0.0, 0.0))]);
        let req = SelectionRequest { in_order: true, ..request(GameId::HaloReach) };
        let mut history = PermutationHistory { previous: vec![Some(0)], ..PermutationHistory::default() };
        let chosen = choose(&s, &req, &mut history, &mut SoundRandom(9)).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(chosen.permutation, 1);
        assert!(chosen.note.contains("skip rejections"), "{}", chosen.note);
    }

    #[test]
    fn the_sound_level_skip_scales_and_is_tested_once() {
        let mut s = plain(GameId::Halo3, 2);
        s.playback.skip_fraction_modifier = 0.5;
        assert_eq!(sound_skip_fraction(&s, None), 0.5);
        s.scale = crate::sound::sound_definitions::SoundScale { skip_fraction_modifier: (0.0, 2.0), present: true, ..Default::default() };
        assert!((sound_skip_fraction(&s, Some(0.5)) - 0.5).abs() < 1e-6, "0.5 × lerp(0, 2, 0.5)");
        assert_eq!(sound_skip_fraction(&s, Some(0.0)), 0.0);
        s.playback.skip_fraction_modifier = 1.0;
        s.scale.skip_fraction_modifier = (1.0, 1.0);
        assert!(sound_skipped(&s, Some(1.0), &mut SoundRandom(5)), "a skip of one always skips");
        s.playback.skip_fraction_modifier = 0.0;
        let mut random = SoundRandom(5);
        assert!(!sound_skipped(&s, Some(1.0), &mut random));
        assert_eq!(random, SoundRandom(5), "nothing drawn at zero");
    }

    #[test]
    fn halo2_impulse_draws_gain_then_pitch_then_the_permutation() {
        // g1:269: gain (one-sided), pitch (always), then the slot draw.
        let mut s = plain(GameId::Halo2, 5);
        s.playback.gain_base_db = -3.0;
        s.playback.gain_variance_db = 2.0;
        s.playback.random_pitch_bounds = (-50.0, 50.0);
        let chosen = choose(&s, &request(GameId::Halo2), &mut PermutationHistory::default(), &mut SoundRandom(31)).unwrap_or_else(|e| panic!("{e:?}"));
        let mut manual = SoundRandom(31);
        let r_gain = manual.real();
        let pitch = manual.range(-50.0, 50.0);
        let slot = manual.slot(5);
        assert_eq!(usize::from(chosen.permutation), slot);
        assert!((chosen.gain_db - (-3.0 + r_gain * 2.0)).abs() < 1e-5, "one-sided: {}", chosen.gain_db);
        assert!((chosen.pitch_cents - pitch).abs() < 1e-3);
    }

    #[test]
    fn halo2_loop_start_spends_a_pinned_pitch_draw_and_wraps_draw_none() {
        let mut s = plain(GameId::Halo2, 5);
        s.playback.gain_variance_db = 6.0;
        s.playback.random_pitch_bounds = (-100.0, 100.0);
        let start = SelectionRequest { stage: DrawStage::LoopStart, ..request(GameId::Halo2) };
        let chosen = choose(&s, &start, &mut PermutationHistory::default(), &mut SoundRandom(8)).unwrap_or_else(|e| panic!("{e:?}"));
        let mut manual = SoundRandom(8);
        manual.next_state();
        assert_eq!(usize::from(chosen.permutation), manual.slot(5), "one pitch step, then the slot");
        assert_eq!(chosen.pitch_cents, -100.0, "pinned to the lower bound");
        assert_eq!(chosen.gain_db, 0.0, "no gain variance on a loop");
        let wrap = SelectionRequest { stage: DrawStage::LoopWrap, ..request(GameId::Halo2) };
        let chosen = choose(&s, &wrap, &mut PermutationHistory::default(), &mut SoundRandom(8)).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(usize::from(chosen.permutation), SoundRandom(8).slot(5), "the slot is the first draw");
    }

    #[test]
    fn halo2_draws_the_sound_skip_even_at_zero() {
        let s = plain(GameId::Halo2, 2);
        let mut random = SoundRandom(5);
        let _ = sound_skipped(&s, None, &mut random);
        assert_ne!(random, SoundRandom(5), "0x42E9F0 always draws");
    }

    #[test]
    fn a_forced_pitch_range_overrides_the_pitch_pick() {
        let s = sound(GameId::HaloReach, vec![range(vec![permutation(0, 0.0, true)], (0.0, 0.0)), range(vec![permutation(1, 0.0, true)], (100.0, 200.0))]);
        let forced = SelectionRequest { pitch_range: Some(1), ..request(GameId::HaloReach) };
        let chosen = choose(&s, &forced, &mut PermutationHistory::default(), &mut SoundRandom(4)).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(chosen.pitch_range, 1);
    }

    #[test]
    fn reach_promotion_control_5000_to_5120() {
        // research wave 9 g4:151: increment 100, threshold 250, cooldown
        // 100 ms, two rules.
        let rule = |pr| PromotionRule { pitch_range: Some(pr), maximum_playing_count: 3, suppression_time_s: 0.1, threshold_ms: 250, increment_ms: 100 };
        let rules = [rule(0), PromotionRule { maximum_playing_count: 0, ..rule(1) }];
        let mut state = PromotionState::default();
        assert_eq!(state.select(&rules, 5000), PromotionChoice::Promoted(0));
        assert_eq!((state.timers[0], state.timeout_ms), (100, 5100));
        assert_eq!(state.select(&rules, 5010), PromotionChoice::Suppressed(0));
        assert_eq!(state.timers[0], 190, "suppressed, but counted");
        assert_eq!(state.select(&rules, 5020), PromotionChoice::Promoted(1));
        assert_eq!((state.timers[0], state.timers[1], state.timeout_ms), (0, 100, 5120));
        assert!(matches!(state.select(&rules, 5119), PromotionChoice::Suppressed(_)));
        assert!(matches!(state.select(&rules, 5120), PromotionChoice::Promoted(_)));
    }

    #[test]
    fn a_pending_permutation_wins_once_in_halo1() {
        let s = plain(GameId::HaloCe, 6);
        let mut history = PermutationHistory { pending: Some((0, 4)), ..PermutationHistory::default() };
        let mut random = SoundRandom(11);
        let first = choose(&s, &request(GameId::HaloCe), &mut history, &mut random);
        assert_eq!(first.map(|c| c.permutation), Ok(4));
        assert_eq!(history.pending, None);
    }

    #[test]
    fn reach_in_order_walks_the_permutations() {
        let s = plain(GameId::HaloReach, 3);
        let req = SelectionRequest { in_order: true, ..request(GameId::HaloReach) };
        let chosen = draw(&s, &req, &mut PermutationHistory::default(), &mut SoundRandom(17), 7);
        assert!(chosen.windows(2).all(|w| (w[0] + 1) % 3 == w[1]), "{chosen:?}");
    }

    /// Every classic loop, whatever the title: the start draws one pitch,
    /// picks its range with it and then its permutation; a later
    /// permutation keeps that pitch and range and draws the permutation
    /// only. Neither draws the gain variance.
    #[test]
    fn a_loop_draws_its_pitch_once() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let five = || (0..5).map(|i| permutation(i, 0.0, true)).collect::<Vec<_>>();
            let mut s = sound(game, vec![range(five(), (-2400.0, 0.0)), range(five(), (0.0, 2400.0))]);
            s.playback.gain_variance_db = 6.0;
            s.playback.random_pitch_bounds = (-100.0, 100.0);
            let start = SelectionRequest { stage: DrawStage::LoopStart, pitch_cents: 1200.0, ..request(game) };
            // What this definition played before picks nothing.
            let mut history = PermutationHistory { previous_range: Some(0), ..PermutationHistory::default() };
            let mut random = SoundRandom(8);
            let chosen = choose(&s, &start, &mut history, &mut random).unwrap_or_else(|e| panic!("{game:?}: {e:?}"));
            let mut manual = SoundRandom(8);
            let real = manual.real();
            let drawn = match game {
                GameId::HaloCe => 1200.0 * ((-100.0f32 / 1200.0).exp2() + ((100.0f32 / 1200.0).exp2() - (-100.0f32 / 1200.0).exp2()) * real).log2(),
                GameId::HaloReach => -100.0 + 200.0 * real,
                GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => -100.0,
            };
            assert_eq!(usize::from(chosen.permutation), manual.slot(5), "{game:?}: one pitch step, then the slot");
            assert!((chosen.pitch_cents - (1200.0 + drawn)).abs() < 1e-2, "{game:?}: {}", chosen.pitch_cents);
            assert_eq!((chosen.pitch_range, chosen.gain_db), (1, 0.0), "{game:?}");

            let wrap = SelectionRequest { stage: DrawStage::LoopWrap, pitch_cents: drawn, pitch_range: Some(1), ..request(game) };
            let mut random = SoundRandom(8);
            let chosen = choose(&s, &wrap, &mut PermutationHistory::default(), &mut random).unwrap_or_else(|e| panic!("{game:?}: {e:?}"));
            assert_eq!(usize::from(chosen.permutation), SoundRandom(8).slot(5), "{game:?}: the slot is the first draw");
            assert_eq!((chosen.pitch_range, chosen.pitch_cents, chosen.gain_db), (1, drawn, 0.0), "{game:?}");
        }
    }

    #[test]
    fn gain_and_pitch_include_the_draws() {
        let mut s = plain(GameId::Halo3, 1);
        s.playback.gain_base_db = -6.0;
        s.playback.gain_variance_db = 2.0;
        s.playback.random_pitch_bounds = (-100.0, 100.0);
        if let Some(range) = s.pitch_ranges.get_mut(0) {
            range.natural_pitch = 50.0;
        }
        let chosen = choose(&s, &SelectionRequest { pitch_cents: 200.0, ..request(GameId::Halo3) }, &mut PermutationHistory::default(), &mut SoundRandom(42));
        let chosen = chosen.unwrap_or_else(|e| panic!("{e:?}"));
        assert!((-8.0..=-4.0).contains(&chosen.gain_db), "{}", chosen.gain_db);
        assert!((50.0..=250.0).contains(&chosen.pitch_cents), "{}", chosen.pitch_cents);
        assert!(!chosen.note.is_empty());
    }
}
