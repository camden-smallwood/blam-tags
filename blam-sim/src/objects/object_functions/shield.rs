//! An object's shield through a play of its shield effects: playing the
//! collapse or the recharge runs the shield the way the game's damage does, so
//! what reads the shield's state (`shield_vitality`, `shield_depleted`,
//! `current_shield_damage`: the shield shell, its sounds and effects) sees the
//! collapse and the recharge, and the recharge (and Reach's pre-recharge)
//! starts its own effect when the game would.
//!
//! The play is stepped with the object that has it ([`ShieldState::step`]): a
//! frame costs the ticks since the last one, not those since the collapse.
//!
//! **Halo 3 and ODST** (MCC `halo3_dllcache_play.dll`, PDB-named, Ares'
//! source), the model's `new damage info[0]/shield`:
//! - **The collapse** (`object_damage_shield`, `object_compute_damage_aftermath`):
//!   the shield at 0, `current_shield_damage` at least 1 (`applied_shield_damage
//!   = MAX(.., 1)` on a depletion), the stun at the model's `stun time` in
//!   ticks (`game_seconds_to_ticks_round`), the shield marked depleted.
//! - **Each tick** (`object_damage_update` 0x18080AD10, MCC's 60 a second):
//!   below the most (1 outside multiplayer, `k_default_maximum_shield_vitality`)
//!   the stun counts down; at 0 the shield gains `game_tick_length · runtime
//!   shield recharge velocity` (Ares `damage.cpp:986`), its first gain
//!   undepleting it and making the `shield recharging effect` when it is
//!   empty or the model does not say `shield recharge plays only when empty`.
//!   Then `object_damage_update_decay` (0x180814950): the shield damage loses
//!   `1 / (game_tick_rate · 2)` a tick (Ares `damage.cpp:3837`; the default
//!   decay time 2 s, delay 0), and is 0 while the shield is depleted.
//! - **`shield_depleted`** (`object_compute_function_value` 0x1807DB310): 1
//!   while the shield is at 0.
//! - **The recharge speed** is baked by the tool: `1 / recharge time`, the
//!   MCC H3 tool's own description of `recharge time` being "the length of
//!   time it would take for the shields to fully recharge after being
//!   completely depleted" over a shield whose most is 1.
//!
//! **Reach** (MCC `tool.exe`, PDB-named, the engine's damage code; the same
//! functions as `reach_tag_test.exe`), the model's live `damage info` (its
//! `new damage info` is an orphaned autogen the game does not run): the
//! shield is a damage section, the first with a `shield material name`
//! (`object_get_primary_shield_damage_section_index`).
//! - **The collapse**: the section at 0 and marked depleted, `current shield
//!   damage` `min(1, current + damage)` (`object_apply_damage_aftermath`: 1
//!   from a whole shield), the section's stun its `stun time` in ticks
//!   (`stun_damage_section` → `sub_1416E2580`). The collapse's effect is the
//!   section's instant response's `transition effect (generic)`.
//! - **Each tick** (`object_damage_update_recharging`): the decay first
//!   (`sub_1417AC1C0`: the depleted shield's damage held at 0), then the
//!   section (`sub_1417ADB00`, in assembly): it recharges only toward the
//!   highest of its `recharge fractions` at or above where it is, or while it
//!   is charging. While stunned the stun counts down, and on the tick it
//!   reaches the `pre recharge effect warn time` in ticks with the section
//!   empty the `pre recharge effect` is made. Unstunned, it gains `game_tick_length
//!   · runtime recharge velocity · recharge speed curve(vitality)`; the first
//!   gain undepletes it (`sub_1417AFF70`) and makes the `recharging effect`
//!   when it is empty or the section does not `play recharge effect only when
//!   empty`; full, it stops charging.
//! - **The recharge speed** (`sub_1417A1B10`, the postprocess): `1 / recharge
//!   time` where `recharge time` is over 0.0001, else 0.
//! - **The functions** (the object part's compute, `sub_1416BBC90`):
//!   `shield_vitality` the section's vitality (`sub_1416E2770`), clamped to 0..1;
//!   `active_shield_vitality` the last shielded section above 0 (here the
//!   same); `shield_depleted` 1 at 0; `current_shield_damage` the object's.
//!
//! **Halo 4** (MCC `sapien.exe`, unnamed: read by structure against Reach's)
//! runs the same damage section: its postprocess (0x141307CB0) sets the
//! section's `runtime recharge velocity` (+0xA8) to `1 / recharge time` over
//! 0.0001; its section update (0x1413148A0) has Reach's fractions, stun
//! countdown, pre-recharge on the warn tick with the section empty, curve,
//! recharging effect only from empty and charging flag; its function switch
//! (0x141208C40) reads `shield_vitality` from the primary shield section
//! (0x141280280) and `shield_depleted` as that section at 0, and
//! `current_shield_damage` from the object (+0x150), which the aftermath
//! (0x14130E270) sets to `min(1, current + damage)` and the decay
//! (0x141313880, from 0x141313530 with the depleted flag) holds at 0 while
//! the shield is depleted. **Halo 2 Anniversary** is this engine and reads the
//! same damage sections, not Halo 2's `new damage info`.
//!
//! **Halo 2** (MCC `halo2_tag_test.exe`, unnamed): Halo 3's run, from the
//! same fields of `new damage info[0]` (beside the body's): the shield
//! update (0x898AB0) counts the stun (set from `stun time` in ticks,
//! 0x898670) down, then gains `velocity · tick length` to 1, the first gain
//! clearing the depleted flag and making the `shield recharging effect`
//! whenever charging starts; the decay (0x899370, default 2 s, no delay)
//! holds the depleted shield's damage at 0; the aftermath sets it to
//! `min(1, current + damage)`. `recharge time` is "the length of time it
//! would take for the shields to fully recharge" (its field's own words).
//!
//! A play of the recharge effect starts the shield empty with its stun run
//! out: the recharge begins at once, and the effect is the one just played.
//!
//! Not modelled: difficulty's enemy recharge scale and multiplayer traits (a
//! preview has neither: 1), the overcharge. Reach recharges a unit's sections
//! only with a player or an actor (or the model's flag 0x8000): the preview's
//! object is taken as the player's.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{TagFieldData, TagFunction, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::game::game_rules::{GameRules, HALO1_TICK_RATE, MCC_TICK_RATE};
use crate::math::function_definitions::tag_function_at;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_functions::read::FunctionInputs;
use crate::tag_files::tag_fields::nth_field;

/// How a game runs its shields.
#[derive(Debug, Clone, Copy)]
pub struct ShieldRules {
    /// Each use is the tick rate's: the stun is `game_seconds_to_ticks_round`
    /// (Ares `damage.cpp:4205`), the recharge `game_tick_length · velocity`,
    /// the decay `1 / (game_tick_rate · time)`.
    pub tick_rate: f32,
    /// `k_current_damage_decay_time_default` (MCC H3 0x180F0E784), seconds.
    pub damage_decay_time: f32,
    /// The most a play is run for, seconds: past it the shield is long whole.
    pub most_play_seconds: f32,
    /// Its shield is one of the `damage sections` of the model's `damage info`,
    /// not of the `new damage info`.
    pub reads_sections: bool,
}

impl ShieldRules {
    /// Halo CE's shield is in its collision model; no play runs it.
    pub const HALO1: Self = Self { tick_rate: HALO1_TICK_RATE, ..Self::HALO2 };
    pub const HALO2: Self =
        Self { tick_rate: MCC_TICK_RATE, damage_decay_time: 2.0, most_play_seconds: 600.0, reads_sections: false };
    pub const HALO3: Self = Self::HALO2;
    pub const ODST: Self = Self::HALO3;
    pub const REACH: Self = Self { reads_sections: true, ..Self::HALO3 };
    pub const HALO4: Self = Self::REACH;
    pub const H2A: Self = Self::HALO4;
    pub const PLAIN: Self = Self::HALO4;

    fn ticks_of(&self, seconds: f32) -> u32 {
        (seconds * self.tick_rate).round().max(0.0) as u32
    }
}

/// How a shield recharges.
#[derive(Debug, Clone)]
pub enum ShieldModel {
    /// Halo 2's, Halo 3's and ODST's.
    Halo3,
    /// A damage section, from Reach on.
    Reach {
        /// `pre recharge effect warn time`, seconds.
        warn: f32,
        /// `recharge speed curve`, over the section's vitality.
        curve: Option<Arc<TagFunction>>,
        /// `recharge fractions`.
        fractions: Vec<f32>,
    },
}

/// The same curve, not one that works out the same.
impl PartialEq for ShieldModel {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Halo3, Self::Halo3) => true,
            (Self::Reach { warn, curve, fractions }, Self::Reach { warn: other_warn, curve: other_curve, fractions: other_fractions }) => {
                let same_curve = match (curve, other_curve) {
                    (Some(curve), Some(other)) => Arc::ptr_eq(curve, other),
                    (None, None) => true,
                    (Some(_), None) | (None, Some(_)) => false,
                };
                warn == other_warn && same_curve && fractions == other_fractions
            }
            (Self::Halo3, Self::Reach { .. }) | (Self::Reach { .. }, Self::Halo3) => false,
        }
    }
}

/// One of the effects a shield makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShieldEvent {
    /// The shield collapses.
    Depleted,
    /// It begins to recharge.
    Recharging,
    /// From Reach on: a moment before it begins to.
    Precharge,
}

/// What an object's model says of its shield.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectShieldRules {
    pub model: ShieldModel,
    /// The stun, seconds.
    pub stun: f32,
    /// Seconds to recharge from empty.
    pub recharge: f32,
    /// The recharge effect plays only from empty.
    pub only_when_empty: bool,
    /// The effect of each [`ShieldEvent`], in its order.
    pub effects: [Option<TagReference>; 3],
    /// The tags those effects are made from, which name the effect among the
    /// object's others: one that two fields name is listed there once.
    pub impacts: [Option<TagReference>; 3],
}

fn effect(holder: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    let reference = holder.reference(field)?;
    Some(TagReference { group: Some(reference.group), path: reference.name.to_owned() })
}

impl ObjectShieldRules {
    /// Of `model`, the root of an object's `.model`; none where it has no
    /// shield. Halo CE has no such tag.
    pub fn read(model: &TagStruct<'_>, game: GameId) -> Option<Self> {
        if game == GameId::HaloCe {
            return None;
        }
        if GameRules::of(Some(game)).shields.reads_sections {
            return Self::of_section(model);
        }
        let info = *model.elements("new damage info").first()?;
        if game == GameId::Halo2 { Self::of_halo2(&info) } else { Self::of_halo3(&info) }
    }

    fn new(model: ShieldModel, times: [f32; 2], only_when_empty: bool, effects: [Option<TagReference>; 3]) -> Self {
        let [stun, recharge] = times;
        Self { model, stun, recharge, only_when_empty, impacts: effects.clone(), effects }
    }

    /// Halo 3's and ODST's `new damage info[0]/shield`.
    fn of_halo3(info: &TagStruct<'_>) -> Option<Self> {
        let shield = info.descend("shield").filter(|shield| shield.real("maximum shield vitality") > 0.0)?;
        let effects = [effect(&shield, "shield depleted effect"), effect(&shield, "shield recharging effect"), None];
        let only_when_empty = info.has_flag("flags", "shield recharge plays only when empty");
        Some(Self::new(ShieldModel::Halo3, [shield.real("stun time"), shield.real("recharge time")], only_when_empty, effects))
    }

    /// Halo 2's `new damage info[0]`: its shield fields sit beside the body's
    /// in one struct, so the shield's `stun time` and `recharge time` are the
    /// second of each name (after `maximum shield vitality`). It makes the
    /// recharging effect whenever its shield starts to charge.
    fn of_halo2(info: &TagStruct<'_>) -> Option<Self> {
        if info.real("maximum shield vitality") <= 0.0 {
            return None;
        }
        let second = |name: &str| match nth_field(*info, name, 1).and_then(|field| field.value()) {
            Some(TagFieldData::Real(value)) => value,
            _ => 0.0,
        };
        let effects = [effect(info, "shield depleted effect"), effect(info, "shield recharging effect"), None];
        Some(Self::new(ShieldModel::Halo3, [second("stun time"), second("recharge time")], false, effects))
    }

    /// The primary shield section of a `damage info`: the first with a
    /// `shield material name`.
    fn of_section(model: &TagStruct<'_>) -> Option<Self> {
        let info = model.descend("damage info").filter(|info| info.real("maximum vitality") > 0.0)?;
        let sections = info.elements("damage sections");
        let section = sections.iter().find(|section| !section.string_id("shield material name").is_empty())?;
        let curve = section.elements("recharge speed curve").first().and_then(|first| tag_function_at(first, "Mapping")).map(Arc::new);
        let fractions = section.elements("recharge fractions").iter().map(|fraction| fraction.real("vitality percentage")).collect();
        let responses = section.elements("instant responses");
        let depleted = responses.iter().find_map(|response| effect(response, "transition effect (generic)"));
        let effects = [depleted, effect(section, "recharging effect"), effect(section, "pre recharge effect")];
        let model = ShieldModel::Reach { warn: section.real("pre recharge effect warn time"), curve, fractions };
        let only_when_empty = section.has_flag("flags", "play recharge effect only when empty");
        Some(Self::new(model, [section.real("stun time"), section.real("recharge time")], only_when_empty, effects))
    }

    /// The effect of `event`.
    pub fn effect(&self, event: ShieldEvent) -> Option<&TagReference> {
        self.effects[event as usize].as_ref()
    }
}

/// A play of a shield effect: which, and when on the world's clock. Of
/// [`ShieldEvent::Precharge`], which runs nothing, the shield stays whole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShieldPlay {
    pub kind: ShieldEvent,
    pub at: f64,
}

/// A shield as far as its play has run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShieldState {
    pub play: ShieldPlay,
    pub vitality: f32,
    /// `current_shield_damage`.
    pub damage: f32,
    /// When the recharge made its effect, once it has.
    pub recharge_began: Option<f64>,
    /// From Reach on: when the pre-recharge effect was made, once it has.
    pub precharge_began: Option<f64>,
    /// Ticks run.
    ticks: u32,
    /// Ticks left of the stun.
    stun: u32,
    depleted: bool,
    charging: bool,
    /// The last tick left all as it was, so the next ones do.
    still: bool,
}

impl ShieldState {
    /// `play` as it begins on an object of `rules`.
    pub fn new(play: ShieldPlay, rules: &ObjectShieldRules, game: &ShieldRules) -> Self {
        let (vitality, damage, stun) = match play.kind {
            ShieldEvent::Depleted => (0.0, 1.0, game.ticks_of(rules.stun)),
            ShieldEvent::Recharging => (0.0, 0.0, 0),
            ShieldEvent::Precharge => (1.0, 0.0, 0),
        };
        Self {
            play,
            vitality,
            damage,
            recharge_began: None,
            precharge_began: None,
            ticks: 0,
            stun,
            depleted: vitality == 0.0,
            charging: false,
            still: false,
        }
    }

    /// Run it on to `time`, ticked as the game ticks it. A clock set back
    /// begins it again.
    pub fn step(&mut self, time: f64, rules: &ObjectShieldRules, game: &ShieldRules) {
        let rate = f64::from(game.tick_rate);
        // A time made from a count of ticks can come back a hair short of it.
        let ticks = ((time - self.play.at) * rate + 1e-6).max(0.0) as u32;
        if ticks < self.ticks {
            *self = Self::new(self.play, rules, game);
        }
        for tick in self.ticks..ticks.min((game.most_play_seconds * game.tick_rate) as u32) {
            if self.still {
                break;
            }
            let before = *self;
            self.tick(self.play.at + f64::from(tick + 1) / rate, rules, game);
            self.still = *self == before;
        }
        self.ticks = ticks;
    }

    /// The next tick, whose time is `now`.
    fn tick(&mut self, now: f64, rules: &ObjectShieldRules, game: &ShieldRules) {
        let velocity = if rules.recharge > 0.0001 { 1.0 / rules.recharge } else { 0.0 };
        match &rules.model {
            ShieldModel::Halo3 => {
                if self.charging || self.vitality < 1.0 {
                    if self.stun == 0 {
                        self.charge(velocity / game.tick_rate, now, rules);
                    } else {
                        self.stun -= 1;
                        self.charging = false;
                    }
                }
                if self.damage > 0.0 {
                    self.damage = (self.damage - 1.0 / (game.tick_rate * game.damage_decay_time)).max(0.0);
                }
                if self.depleted {
                    self.damage = 0.0;
                }
            }
            ShieldModel::Reach { warn, curve, fractions } => {
                if self.depleted {
                    self.damage = 0.0;
                }
                let target = fractions.iter().copied().rfind(|fraction| *fraction >= self.vitality).unwrap_or(0.0);
                if !self.charging && target <= self.vitality {
                    return;
                }
                if self.stun != 0 {
                    self.stun -= 1;
                    if self.vitality == 0.0 && self.stun == game.ticks_of(*warn) && self.precharge_began.is_none() {
                        self.precharge_began = Some(now);
                    }
                    self.charging = false;
                    return;
                }
                let scale = curve.as_ref().map_or(1.0, |curve| curve.evaluate(self.vitality, 0.0));
                self.charge(velocity * scale / game.tick_rate, now, rules);
            }
        }
    }

    /// Gain `amount` toward 1.
    fn charge(&mut self, amount: f32, now: f64, rules: &ObjectShieldRules) {
        if amount > 0.0 {
            self.depleted = false;
            if !self.charging && (self.vitality == 0.0 || !rules.only_when_empty) && self.recharge_began.is_none() {
                self.recharge_began = Some(now);
            }
        }
        let next = self.vitality + amount;
        (self.vitality, self.charging) = if next >= 1.0 {
            (1.0, false)
        } else {
            (next.max(0.0), amount > 0.0)
        };
    }

    /// Whether another [`Self::step`] can change it. A shield with nothing to
    /// recharge toward stays empty, and stands still so.
    pub fn moves(&self) -> bool {
        !self.still
    }

    /// Whether the shield is as it was before the play, which is then over.
    pub fn is_over(&self) -> bool {
        self.still && self.vitality == 1.0 && self.damage == 0.0
    }

    /// Write what the object's functions read of the shield over `inputs`.
    pub fn write(&self, inputs: &mut FunctionInputs, game: &ShieldRules) {
        inputs.set(FunctionName::SHIELD_VITALITY, Some(self.vitality));
        inputs.set(FunctionName::SHIELD_DEPLETED, Some(f32::from(u8::from(self.vitality == 0.0))));
        inputs.set(FunctionName::CURRENT_SHIELD_DAMAGE, Some(self.damage));
        if game.reads_sections {
            inputs.set(FunctionName::ACTIVE_SHIELD_VITALITY, Some(self.vitality));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALO3: &ShieldRules = &ShieldRules::HALO3;
    const REACH: &ShieldRules = &ShieldRules::REACH;

    /// The H3 chief's (`masterchief.model`: stun 5 s, recharge 2 s).
    fn chief() -> ObjectShieldRules {
        ObjectShieldRules::new(ShieldModel::Halo3, [5.0, 2.0], false, [None, None, None])
    }

    /// Reach's spartan's shield section (`spartans.model` `damage info`
    /// section 2: stun 6 s, recharge 3 s, fractions [1], warn 0.065 s).
    fn spartan(fractions: Vec<f32>) -> ObjectShieldRules {
        ObjectShieldRules::new(ShieldModel::Reach { warn: 0.065, curve: None, fractions }, [6.0, 3.0], true, [None, None, None])
    }

    fn after(kind: ShieldEvent, seconds: f64, rules: &ObjectShieldRules, game: &ShieldRules) -> ShieldState {
        let mut state = ShieldState::new(ShieldPlay { kind, at: 10.0 }, rules, game);
        state.step(10.0 + seconds, rules, game);
        state
    }

    fn depleted(state: &ShieldState, game: &ShieldRules) -> Option<f32> {
        let mut inputs = FunctionInputs::default();
        state.write(&mut inputs, game);
        inputs.get(FunctionName::SHIELD_DEPLETED)
    }

    /// A collapse: the shield empty and depleted through the stun (300 ticks
    /// at 60 a second), the damage 1 at the hit and 0 from the first tick (a
    /// depleted shield's damage is cleared each decay); the recharge then
    /// begins on tick 301, making the recharging effect, and fills in 2 s.
    #[test]
    fn a_collapse_stuns_then_recharges_as_the_game_ticks() {
        let at = |seconds: f64| after(ShieldEvent::Depleted, seconds, &chief(), HALO3);
        let shown = |state: &ShieldState| (state.vitality, state.damage, depleted(state, HALO3), state.recharge_began);
        assert_eq!(shown(&at(0.0)), (0.0, 1.0, Some(1.0), None));
        assert_eq!(shown(&at(4.9)), (0.0, 0.0, Some(1.0), None), "stunned");
        let began = at(5.5);
        let start = began.recharge_began.expect("the recharge began");
        assert!((start - (10.0 + 301.0 / 60.0)).abs() < 1e-6, "on tick 301: {start}");
        assert!(began.vitality > 0.0 && depleted(&began, HALO3) == Some(0.0));
        assert_eq!(at(7.2).vitality, 1.0, "full in the recharge time");
        let half = at(301.0 / 60.0 + 1.0).vitality;
        assert!((half - 0.5).abs() < 0.02, "half in half the time: {half}");
    }

    /// Stepped frame by frame it comes to what one long step does, a clock
    /// set back begins it again, and once the shield is whole nothing is left
    /// to step.
    #[test]
    fn steps_of_any_length_come_to_the_same() {
        for (rules, game) in [(chief(), HALO3), (spartan(vec![1.0]), REACH)] {
            let play = ShieldPlay { kind: ShieldEvent::Depleted, at: 10.0 };
            let mut stepped = ShieldState::new(play, &rules, game);
            for frame in 0..=620u32 {
                stepped.step(10.0 + f64::from(frame) / 100.0, &rules, game);
            }
            assert_eq!(stepped, after(ShieldEvent::Depleted, 6.2, &rules, game));
            assert!(stepped.moves() && !stepped.is_over());
            stepped.step(11.0, &rules, game);
            assert_eq!(stepped, after(ShieldEvent::Depleted, 1.0, &rules, game));
            stepped.step(25.0, &rules, game);
            assert!(!stepped.moves() && stepped.is_over());
        }
    }

    #[test]
    fn a_played_recharge_begins_at_once() {
        let state = after(ShieldEvent::Recharging, 0.5, &chief(), HALO3);
        assert!(state.vitality > 0.2 && state.recharge_began.is_some_and(|began| began < 10.1));
        let precharge = after(ShieldEvent::Precharge, 0.5, &spartan(vec![1.0]), REACH);
        assert_eq!((precharge.vitality, precharge.is_over()), (1.0, true));
    }

    /// The flag holds the effect back for a shield that is not empty; a
    /// collapse always recharges from empty.
    #[test]
    fn only_when_empty_holds_the_effect_for_an_empty_shield() {
        let flagged = ObjectShieldRules { only_when_empty: true, ..chief() };
        for rules in [flagged, chief()] {
            assert!(after(ShieldEvent::Depleted, 6.0, &rules, HALO3).recharge_began.is_some());
        }
    }

    /// Reach's section: the stun (360 ticks at 60 a second) counts down with
    /// the section empty, the pre-recharge effect made on the tick the stun
    /// reaches the warn time's 4 ticks (tick 356), the recharge on tick 361 at
    /// 1/3 a second, making the recharging effect, full 3 s later. A section
    /// whose fractions all sit below it does not start recharging.
    #[test]
    fn a_reach_shield_section_stuns_warns_and_recharges() {
        let at = |seconds: f64| after(ShieldEvent::Depleted, seconds, &spartan(vec![1.0]), REACH);
        assert_eq!((at(0.0).vitality, at(0.0).damage), (0.0, 1.0));
        let stunned = at(5.0);
        assert_eq!((stunned.vitality, stunned.damage, stunned.precharge_began, stunned.recharge_began), (0.0, 0.0, None, None));
        let warned = at(6.0);
        let warn = warned.precharge_began.expect("the pre-recharge effect") - 10.0;
        assert!((warn - 356.0 / 60.0).abs() < 1e-6, "on tick 356: {warn}");
        assert_eq!(warned.recharge_began, None, "not yet recharging");
        let start = at(6.2).recharge_began.expect("the recharge") - 10.0;
        assert!((start - 361.0 / 60.0).abs() < 1e-6, "on tick 361: {start}");
        assert_eq!(at(361.0 / 60.0 + 3.05).vitality, 1.0, "full in 3 s");
        let half = at(7.5).vitality;
        assert!((half - 0.5).abs() < 0.02, "half in 1.5 s: {half}");
        let low = after(ShieldEvent::Depleted, 8.0, &spartan(Vec::new()), REACH);
        assert_eq!((low.vitality, low.moves(), low.is_over()), (0.0, false, false), "no fraction to recharge toward");
        let mut inputs = FunctionInputs::default();
        stunned.write(&mut inputs, REACH);
        assert_eq!(inputs.get(FunctionName::ACTIVE_SHIELD_VITALITY), Some(0.0));
    }

    /// With `BLAM_TEST_H2EK`: Halo 2's chief reads his shield from `new damage
    /// info[0]`, its own `stun time` (5 s) and `recharge time` (2 s), the
    /// second of each name beside the body's; the collapse empties and
    /// depletes it, the stun holds it, then it recharges and makes the
    /// recharging effect.
    #[test]
    fn halo2_shield_collapse_runs_the_shield() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let path = r"objects\characters\masterchief\masterchief";
        let chief = tags.runtime::<crate::objects::object_definitions::ObjectDefinition>((b"bipd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let rules = chief.shield.clone().expect("the chief's model has a shield");
        assert_eq!((rules.stun, rules.recharge, rules.only_when_empty), (5.0, 2.0, false), "the shield's, not the body's");
        assert!(rules.effect(ShieldEvent::Depleted).is_some() && rules.effect(ShieldEvent::Recharging).is_some());
        let game = &ShieldRules::HALO2;
        let shown = |seconds: f64| {
            let state = after(ShieldEvent::Depleted, seconds, &rules, game);
            (state.vitality, depleted(&state, game), state.recharge_began.is_some())
        };
        assert_eq!(shown(0.0), (0.0, Some(1.0), false), "the hit");
        assert_eq!(shown(4.5), (0.0, Some(1.0), false), "stunned");
        let (vitality, empty, began) = shown(5.5);
        assert!(vitality > 0.0 && empty == Some(0.0) && began, "recharging with its effect");
    }
}
