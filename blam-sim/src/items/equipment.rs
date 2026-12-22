//! Loose gen3 equipment on the level clock.
//!
//! The editor creates the object while paused; only game ticks advance its
//! functions and its proximity mine's timeout. What starts that timeout:
//!
//! - Halo 3 and ODST: creation, for a mine with no `charges` (H3 Sapien
//!   0x1409D4DF0, ODST Sapien 0x140A78B10). Nothing ends it early.
//! - Reach: creation activates only equipment with a `tree of life` (Sapien
//!   0x141147540 → 0x14112A1D0 → 0x14112A6F0); a mine's own constructor is
//!   empty, so a mine alone never starts.
//! - Halo 4 and H2A: creation activates a mine or a `tree of life`. H4
//!   tag_test: 0x140F1EE20 → 0x140F306D0 → 0x140F17450 → 0x140F17970 →
//!   0x140F17D40. H2AMP Sapien: 0x1412534B0 → 0x1412BE4F0 → 0x14124BAB0 →
//!   0x14124C3A0.
//!
//! The level preview supplies no inventory owner, moving phantom contacts,
//! gameplay damage, or scripted vitality overrides. From Reach on this
//! models the loose single-ability mine/Tree of Life lifetime, including
//! operator admission, energy and duration. Other operators, movement-driven
//! energy and removal on deactivation need their own simulation. A depleted
//! object stays in the level with its depleted functions: the editor still
//! shows what is placed there, where a damage response may delete it in
//! game. Cached constant-velocity functions driven by the stable vitality
//! channels are reproduced here; other interpolation modes and time-varying
//! cache targets keep the ordinary function evaluation.

use std::sync::Arc;

use blam_tags::{TagFile, TagStruct, game::GameFamily, tag_function::FunctionType};

use crate::game::game_rules::MCC_TICK_RATE;
use crate::objects::object_functions::{Clock, FunctionValues, ObjectFunctions, halo3::DamageExports, read::Evaluation};
use crate::tag_files::tag_fields::{elements, has_flag, object_block};

const TICK_LENGTH: f32 = 1.0 / MCC_TICK_RATE;
const VITALITY_NAMES: [&str; 5] = ["alive", "body_vitality", "shield_vitality", "active_shield_vitality", "shield_depleted"];
/// The exports loose equipment counts as the level plays.
pub(crate) const COUNTED_NAMES: [&str; 5] = ["age", "death", "on", "energy", "energy_burned"];

/// The `self destruct time` of `object`'s proximity mine: a block of the
/// equipment itself up to Reach, of its first mine ability from Halo 4 on.
pub(crate) fn mine_timeout(object: &TagFile) -> Option<f32> {
    let root = object.root();
    let abilities = if root.field("abilities").is_some() { elements(root, "abilities") } else { vec![root] };
    let mine = abilities.into_iter().find_map(|ability| elements(ability, "proximity mine").into_iter().next())?;
    Some(mine.read_real("self destruct time").unwrap_or(0.0))
}

/// What a mine last used `used_for` seconds ago exports as `death`: how far
/// it is into its last five seconds (Ares `items/equipment.cpp:486`, Reach
/// Sapien 0x141146A40, H4 Sapien 0x1412BF760, H2A Sapien 0x1412BE530).
pub(crate) fn mine_death(timeout: f32, used_for: f32) -> f32 {
    (1.0 - (timeout - used_for).max(0.0) / 5.0).clamp(0.0, 1.0)
}

/// A placed proximity mine's `death` clock.
#[derive(Debug, Clone, Copy)]
struct MineClock {
    timeout: f32,
    used_at_creation: bool,
}

impl MineClock {
    fn death(self, updates: u32) -> f32 {
        // A mine never used holds a last use time of NONE, which is -1.
        let ticks = updates as f32 + if self.used_at_creation { 0.0 } else { 1.0 };
        mine_death(self.timeout, ticks * TICK_LENGTH)
    }
}

#[derive(Debug, Clone)]
pub struct PlacedEquipment {
    damage: DamageExports,
    mine: Option<MineClock>,
    depletion_update: Option<u32>,
    travel: Vec<(String, Option<[f32; 2]>)>,
    /// From Reach on: the ability whose energy it exports.
    ability: Option<LooseAbility>,
}

impl PlacedEquipment {
    /// `object` of `game` as a loose placement, or none for a tag that is no
    /// equipment or whose abilities are not modeled here.
    pub(crate) fn read(game: GameFamily, object: &TagFile, model: Option<&TagFile>) -> Option<Self> {
        if object.header.group_tag != u32::from_be_bytes(*b"eqip") {
            return None;
        }
        let timeout = mine_timeout(object);
        let (used_at_creation, ability) = match game {
            GameFamily::Halo3 => {
                timeout?;
                (object.root().read_int_any("charges") == Some(0), None)
            }
            GameFamily::Reach | GameFamily::Halo4 => {
                let ability = LooseAbility::read(game, object)?;
                (ability.starts(), Some(ability))
            }
            GameFamily::Halo1 | GameFamily::Halo2 => return None,
        };
        let damage = DamageExports::read(game, model);
        let depletion_update = timeout
            .filter(|_| used_at_creation && !damage.cannot_die)
            .and_then(expiry_tick)
            // Duration and energy may deactivate it before the mine's own
            // update runs on that tick (H4 tag_test 0x140F17E10, H4 360
            // 0x84B46720, Reach Sapien 0x14112D360).
            .filter(|&tick| ability.as_ref().is_none_or(|ability| ability.charge_after(tick + 1).active))
            .map(|tick| tick + 1);
        let mine = timeout.map(|timeout| MineClock { timeout, used_at_creation });
        let travel = object_block(object, "functions")
            .map(|block| elements(block, "functions"))
            .unwrap_or_default()
            .into_iter()
            .filter_map(|entry| {
                crate::math::function_definitions::tag_function_at(&entry, "default function")?;
                Some((entry.read_string_id("export name").unwrap_or_default(), linear_travel(entry)))
            })
            .collect();
        Some(Self { damage, mine, depletion_update, travel, ability })
    }
}

fn linear_travel(entry: TagStruct<'_>) -> Option<[f32; 2]> {
    let rows = elements(entry, "interpolation");
    let travel = |row: TagStruct<'_>| {
        (row.read_enum_option("interpolation mode").as_deref() == Some("constant velocity"))
            .then(|| row.read_real("linear travel time"))
            .flatten()
            .filter(|travel| travel.is_finite() && *travel >= 0.0)
    };
    match rows.as_slice() {
        [rise, fall] => Some([travel(*rise)?, travel(*fall)?]),
        [first, ..] => Some([travel(*first)?; 2]),
        [] => None,
    }
}

/// The one mine or Tree of Life ability of loose equipment, from Reach on,
/// and the energy the equipment holds.
#[derive(Debug, Clone, Copy)]
struct LooseAbility {
    game: GameFamily,
    /// Whether an ability's constructor asks to activate it.
    activates_itself: bool,
    charges: i128,
    energy: f32,
    minimum_energy: f32,
    activation_cost: f32,
    deactivation_cost: f32,
    /// `Deactivating during warmup will apply deactivation energy penalty`.
    warmup_end_costs: bool,
    energy_rate: f32,
    idle_energy_rate: f32,
    recovery: f32,
    duration: f32,
    warmup: f32,
    needs_owner_animation: bool,
}

/// Loose equipment's energy after some updates.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Charge {
    active: bool,
    energy: f32,
    /// Updates the energy still waits after a deactivation before it moves.
    recovery: u32,
}

/// What loose equipment exports of its energy, from Reach on:
/// `equipment_compute_function_value` (Reach Sapien 0x14112B2A0, H4 Sapien
/// 0x141273670, H2A Sapien 0x1412529D0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquipmentCharge {
    /// `on`: 1 while it is active.
    pub on: f32,
    /// `energy`: what it has left.
    pub energy: f32,
    /// `energy_burned`: Reach's seconds active past the warmup times its
    /// `active energy rate`. Halo 4's and H2A's case runs on into the next
    /// (H4 Sapien 0x14127383E, H2A 0x141252B9E) and answers with
    /// `jetpack_height`, which loose equipment has none of.
    pub burned: f32,
}

impl EquipmentCharge {
    /// `object` of `game` once it has lain `seconds` where it was placed,
    /// or none before Reach, whose exporter has no such names.
    pub(crate) fn of_loose(game: GameFamily, object: &TagFile, seconds: f32) -> Option<Self> {
        if !matches!(game, GameFamily::Reach | GameFamily::Halo4) {
            return None;
        }
        let ability = LooseAbility::read(game, object).unwrap_or_else(|| LooseAbility::never_used(game, object));
        Some(ability.exports_after(completed_updates(seconds)))
    }

    /// Its exports by name.
    fn named(self) -> [(&'static str, f32); 3] {
        [("on", self.on), ("energy", self.energy), ("energy_burned", self.burned)]
    }
}

fn round_ticks(seconds: f32) -> u32 {
    (seconds * MCC_TICK_RATE + 0.5) as u32
}

impl LooseAbility {
    /// Equipment whose abilities are not modeled here: creation activates
    /// none of them, so only the energy it holds moves.
    fn never_used(game: GameFamily, object: &TagFile) -> Self {
        let root = object.root();
        let real = |name| root.read_real(name).unwrap_or(0.0);
        Self {
            game,
            activates_itself: false,
            charges: 0,
            // Reach equipment is created full (Sapien 0x14112C480), Halo
            // 4's at its `initial energy` (Sapien 0x141274150).
            energy: if game == GameFamily::Reach { 1.0 } else { real("initial energy") },
            minimum_energy: 0.0,
            activation_cost: 0.0,
            deactivation_cost: 0.0,
            warmup_end_costs: false,
            energy_rate: 0.0,
            idle_energy_rate: real("inactive energy rate"),
            recovery: real("energy recovery time"),
            duration: 0.0,
            warmup: 0.0,
            needs_owner_animation: false,
        }
    }

    fn read(game: GameFamily, object: &TagFile) -> Option<Self> {
        let root = object.root();
        let in_reach = game == GameFamily::Reach;
        // Reach keeps its one ability's fields in the equipment itself.
        let abilities = if in_reach { vec![root] } else { elements(root, "abilities") };
        let &[ability] = abilities.as_slice() else { return None };
        let mines = elements(ability, "proximity mine").len();
        let trees = elements(ability, "tree of life").len();
        if !matches!((mines, trees), (1, 0 | 1) | (0, 1)) {
            return None;
        }
        // The camera isn't an ability; every other block here is one.
        if ability.fields().any(|field| {
            !matches!(field.clean_name().as_ref(), "proximity mine" | "tree of life" | "override camera")
                && field.as_block().is_some_and(|block| !block.is_empty())
        }) || (!in_reach && has_flag(root, "flags", "is removed from world on deactivation"))
        {
            return None;
        }
        let real = |name| ability.read_real(name).unwrap_or(0.0);
        if real("movement speed domain") > 0.0001 {
            return None;
        }
        Some(Self {
            activates_itself: !in_reach || trees == 1,
            charges: ability.read_int_any("charges").unwrap_or(0),
            minimum_energy: real("minimum activation energy"),
            activation_cost: real("activation energy cost"),
            deactivation_cost: real("deactivation energy cost"),
            warmup_end_costs: !in_reach && has_flag(ability, "secondary flags", "Deactivating during warmup will apply deactivation energy penalty"),
            energy_rate: real("active energy rate"),
            duration: real("duration"),
            warmup: real("warmup time"),
            needs_owner_animation: ability.read_string_id("activation animation").is_some_and(|name| !name.is_empty()),
            ..Self::never_used(game, object)
        })
    }

    /// Whether creation activates it. H4 tag_test 0x140F18410, Reach Sapien
    /// 0x14112B0E0 and 0x14112AAB0: the signed cost is added, and a positive
    /// (grant) cost also permits activation below minimum energy. NONE owner
    /// passes the owner restrictions, but a named animation needs one.
    fn starts(&self) -> bool {
        self.activates_itself && self.charges != 0 && !self.needs_owner_animation
            && (self.energy >= self.minimum_energy || self.activation_cost > 0.0)
    }

    /// The tick an activation at creation runs out on, or none for one that
    /// lasts until something ends it.
    fn last_tick(&self) -> Option<u32> {
        if self.duration < 0.0 {
            None
        } else if self.duration <= 0.001 {
            Some(0)
        } else {
            Some(round_ticks(self.duration).max(1))
        }
    }

    /// What `updates` game updates after its creation leave.
    fn charge_after(&self, updates: u32) -> Charge {
        let active = self.starts();
        let energy = if active { (self.energy + self.activation_cost).clamp(0.0, 1.0) } else { self.energy };
        let mut charge = Charge { active, energy, recovery: 0 };
        let mut tick = 0;
        while tick < updates {
            let before = charge;
            self.update(&mut charge, tick);
            tick += 1;
            if charge != before {
                continue;
            }
            // Nothing moves until the warmup or the duration runs out.
            if !charge.active {
                break;
            }
            let turns = [Some(round_ticks(self.warmup)), self.last_tick()];
            let next = turns.into_iter().flatten().filter(|&turn| turn >= tick).min();
            tick = next.map_or(updates, |next| next.min(updates));
        }
        charge
    }

    /// The equipment's energy update `tick` updates after its creation (Reach
    /// Sapien 0x14112D360, H4 Sapien 0x141270AF0).
    fn update(&self, charge: &mut Charge, tick: u32) {
        let runs_out = charge.active && self.last_tick().is_some_and(|last| tick >= last);
        if runs_out {
            self.deactivate(charge, tick);
        }
        if charge.active {
            if tick >= round_ticks(self.warmup) {
                charge.energy += self.energy_rate * TICK_LENGTH;
            }
        } else if !runs_out || self.game != GameFamily::Reach {
            // Reach's update leaves the energy alone on the tick it runs
            // out; Halo 4's already counts that tick as idle.
            if charge.recovery > 0 {
                charge.recovery -= 1;
            } else {
                charge.energy += self.idle_energy_rate / MCC_TICK_RATE;
            }
        }
        charge.energy = charge.energy.clamp(0.0, 1.0);
        if charge.active && charge.energy <= 0.0 {
            self.deactivate(charge, tick);
        }
    }

    /// Reach Sapien 0x14112B780, H4 Sapien 0x14126DCB0: one ended while it
    /// still warms up pays no cost and recovers at once, unless Halo 4's
    /// flag charges it.
    fn deactivate(&self, charge: &mut Charge, tick: u32) {
        let warmup = round_ticks(self.warmup);
        let warmed = match self.game {
            GameFamily::Reach => tick >= warmup,
            _ => tick > warmup,
        };
        charge.active = false;
        if warmed || self.warmup_end_costs {
            charge.recovery = round_ticks(self.recovery);
            charge.energy = (charge.energy + self.deactivation_cost).clamp(0.0, 1.0);
        }
    }

    fn exports_after(&self, updates: u32) -> EquipmentCharge {
        let charge = self.charge_after(updates);
        let lasts = charge.active && self.last_tick().is_none_or(|last| updates < last);
        let burned = if charge.active && self.game == GameFamily::Reach {
            updates.saturating_sub(round_ticks(self.warmup)) as f32 * TICK_LENGTH * self.energy_rate.abs()
        } else {
            0.0
        };
        EquipmentCharge {
            on: f32::from(u8::from(lasts)),
            energy: charge.energy.clamp(0.0, 1.0),
            burned: burned.clamp(0.0, 1.0),
        }
    }
}

/// The first game tick at which the mine expires (H3 Sapien 0x1409D557A, ODST
/// Sapien 0x140A792AA, Reach Sapien 0x141146AE0, H2AMP Sapien 0x1412BE6A0,
/// H4 tag_test 0x140F30880). Compare the product in f32: 1500 * tick length
/// is already greater than 25. A zero timeout disables this branch.
fn expiry_tick(seconds: f32) -> Option<u32> {
    let passes = |tick: u32| tick as f32 * TICK_LENGTH > seconds;
    let mut last = u32::MAX - 1;
    if !seconds.is_finite() || seconds == 0.0 || !passes(last) {
        return None;
    }
    let mut first = 0;
    while first < last {
        let middle = first + (last - first) / 2;
        if passes(middle) {
            last = middle;
        } else {
            first = middle + 1;
        }
    }
    Some(first)
}

/// How many game ticks have run `seconds` in.
pub(crate) fn completed_updates(seconds: f32) -> u32 {
    let updates = (f64::from(seconds) * f64::from(MCC_TICK_RATE)) as u32;
    let next = updates.saturating_add(1);
    // The scene clock is f32. Its exact tick boundary can round down when
    // expressed in seconds (e.g. 63/60); keep that representable boundary.
    if seconds >= (f64::from(next) / f64::from(MCC_TICK_RATE)) as f32 {
        next
    } else {
        updates
    }
}

#[derive(Debug)]
struct Interpolation {
    name: String,
    travel: [f32; 2],
    alive: f32,
    depleted: f32,
}

impl Interpolation {
    fn advance(&self, mut current: f32, target: f32, ticks: u32) -> f32 {
        if ticks == 0 || current == target {
            return current;
        }
        let travel = self.travel[usize::from(target < current)];
        if travel == 0.0 {
            return target;
        }
        // H2AMP Sapien 0x14120EF90: one rounded addition per simulation
        // update. Multiplying a step by the tick count gives different bits.
        let step = 1.0 / (travel * MCC_TICK_RATE);
        let advance: fn(f32, f32) -> f32 = if target < current { f32::max } else { f32::min };
        let step = step.copysign(target - current);
        for _ in 0..ticks {
            let next = advance(current + step, target);
            if next == target || next == current {
                return next;
            }
            current = next;
        }
        current
    }
}

/// Values for one loose placement. A frame samples its time absolutely:
/// repeated or paused frames don't step it, and a rewind reproduces the
/// corresponding earlier tick without depending on cameras or draw order.
#[derive(Debug)]
pub struct PlacedEquipmentFunctions {
    mine: Option<MineClock>,
    depletion_update: Option<u32>,
    ability: Option<LooseAbility>,
    /// Which of [`VITALITY_NAMES`] the game's objects export.
    vitality: Vec<&'static str>,
    functions: Arc<ObjectFunctions>,
    alive: FunctionValues,
    depleted: FunctionValues,
    object: u32,
    interpolations: Vec<Interpolation>,
}

impl PlacedEquipmentFunctions {
    pub fn new(equipment: &PlacedEquipment, functions: Arc<ObjectFunctions>, mut inputs: FunctionValues, object: u32) -> Self {
        let mut depleted = inputs.clone();
        let vitality: Vec<&'static str> = VITALITY_NAMES.into_iter().filter(|name| functions.type_exports(name)).collect();
        for &name in &vitality {
            inputs.insert(name.to_owned(), equipment.damage.value(name, true).unwrap_or_default());
            depleted.insert(name.to_owned(), equipment.damage.value(name, false).unwrap_or_default());
        }
        let supported_input = |name: &str| {
            matches!(name, "" | "zero" | "one") || vitality.contains(&name)
        };
        let mut interpolations: Vec<Interpolation> = Vec::new();
        for (slot, function) in functions.functions.iter().enumerate() {
            let name = function.export.as_str();
            if name.is_empty() || functions.type_exports(name)
                || functions.functions[..slot].iter().any(|entry| entry.export == name)
                || function.function.function_type() == FunctionType::Periodic
                || ![&function.import, &function.range, &function.scale_by, &function.turn_off_with].into_iter().all(|name| supported_input(name))
            {
                continue;
            }
            if let Some(travel) = equipment.travel.iter().find(|(export, _)| export == name).and_then(|(_, travel)| *travel) {
                interpolations.push(Interpolation {
                    name: name.to_owned(),
                    travel,
                    alive: functions.at_rest(name, &inputs, 0.0, object).0,
                    depleted: functions.at_rest(name, &depleted, 0.0, object).0,
                });
            }
        }
        Self {
            mine: equipment.mine,
            depletion_update: equipment.depletion_update,
            ability: equipment.ability,
            vitality,
            functions,
            alive: inputs,
            depleted,
            object,
            interpolations,
        }
    }

    /// The functions its definition makes.
    pub(crate) fn functions(&self) -> &ObjectFunctions {
        &self.functions
    }

    /// What its type exports `seconds` in, over what its placement gives,
    /// and the functions whose cached interpolation is reproduced.
    fn moment(&self, seconds: f32) -> (FunctionValues, FunctionValues) {
        let updates = completed_updates(seconds);
        let alive_updates = self.depletion_update.map_or(updates, |death| updates.min(death));
        let depleted_updates = updates - alive_updates;
        // The update that depletes the body already ran interpolation
        // while alive (H2AMP Sapien 0x1411DBB60, H4 tag_test 0x140E54200).
        let mut inputs = if self.depletion_update.is_some_and(|death| updates >= death) {
            self.depleted.clone()
        } else {
            self.alive.clone()
        };
        inputs.insert("age".to_owned(), (updates as f32 * TICK_LENGTH / 5.0).min(1.0));
        if let Some(mine) = self.mine {
            inputs.insert("death".to_owned(), mine.death(updates));
        }
        if let Some(ability) = &self.ability {
            for (name, value) in ability.exports_after(updates).named() {
                inputs.insert(name.to_owned(), value);
            }
        }
        let cached = self.interpolations.iter().map(|interpolation| {
            let alive = interpolation.advance(0.0, interpolation.alive, alive_updates);
            let value = interpolation.advance(alive, interpolation.depleted, depleted_updates);
            (interpolation.name.clone(), value)
        }).collect();
        (inputs, cached)
    }

    pub fn values_at(&self, seconds: f32) -> FunctionValues {
        let seconds = seconds.max(0.0);
        let (inputs, cached) = self.moment(seconds);
        let evaluation = Evaluation { cached: Some(&cached), ..Evaluation::default() };
        let mut values = self.functions.values_cached(&inputs, &[], Clock::of_object(seconds, self.object), evaluation);
        // What reads the type's exports by name, past the functions.
        for name in self.vitality.iter().copied().chain(COUNTED_NAMES) {
            if let Some(&value) = inputs.get(name) {
                values.insert(name.to_owned(), value);
            }
        }
        values
    }

    /// `object_get_function_value` of `name` `seconds` in: the value and
    /// whether it is on.
    pub fn value_at(&self, name: &str, seconds: f32) -> (f32, bool) {
        let seconds = seconds.max(0.0);
        let (inputs, cached) = self.moment(seconds);
        let evaluation = Evaluation { cached: Some(&cached), ..Evaluation::default() };
        self.functions.value_cached(name, &inputs, &FunctionValues::new(), Clock::of_object(seconds, self.object), 0, evaluation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::read_gen3_object_functions;
    use blam_tags::{StringIdData, TagFieldData, game::GameId};

    const DROP_SHIELD: &str = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";
    const GEN3: [GameId; 5] = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn new_tag(game: GameId, group: &str) -> TagFile {
        TagFile::new(blam_tags::test_kits::definitions_root().join(game.as_str()).join(format!("{group}.json"))).expect(group)
    }

    fn add_element(tag: &mut TagFile, path: &str) {
        tag.root_mut().field_path_mut(path).expect(path).as_block_mut().expect(path).add_element();
    }

    fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
        tag.root_mut().field_path_mut(path).expect(path).set(value).expect(path);
    }

    /// Where `game`'s equipment keeps its ability fields.
    fn ability(game: GameId, field: &str) -> String {
        let holder = if game.family() == Some(GameFamily::Halo4) { "abilities[0]/" } else { "" };
        format!("{holder}{field}")
    }

    /// A model whose damage info, in the block `of` reads, has a body and a
    /// shield.
    fn damageable_model(game: GameId, of: GameFamily) -> TagFile {
        let mut model = new_tag(game, "model");
        if of == GameFamily::Halo3 {
            add_element(&mut model, "new damage info");
            set_real(&mut model, "new damage info[0]/body/maximum vitality", 50.0);
            set_real(&mut model, "new damage info[0]/shield/maximum shield vitality", 50.0);
        } else {
            set_real(&mut model, "damage info/maximum vitality", 50.0);
            add_element(&mut model, "damage info/damage sections");
            set_real(&mut model, "damage info/damage sections[0]/vitality percentage", 1.0);
            set(&mut model, "damage info/damage sections[0]/shield material name",
                TagFieldData::StringId(StringIdData { string: "energy_shield_thick".to_owned() }));
        }
        model
    }

    /// A lone mine of `timeout` seconds that `game` lets run its full time
    /// once something starts it.
    fn mine(game: GameId, timeout: f32) -> TagFile {
        let mut equipment = new_tag(game, "equipment");
        if game.family() == Some(GameFamily::Halo4) {
            add_element(&mut equipment, "abilities");
            // Created with none, it would end at once.
            set_real(&mut equipment, "initial energy", 1.0);
        }
        add_element(&mut equipment, &ability(game, "proximity mine"));
        set_real(&mut equipment, &ability(game, "proximity mine[0]/self destruct time"), timeout);
        if game.family() != Some(GameFamily::Halo3) {
            set_real(&mut equipment, &ability(game, "duration"), -1.0);
            set_charges(&mut equipment, game, -1);
        }
        equipment
    }

    fn set_charges(equipment: &mut TagFile, game: GameId, charges: i16) {
        set(equipment, &ability(game, "charges"), TagFieldData::ShortInteger(charges));
    }

    fn placed(game: GameId, equipment: &TagFile, model: &TagFile) -> PlacedEquipment {
        PlacedEquipment::read(game.family().unwrap(), equipment, Some(model)).unwrap_or_else(|| panic!("{game:?}: loose equipment"))
    }

    #[test]
    fn each_game_starts_a_loose_mine_by_its_own_rule() {
        for game in GEN3 {
            let halo3 = game.family() == Some(GameFamily::Halo3);
            let model = damageable_model(game, game.family().unwrap());
            let expiry = |equipment: &TagFile| placed(game, equipment, &model).depletion_update;
            let lone = mine(game, 15.0);
            let mut tree = lone.clone();
            add_element(&mut tree, &ability(game, "tree of life"));
            // Reach creates a lone mine idle; every other game starts it.
            assert_eq!(expiry(&lone), (game != GameId::HaloReach).then_some(901), "{game:?}: a lone mine");
            assert_eq!(expiry(&tree), Some(901), "{game:?}: a mine with a tree of life");
            // Halo 3 starts a mine with no charges to spend. Reach and Halo
            // 4 refuse to activate one.
            for charges in [-1, 0, 1] {
                let mut equipment = tree.clone();
                set_charges(&mut equipment, game, charges);
                assert_eq!(expiry(&equipment), ((charges == 0) == halo3).then_some(901), "{game:?}: {charges} charges");
            }
            // Only from Reach on does the ability's own duration end it.
            let mut short = tree.clone();
            set_real(&mut short, &ability(game, "duration"), 10.0);
            assert_eq!(expiry(&short), halo3.then_some(901), "{game:?}: a ten second duration");
            assert_eq!(expiry(&mine(game, 0.0)), None, "{game:?}: a mine with no timeout");
            // A second kind of ability has no simulation here, but Halo 3
            // runs each kind by itself.
            let mut noisy = tree.clone();
            add_element(&mut noisy, &ability(game, "moition tracker noise"));
            let read = PlacedEquipment::read(game.family().unwrap(), &noisy, Some(&model));
            assert_eq!(read.map(|placed| placed.depletion_update), halo3.then_some(Some(901)), "{game:?}: another ability");
            let plain = PlacedEquipment::read(game.family().unwrap(), &new_tag(game, "equipment"), Some(&model));
            assert!(plain.is_none(), "{game:?}: equipment with no mine");
        }
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let mut model = damageable_model(game, game.family().unwrap());
            model.root_mut().field_path_mut("damage info/flags").unwrap()
                .flag_mut("cannot die from damage").unwrap().set(true).unwrap();
            let mut tree = mine(game, 15.0);
            add_element(&mut tree, &ability(game, "tree of life"));
            assert_eq!(placed(game, &tree, &model).depletion_update, None, "{game:?}: a model that cannot die");
        }
    }

    #[test]
    fn a_loose_mine_exports_its_last_seconds_and_its_depletion() {
        for game in GEN3 {
            let family = game.family().unwrap();
            let model = damageable_model(game, family);
            let mut equipment = mine(game, 15.0);
            add_element(&mut equipment, &ability(game, "tree of life"));
            let functions = |equipment: &TagFile| Arc::new(read_gen3_object_functions(family, equipment, Some(&model)).expect("the object's functions"));
            let sampled = |equipment: &TagFile| PlacedEquipmentFunctions::new(&placed(game, equipment, &model), functions(equipment), FunctionValues::new(), 0);
            let loose = sampled(&equipment);
            let at = |tick: u32, name: &str| loose.values_at(tick as f32 / MCC_TICK_RATE).get(name).copied();
            for name in ["alive", "body_vitality", "shield_vitality"] {
                assert_eq!((at(900, name), at(901, name), at(900, name)), (Some(1.0), Some(0.0), Some(1.0)), "{game:?}: {name}");
            }
            assert_eq!((at(900, "shield_depleted"), at(901, "shield_depleted")), (Some(0.0), Some(1.0)), "{game:?}");
            // Halo 3's object part has no such name.
            let active = |value| (family != GameFamily::Halo3).then_some(value);
            assert_eq!((at(900, "active_shield_vitality"), at(901, "active_shield_vitality")), (active(1.0), active(0.0)), "{game:?}");
            assert_eq!((at(0, "age"), at(300, "age")), (Some(0.0), Some(1.0)), "{game:?}");
            assert_eq!((at(590, "death"), at(900, "death")), (Some(0.0), Some(1.0)), "{game:?}");
            let half = at(750, "death").expect("death");
            assert!((half - 0.5).abs() < 1e-5, "{game:?}: {half}");
            // One never started still counts, from a tick before the game.
            let mut idle = equipment.clone();
            set_charges(&mut idle, game, if family == GameFamily::Halo3 { 1 } else { 0 });
            let idle = sampled(&idle);
            let death = |tick: u32| idle.values_at(tick as f32 / MCC_TICK_RATE)["death"];
            assert!((death(749) - 0.5).abs() < 1e-5, "{game:?}: {}", death(749));
            assert_eq!(idle.values_at(20.0)["alive"], 1.0, "{game:?}: never started");
            // An object at rest has stood for two seconds.
            let rest = functions(&mine(game, 6.5)).idle("death");
            assert!((rest - 0.1).abs() < 1e-5, "{game:?}: {rest}");
            assert!(!functions(&new_tag(game, "equipment")).type_exports("death"), "{game:?}: only a mine claims it");
        }
    }

    /// `on`, `energy` and `energy_burned` of a mine active from its creation,
    /// and of equipment nothing activates.
    #[test]
    fn loose_equipment_exports_its_energy_from_reach_on() {
        for game in GEN3 {
            let family = game.family().unwrap();
            let model = damageable_model(game, family);
            let mut equipment = mine(game, 15.0);
            add_element(&mut equipment, &ability(game, "tree of life"));
            let object_functions = |equipment: &TagFile| read_gen3_object_functions(family, equipment, Some(&model)).expect("the object's functions");
            let names = ["on", "energy", "energy_burned"];
            if family == GameFamily::Halo3 {
                let functions = object_functions(&equipment);
                assert!(names.into_iter().all(|name| !functions.type_exports(name)), "{game:?}: its exporter has none of them");
                continue;
            }
            // Twelve seconds active, the first two warming up, then a rest
            // of one second before it refills.
            set_real(&mut equipment, &ability(game, "duration"), 12.0);
            set_real(&mut equipment, &ability(game, "warmup time"), 2.0);
            set_real(&mut equipment, &ability(game, "active energy rate"), -0.05);
            set_real(&mut equipment, "energy recovery time", 1.0);
            set_real(&mut equipment, "inactive energy rate", 0.25);
            if family == GameFamily::Halo4 {
                set_real(&mut equipment, "initial energy", 1.0);
            }
            let loose = PlacedEquipmentFunctions::new(&placed(game, &equipment, &model), Arc::new(object_functions(&equipment)), FunctionValues::new(), 0);
            let at = |seconds: f32| names.map(|name| loose.value_at(name, seconds));
            let near = |seconds: f32, want: [f32; 3]| {
                let got = at(seconds);
                for ((value, on), want) in got.into_iter().zip(want) {
                    assert!((value - want).abs() < 1e-3 && on == (value > 0.0), "{game:?} at {seconds}: {got:?}, not {want}");
                }
                let values = loose.values_at(seconds);
                assert_eq!(names.map(|name| values[name]), got.map(|(value, _)| value), "{game:?} at {seconds}: the values by name");
            };
            // Halo 4's and H2A's `energy_burned` answers with the height of
            // a jet pack.
            let burned = |value: f32| if game == GameId::HaloReach { value } else { 0.0 };
            near(0.0, [1.0, 1.0, 0.0]);
            near(2.0, [1.0, 1.0, 0.0]);
            near(6.0, [1.0, 0.8, burned(0.2)]);
            near(11.5, [1.0, 0.525, burned(0.475)]);
            near(12.5, [0.0, 0.5, 0.0]);
            // Halo 4 already counts the update it runs out on as idle.
            let refilled = if game == GameId::HaloReach { 59.0 } else { 60.0 };
            near(14.0, [0.0, 0.5 + refilled * 0.25 / MCC_TICK_RATE, 0.0]);
            near(60.0, [0.0, 1.0, 0.0]);
            // One nothing activates only holds its energy.
            let mut idle = equipment.clone();
            set_charges(&mut idle, game, 0);
            let functions = object_functions(&idle);
            assert_eq!(names.map(|name| functions.idle(name)), [0.0, 1.0, 0.0], "{game:?}: at rest");
            // At rest an active one has stood for two seconds.
            assert_eq!(names.map(|name| object_functions(&equipment).idle(name)), [1.0, 1.0, 0.0], "{game:?}: at rest");
            // Energy that runs out ends it, and pays the deactivation cost.
            set_real(&mut equipment, &ability(game, "active energy rate"), -0.5);
            set_real(&mut equipment, &ability(game, "deactivation energy cost"), 0.5);
            set_real(&mut equipment, "inactive energy rate", 0.0);
            let drained = PlacedEquipmentFunctions::new(&placed(game, &equipment, &model), Arc::new(object_functions(&equipment)), FunctionValues::new(), 0);
            assert!(drained.value_at("on", 3.9).1, "{game:?}: two seconds of energy after the warmup");
            assert_eq!(drained.value_at("on", 4.1), (0.0, false), "{game:?}");
            assert_eq!(drained.value_at("energy", 4.1), (0.5, true), "{game:?}");
        }
    }

    #[test]
    fn each_game_reads_vitality_from_its_own_damage_info() {
        let names = ["body_vitality", "shield_vitality"];
        for game in GEN3 {
            let family = game.family().unwrap();
            let equipment = new_tag(game, "equipment");
            let vitality = |model: &TagFile| {
                let functions = read_gen3_object_functions(family, &equipment, Some(model)).expect("the object's functions");
                names.map(|name| functions.idle(name))
            };
            assert_eq!(vitality(&damageable_model(game, family)), [1.0; 2], "{game:?}");
            assert_eq!(vitality(&new_tag(game, "model")), [0.0; 2], "{game:?}: no damage info");
            if family != GameFamily::Halo3 {
                let older = damageable_model(game, GameFamily::Halo3);
                assert_eq!(vitality(&older), [0.0; 2], "{game:?}: only the block it no longer runs");
            }
        }
    }

    /// Reach's stock drop shield, the one placed equipment there with a
    /// timeout: its shield is up until just after 15 seconds.
    #[test]
    fn reach_drop_shield_raises_its_shield_until_it_expires() {
        let game = GameId::HaloReach;
        let Some(root) = blam_tags::test_kits::game_kit_tags(game) else { return };
        let tags = crate::tag_files::BackendTags::kit_folder(game, &root, blam_tags::test_kits::definitions_root());
        let equipment = tags.read_tag("equipment", DROP_SHIELD).expect("the kit's equipment");
        let model = tags.read_tag("model", DROP_SHIELD).expect("the kit's inline damage info");
        let functions = read_gen3_object_functions(GameFamily::Reach, &equipment, Some(&model)).expect("its functions");
        assert_eq!(functions.at_rest("shield_strength", &FunctionValues::new(), 2.0, 0).0, 1.0);
        let loose = PlacedEquipmentFunctions::new(&placed(game, &equipment, &model), Arc::new(functions), FunctionValues::new(), 0);
        let at = |tick: u32| {
            let values = loose.values_at(tick as f32 / MCC_TICK_RATE);
            ["alive", "shield_strength", "activation"].map(|name| values[name])
        };
        assert_eq!(at(0), [1.0, 1.0, 0.0]);
        assert_eq!(at(900), [1.0, 1.0, 1.0]);
        assert_eq!(at(901), [0.0, 0.0, 1.0], "interpolation precedes depletion");
        assert_eq!(at(902), [0.0, 0.0, 0.0], "its falling row takes no time");
    }

    fn shield() -> Option<(TagFile, TagFile)> {
        let game = GameId::Halo4;
        let root = blam_tags::test_kits::game_kit_tags(game)?;
        let definitions = blam_tags::test_kits::definitions_root();
        let tags = crate::tag_files::BackendTags::kit_folder(game, &root, &definitions);
        Some((
            tags.read_tag("equipment", DROP_SHIELD).expect("the kit's equipment"),
            tags.read_tag("model", DROP_SHIELD).expect("the kit's inline damage info"),
        ))
    }

    fn set_real(tag: &mut TagFile, path: &str, value: f32) {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).expect(path);
        let value = match field.as_ref().value().expect(path) {
            TagFieldData::Real(_) => TagFieldData::Real(value),
            TagFieldData::RealFraction(_) => TagFieldData::RealFraction(value),
            TagFieldData::RealSlider(_) => TagFieldData::RealSlider(value),
            other => panic!("{path}: {other:?}"),
        };
        field.set(value).expect(path);
    }

    #[test]
    fn placed_equipment_clock_preserves_rounded_tick_boundaries() {
        for tick in [1, 63, 125, 900, 1500, 1501] {
            let seconds = tick as f32 / MCC_TICK_RATE;
            assert_eq!(completed_updates(seconds), tick);
            assert_eq!(completed_updates(f32::from_bits(seconds.to_bits() - 1)), tick - 1);
        }
        assert_eq!(expiry_tick(25.0), Some(1500));
        assert_eq!(expiry_tick(15.0), Some(900));
        assert_eq!(expiry_tick(0.0), None);
    }

    #[test]
    fn halo4_loose_equipment_checks_authored_activation_and_body_protection() {
        let Some((equipment, mut model)) = shield() else { return };
        let expiry = |equipment: &TagFile, model: &TagFile| {
            placed(GameId::Halo4, equipment, model).depletion_update
        };
        assert_eq!(expiry(&equipment, &model), Some(901));
        let mut denied = equipment.clone();
        denied.root_mut().field_path_mut("abilities[0]/charges").unwrap().set(TagFieldData::ShortInteger(0)).unwrap();
        assert_eq!(expiry(&denied, &model), None);
        let mut costs = equipment.clone();
        set_real(&mut costs, "initial energy", 0.25);
        set_real(&mut costs, "abilities[0]/minimum activation energy", 0.5);
        assert_eq!(expiry(&costs, &model), None, "insufficient energy");
        set_real(&mut costs, "abilities[0]/activation energy cost", 0.125);
        assert_eq!(expiry(&costs, &model), Some(901), "a positive grant bypasses minimum energy");
        set_real(&mut costs, "abilities[0]/minimum activation energy", 0.25);
        set_real(&mut costs, "abilities[0]/activation energy cost", -0.25);
        assert_eq!(expiry(&costs, &model), None, "allowed to start but deactivates before the mine update at zero energy");
        set_real(&mut costs, "abilities[0]/activation energy cost", -0.125);
        assert_eq!(expiry(&costs, &model), Some(901), "a paid cost that leaves positive energy");
        set_real(&mut costs, "abilities[0]/active energy rate", -0.25);
        assert_eq!(expiry(&costs, &model), None, "drained before timeout");
        set_real(&mut costs, "abilities[0]/active energy rate", 0.0);
        set_real(&mut costs, "abilities[0]/duration", 15.0);
        assert_eq!(expiry(&costs, &model), None, "duration ends before the mine check at the same tick");
        set_real(&mut costs, "abilities[0]/duration", 16.0);
        assert_eq!(expiry(&costs, &model), Some(901));
        model.root_mut().field_path_mut("damage info/flags").unwrap()
            .flag_mut("cannot die from damage").unwrap().set(true).unwrap();
        assert_eq!(expiry(&equipment, &model), None, "body depletion respects the model's damage protection");
    }

    #[test]
    fn halo4_cached_equipment_functions_use_the_authored_falling_row() {
        let Some((mut equipment, model)) = shield() else { return };
        set_real(&mut equipment, "item/object/functions[0]/interpolation[1]/linear travel time", 0.25);
        let lifetime = placed(GameId::Halo4, &equipment, &model);
        let functions = read_gen3_object_functions(GameFamily::Halo4, &equipment, Some(&model)).unwrap();
        let loose = PlacedEquipmentFunctions::new(&lifetime, Arc::new(functions), FunctionValues::new(), 0);
        let sample = |tick| {
            let values = loose.values_at(tick as f32 / 60.0);
            (values["alive"], values["activation"])
        };
        assert_eq!(sample(0), (1.0, 0.0));
        assert_eq!(sample(900), (1.0, 1.0));
        assert_eq!(sample(901), (0.0, 1.0), "interpolation precedes depletion");
        assert_eq!(sample(902), (0.0, 1.0 - 1.0 / 15.0));
        let almost_off = (0..14).fold(1.0f32, |value, _| value - 1.0 / 15.0);
        assert_eq!(sample(915), (0.0, almost_off), "replay the rounded additions on the falling row");
        assert_eq!(sample(917), (0.0, 0.0));
        assert_eq!(sample(901), (0.0, 1.0), "rewinding also restores the cached output");
    }

    #[test]
    fn halo4_inline_shield_exports_distinguish_disabled_sections_and_no_capacity() {
        let Some((_, mut model)) = shield() else { return };
        let read = |model: &TagFile| DamageExports::read(GameFamily::Halo4, Some(model));
        let rest = read(&model);
        assert!(rest.body && rest.shield && rest.active_shield && rest.shield_capacity);
        assert_eq!(rest.value("shield_depleted", false), Some(1.0));
        model.root_mut().field_path_mut("damage info/damage sections[0]/flags").unwrap()
            .flag_mut("starts inactive").unwrap().set(true).unwrap();
        let inactive = read(&model);
        assert!(inactive.body && inactive.shield_capacity);
        assert!(!inactive.shield && !inactive.active_shield);
        assert_eq!(inactive.value("shield_depleted", true), Some(1.0));
        model.root_mut().field_path_mut("damage info/damage sections").unwrap().as_block_mut().unwrap().duplicate_element(0).unwrap();
        let mut section = model.root_mut();
        let mut flags = section.field_path_mut("damage info/damage sections[1]/flags").unwrap();
        flags.flag_mut("starts inactive").unwrap().set(false).unwrap();
        flags.flag_mut("takes full dmg when object dies").unwrap().set(false).unwrap();
        let two = read(&model);
        assert!(!two.shield && two.active_shield && two.active_shield_after_death);
        set_real(&mut model, "damage info/maximum vitality", 0.0);
        let absent = read(&model);
        assert_eq!(absent.value("shield_depleted", true), Some(0.0));
        assert_eq!(absent.value("alive", true), Some(1.0));
    }
}
