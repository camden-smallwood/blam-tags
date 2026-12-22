//! Authored weapon firing and the function inputs produced by a shot.

use std::sync::LazyLock;

use blam_tags::{TagStruct, game::GameId};
use blam_tags_definitions::runtime::TagReference;

use crate::game::game_rules::{HALO1_TICK_RATE, MCC_TICK_RATE};
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_functions::names::FunctionName;

const MINIMUM_WEAPON_TIME: f32 = 0.0001;
const DEFAULT_BARREL_RATE: f32 = 30.0;

static AMMUNITION: LazyLock<[FunctionName; 4]> = LazyLock::new(|| [
    "primary_ammunition", "secondary_ammunition", "primary_ammunition_ones", "primary_ammunition_tens",
].map(FunctionName::of));

static FIRING: LazyLock<[FunctionName; 10]> = LazyLock::new(|| [
    "heat", "primary_rate_of_fire", "secondary_rate_of_fire", "primary_firing_on", "secondary_firing_on",
    "primary_firing", "secondary_firing", "primary_ejection_port", "secondary_ejection_port", "illumination",
].map(FunctionName::of));

#[derive(Debug, Clone)]
pub struct WeaponDefinition {
    pub label: String,
    pub class: String,
    pub extension_of_parent: bool,
    pub hud: Option<TagReference>,
    pub triggers: Vec<WeaponTrigger>,
    pub magazine: [u16; 2],
    pub(crate) grip: String,
    magazine_capacity: [u16; 2],
    heat_limit: f32,
    heat_fall: f32,
    heat_illumination: f32,
    tick_rate: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeaponTrigger {
    pub rounds_per_second: [f32; 2],
    /// Rates per second; recovery falls below are already per tick.
    pub acceleration: f32,
    pub deceleration: f32,
    pub illumination_fall: Option<f32>,
    pub ejection_fall: Option<f32>,
    pub heat_per_round: f32,
    pub random: bool,
    pub effects: Vec<([i16; 2], Option<TagReference>)>,
}

impl WeaponDefinition {
    pub fn read(object: &TagStruct<'_>, game: GameId) -> Self {
        let ce = game == GameId::HaloCe;
        let halo4 = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
        let tick_rate = if ce { HALO1_TICK_RATE } else { MCC_TICK_RATE };
        let holder = object.holder_of("magazines").unwrap_or(*object);
        let magazines = holder.elements("magazines");
        let [primary, secondary] = std::array::from_fn(|index| magazines.get(index).map_or([0; 2], |entry| read_magazine(entry, halo4)));
        let magazine = [primary[0], secondary[0]];
        let magazine_capacity = [primary[1], secondary[1]];
        let (label, class) = weapon_labels(&holder, game);
        let hud_field = match game {
            GameId::HaloCe => "hud interface",
            GameId::Halo2 => "new hud interface",
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved => "chud interface",
            GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 => "hud screen reference",
        };
        let triggers = if ce {
            holder.elements("triggers").into_iter().map(|row| WeaponTrigger::read(row, tick_rate, halo4)).collect()
        } else {
            let barrels = holder.elements("barrels");
            holder.elements("triggers").iter().filter_map(|trigger| {
                let primary = usize::try_from(trigger.read_block_index("primary barrel")).ok().and_then(|index| barrels.get(index));
                let secondary = usize::try_from(trigger.read_block_index("secondary barrel")).ok().and_then(|index| barrels.get(index));
                Some(WeaponTrigger::read(*primary.or(secondary)?, tick_rate, halo4))
            }).collect()
        };
        Self {
            label,
            class,
            extension_of_parent: object.holder_of("bounding radius").is_some_and(|base| base.has_flag("flags", "extension of parent")),
            hud: object.holder_of(hud_field).and_then(|holder| reference(&holder, hud_field)),
            triggers,
            magazine,
            magazine_capacity,
            grip: holder.string_id("handle node").to_owned(),
            heat_limit: if ce { holder.real("overheated threshold").clamp(0.0, 1.0) } else { 1.0 },
            heat_fall: holder.real("heat loss per second").max(0.0) / tick_rate,
            heat_illumination: holder.real("heat illumination"),
            tick_rate,
        }
    }

    /// CE `weapon_new` 0x5E8C70 loads only the rounds it has, up to capacity.
    /// `weapon_export_function_values` 0x5EA150 supplies loaded / capacity.
    pub fn ammunition_input(&self, name: FunctionName) -> Option<f32> {
        let [primary, secondary, ones, tens] = *AMMUNITION;
        let fraction = |index: usize| {
            let maximum = self.magazine_capacity[index];
            if maximum == 0 { 0.0 } else { f32::from(self.magazine[index]) / f32::from(maximum) }
        };
        Some(match name {
            name if name == primary => fraction(0),
            name if name == secondary => fraction(1),
            name if name == ones => f32::from(self.magazine[0] % 10) * 0.1,
            name if name == tens => f32::from(self.magazine[0] / 10 % 10) * 0.1,
            _ => return None,
        })
    }
}

fn read_magazine(row: &TagStruct<'_>, halo4: bool) -> [u16; 2] {
    let rounds = |field| row.int(field).clamp(0, i64::from(u16::MAX)) as u16;
    let capacity = rounds("rounds loaded maximum");
    let initial = if halo4 {
        // H4 0x1412EE500, H2A 0x1412ED020: capacity is signed, but the
        // comparisons for total maximum and initial use unsigned words.
        let total_maximum = (row.int("rounds total maximum") as u16).max(capacity);
        (row.int("rounds total initial") as u16).min(total_maximum)
    } else {
        rounds("rounds total initial")
    };
    [initial.min(capacity), capacity]
}

pub(crate) fn weapon_labels(holder: &TagStruct<'_>, game: GameId) -> (String, String) {
    if game == GameId::HaloCe {
        (holder.read_string("label").unwrap_or_default(), String::new())
    } else {
        (holder.string_id("weapon name").to_owned(), holder.string_id("weapon class").to_owned())
    }
}

fn reference(holder: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    let at = holder.reference(field)?;
    Some(TagReference { group: Some(at.group), path: at.name.to_owned() })
}

impl WeaponTrigger {
    fn read(row: TagStruct<'_>, tick_rate: f32, halo4: bool) -> Self {
        // H4/H2A barrels store the authored firing rates under `firing`.
        // In H2A the barrel itself also has unrelated recoil times.
        let firing = if halo4 { row.holder_of("rounds per second") } else { Some(row) };
        let bounds = firing.map_or_else(Default::default, |firing| firing.read_real_bounds("rounds per second"));
        let rounds_per_second = [bounds.lower, bounds.upper].map(|bound| {
            // H4 0x1412EEB70, H2A 0x1412ED6F0: each bound defaults independently.
            if halo4 && bound <= MINIMUM_WEAPON_TIME { DEFAULT_BARREL_RATE } else { bound }
        });
        let bake = |seconds| rate_per_second(seconds, if halo4 { DEFAULT_BARREL_RATE } else { tick_rate });
        let firing_rate = |name| bake(firing.map_or(0.0, |fields| fields.real(name)));
        let recovery = |name| {
            let seconds = row.real(name);
            // H4 0x1412EE500, H2A 0x1412ED020 bake even a zero duration.
            if halo4 {
                Some(bake(seconds) / tick_rate)
            } else {
                (seconds > 0.0).then(|| {
                    if seconds <= MINIMUM_WEAPON_TIME { 1.0 } else { tick_rate.recip() / seconds }
                })
            }
        };
        let effects = row.elements("firing effects").iter().map(|entry| {
            let bounds = [entry.int("shot count lower bound") as i16, entry.int("shot count upper bound") as i16];
            (bounds, reference(entry, "firing effect"))
        }).collect();
        Self {
            rounds_per_second,
            acceleration: firing_rate("acceleration time"),
            deceleration: firing_rate("deceleration time"),
            illumination_fall: recovery("illumination recovery time"),
            ejection_fall: recovery("ejection port recovery time").filter(|_| !row.has_flag("flags", "ejects during chamber")),
            heat_per_round: row.real("heat generated per round"),
            random: row.has_flag("flags", "random firing effects"),
            effects,
        }
    }
}

/// CE tool bakes a full tick's fall below this duration (0x4A5930);
/// Halo 4 and H2A instead bake the fixed fallback rate.
fn rate_per_second(seconds: f32, fallback: f32) -> f32 {
    if seconds <= MINIMUM_WEAPON_TIME { fallback } else { seconds.recip() }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TriggerShots {
    pub used: u16,
    pub current: i16,
    pub left: i16,
    pub last: Option<(i64, f32)>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeaponShots {
    pub triggers: Vec<TriggerShots>,
    pub heat: Option<(i64, f32)>,
    pub rate: f32,
}

impl WeaponShots {
    /// One scheduled shot, with the firing effect still in tag order.
    pub fn fire<'a>(&mut self, weapon: &'a WeaponDefinition, trigger: usize, rate: f32, time: f64, random: &mut CeRandom) -> Option<&'a TagReference> {
        let definition = weapon.triggers.get(trigger)?;
        self.triggers.resize(weapon.triggers.len(), TriggerShots::default());
        let now = weapon.tick(time);
        let rate = if rate.is_finite() { rate.clamp(0.0, 1.0) } else { 0.0 };
        self.rate = rate;
        self.heat = Some((now, (self.heat_at(weapon, now) + definition.heat_per_round).clamp(0.0, weapon.heat_limit)));
        let state = &mut self.triggers[trigger];
        state.last = Some((now, rate));
        let count = definition.effects.len().min(16);
        if count == 0 {
            return None;
        }
        let current = usize::try_from(state.current).ok().filter(|&index| index < count);
        if let Some(index) = current.filter(|_| state.left > 0) {
            state.left -= 1;
            return definition.effects[index].1.as_ref();
        }
        let full = ((1u32 << count) - 1) as u16;
        state.used &= full;
        let start = current.unwrap_or(0);
        let mut index = if definition.random { usize::from(random.bits()) % count } else { start };
        loop {
            if state.used == full {
                state.used = 0;
            }
            loop {
                index = (index + 1) % count;
                if state.used & (1 << index) == 0 {
                    break;
                }
            }
            state.used |= 1 << index;
            state.current = index as i16;
            let [lower, upper] = definition.effects[index].0;
            let span = i64::from(upper) - i64::from(lower);
            state.left = (i64::from(lower) + ((span * i64::from(random.bits())) >> 16)) as i16;
            if state.left > 0 || index == start {
                break;
            }
        }
        state.left = state.left.saturating_sub(1);
        definition.effects[index].1.as_ref()
    }

    fn heat_at(&self, weapon: &WeaponDefinition, now: i64) -> f32 {
        self.heat.filter(|(tick, _)| *tick <= now).map_or(0.0, |(tick, heat)| {
            (heat - weapon.heat_fall * now.saturating_sub(tick) as f32).max(0.0)
        })
    }

    /// The dynamic inputs; missing values leave the object's rest exports in place.
    pub fn input(&self, weapon: &WeaponDefinition, name: FunctionName, time: f64) -> Option<f32> {
        let [heat_name, primary_rate, secondary_rate, primary_on, secondary_on, primary_fire,
            secondary_fire, primary_ejection, secondary_ejection, illumination] = *FIRING;
        let now = weapon.tick(time);
        let since = |trigger: usize| {
            let (tick, rate) = self.triggers.get(trigger)?.last.filter(|(tick, _)| *tick <= now)?;
            Some((now.saturating_sub(tick) as f32, rate))
        };
        let fall = |trigger, pick: fn(&WeaponTrigger) -> Option<f32>| {
            let Some((ticks, _)) = since(trigger) else { return 0.0 };
            weapon.triggers.get(trigger).and_then(pick).map_or(0.0, |fall| (1.0 - ticks * fall).max(0.0))
        };
        let rate = |trigger| {
            let Some((ticks, rate)) = since(trigger) else { return 0.0 };
            weapon.triggers.get(trigger).map_or(0.0, |trigger| {
                (rate - ticks * (trigger.deceleration / weapon.tick_rate)).max(0.0)
            })
        };
        let fired = || (0..self.triggers.len()).filter_map(since).any(|(ticks, _)| ticks <= 1.0);
        let value = match name {
            name if name == heat_name => self.heat_at(weapon, now),
            name if name == primary_rate || name == primary_on => rate(0),
            name if name == secondary_rate || name == secondary_on => rate(1),
            name if name == primary_fire => if fired() { rate(0) } else { 0.0 },
            name if name == secondary_fire => if fired() { rate(1) } else { 0.0 },
            name if name == primary_ejection => fall(0, |trigger| trigger.ejection_fall),
            name if name == secondary_ejection => fall(1, |trigger| trigger.ejection_fall),
            name if name == illumination => (0..weapon.triggers.len()).map(|trigger| fall(trigger, |trigger| trigger.illumination_fall))
                .fold(self.heat_at(weapon, now) * weapon.heat_illumination, f32::max),
            _ => return weapon.ammunition_input(name),
        };
        (value > 0.0).then_some(value)
    }
}

impl WeaponDefinition {
    fn tick(&self, seconds: f64) -> i64 {
        (seconds * f64::from(self.tick_rate)).floor() as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::{TagFieldData, TagFile, math::RealBounds};

    #[test]
    fn halo4_and_h2a_normalize_magazines_and_bake_nested_firing_rates() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join(game.as_str()).join("weapon.json"))
                .expect("weapon definition");
            for block in ["magazines", "magazines", "triggers", "barrels"] {
                tag.root_mut().field_path_mut(block).expect(block).as_block_mut().expect(block).add_element();
            }
            for (field, value) in [
                ("magazines[0]/rounds total initial", TagFieldData::ShortInteger(-1)),
                ("magazines[0]/rounds total maximum", TagFieldData::ShortInteger(20)),
                ("magazines[0]/rounds loaded maximum", TagFieldData::ShortInteger(30)),
                ("magazines[1]/rounds total initial", TagFieldData::ShortInteger(15)),
                ("magazines[1]/rounds loaded maximum", TagFieldData::ShortInteger(-1)),
                ("triggers[0]/primary barrel", TagFieldData::ShortBlockIndex(0)),
                ("barrels[0]/firing/rounds per second", TagFieldData::RealBounds(RealBounds {
                    lower: MINIMUM_WEAPON_TIME,
                    upper: 40.0,
                })),
                ("barrels[0]/firing/acceleration time", TagFieldData::Real(0.25)),
                ("barrels[0]/firing/deceleration time", TagFieldData::Real(0.0)),
                ("barrels[0]/ejection port recovery time", TagFieldData::Real(0.5)),
                ("barrels[0]/illumination recovery time", TagFieldData::Real(0.0)),
            ] {
                tag.root_mut().field_path_mut(field).expect(field).set(value).expect(field);
            }
            let weapon = WeaponDefinition::read(&tag.root(), game);
            assert_eq!(weapon.magazine, [30, 0], "{game:?}");
            assert_eq!(weapon.magazine_capacity, [30, 0], "{game:?}");
            let [trigger] = weapon.triggers.as_slice() else { panic!("{game:?}: one trigger with a barrel") };
            assert_eq!(trigger.rounds_per_second, [30.0, 40.0], "{game:?}");
            assert_eq!((trigger.acceleration, trigger.deceleration), (4.0, 30.0), "{game:?}");
            assert_eq!(trigger.illumination_fall, Some(30.0 / MCC_TICK_RATE), "{game:?}");
            assert_eq!(trigger.ejection_fall, Some(2.0 / MCC_TICK_RATE), "{game:?}");

            let mut shots = WeaponShots::default();
            shots.fire(&weapon, 0, 1.0, 0.0, &mut CeRandom::default());
            let one_tick = 1.0 / f64::from(MCC_TICK_RATE);
            assert_eq!(shots.input(&weapon, FunctionName::of("primary rate of fire"), one_tick), Some(0.5), "{game:?}");
        }
    }

    #[test]
    fn sequential_effects_advance_before_the_first_pick_and_keep_their_shot_count() {
        let effect = |number: usize| Some(TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: number.to_string() });
        let weapon = WeaponDefinition {
            label: String::new(), class: String::new(), extension_of_parent: false, hud: None, magazine: [60, 0],
            triggers: vec![WeaponTrigger {
                rounds_per_second: [1.0; 2], acceleration: 0.0, deceleration: 2.0,
                illumination_fall: Some(1.0 / 3.0), ejection_fall: None, heat_per_round: 0.3,
                random: false, effects: vec![([1, 1], effect(0)), ([2, 2], effect(1)), ([1, 1], effect(2))],
            }],
            grip: String::new(), magazine_capacity: [120, 0],
            heat_limit: 0.8, heat_fall: 0.01, heat_illumination: 0.0, tick_rate: HALO1_TICK_RATE,
        };
        let mut shots = WeaponShots::default();
        let mut random = CeRandom::default();
        assert_eq!(shots.input(&weapon, FunctionName::of("primary ammunition"), 0.0), Some(0.5));
        let picks: Vec<_> = (0..6).map(|shot| shots.fire(&weapon, 0, 1.0, f64::from(shot), &mut random).map(|effect| effect.path.as_str())).collect();
        assert_eq!(picks, ["1", "1", "2", "0", "1", "1"].map(Some));
        let illumination = FunctionName::of("illumination");
        assert_eq!(shots.input(&weapon, illumination, 5.0), Some(1.0));
        assert_eq!(shots.input(&weapon, illumination, 5.12), None);
    }
}
