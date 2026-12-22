//! Loose equipment definitions, with the mine's native expiration boundary.

use blam_tags::{TagStruct, game::GameId};

use crate::game::game_rules::MCC_TICK_RATE;
use crate::objects::object_functions::{halo3::DamageExports, names::FunctionName};

const TICK_LENGTH: f32 = 1.0 / MCC_TICK_RATE;

#[derive(Debug, Clone)]
pub struct EquipmentDefinition {
    pub damage: DamageExports,
    pub mine: Option<EquipmentMine>,
    pub depletion_update: Option<u32>,
    pub travel: Vec<(FunctionName, Option<[f32; 2]>)>,
    pub ability: Option<EquipmentAbility>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquipmentMine {
    pub timeout: f32,
    pub used_at_creation: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquipmentAbility {
    pub activates_itself: bool,
    pub charges: i32,
    pub energy: f32,
    pub minimum_energy: f32,
    pub activation_cost: f32,
    pub deactivation_cost: f32,
    pub warmup_end_costs: bool,
    pub energy_rate: f32,
    pub idle_energy_rate: f32,
    pub recovery: f32,
    pub duration: f32,
    pub warmup: f32,
    pub needs_owner_animation: bool,
}

/// `equipment_compute_function_value`: Reach 0x14112B2A0, H4 0x141273670,
/// H2A 0x1412529D0. Halo 4 and H2A use jetpack height for `energy_burned`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquipmentCharge {
    pub on: f32,
    pub energy: f32,
    pub burned: f32,
}

pub(crate) const COUNTED_NAMES: [&str; 5] = ["age", "death", "on", "energy", "energy_burned"];

impl EquipmentDefinition {
    pub fn read(object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, game: GameId) -> Option<Self> {
        let (reach, named_abilities) = match game {
            GameId::HaloCe | GameId::Halo2 => return None,
            GameId::Halo3 | GameId::Halo3Odst => (false, false),
            GameId::HaloReach => (true, true),
            GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => (false, true),
        };
        let abilities = if named_abilities && !reach { object.elements("abilities") } else { vec![*object] };
        let timeout = abilities.iter().find_map(|ability| {
            ability.elements("proximity mine").first().map(|mine| mine.real("self destruct time"))
        });
        let ability = named_abilities.then(|| EquipmentAbility::read(object, &abilities, reach));
        if timeout.is_none() && ability.is_none() {
            return None;
        }
        // Reach's mine constructor is empty; the Tree of Life activates it.
        // Halo 4/H2A activate either; H3/ODST start a mine with no charges.
        let used_at_creation = ability.as_ref().map_or_else(|| object.int("charges") == 0, EquipmentAbility::starts);
        let damage = DamageExports::read(game, model);
        let depletion_update = timeout
            .filter(|_| used_at_creation && !damage.cannot_die)
            .and_then(expiry_tick)
            .filter(|&tick| ability.as_ref().is_none_or(|ability| ability.active_at(tick)))
            .map(|tick| tick + 1);
        let mine = timeout.map(|timeout| EquipmentMine { timeout, used_at_creation });
        let travel = object.holder_of("functions").map(|holder| holder.elements("functions")).unwrap_or_default()
            .into_iter().filter_map(|entry| {
                crate::math::function_definitions::tag_function_at(&entry, "default function")?;
                Some((FunctionName::of(entry.string_id("export name")), linear_travel(entry)))
            }).collect();
        Some(Self { damage, mine, depletion_update, travel, ability })
    }
}

impl EquipmentAbility {
    fn read(object: &TagStruct<'_>, rows: &[TagStruct<'_>], reach: bool) -> Self {
        let idle = Self {
            activates_itself: false,
            charges: 0,
            // Reach 0x14112C480 creates full; Halo 4 0x141274150 uses the tag.
            energy: if reach { 1.0 } else { object.real("initial energy") },
            minimum_energy: 0.0,
            activation_cost: 0.0,
            deactivation_cost: 0.0,
            warmup_end_costs: false,
            energy_rate: 0.0,
            idle_energy_rate: object.real("inactive energy rate"),
            recovery: object.real("energy recovery time"),
            duration: 0.0,
            warmup: 0.0,
            needs_owner_animation: false,
        };
        let [row] = rows else { return idle };
        let mines = row.elements("proximity mine").len();
        let trees = row.elements("tree of life").len();
        let other_ability = row.fields().any(|field| {
            !matches!(field.clean_name().as_ref(), "proximity mine" | "tree of life" | "override camera")
                && field.as_block().is_some_and(|block| !block.is_empty())
        });
        if !matches!((mines, trees), (1, 0 | 1) | (0, 1)) || other_ability
            || (!reach && object.has_flag("flags", "is removed from world on deactivation"))
            || row.real("movement speed domain") > 0.0001
        {
            return idle;
        }
        Self {
            activates_itself: !reach || trees == 1,
            charges: row.int("charges") as i32,
            minimum_energy: row.real("minimum activation energy"),
            activation_cost: row.real("activation energy cost"),
            deactivation_cost: row.real("deactivation energy cost"),
            warmup_end_costs: !reach && row.has_flag("secondary flags", "Deactivating during warmup will apply deactivation energy penalty"),
            energy_rate: row.real("active energy rate"),
            duration: row.real("duration"),
            warmup: row.real("warmup time"),
            needs_owner_animation: !row.string_id("activation animation").is_empty(),
            ..idle
        }
    }

    fn starts(&self) -> bool {
        self.activates_itself && self.charges != 0 && !self.needs_owner_animation
            && (self.energy >= self.minimum_energy || self.activation_cost > 0.0)
    }

    /// Before a mine checks its lifetime, the ability has already updated.
    /// Only duration and depletion can end it between creation and that check
    /// (Reach 0x14112D360, H4 tag_test 0x140F17E10).
    fn active_at(&self, tick: u32) -> bool {
        let ticks = |seconds| (seconds * MCC_TICK_RATE + 0.5) as u32;
        if self.duration >= 0.0 {
            let last = if self.duration <= 0.001 { 0 } else { ticks(self.duration).max(1) };
            if tick >= last {
                return false;
            }
        }
        let mut energy = (self.energy + self.activation_cost).clamp(0.0, 1.0);
        let warmup = ticks(self.warmup);
        if tick < warmup {
            return energy > 0.0;
        }
        // With zero energy, a warmup of at least one tick would have ended
        // the ability before a positive energy rate could refill it.
        if warmup != 0 && energy == 0.0 {
            return false;
        }
        let change = self.energy_rate * TICK_LENGTH;
        for _ in warmup..=tick {
            let next = (energy + change).clamp(0.0, 1.0);
            if next == 0.0 || next == energy {
                return next > 0.0;
            }
            energy = next;
        }
        true
    }
}

fn linear_travel(entry: TagStruct<'_>) -> Option<[f32; 2]> {
    let rows = entry.elements("interpolation");
    let travel = |row: TagStruct<'_>| {
        (row.read_enum_option("interpolation mode").as_deref() == Some("constant velocity"))
            .then(|| row.read_real("linear travel time")).flatten()
            .filter(|travel| travel.is_finite() && *travel >= 0.0)
    };
    match rows.as_slice() {
        [rise, fall] => Some([travel(*rise)?, travel(*fall)?]),
        [first, ..] => Some([travel(*first)?; 2]),
        [] => None,
    }
}

/// H3 0x1409D557A, ODST 0x140A792AA, Reach 0x141146AE0,
/// H2A 0x1412BE6A0, H4 tag_test 0x140F30880: strict comparison in f32.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expiry_keeps_the_game_comparison_and_zero_disables_it() {
        assert_eq!(expiry_tick(25.0), Some(1500));
        assert_eq!(expiry_tick(15.0), Some(900));
        assert_eq!(expiry_tick(0.0), None);
    }

    #[test]
    fn an_ability_that_runs_out_on_the_mine_tick_prevents_depletion() {
        let ability = EquipmentAbility {
            activates_itself: true, charges: -1, energy: 1.0, minimum_energy: 0.0,
            activation_cost: 0.0, deactivation_cost: 0.0, warmup_end_costs: false,
            energy_rate: 0.0, idle_energy_rate: 0.0, recovery: 0.0, duration: 15.0,
            warmup: 0.0, needs_owner_animation: false,
        };
        assert!(ability.starts());
        assert!(ability.active_at(899));
        assert!(!ability.active_at(900));
    }
}
