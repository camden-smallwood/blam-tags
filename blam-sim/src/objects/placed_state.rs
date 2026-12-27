//! What a placement says of its object's life: alive or placed dead, a
//! vehicle standing open or closed, and the damage a dead one shows.
//!
//! # Dead
//!
//! A unit placed with `dead` has its body and shield emptied while it is
//! made: Halo 2 S `0x9ECB30` → `0xA1E340`, Halo 3 S `0x14099AE00` (vehicles
//! through `0x14099E2C0`). That runs the damage sections of the model's `new
//! damage info` silently, so a dead brute has lost its armor and a dead
//! Flood combat form's chest is open:
//!
//! - the sections flagged `takes full dmg when object dies` (Halo 2 S
//!   `0xA18D80`, Halo 3 S `0x14099AE00`), in Halo 3 and ODST after those
//!   flagged `takes full dmg when shield depl` (S `0x14099B1A0`);
//! - of a section's `instant responses`, those whose threshold an empty
//!   section meets; Halo 3 picks the ones with `damage threshold` 0 (S
//!   `0x140993FC0`), each dropped by its `skip fraction`;
//! - each sets its region to its `new state` (Halo 2 S `0xA19590` →
//!   `0x9D3890`, Halo 3 S `0x140994C30`); a state only ever goes up;
//! - the region then draws the permutation that the variant names for the
//!   state (Halo 3 S `0x1405B6990`), the parent variant's where the variant
//!   names none (S `0x1405B63E0`). An empty name is no permutation: nothing
//!   is drawn.
//!
//! No model that Halo CE, Reach, Halo 4 or Halo 2 Anniversary place dead
//! changes a region.

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::game::game_rules::GameRules;
use crate::math::random_math::Random;
use crate::models::models::{ModelVariant, VariantRoll};
use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::Placement;

/// What a placement says of the object's life; the same rule in seven games.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacedState {
    pub life: Life,
    pub opening: Opening,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Life {
    #[default]
    Alive,
    PlacedDead,
}

/// How a placed vehicle stands. Bit 1 of its unit flags is `closed` in Halo
/// 2, 3 and ODST and `opened` in Reach, Halo 4 and Halo 2 Anniversary: set,
/// it turns the game's default round. Only vehicles read it; the same bit of
/// a biped does nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Opening {
    /// As the game rests every vehicle
    /// ([`VehicleRestRule::open_by_default`](crate::objects::object_rules::VehicleRestRule)).
    #[default]
    AsDefined,
    Closed,
    Opened,
}

impl Placement {
    /// What the placement says of the object's life in `game`.
    pub fn state(&self, game: GameId) -> PlacedState {
        let life = if self.flags.dead { Life::PlacedDead } else { Life::Alive };
        let by_default = GameRules::of(Some(game)).objects.vehicles.open_by_default;
        let opening = match self.flags.stands_open.filter(|_| self.kind == ObjectType::Vehicle) {
            Some(open) if open == by_default => Opening::AsDefined,
            Some(true) => Opening::Opened,
            Some(false) => Opening::Closed,
            None => Opening::AsDefined,
        };
        PlacedState { life, opening }
    }
}

/// What a dead object changes, by game (`GameRules::objects.dead`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeadRules {
    /// Whether a dead biped keeps its shadow (Halo 2, Halo 3 and ODST: no).
    pub biped_shadow: bool,
    /// Factor on how far its shadow reaches (Reach 0.3).
    pub shadow_reach: f32,
    /// Factor on the distance at which its shadow fades (Halo 4, Halo 2
    /// Anniversary 3).
    pub shadow_fade: f32,
    /// Factor on the distance at which the object itself fades (Halo 3, ODST
    /// 3.125; Reach, Halo 4, Halo 2 Anniversary 1.5).
    pub fade_distance: f32,
}

/// A region's damage state, in the order it can only go up in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DamageState {
    Default,
    MinorDamage,
    MediumDamage,
    MajorDamage,
    Destroyed,
}

impl DamageState {
    const ALL: [Self; 5] = [Self::Default, Self::MinorDamage, Self::MediumDamage, Self::MajorDamage, Self::Destroyed];

    /// The tags' name of it, in every game.
    const fn option(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::MinorDamage => "minor damage",
            Self::MediumDamage => "medium damage",
            Self::MajorDamage => "major damage",
            Self::Destroyed => "destroyed",
        }
    }

    fn of(option: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|state| option.eq_ignore_ascii_case(state.option()))
    }
}

/// How a game's damage sections run on an object placed dead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeathSections {
    /// No region changes.
    None,
    /// Halo 2: the sections of the body.
    Body,
    /// Halo 3, ODST: the shield's, then the body's; responses of threshold 0.
    ShieldThenBody,
}

impl DeathSections {
    fn of(game: GameId) -> Self {
        match game {
            GameId::Halo2 => Self::Body,
            GameId::Halo3 | GameId::Halo3Odst => Self::ShieldThenBody,
            GameId::HaloCe | GameId::Halo2Amp | GameId::HaloReach | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::None,
        }
    }
}

const BODY_SECTION: &str = "takes full dmg when object dies";
const SHIELD_SECTION: &str = "takes full dmg when shield depl";

/// The damage state that dying puts each region of `variant` in, in the
/// variant's order, by the state's name (`destroyed`); `None` where nothing
/// changes the region. `model` is the root of the object's `hlmt`. A `skip
/// fraction` is drawn from `roll`, so one object always loses the same parts;
/// [`VariantRoll::Likeliest`] drops what is dropped more often than not.
/// What a region draws then is `region_in_state`'s.
pub fn dead_region_states(model: &TagStruct<'_>, variant: Option<&ModelVariant>, roll: VariantRoll, game: GameId) -> Vec<Option<String>> {
    let Some(variant) = variant else { return Vec::new() };
    let mut states: Vec<Option<DamageState>> = vec![None; variant.regions.len()];
    let sections: Vec<TagStruct<'_>> = model.elements("new damage info").iter().flat_map(|info| info.elements("damage sections")).collect();
    let order: Vec<&TagStruct<'_>> = match DeathSections::of(game) {
        DeathSections::None => Vec::new(),
        DeathSections::Body => sections.iter().filter(|s| s.has_flag("flags", BODY_SECTION)).collect(),
        DeathSections::ShieldThenBody => {
            let of_shield = |s: &&TagStruct<'_>| s.has_flag("flags", SHIELD_SECTION);
            let of_body = |s: &&TagStruct<'_>| !s.has_flag("flags", SHIELD_SECTION) && s.has_flag("flags", BODY_SECTION);
            sections.iter().filter(of_shield).chain(sections.iter().filter(of_body)).collect()
        }
    };
    let mut random = match roll {
        VariantRoll::Likeliest => None,
        VariantRoll::Seeded(seed) => Some(Random::seeded(&[seed, u32::from_be_bytes(*b"dead")])),
    };
    for response in order.iter().flat_map(|section| section.elements("instant responses")) {
        let threshold = response.real("damage threshold");
        let met = match DeathSections::of(game) {
            DeathSections::None => false,
            DeathSections::Body => threshold >= 0.0,
            DeathSections::ShieldThenBody => threshold == 0.0,
        };
        if !met || skipped(response.real("skip fraction"), random.as_mut()) {
            continue;
        }
        let mut set = |region: &str, state: &str| {
            let (Some(at), Some(state)) = (variant.regions.iter().position(|r| !region.is_empty() && r.name.eq_ignore_ascii_case(region)), DamageState::of(state)) else {
                return;
            };
            states[at] = states[at].max(Some(state));
        };
        set(response.string_id("region"), &response.option("new state"));
        if DeathSections::of(game) == DeathSections::ShieldThenBody {
            set(response.string_id("region (secondary)"), &response.option("new state (secondary)"));
        }
    }
    states.into_iter().map(|state| state.map(|state| state.option().to_owned())).collect()
}

/// Whether a response is dropped: `skip fraction` 0 always fires, 1 never.
/// Only a fraction between draws a number.
fn skipped(fraction: f32, random: Option<&mut Random>) -> bool {
    if fraction <= 0.0 || fraction >= 1.0 {
        return fraction >= 1.0;
    }
    random.map_or(fraction > 0.5, |random| random.unit() < fraction)
}

/// What region `region` of the variant called `variant` draws in the damage
/// state called `state`, when it stands with permutation `drawn` (`None`: it
/// draws nothing). `Some(None)`: nothing is drawn. `None`: the region keeps
/// what it draws, since it stands in that state or a higher one already, or
/// neither the variant nor its parents know the state.
pub(crate) fn region_in_state(model: &TagStruct<'_>, variant: &str, region: &str, drawn: Option<&str>, state: &str) -> Option<Option<String>> {
    let wanted = DamageState::of(state)?;
    let variants = model.elements("variants");
    let own = variants.iter().position(|v| v.string_id("name").eq_ignore_ascii_case(variant))?;
    // The entries of the region, the variant's own first, then what each
    // parent variant adds (at most one round through all of them).
    let mut entries: Vec<TagStruct<'_>> = Vec::new();
    let mut at = Some(own);
    for _ in 0..variants.len() {
        let Some(named) = at.and_then(|v| variants.get(v)).and_then(|v| v.elements("regions").into_iter().find(|r| r.string_id("region name").eq_ignore_ascii_case(region))) else {
            break;
        };
        entries.extend(named.elements("permutations"));
        at = named.index("parent variant");
    }
    let names = |entry: &TagStruct<'_>| {
        let name = drawn.unwrap_or("");
        entry.string_id("permutation name").eq_ignore_ascii_case(name) || entry.elements("states").iter().any(|s| s.string_id("permutation name").eq_ignore_ascii_case(name))
    };
    let chosen = entries.iter().find(|entry| names(entry)).or(entries.first())?.string_id("permutation name");
    // An entry's states, with those its parents' entries of the same name add.
    let states: Vec<TagStruct<'_>> = entries.iter().filter(|e| e.string_id("permutation name").eq_ignore_ascii_case(chosen)).flat_map(|e| e.elements("states")).collect();
    let state_of = |s: &TagStruct<'_>| DamageState::of(&s.option("state"));
    let stands_in = states.iter().find(|s| s.string_id("permutation name").eq_ignore_ascii_case(drawn.unwrap_or(""))).and_then(state_of).unwrap_or(DamageState::Default);
    if stands_in >= wanted {
        return None;
    }
    let named = states.iter().find(|s| state_of(s) == Some(wanted))?.string_id("permutation name");
    Some((!named.is_empty()).then(|| named.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits;

    fn standing(kind: ObjectType, stands_open: Option<bool>, game: GameId) -> Opening {
        let mut placement = crate::objects::object_placement::tests::placement(kind);
        placement.flags.stands_open = stands_open;
        placement.state(game).opening
    }

    #[test]
    fn a_vehicle_says_only_what_differs_from_its_game() {
        // Halo 2 to ODST rest a vehicle open, Reach on closed.
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            assert_eq!(standing(ObjectType::Vehicle, Some(true), game), Opening::AsDefined);
            assert_eq!(standing(ObjectType::Vehicle, Some(false), game), Opening::Closed);
        }
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(standing(ObjectType::Vehicle, Some(false), game), Opening::AsDefined);
            assert_eq!(standing(ObjectType::Vehicle, Some(true), game), Opening::Opened);
        }
        assert_eq!(standing(ObjectType::Vehicle, None, GameId::HaloCe), Opening::AsDefined);
        assert_eq!(standing(ObjectType::Biped, Some(true), GameId::HaloReach), Opening::AsDefined);
    }

    #[test]
    fn a_skip_fraction_of_zero_fires_and_one_never_does() {
        let mut random = Random(7);
        assert!(!skipped(0.0, Some(&mut random)));
        assert!(skipped(1.0, Some(&mut random)));
        assert_eq!(random, Random(7), "neither draws a number");
        let dropped = (0..1000).filter(|_| skipped(0.25, Some(&mut random))).count();
        assert!((200..300).contains(&dropped), "{dropped} of 1000 dropped");
    }

    /// The model of `path` and what the regions of `variant` turn into.
    fn dead(game: GameId, path: &str, variant: &str) -> Option<Vec<(String, Option<Option<String>>)>> {
        let kit = test_kits::kit(game)?;
        let tags = kit.tags();
        let model = tags.tag((b"hlmt", path)).expect("the model reads");
        let regions = model.root().elements("variants").iter().find(|v| v.string_id("name") == variant).expect("the variant").elements("regions");
        let named = ModelVariant {
            name: variant.to_owned(),
            regions: regions.iter().map(|r| crate::models::models::VariantRegion { name: r.string_id("region name").to_owned(), ..Default::default() }).collect(),
            ..ModelVariant::default()
        };
        let states = dead_region_states(&model.root(), Some(&named), VariantRoll::Likeliest, game);
        let drawn = |region: &TagStruct<'_>| region.elements("permutations").first().map(|p| p.string_id("permutation name").to_owned());
        Some(
            regions
                .iter()
                .zip(states)
                .map(|(region, state)| {
                    let name = region.string_id("region name");
                    (name.to_owned(), state.and_then(|state| region_in_state(&model.root(), variant, name, drawn(region).as_deref(), &state)))
                })
                .collect(),
        )
    }

    #[test]
    #[ignore = "needs a Halo 2 editing kit"]
    fn kit_a_dead_combat_form_has_an_open_chest() {
        let Some(regions) = dead(GameId::Halo2, r"objects\characters\floodcombat_elite\floodcombat_elite", "standard") else { return };
        let torso = regions.iter().find(|(name, _)| name == "torso").expect("a torso");
        assert_eq!(torso.1, Some(Some("destroyed".to_owned())));
    }

    #[test]
    #[ignore = "needs a Halo 3 editing kit"]
    fn kit_a_dead_brute_has_lost_its_armor() {
        let Some(regions) = dead(GameId::Halo3, r"objects\characters\brute\brute", "minor") else { return };
        for region in ["armor", "helmet"] {
            let of = regions.iter().find(|(name, _)| name == region).expect("the region");
            assert_eq!(of.1, Some(None), "{region} draws nothing");
        }
    }
}
