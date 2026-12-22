//! Which Wwise banks a scene has to have (Halo 4, H2AMP): the globals', the
//! level's and those its sounds name, in the order the game asks for them,
//! worked out from forms and pinned tags where the plan is made, so whoever
//! loads the banks reads no tag.
//!
//! A `.soundbank` tag lists alternatives and the bank loader picks one
//! (`BankPicker`). The game asks in this order (mission-recovery.md,
//! h2amp-mount.md, map-loading.md): the `sound globals`' Init, global and
//! extra banks and the campaign's or the multiplayer one, the scenario's
//! four slots, the zone set's cinematic bank; then a sound's own bank as it
//! is posted. Whoever loads must keep that order: of two banks that hold the
//! same object the first asked for gives it.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use blam_tags::{TagReferenceAt, TagStruct};

use crate::sound::sound_definitions::SoundDefinition;
use crate::sound::sound_media::wwise_package_dir;
use crate::sound::structure_sound::{ScenarioAcoustics, ScenarioSoundBank};
use crate::tag_files::Tags;

/// The banks a scene has to have, and where they are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankRequest {
    /// The kit's package folder ([`wwise_package_dir`]).
    pub packages: Arc<Path>,
    /// `None`: the kit's default language.
    pub language: Option<Arc<str>>,
    pub scope: BankScope,
    /// The rows of the globals' `Streaming pack files` in their order;
    /// `None` when there are none to read: then the packages the games ship
    /// are meant.
    pub packs: Option<Arc<[StreamingPack]>>,
}

/// How much of the packages a [`BankRequest`] asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BankScope {
    /// Every bank: the clip player, which may play any event, and a scene
    /// without a scenario or whose scenario names no bank.
    All,
    Demand {
        /// Wwise bank names, in the order they are asked for, each once.
        banks: Vec<Arc<str>>,
        /// What could not be found out, to be said and never guessed.
        unresolved: Vec<String>,
    },
}

/// One `Streaming pack files` row of the globals' `sound globals`
/// (`StreamingPackBlock`: `flags`, `Streaming pck file`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingPack {
    /// The package's file name under `sound/pc` (or the language folder).
    pub file: String,
    /// The row's flags name `Language pack`: localized lookup.
    pub language_pack: bool,
}

/// The banks of a scene: its scenario's rows for `zone_set` (`None`: no zone
/// set is active, as before the first switch) and every one of `sounds`' own.
/// `None` for a game without Wwise.
pub fn bank_request(
    tags: &Tags,
    language: Option<Arc<str>>,
    scenario: Option<&ScenarioAcoustics>,
    zone_set: Option<u32>,
    sounds: &mut dyn Iterator<Item = &SoundDefinition>,
) -> Option<BankRequest> {
    if !tags.rules().sound.wwise {
        return None;
    }
    let globals = tags.tag((b"matg", r"globals\globals"));
    let sound_globals = globals.as_ref().map(|globals| globals.root().block_containing("sound globals").and_then(|block| block.element(0)));
    let rows: &[ScenarioSoundBank] = scenario.map_or(&[], |scenario| scenario.sound_banks.as_slice());
    let scope = if rows.is_empty() {
        BankScope::All
    } else {
        let mut demand = Demand::default();
        match &sound_globals {
            Ok(Some(sound_globals)) => demand.globals(tags, sound_globals, rows.iter().any(|row| row.multiplayer)),
            Ok(None) => demand.unresolved("globals: no sound globals".to_owned()),
            Err(error) => demand.unresolved(format!("globals: {error}")),
        }
        demand.scenario(rows, zone_set);
        for bank in sounds.filter_map(|sound| sound.sound_bank.as_ref()) {
            if let Some(group) = bank.group {
                demand.bank(tags, TagReferenceAt { group, name: &bank.path });
            }
        }
        BankScope::Demand { banks: demand.banks, unresolved: demand.unresolved }
    };
    let packs = sound_globals.ok().flatten().map(|sound_globals| streaming_packs(&sound_globals)).filter(|packs| !packs.is_empty());
    let packages = wwise_package_dir(tags.kit().store().backend().root_directory_path()).into();
    Some(BankRequest { packages, language, scope, packs: packs.map(Arc::from) })
}

/// The banks asked for so far.
#[derive(Default)]
struct Demand {
    banks: Vec<Arc<str>>,
    /// Their names in lower case: asking again allocates no second row, the
    /// first stays (mission-recovery.md).
    asked: HashSet<String>,
    unresolved: Vec<String>,
    picker: BankPicker,
}

impl Demand {
    fn unresolved(&mut self, what: String) {
        // Many sounds name the same bank.
        if !self.unresolved.contains(&what) {
            self.unresolved.push(what);
        }
    }

    /// One of `names`. False when there is none.
    fn pick(&mut self, names: &[Arc<str>]) -> bool {
        let Some(name) = self.picker.pick(names) else { return false };
        if self.asked.insert(name.to_ascii_lowercase()) {
            self.banks.push(Arc::clone(name));
        }
        true
    }

    /// The `.soundbank` tag `reference` names.
    fn bank(&mut self, tags: &Tags, reference: TagReferenceAt<'_>) {
        let Ok(bank) = tags.tag(reference) else {
            self.unresolved(format!("{}.soundbank: not readable", reference.name));
            return;
        };
        if !self.pick(&soundbank_names(&bank.root())) {
            self.unresolved(format!("{}.soundbank: no bank names", reference.name));
        }
    }

    /// The banks every level has.
    fn globals(&mut self, tags: &Tags, sound_globals: &TagStruct<'_>, multiplayer: bool) {
        let mode = if multiplayer { "Multiplayer sound bank" } else { "Campaign sound bank" };
        for name in ["Init sound bank", "Global sound bank", "Extra sound bank", mode] {
            if let Some(reference) = sound_globals.reference(name) {
                self.bank(tags, reference);
            }
        }
    }

    /// The scenario's own, and those of `zone_set`.
    fn scenario(&mut self, rows: &[ScenarioSoundBank], zone_set: Option<u32>) {
        let active = zone_set.and_then(|index| 1u64.checked_shl(index)).unwrap_or(0);
        for row in rows {
            let wanted = row.zone_sets == u64::MAX || row.zone_sets & active != 0;
            // A multiplayer scenario without a bank has one row without
            // names, which only says that it is one.
            let says_multiplayer = row.multiplayer && rows.len() == 1;
            if wanted && !self.pick(&row.names) && !says_multiplayer {
                self.unresolved("scenario: a soundbank without bank names".to_owned());
            }
        }
    }
}

/// The bank loader's choice among a `.soundbank`'s alternatives
/// (`0x1406F9AE0`, mission-recovery.md): the generator steps to
/// `1664525 * seed + 1013904223` and gives the entry `(seed >> 16) % count`.
/// One generator serves a whole request.
///
/// The game seeds it from the clock and draws from it elsewhere too, so its
/// own choice differs from run to run. Here it starts at 0, so the same scene
/// always has the same banks. (H2AMP's loader was not traced.)
#[derive(Default)]
struct BankPicker {
    seed: u32,
}

impl BankPicker {
    /// `None` for an empty list, which draws nothing.
    fn pick<'a>(&mut self, names: &'a [Arc<str>]) -> Option<&'a Arc<str>> {
        if names.is_empty() {
            return None;
        }
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        names.get((self.seed >> 16) as usize % names.len())
    }
}

/// A `.soundbank` tag's `Sound bank list` names, in order.
fn soundbank_names(bank: &TagStruct<'_>) -> Vec<Arc<str>> {
    bank.elements("Sound bank list").iter().map(|row| row.string_id("Sound bank name")).filter(|name| !name.is_empty()).map(Arc::from).collect()
}

/// The `Streaming pack files` rows that name a file.
fn streaming_packs(sound_globals: &TagStruct<'_>) -> Vec<StreamingPack> {
    let rows = sound_globals.elements("Streaming pack files");
    let packs = rows.iter().map(|row| StreamingPack { file: row.string_id("Streaming pck file").trim().to_owned(), language_pack: row.has_flag("flags", "Language pack") });
    packs.filter(|pack| !pack.file.is_empty()).collect()
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;
    use blam_tags::{StringIdData, TagFieldData, TagFile};
    use blam_tags_definitions::runtime::TagReference;

    use super::*;
    use crate::tag_files::test_kits;

    fn names(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|&name| Arc::from(name)).collect()
    }

    /// A Halo 4 `.soundbank` that lists `names`.
    fn soundbank(names: &[&str]) -> TagFile {
        let path = blam_tags::test_kits::definitions_root().join("halo4_mcc").join("soundbank.json");
        let mut tag = TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        {
            let mut root = tag.root_mut();
            let mut list = root.field_mut("Sound bank list").expect("a soundbank has its list");
            let mut list = list.as_block_mut().expect("the list is a block");
            for (index, name) in names.iter().enumerate() {
                list.add_element();
                let mut row = list.element_mut(index).expect("the row just added");
                let name = StringIdData { string: (*name).to_owned() };
                assert!(row.field_mut("Sound bank name").expect("a name").set(TagFieldData::StringId(name)).is_ok());
            }
        }
        tag
    }

    fn sound(bank: &str) -> SoundDefinition {
        let mut sound = SoundDefinition::empty(r"sound\a", GameId::Halo4);
        sound.sound_bank = Some(TagReference { group: Some(u32::from_be_bytes(*b"sbnk")), path: bank.to_owned() });
        sound
    }

    fn slot(slot: &[&str], zone_sets: u64) -> ScenarioSoundBank {
        ScenarioSoundBank { names: names(slot), zone_sets, multiplayer: false }
    }

    /// mission-recovery.md: the generator is `1664525 * seed + 1013904223`
    /// and picks `(seed >> 16) % count`; an empty list draws nothing.
    #[test]
    fn a_bank_is_picked_by_the_loaders_generator() {
        let names: Vec<Arc<str>> = (0..5).map(|i| Arc::from(format!("vfx_explo_fore_large_{i}"))).collect();
        let mut picker = BankPicker::default();
        let first = picker.pick(&names).cloned();
        assert_eq!(picker.seed, 1_013_904_223);
        assert_eq!(first, names.get((1_013_904_223u32 >> 16) as usize % 5).cloned());
        assert!(picker.pick(&[]).is_none());
        assert_eq!(picker.seed, 1_013_904_223);
        let reached: HashSet<Option<Arc<str>>> = (0..20).map(|seed| BankPicker { seed }.pick(&names).cloned()).collect();
        assert_eq!(reached.len(), 5, "twenty seeds reach every entry (mission-recovery.md)");
    }

    #[test]
    fn a_scene_asks_for_its_banks_in_order_and_once() {
        let kit = test_kits::documents(GameId::Halo4, vec![(b"sbnk", r"banks\own", soundbank(&["Own"])), (b"sbnk", r"banks\level", soundbank(&["LEVEL"]))]);
        let acoustics = ScenarioAcoustics { sound_banks: vec![slot(&["level"], u64::MAX), slot(&["opening"], 1 << 3), slot(&["ending"], 1 << 4)], ..ScenarioAcoustics::default() };
        let sounds = [sound(r"banks\own"), sound(r"banks\level"), sound(r"banks\none"), sound(r"banks\none")];
        let request = bank_request(&kit.tags(), None, Some(&acoustics), Some(3), &mut sounds.iter()).expect("Halo 4 has Wwise");
        let BankScope::Demand { banks, unresolved } = request.scope else { panic!("a scenario with banks asks for its own") };
        assert_eq!(banks, names(&["level", "opening", "Own"]));
        assert_eq!(unresolved.len(), 2, "the globals and one bank tag: {unresolved:?}");
        assert_eq!(unresolved[1], r"banks\none.soundbank: not readable");
        assert_eq!(request.packs, None);
    }

    #[test]
    fn a_scene_without_named_banks_asks_for_all() {
        let kit = test_kits::documents(GameId::Halo4, Vec::new());
        let scope = |acoustics: Option<&ScenarioAcoustics>| bank_request(&kit.tags(), None, acoustics, None, &mut std::iter::empty()).map(|request| request.scope);
        assert_eq!(scope(None), Some(BankScope::All));
        assert_eq!(scope(Some(&ScenarioAcoustics::default())), Some(BankScope::All));
        let reach = test_kits::documents(GameId::HaloReach, Vec::new());
        assert_eq!(bank_request(&reach.tags(), None, None, None, &mut std::iter::empty()), None);
    }

    #[test]
    #[ignore = "reads the Halo 4 and H2AMP editing kits (BLAM_TEST_H4EK and BLAM_TEST_H2AEK)"]
    fn the_kits_globals_list_their_streaming_packs() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let request = bank_request(&kit.tags(), None, None, None, &mut std::iter::empty()).expect("Wwise kit");
            let rows = request.packs.expect("globals name streaming packs");
            for name in ["sfxstream.pck", "sfxbank.pck", "soundstream.pck", "soundbank.pck"] {
                assert!(rows.iter().any(|row| row.file.eq_ignore_ascii_case(name)), "{game:?}: missing {name} in {rows:?}");
            }
            assert!(rows.iter().any(|row| row.file.eq_ignore_ascii_case("soundbank.pck") && row.language_pack));
            assert!(rows.iter().any(|row| row.file.eq_ignore_ascii_case("sfxbank.pck") && !row.language_pack));
            if game == GameId::Halo2Amp {
                assert_eq!(rows.len(), 4);
                assert!(rows.first().is_some_and(|row| row.file.eq_ignore_ascii_case("soundstream.pck") && row.language_pack));
            }
        }
    }
}
