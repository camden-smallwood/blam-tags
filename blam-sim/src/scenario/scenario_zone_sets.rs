//! Zone sets: Sapien's postprocess and its initial selection (Ares
//! `scenario/scenario_zone_sets.cpp`). Halo CE and Halo 2 have no zone sets:
//! BSP 0.

use std::sync::Arc;

use crate::scenario::scenario::{ScenarioModel, ZoneSet};
use crate::scenario::scenario_constants::{BspIndex, BspMask, ZoneSetIndex};
use blam_tags::game::GameFamily;

/// Whose zone-set postprocess to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneSetMode {
    /// Sapien's, on an editor load.
    Editor,
    /// The cache build's.
    Cache,
}

/// What a level shows: a zone set's BSPs, or one BSP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BspSelection {
    ZoneSet(ZoneSetIndex),
    SingleBsp(BspIndex),
}

impl BspSelection {
    /// The zone set's name or the BSP's tag basename. An unnamed entry
    /// has an empty name; an index outside the scenario has no entry.
    pub fn name(self, scenario: &ScenarioModel) -> Option<&str> {
        match self {
            Self::ZoneSet(i) => Some(&scenario.zone_sets.get(usize::from(i))?.name),
            Self::SingleBsp(i) => {
                let bsp = scenario.bsps.get(usize::from(i))?;
                Some(bsp.structure.as_ref().and_then(|r| r.path.rsplit(['\\', '/']).next()).unwrap_or_default())
            }
        }
    }
}

/// The zone-set postprocess for `mode`: a scenario with no valid set gets one
/// set per BSP.
///
/// `scenario_postprocess_zone_sets` (H3 Sapien S `0x1403ECA60`; ODST M
/// `0x1404EA6D0`; Reach faux `scenario_definitions.cpp:339-404`):
///
/// 1. every set's BSP mask loses bits past the scenario's BSPs and bits of a
///    BSP whose reference is NONE;
/// 2. sets left with no BSP are removed, and so are sets the postprocess
///    generated before (`interal zone set`, 0x4);
/// 3. only for a cache build: `debug purposes only` (0x2) sets, sets named
///    `all`, and sets holding every BSP whose name has the word `all` are
///    removed;
/// 4. if none is left, one set per valid BSP is created, named after the
///    BSP, flagged internal.
///
/// The Reach and Halo 4 editors keep every authored set (5-reach §B1); the
/// generated ones are not authored, so the same rule serves them. Halo CE
/// and Halo 2 have no zone sets: nothing changes. Each set's PVS index is
/// left as stored.
pub fn scenario_postprocess_zone_sets(m: &mut ScenarioModel, mode: ZoneSetMode) {
    if matches!(m.family, GameFamily::Halo1 | GameFamily::Halo2) {
        return;
    }
    let valid = valid_bsps(m);
    let zone_sets = Arc::make_mut(&mut m.zone_sets);
    for z in zone_sets.iter_mut() {
        z.bsps = BspMask(z.bsps.0 & valid.0);
    }
    zone_sets.retain(|z| {
        if z.bsps.is_empty() || z.internal {
            return false;
        }
        if mode == ZoneSetMode::Cache && (z.debug_purposes_only || z.name.eq_ignore_ascii_case("all") || (z.bsps == valid && has_word_all(&z.name))) {
            return false;
        }
        true
    });
    if zone_sets.is_empty() {
        for b in valid.iter() {
            let name = m.bsps[b as usize]
                .structure
                .as_ref()
                .map(|r| r.path.rsplit('\\').next().unwrap_or(&r.path).to_owned())
                .unwrap_or_default();
            zone_sets.push(ZoneSet { name, bsps: BspMask::single(b), internal: true, ..ZoneSet::default() });
        }
    }
}

/// The scenario's BSPs whose reference names a tag.
fn valid_bsps(m: &ScenarioModel) -> BspMask {
    let mut mask = BspMask::EMPTY;
    for (i, b) in m.bsps.iter().enumerate().take(32) {
        if b.structure.is_some() {
            mask = mask.with(i as u8);
        }
    }
    mask
}

/// `all` as a whole word: delimited by the string's ends or by anything but
/// a letter or digit (`set_all`, `all bsps`, not `hallway`).
fn has_word_all(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    lower.match_indices("all").any(|(i, _)| {
        let before = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let after = i + 3 >= bytes.len() || !bytes[i + 3].is_ascii_alphanumeric();
        before && after
    })
}

/// What Sapien selects on open: zone set 0; Halo CE and Halo 2, BSP 0.
///
/// - Halo CE: the scenario load calls `load_structure_bsp(0)` (S `0x4B33A0`).
/// - Halo 2: `scenario_load_initial_structure_bsp(options+688)` with the
///   option zeroed by `game_options_new` (S `0x5BEBD0`, `0x5E89F0`).
/// - Halo 3: `main_game_start` clamps `initial_zone_set_index`, zero at start
///   (S `0x140417ED0`). ODST, Reach and Halo 4 take the zone set the options
///   name, 0 when none matches (ODST A `main/main_game.cpp:1692`, Reach X
///   `0x82D19780`, H4 X `0x82FCB980`); Sapien's own choice is not in those
///   builds, so zone set 0 is the shared default.
///
/// Call after [`scenario_postprocess_zone_sets`]. A scenario with no zone
/// set (and no BSP to make one from) selects BSP 0.
pub fn sapien_initial_selection(m: &ScenarioModel) -> BspSelection {
    match m.family {
        GameFamily::Halo1 | GameFamily::Halo2 => BspSelection::SingleBsp(0),
        GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 if m.zone_sets.is_empty() => BspSelection::SingleBsp(0),
        GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => BspSelection::ZoneSet(0),
    }
}

/// The BSPs a selection makes active: a zone set's mask (only BSPs the
/// scenario has), or the one BSP; nothing for an index out of range.
pub fn active_bsps(m: &ScenarioModel, s: BspSelection) -> BspMask {
    let valid = valid_bsps(m);
    match s {
        BspSelection::ZoneSet(i) => m.zone_sets.get(i as usize).map_or(BspMask::EMPTY, |z| BspMask(z.bsps.0 & valid.0)),
        BspSelection::SingleBsp(b) => BspMask(BspMask::single(b).0 & valid.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_is_a_whole_word() {
        assert!(has_word_all("all"));
        assert!(has_word_all("set_all"));
        assert!(has_word_all("ALL BSPS"));
        // The disagreeing cases: `all` inside a word.
        assert!(!has_word_all("hallway"));
        assert!(!has_word_all("allies"));
    }
}
