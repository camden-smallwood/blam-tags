//! What each game's MCC Sapien does to a tag when it loads one, step by step,
//! and where our code does it.
//!
//! A game has one table ([`LoadSteps`]) with a row for each step that concerns
//! what we draw, play or show, including HUD definitions. Steps solely for AI,
//! multiplayer rules, and saved games are outside this table. A struct that
//! several groups share stands at the first of them.
//!
//! Only a step that deletes elements, or that more than one of our definitions
//! reads the result of, changes the tag itself ([`Verdict::Tag`]); every other
//! step is a function called where the definition is built. A field such a step
//! writes is read from the definition only: in the raw tag it is what the tool
//! last happened to store.

mod h2a;
mod halo1;
mod halo2;
mod halo3;
mod halo4;
mod odst;
mod reach;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::tag_files::tag_group_table::TagGroupTable;
use blam_tags::tag_files::tag_key::TagHandle;
use blam_tags::tag_files::tag_load_error::TagLoadError;

use super::{TagAddress, Tags};

/// One row of a game's table: one step Sapien runs when it loads a tag of
/// this group.
pub struct LoadStep {
    pub group: [u8; 4],
    /// Empty: the group's own step. Otherwise the block or struct in the group
    /// it belongs to (path without indices).
    pub part: &'static str,
    /// In that game's MCC Sapien.
    pub address: u64,
    pub verdict: Verdict,
}

/// What our code does about a step.
#[derive(Clone, Copy)]
pub enum Verdict {
    /// Changes a copy of the tag. For small tags only.
    Tag(StepFn),
    /// Done where this definition is built, because the tag is big or its file
    /// has no such field. The text names type and function.
    Form(&'static str),
    /// Writes nothing we read. The text records its relevant behavior.
    NoEffect(&'static str),
    /// A known gap. A development build names it when such a tag is loaded.
    Open(&'static str),
}

/// Lives beside the type it finishes, named `<what>_postprocess`, with the
/// address in its comment. Must not panic; a field the file does not have is
/// left alone. Runs exactly once per finished tag.
pub type StepFn = fn(&mut TagFile, &LoadStepContext<'_>);

/// What a step may ask while it changes its tag.
pub struct LoadStepContext<'a> {
    game: GameId,
    tags: &'a Tags,
}

impl LoadStepContext<'_> {
    pub fn game(&self) -> GameId {
        self.game
    }

    /// Another tag as stored. Its version or absence is an input of the
    /// finished tag. A step that needs another *finished* tag is a `Form`.
    pub fn raw<'t>(&self, tag: impl Into<TagAddress<'t>>) -> Result<TagHandle, TagLoadError> {
        self.tags.raw(tag)
    }

    pub fn note(&self, note: impl Into<Arc<str>>) {
        self.tags.note(note);
    }
}

impl<'a> LoadStepContext<'a> {
    pub(crate) fn new(game: GameId, tags: &'a Tags) -> Self {
        Self { game, tags }
    }
}

/// One game's steps and the order its parents run in.
pub struct LoadSteps {
    /// Within a group in the order Sapien runs them: blocks and structs inside
    /// out first, the group's own step last.
    pub rows: &'static [LoadStep],
    pub order: ParentOrder,
}

impl LoadSteps {
    pub const HALO1: Self = halo1::STEPS;
    pub const HALO2: Self = halo2::STEPS;
    pub const HALO3: Self = halo3::STEPS;
    pub const ODST: Self = odst::STEPS;
    pub const REACH: Self = reach::STEPS;
    pub const HALO4: Self = halo4::STEPS;
    pub const H2A: Self = h2a::STEPS;
    /// A game whose Sapien does not exist or was not read: tags stay as stored.
    pub const PLAIN: Self = Self { rows: &[], order: ParentOrder::ParentsFirst };
}

/// Which of a tag's groups has its steps run first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParentOrder {
    /// biped, unit, object: Halo CE (`0x499980`), Halo 2 (`0x564F30`).
    OwnGroupFirst,
    /// object, unit, biped: Halo 3, ODST, Reach, Halo 4, Halo 2 Anniversary.
    ParentsFirst,
}

/// The finished tag. `raw` itself when the group and its parents have no `Tag`
/// row.
pub(crate) fn run(steps: &LoadSteps, table: &TagGroupTable, raw: &TagHandle, cx: &LoadStepContext<'_>) -> Arc<TagFile> {
    let mut finished: Option<TagFile> = None;
    for group in groups_in_order(steps.order, table, raw.key.group) {
        for step in steps.rows.iter().filter(|step| u32::from_be_bytes(step.group) == group) {
            match step.verdict {
                Verdict::Tag(change) => change(finished.get_or_insert_with(|| TagFile::clone(&raw.tag)), cx),
                Verdict::Open(gap) => name_gap(cx.game, step, gap),
                Verdict::Form(_) | Verdict::NoEffect(_) => {}
            }
        }
    }
    finished.map_or_else(|| Arc::clone(&raw.tag), Arc::new)
}

/// `group` and its ancestors in the order their steps run.
fn groups_in_order(order: ParentOrder, table: &TagGroupTable, group: u32) -> Vec<u32> {
    let mut groups = vec![group];
    groups.extend(table.ancestors(group));
    match order {
        ParentOrder::OwnGroupFirst => {}
        ParentOrder::ParentsFirst => groups.reverse(),
    }
    groups
}

/// In a development build: says once for each row that a tag was loaded whose
/// step we do not do.
fn name_gap(game: GameId, step: &LoadStep, gap: &str) {
    static NAMED: Mutex<BTreeSet<(&str, u64, &str)>> = Mutex::new(BTreeSet::new());
    if !cfg!(debug_assertions) {
        return;
    }
    if NAMED.lock().unwrap_or_else(PoisonError::into_inner).insert((game.as_str(), step.address, step.part)) {
        let group = blam_tags::tag_files::tag_fields::format_group_tag(u32::from_be_bytes(step.group));
        eprintln!("load step not done: {} {group} {} {:#x}: {gap}", game.as_str(), step.part, step.address);
    }
}

/// A row whose function changes the tag.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "lets the const load-step tables use four-byte group literals directly")]
const fn tag(group: &[u8; 4], part: &'static str, address: u64, change: StepFn) -> LoadStep {
    LoadStep { group: *group, part, address, verdict: Verdict::Tag(change) }
}

/// A row done in a definition.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "lets the const load-step tables use four-byte group literals directly")]
const fn form(group: &[u8; 4], part: &'static str, address: u64, function: &'static str) -> LoadStep {
    LoadStep { group: *group, part, address, verdict: Verdict::Form(function) }
}

/// A row that writes nothing we read.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "lets the const load-step tables use four-byte group literals directly")]
const fn no_effect(group: &[u8; 4], part: &'static str, address: u64, writes: &'static str) -> LoadStep {
    LoadStep { group: *group, part, address, verdict: Verdict::NoEffect(writes) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAMES: [(GameId, LoadSteps); 7] = [
        (GameId::HaloCe, LoadSteps::HALO1),
        (GameId::Halo2, LoadSteps::HALO2),
        (GameId::Halo3, LoadSteps::HALO3),
        (GameId::Halo3Odst, LoadSteps::ODST),
        (GameId::HaloReach, LoadSteps::REACH),
        (GameId::Halo4, LoadSteps::HALO4),
        (GameId::Halo2Amp, LoadSteps::H2A),
    ];

    fn groups(game: GameId) -> Arc<TagGroupTable> {
        TagGroupTable::for_definitions(&blam_tags::test_kits::definitions_root(), game)
    }

    #[test]
    fn a_biped_runs_its_parents_steps_in_the_order_of_its_game() {
        let [biped, unit, object] = [b"bipd", b"unit", b"obje"].map(|group| u32::from_be_bytes(*group));
        for (game, steps) in &GAMES {
            let own_first = matches!(game, GameId::HaloCe | GameId::Halo2);
            let expected = if own_first { [biped, unit, object] } else { [object, unit, biped] };
            assert_eq!(groups_in_order(steps.order, &groups(*game), biped), expected, "{game:?}");
        }
    }

    /// A row under a wrong code would never be asked for.
    #[test]
    fn every_row_names_a_group_of_its_game() {
        for (game, steps) in &GAMES {
            let groups = groups(*game);
            for step in steps.rows {
                assert!(groups.group(u32::from_be_bytes(step.group)).is_some(), "{game:?} {:?} {:#x}", step.group.escape_ascii().to_string(), step.address);
            }
        }
    }
}
