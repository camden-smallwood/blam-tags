//! Tags read through a provider: raw and uncached through `BackendTags`, one
//! block decoded without the rest of the tag (`decode_block`,
//! `decode_struct_at`), and a cache over a provider that reads each tag once
//! until it is forgotten.
//!
//! Kit from `BLAM_TEST_H3EK` (the kit root), through
//! `blam_tags::test_kits::kit_tags`.

use std::cell::Cell;
use std::rc::Rc;

use blam_sim::tag_files::{BackendTags, TagCache, TagLoadError, TagProvider, decode_block, decode_struct_at};
use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags_definitions::scenario::scenario_definitions::{ScenarioStructureBspReference, ScenarioZoneSet};

const GUARDIAN: &str = "levels\\multi\\guardian\\guardian";

/// A kit folder that counts its reads.
struct Counting {
    inner: BackendTags,
    reads: Rc<Cell<usize>>,
}

impl TagProvider for Counting {
    fn game(&self) -> GameId {
        self.inner.game()
    }

    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        self.reads.set(self.reads.get() + 1);
        self.inner.read_tag(group, path)
    }
}

#[test]
fn a_block_decodes_alone_and_matches_the_raw_block() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else {
        return;
    };
    let mut kit = BackendTags::kit_folder(GameId::Halo3, tags, definitions_root());
    let tag = kit.read_tag("scenario", GUARDIAN).unwrap();
    let root = tag.root();

    let (zone_sets, report) = decode_block::<ScenarioZoneSet>(root, "zone sets", GameId::Halo3);
    let (bsps, _) = decode_block::<ScenarioStructureBspReference>(root, "structure bsps", GameId::Halo3);
    let raw = |block: &str| root.field_path(block).and_then(|f| f.as_block()).map_or(0, |b| b.len());
    eprintln!("guardian: {} zone sets, {} structure bsps; missing fields: {:?}", zone_sets.len(), bsps.len(), report.missing);
    assert!(!zone_sets.is_empty() && !bsps.is_empty());
    assert_eq!(zone_sets.len(), raw("zone sets"));
    assert_eq!(bsps.len(), raw("structure bsps"));

    // One element by path; past the block's end there is none.
    assert!(decode_struct_at::<ScenarioZoneSet>(root, "zone sets[0]", GameId::Halo3).is_some());
    let past = format!("zone sets[{}]", zone_sets.len());
    assert!(decode_struct_at::<ScenarioZoneSet>(root, &past, GameId::Halo3).is_none());

    // The disagreeing case: a block the tag lacks decodes to nothing and is
    // reported missing.
    let (none, report) = decode_block::<ScenarioZoneSet>(root, "no such block", GameId::Halo3);
    assert!(none.is_empty());
    assert_eq!(report.missing.get("no such block"), Some(&1));
}

#[test]
fn the_cache_reads_a_tag_once_until_it_is_forgotten() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else {
        return;
    };
    let reads = Rc::new(Cell::new(0));
    let provider = Counting { inner: BackendTags::kit_folder(GameId::Halo3, tags, definitions_root()), reads: reads.clone() };
    let mut cache = TagCache::with_provider(Box::new(provider), definitions_root());

    let first = cache.load("scenario", GUARDIAN).unwrap();
    let again = cache.load("scenario", GUARDIAN).unwrap();
    assert!(Rc::ptr_eq(&first, &again));
    assert_eq!(reads.get(), 1, "a kept tag is read once");

    // Transient reads and raw reads go to the provider every time, and keep
    // nothing.
    cache.load_transient("scenario", GUARDIAN).unwrap();
    cache.read_tag("scenario", GUARDIAN).unwrap();
    assert_eq!(reads.get(), 3);
    assert!(Rc::ptr_eq(&first, &cache.load("scenario", GUARDIAN).unwrap()));
    assert_eq!(reads.get(), 3);

    // The disagreeing case: forgotten, it is read again as a new tag.
    cache.forget("scenario", &GUARDIAN.to_ascii_uppercase());
    let reloaded = cache.load("scenario", GUARDIAN).unwrap();
    assert!(!Rc::ptr_eq(&first, &reloaded));
    assert_eq!(reads.get(), 4);
    eprintln!("guardian: {} provider reads", reads.get());
}
