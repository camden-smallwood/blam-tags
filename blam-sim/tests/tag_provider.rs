//! Tags read raw through `BackendTags`, one
//! block decoded without the rest of the tag (`decode_block`,
//! `decode_struct_at`), and a cache over it that reads each tag once
//! until it is forgotten.
//!
//! Kit from `BLAM_TEST_H3EK` (the kit root), through
//! `blam_tags::test_kits::kit_tags`.

use std::rc::Rc;

use blam_sim::tag_files::{BackendTags, TagCache, decode_block, decode_struct_at};
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags_definitions::scenario::scenario_definitions::{ScenarioStructureBspReference, ScenarioZoneSet};

const GUARDIAN: &str = "levels\\multi\\guardian\\guardian";

#[test]
fn a_block_decodes_alone_and_matches_the_raw_block() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else {
        return;
    };
    let kit = BackendTags::kit_folder(GameId::Halo3, tags, definitions_root());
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
    let mut cache = TagCache::with_tags(BackendTags::kit_folder(GameId::Halo3, tags, definitions_root()), definitions_root());
    let reads = |cache: &TagCache| cache.tags().read_count();

    let first = cache.load("scenario", GUARDIAN).unwrap();
    let again = cache.load("scenario", GUARDIAN).unwrap();
    assert!(Rc::ptr_eq(&first, &again));
    assert_eq!(reads(&cache), 1, "a kept tag is read once");

    // Transient reads and raw reads go to the provider every time, and keep
    // nothing.
    cache.load_transient("scenario", GUARDIAN).unwrap();
    cache.tags().read_tag("scenario", GUARDIAN).unwrap();
    assert_eq!(reads(&cache), 3);
    assert!(Rc::ptr_eq(&first, &cache.load("scenario", GUARDIAN).unwrap()));
    assert_eq!(reads(&cache), 3);

    // The disagreeing case: forgotten, it is read again as a new tag.
    cache.forget("scenario", &GUARDIAN.to_ascii_uppercase());
    let reloaded = cache.load("scenario", GUARDIAN).unwrap();
    assert!(!Rc::ptr_eq(&first, &reloaded));
    assert_eq!(reads(&cache), 4);
    eprintln!("guardian: {} provider reads", reads(&cache));
}
