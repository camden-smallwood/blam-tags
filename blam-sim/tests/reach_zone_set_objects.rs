//! Reach's zone-set object creation on a real level (MCC Sapien S
//! `0x1410970B0`, attach pass S `0x14109B1A0`): a placement whose `can
//! attach to bsp flags` name only BSPs the zone set does not load is not
//! created; one in a loaded BSP is.
//!
//! m20 has one zone set per BSP: `zoneset_000` (BSP 0) and `zoneset_002`
//! (BSP 1). The placements created for BSP 1 alone, by their flags, must be
//! absent from BSP 0's set, and the other way round. Kit from
//! `BLAM_TEST_HREK`. Release only.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::physics::collisions::BspPointQuery;
use blam_sim::scenario::scenario_constants::BspMask;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const M20: &str = "levels\\solo\\m20\\m20";

fn zone_set(level: &Level, name: &str) -> u16 {
    level.scenario.zone_sets.iter().position(|z| z.name.eq_ignore_ascii_case(name)).unwrap_or_else(|| panic!("m20 has {name}")) as u16
}

/// The placements `level` created, by placement index.
fn created(level: &Level) -> Vec<u32> {
    level.objects.iter().map(|c| c.placement).collect()
}

#[test]
fn reach_objects_of_an_unloaded_bsp_are_not_created() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let mut k = BackendTags::kit_folder(GameId::HaloReach, tags, definitions_root());
    let first = level_load(&mut k, M20, None, &CreationOptions::default()).expect("m20 loads");
    let (z0, z2) = (zone_set(&first, "zoneset_000"), zone_set(&first, "zoneset_002"));
    let bsp0 = level_load(&mut k, M20, Some(BspSelection::ZoneSet(z0)), &CreationOptions::default()).expect("zoneset_000");
    let bsp1 = level_load(&mut k, M20, Some(BspSelection::ZoneSet(z2)), &CreationOptions::default()).expect("zoneset_002");
    assert_eq!((bsp0.active, bsp1.active), (BspMask::single(0), BspMask::single(1)));
    let (in0, in1) = (created(&bsp0), created(&bsp1));

    // Created for BSP 1 by its own flags: the attach pass of zoneset_002
    // gave it BSP 1 and nothing names BSP 0 (no stored or policy bit, and
    // its position in no BSP 0 leaf).
    let only1: Vec<u32> = bsp1
        .objects
        .iter()
        .filter(|c| {
            let p = &bsp1.scenario.placements[c.placement as usize];
            let p0 = &bsp0.scenario.placements[c.placement as usize];
            p.parent.is_none() && !(p.flags.startup && !p.flags.not_automatically) && !p0.stored_can_attach.contains(0)
        })
        .map(|c| c.placement)
        .collect();
    eprintln!("m20: zoneset_000 {} objects, zoneset_002 {}, {} of BSP 1 alone", in0.len(), in1.len(), only1.len());
    assert!(!only1.is_empty(), "m20's BSP 1 has placements of its own");
    for i in &only1 {
        let p = &bsp0.scenario.placements[*i as usize];
        assert!(
            !in0.contains(i),
            "placement {i} ({:?} {:?} at {:?}) belongs to BSP 1 only but zoneset_000 created it",
            p.kind,
            p.definition.as_ref().map(|d| &d.path),
            p.position
        );
    }

    // The control: BSP 0's own placements are created in zoneset_000, and
    // one of them stands in BSP 0's structure.
    let only0: Vec<u32> = bsp0
        .objects
        .iter()
        .filter(|c| {
            let p = &bsp0.scenario.placements[c.placement as usize];
            p.parent.is_none() && !(p.flags.startup && !p.flags.not_automatically) && !bsp1.scenario.placements[c.placement as usize].stored_can_attach.contains(1)
        })
        .map(|c| c.placement)
        .collect();
    assert!(!only0.is_empty(), "m20's BSP 0 has placements of its own");
    assert!(only0.iter().all(|i| !in1.contains(i)), "a BSP 0 placement created in zoneset_002");
    assert!(
        only0.iter().any(|&i| bsp0.collision.bsp_containing(bsp0.active, bsp0.scenario.placements[i as usize].position) == Some(0)),
        "a BSP 0 placement inside BSP 0"
    );
}
