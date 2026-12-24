//! Halo 3 riverworld's respawn markers: created when their position stands in an active BSP, whatever
//! their bounding sphere (H3 MCC Sapien `scenario_object_in_active_bsp`, S `0x1409618B0`).

#[cfg(test)]
mod tests {
    use crate::objects::object_placement::{CreationOptions, ObjectType, objects_create_from_scenario};
    use crate::scenario::scenario::PlacementSource;
    use crate::scenario::scenario_layers::Category;
    use crate::scenario::scenario_zone_state::{Level, LevelInputs};
    use crate::tag_files::test_kits;

    use blam_tags::game::GameId;

    /// Riverworld's respawn markers by the cliff (`objects\multi\spawning\respawn_point`, scenery 38,
    /// 39 and 91 of the scenery resource `resources\riverworld`, the three a Sapien capture shows
    /// there) stand on the ground with their bounding sphere's center under it (offset z −0.49, radius 0.45).
    /// The scenario's `new split resources` name a primary scenery resource, which owns the level's
    /// scenery (H3 Sapien `0x14041BAA0`): the rows are the resource's, not the scenario's own block's.
    /// Halo 3 Sapien tests the position's leaf before the sphere (`scenario_object_in_active_bsp`, S
    /// `0x1409618B0`) and draws them. Control: marker 38 moved far below the world is still not created.
    #[test]
    fn riverworld_respawn_markers_are_created() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let creation = CreationOptions::default();
        let inputs = LevelInputs { scenario: r"levels\multi\riverworld\riverworld", selection: None, creation: creation.clone(), previous: None, threads: 1 };
        let level = Level::load(&kit.tags(), &inputs).unwrap_or_else(|error| panic!("riverworld: {error}"));
        let source = level.scenario.layers.iter().find(|layer| layer.categories.contains(&Category::Scenery)).map(|layer| layer.source).expect("a layer owns the scenery");
        assert!(matches!(source, PlacementSource::Merged(_)), "the scenery resource owns the scenery: {source:?}");
        let marker = |row: usize| level.scenario.placements.at(source, ObjectType::Scenery, row).expect("the marker's placement");
        for row in [38, 39, 91] {
            let slot = marker(row);
            let p = &level.scenario.placements[slot];
            assert!(p.definition.as_ref().is_some_and(|d| d.path.ends_with("respawn_point")), "scenery[{row}] is a marker");
            assert!(level.objects.iter().any(|o| o.placement == slot.0), "scenery[{row}] is created");
        }
        let mut moved = (*level.scenario).clone();
        moved.placements.edit(marker(38)).position.z -= 1000.0;
        let created = objects_create_from_scenario(&moved, level.active, &creation, &*level.collision);
        assert!(!created.iter().any(|o| o.placement == marker(38).0), "a marker in no BSP is not created");
        assert!(created.iter().any(|o| o.placement == marker(39).0), "its neighbor still is");
    }
}
