//! Halo 2 per-vertex scenery buckets (F16 H2-MAT): the lightmap group's
//! `scenery object bucket refs`, parallel to `scenery object info`, give
//! each per-vertex scenery its geometry bucket and per-section first vertex
//! (`rasterizer_visible_section_render` M 0x949950 draws a scenery with a
//! bucket through `lightmap_group_get_color_vertex_buffer` /
//! `_incident_direction_vertex_buffer` at its section).
//!
//! Kit 03a (`BLAM_TEST_H2EK`), BSP 1 (`earthcity_2`). Release only.

use blam_sim::render::render_objects_static_lighting_halo2::Halo2ObjectLightmapMode;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_level_assembly_halo2::halo2_level_assembly;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

/// The garage doors (per-vertex) read a bucket with section offsets inside
/// a stored geometry bucket; every scenery info entry reads one; the
/// control: no machine probe (Halo 3 on) or dynamic object gets one.
#[test]
fn kit_per_vertex_scenery_read_their_buckets() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let level = level_load(&mut kit, "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", Some(BspSelection::SingleBsp(1)), &CreationOptions::default()).expect("03a loads");
    let lightmap = level.bsps.iter().find_map(|b| b.lightmap.as_ref()).expect("a lightmap");
    assert!(!lightmap.scenery_probes.is_empty(), "scenery object info read");
    let with = lightmap.scenery_probes.iter().filter(|p| p.bucket.is_some()).count();
    assert_eq!(with, lightmap.scenery_probes.len(), "every info entry has its bucket ref");
    for probe in &lightmap.scenery_probes {
        let (bucket, offsets) = probe.bucket.as_ref().unwrap();
        let block = lightmap.per_vertex.get(usize::from(*bucket)).expect("the bucket is stored");
        assert!(!offsets.is_empty(), "section offsets read");
        for &offset in offsets {
            assert!(block.halves.len() > usize::from(offset) * usize::from(block.stride), "offset {offset} inside bucket {bucket}");
        }
    }
    let a = halo2_level_assembly(&level, &mut kit);
    let mut doors = 0;
    for (i, light) in a.object_lights.iter().enumerate() {
        let placement = &level.scenario.placements[level.objects[i].placement as usize];
        let path = placement.definition.as_ref().map(|d| d.path.to_ascii_lowercase()).unwrap_or_default();
        if path.ends_with("garage_door") {
            let Halo2ObjectLightmapMode::PerVertex(index) = light.mode else { panic!("{path}: {:?}", light.mode) };
            assert!(lightmap.scenery_probes[usize::from(index)].bucket.is_some());
            doors += 1;
        }
    }
    assert!(doors >= 2, "{doors} doors");
    assert!(lightmap.machine_probes.iter().all(|p| p.bucket.is_none()));
}
