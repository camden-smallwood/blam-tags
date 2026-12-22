//! Halo 2 scenery lit per vertex: the lightmap group's `scenery object bucket
//! refs`, parallel to `scenery object info`, give each such scenery its
//! geometry bucket and the first vertex of each section
//! (`rasterizer_visible_section_render` M 0x949950 draws a scenery with a
//! bucket through `lightmap_group_get_color_vertex_buffer` /
//! `_incident_direction_vertex_buffer` at its section).
//!
//! Kit 03a (`BLAM_TEST_H2EK`), BSP 1 (`earthcity_2`). Release only.

mod visibility_common;

use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::objects::object_lighting_flags::ObjectLightmapMode;
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_tags::game::GameId;
use visibility_common::{kit, loaded_level};

/// The garage doors (per vertex) read a bucket with section offsets inside a
/// stored geometry bucket; every scenery info entry reads one; the control: no
/// machine probe (Halo 3 on) gets one.
#[test]
fn kit_per_vertex_scenery_read_their_buckets() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa", Some(BspSelection::SingleBsp(1)));
    let lightmap = level.bsp(1).and_then(|bsp| bsp.lightmap.as_ref()).expect("earthcity_2's lightmap");
    assert!(!lightmap.scenery_probes.is_empty(), "scenery object info read");
    for (at, probe) in lightmap.scenery_probes.iter().enumerate() {
        let (bucket, offsets) = probe.bucket.as_ref().unwrap_or_else(|| panic!("info entry {at} has no bucket ref"));
        let block = lightmap.per_vertex.get(usize::from(*bucket)).expect("the bucket is stored");
        assert!(!offsets.is_empty(), "section offsets read");
        for &offset in offsets {
            assert!(block.words::<1>(usize::from(offset)).is_some(), "offset {offset} inside bucket {bucket}");
        }
    }

    let mut states = ObjectStates::new(Arc::clone(&level.objects), &ObjectClips::new(&tags));
    level.lighter.light_all(&mut states);
    let mut doors = 0;
    for (index, object) in level.objects.iter().filter(|(_, object)| object.parent.is_none()) {
        let Some(definition) = level.objects.definition_of(index) else { continue };
        if !definition.tag.path.to_ascii_lowercase().ends_with("garage_door") {
            continue;
        }
        let ObjectLight::Halo2(light) = &states.row(index).light else { panic!("{:?}: no Halo 2 light", object.origin) };
        let ObjectLightmapMode::PerVertex(entry) = light.mode else { panic!("{}: {:?}", definition.tag.path, light.mode) };
        assert!(lightmap.scenery_probes[usize::from(entry)].bucket.is_some());
        doors += 1;
    }
    assert!(doors >= 2, "{doors} doors");
    assert!(lightmap.machine_probes.iter().all(|probe| probe.bucket.is_none()));
}
