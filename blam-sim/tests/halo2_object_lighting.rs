//! Halo 2 object lighting in a level (`object_lights_halo2`), F16 H2-LIGHT:
//!
//! - an object whose every ray fails keeps the new render state's
//!   `render_lighting_default` (M `0x6B5300` maps only a successful
//!   `object_lights_get_radiosity`, M `0x8FF190`); the control: mapping
//!   the zeroed radiosity, which this used to do, is black, and a sampled
//!   object is mapped from its radiosity;
//! - the lightmap's `scenery object info` reads its `unique ID` (it read
//!   every id as 0), so placed scenery find their entry and draw
//!   per-vertex (2-h2-placed §2.6); the control: a scenery with no entry
//!   (the crashed Pelican) stays dynamic;
//! - the level's global lighting (`globals.default global lighting`, a
//!   `gldf` `.chocolate_mountain`) reads, so a sampled object is mapped
//!   through its element (M `0x8FCD70`), not the hard-coded fallback; the
//!   control: the cross-game group table's name for `gldf` (`cheap_light`)
//!   reads nothing, which is what every object fell back from (F16 H2-SENT).
//!
//! Kit 03a (`BLAM_TEST_H2EK`), BSP 1 (`earthcity_2`). Release only.

use blam_sim::render::render_objects_static_lighting_halo2::{
    CHOCOLATE_MOUNTAIN_GROUP, Halo2LightingSource, Halo2ObjectLightmapMode, Halo2Radiosity, Halo2RenderLighting, chocolate_mountain_load, halo2_type_index,
    object_lighting_from_radiosity,
};
use blam_sim::tag_files::TagProvider;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_level_assembly_halo2::halo2_level_assembly;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const OLDMOMBASA: &str = "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa";

fn earthcity_2() -> Option<(BackendTags, Level)> {
    let tags = kit_tags("BLAM_TEST_H2EK")?;
    let mut kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let level = level_load(&mut kit, OLDMOMBASA, Some(BspSelection::SingleBsp(1)), &CreationOptions::default()).expect("03a loads");
    Some((kit, level))
}

#[test]
fn kit_unsampled_objects_keep_the_default_record() {
    let Some((mut kit, level)) = earthcity_2() else { return };
    let a = halo2_level_assembly(&level, &mut kit);
    let mut warnings = Vec::new();
    let global = chocolate_mountain_load(&mut kit, &level, &mut warnings);
    let (mut missed, mut sampled) = (0, 0);
    for (i, light) in a.object_lights.iter().enumerate() {
        let placement = &level.scenario.placements[level.objects[i].placement as usize];
        match light.source {
            Halo2LightingSource::NoHit => {
                missed += 1;
                assert_eq!(light.lighting, Halo2RenderLighting::render_default(), "object {i}: a failed sample keeps the default record");
            }
            Halo2LightingSource::Lightmap => {
                sampled += 1;
                let mapped = object_lighting_from_radiosity(&light.radiosity, global.as_ref(), halo2_type_index(placement.kind));
                assert_eq!(light.lighting, mapped, "object {i}: a sample is mapped");
            }
            Halo2LightingSource::NoLightmaps => panic!("earthcity_2 has lightmaps"),
        }
    }
    eprintln!("03a bsp 1: {missed} objects unsampled, {sampled} sampled");
    assert!(missed > 0 && sampled > 0);
    // The control: what an unsampled object drew with before, the zeroed
    // radiosity mapped, is black; the default is not.
    let zero = object_lighting_from_radiosity(&Halo2Radiosity::default(), global.as_ref(), halo2_type_index(blam_sim::objects::object_placement::ObjectType::Crate));
    assert_ne!(zero, Halo2RenderLighting::render_default());
    assert_eq!(zero.primary_color, [0.0; 3]);
    assert!(Halo2RenderLighting::render_default().primary_color[0] > 0.1);
}

#[test]
fn kit_scenery_find_their_lightmap_object_info() {
    let Some((mut kit, level)) = earthcity_2() else { return };
    let lightmap = level.bsps.iter().find(|b| b.index == 1).and_then(|b| b.lightmap.as_ref()).expect("earthcity_2's lightmap");
    // `scenery object info[0].unique ID` as stored.
    assert_eq!(lightmap.scenery_probes.first().map(|s| s.unique_id), Some(269_746_245));
    assert!(lightmap.scenery_probes.iter().all(|s| s.unique_id != 0));
    let a = halo2_level_assembly(&level, &mut kit);
    let per_vertex = a.object_lights.iter().filter(|l| matches!(l.mode, Halo2ObjectLightmapMode::PerVertex(_))).count();
    eprintln!("03a bsp 1: {per_vertex} objects per-vertex of {} entries", lightmap.scenery_probes.len());
    assert!(per_vertex > 0, "placed scenery find their entry");
    // The control: the crashed Pelican (unique id 0xD3380FE2) has no entry.
    let pelican = level
        .objects
        .iter()
        .position(|o| level.scenario.placements[o.placement as usize].definition.as_ref().is_some_and(|d| d.path.ends_with("pelican_crashed")))
        .expect("the crashed Pelican");
    assert!(lightmap.scenery_probes.iter().all(|s| s.unique_id as u32 != level.scenario.placements[level.objects[pelican].placement as usize].unique_id));
    assert_eq!(a.object_lights[pelican].mode, Halo2ObjectLightmapMode::Dynamic);
}

#[test]
fn kit_global_lighting_reads_and_maps_objects() {
    let Some((mut kit, level)) = earthcity_2() else { return };
    let a = halo2_level_assembly(&level, &mut kit);
    assert!(a.warnings.iter().all(|w| !w.starts_with("global lighting")), "{:?}", a.warnings);
    let global = a.global_lighting.as_ref().expect("globals' default global lighting reads");
    assert_eq!(global.tag.group, CHOCOLATE_MOUNTAIN_GROUP);
    // The control: the group the cross-game table gives `gldf` names
    // another game's group, and no Halo 2 tag reads under it.
    assert_eq!(blam_tags::paths::group_tag_to_extension(u32::from_be_bytes(*b"gldf")), Some("cheap_light"));
    assert!(kit.read_tag("cheap_light", &global.tag.path).is_err());
    // A sampled object is mapped through the global's element for its type,
    // which differs from the fallback a missing global takes.
    let (i, light) = a.object_lights.iter().enumerate().find(|(_, l)| l.source == Halo2LightingSource::Lightmap).expect("a sampled object");
    let kind = halo2_type_index(level.scenario.placements[level.objects[i].placement as usize].kind);
    assert!(global.element_for(kind).is_some(), "the global has an element for type {kind}");
    assert_eq!(light.lighting, object_lighting_from_radiosity(&light.radiosity, Some(global), kind));
    assert_ne!(light.lighting, object_lighting_from_radiosity(&light.radiosity, None, kind), "the element maps differently from the fallback");
}
