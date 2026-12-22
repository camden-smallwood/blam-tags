//! Halo 2 object lighting on a level of the kit
//! (`render::render_objects_static_lighting_halo2`):
//!
//! - an object whose every ray fails keeps the new render state's
//!   `render_lighting_default` (M `0x6B5300` maps only a successful
//!   `object_lights_get_radiosity`, M `0x8FF190`), and one that found light is
//!   mapped from its radiosity; the control: the zeroed radiosity maps to
//!   black;
//! - the lightmap's `scenery object info` reads its `unique ID`, so placed
//!   scenery find their entry and draw per vertex; the control: a scenery
//!   without an entry (the crashed Pelican) is dynamic;
//! - the level's global lighting (`globals.default global lighting`, a `gldf`
//!   `.chocolate_mountain`) reads, so a sampled object is mapped through its
//!   element (M `0x8FCD70`), not the hard-coded fallback; the control: the
//!   name that the later games have for `gldf` (`cheap_light`) reads nothing;
//! - one object lit alone has the light it has among all;
//! - an object with `use static massive lightmap sample` keeps its light where
//!   it is moved to (`0x819C70`), any other is lit anew.
//!
//! Kit 03a (`BLAM_TEST_H2EK`), BSP 1 (`earthcity_2`), and 06a, whose emitters
//! and doors have the mean light. Release only.

mod visibility_common;

use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::objects::object_lighting_flags::ObjectLightmapMode;
use blam_sim::objects::object_placement::{LevelObject, ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::render::chocolate_mountain_definitions::ChocolateMountain;
use blam_sim::render::render_objects_static_lighting_halo2::{
    Halo2LightingSource, Halo2ObjectLight, Halo2Radiosity, Halo2RenderLighting, halo2_type_index, object_lighting_from_radiosity,
};
use blam_sim::scenario::scenario::Placement;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;
use visibility_common::{kit, loaded_level};

const OLDMOMBASA: &str = r"scenarios\solo\03a_oldmombasa\03a_oldmombasa";

const SENTINELWALLS: &str = r"scenarios\solo\06a_sentinelwalls\06a_sentinelwalls";

/// A level with the light of its objects.
struct Lit {
    kit: TagKit,
    level: LoadedLevel,
    states: ObjectStates,
}

impl Lit {
    fn earthcity_2() -> Option<Self> {
        Some(Self::of(kit(GameId::Halo2)?, OLDMOMBASA, 1))
    }

    fn of(kit: TagKit, scenario: &str, bsp: BspIndex) -> Self {
        let tags = kit.tags();
        let level = loaded_level(&tags, scenario, Some(BspSelection::SingleBsp(bsp)));
        let mut states = ObjectStates::new(Arc::clone(&level.objects), &ObjectClips::new(&tags));
        level.lighter.light_all(&mut states);
        Self { kit, level, states }
    }

    /// The objects that stand on their own, with their light.
    fn roots(&self) -> impl Iterator<Item = (ObjectIndex, &LevelObject, &Halo2ObjectLight)> {
        self.level.objects.iter().filter(|(_, object)| object.parent.is_none()).filter_map(|(index, object)| {
            let ObjectLight::Halo2(light) = &self.states.row(index).light else { return None };
            Some((index, object, &**light))
        })
    }

    fn placement(&self, object: &LevelObject) -> Option<&Placement> {
        let ObjectOrigin::Placed { placement, .. } = object.origin else { return None };
        self.level.scenario.placements.get(placement as usize).map(|placement| &**placement)
    }
}

/// The global lighting the level names, and where it is.
fn global_lighting(tags: &Tags, level: &LoadedLevel) -> (TagReference, Arc<ChocolateMountain>) {
    let own = level.scenario.settings.global_lighting.clone();
    let lighting = own.unwrap_or_else(|| {
        let globals = tags.tag((b"matg", r"globals\globals")).expect("the globals");
        let root = globals.root();
        let lighting = root.reference("default global lighting").expect("the globals name a global lighting");
        TagReference { group: Some(lighting.group), path: lighting.name.to_owned() }
    });
    let mountain = tags.runtime::<ChocolateMountain>(&lighting, &()).expect("the global lighting reads");
    (lighting, mountain)
}

#[test]
fn kit_unsampled_objects_keep_the_default_record() {
    let Some(lit) = Lit::earthcity_2() else { return };
    let (_, global) = global_lighting(&lit.kit.tags(), &lit.level);
    let (mut missed, mut sampled) = (0, 0);
    for (index, object, light) in lit.roots() {
        match light.source {
            Halo2LightingSource::NoHit => {
                missed += 1;
                assert_eq!(light.lighting, Halo2RenderLighting::render_default(), "{index:?}: a failed sample keeps the default record");
            }
            Halo2LightingSource::Lightmap | Halo2LightingSource::Transparent | Halo2LightingSource::Object | Halo2LightingSource::Sky => {
                sampled += 1;
                let mapped = object_lighting_from_radiosity(&light.radiosity, Some(&global), halo2_type_index(object.kind));
                assert_eq!(light.lighting, mapped, "{index:?}: a sample is mapped");
                assert_eq!(light.hit.is_some(), light.source == Halo2LightingSource::Lightmap, "{index:?}");
            }
            Halo2LightingSource::Averaged => {
                let definition = lit.level.objects.definition_of(index).expect("a lit object has a definition");
                assert!(definition.lighting.averaged_at_load, "{index:?}: only a flagged object has the mean light");
            }
            Halo2LightingSource::NoLightmaps => panic!("earthcity_2 has lightmaps"),
        }
    }
    eprintln!("03a bsp 1: {missed} objects unsampled, {sampled} sampled");
    assert!(missed > 0 && sampled > 0);
    // The control: the zeroed radiosity maps to black, the default is not.
    let zero = object_lighting_from_radiosity(&Halo2Radiosity::default(), Some(&global), halo2_type_index(ObjectType::Crate));
    assert_ne!(zero, Halo2RenderLighting::render_default());
    assert_eq!(zero.primary_color, [0.0; 3]);
    assert!(Halo2RenderLighting::render_default().primary_color[0] > 0.1);
}

#[test]
fn kit_scenery_find_their_lightmap_object_info() {
    let Some(lit) = Lit::earthcity_2() else { return };
    let lightmap = lit.level.bsp(1).and_then(|bsp| bsp.lightmap.as_ref()).expect("earthcity_2's lightmap");
    // `scenery object info[0].unique ID` as stored.
    assert_eq!(lightmap.scenery_probes.first().map(|entry| entry.unique_id), Some(269_746_245));
    assert!(lightmap.scenery_probes.iter().all(|entry| entry.unique_id != 0));
    let per_vertex = lit.roots().filter(|(_, _, light)| matches!(light.mode, ObjectLightmapMode::PerVertex(_))).count();
    eprintln!("03a bsp 1: {per_vertex} objects per vertex of {} entries", lightmap.scenery_probes.len());
    assert!(per_vertex > 0, "placed scenery find their entry");
    // The control: the crashed Pelican (unique id 0xD3380FE2) has no entry.
    let (id, light) = lit
        .roots()
        .find_map(|(_, object, light)| {
            let placement = lit.placement(object)?;
            placement.definition.as_ref()?.path.ends_with("pelican_crashed").then_some((placement.unique_id, light))
        })
        .expect("the crashed Pelican");
    assert!(lightmap.scenery_probes.iter().all(|entry| entry.unique_id as u32 != id));
    assert_eq!(light.mode, ObjectLightmapMode::Dynamic);
}

#[test]
fn kit_global_lighting_reads_and_maps_objects() {
    let Some(lit) = Lit::earthcity_2() else { return };
    let tags = lit.kit.tags();
    let (tag, global) = global_lighting(&tags, &lit.level);
    let group = tag.group.expect("the reference has a group");
    assert_eq!(tags.group_name(group).as_deref(), Some("chocolate_mountain"));
    // The control: the name that the table of all games gives `gldf` is another
    // game's, and no Halo 2 tag reads under it.
    assert_eq!(blam_tags::paths::group_tag_to_extension(u32::from_be_bytes(*b"gldf")), Some("cheap_light"));
    assert!(tags.tag(("cheap_light", tag.path.as_str())).is_err());
    // A sampled object is mapped through the global's element for its type,
    // which differs from the fallback that a missing global takes.
    let (_, object, light) = lit.roots().find(|(_, _, light)| light.source == Halo2LightingSource::Lightmap).expect("a sampled object");
    let kind = halo2_type_index(object.kind);
    assert!(global.element_for(kind).is_some(), "the global has an element for type {kind}");
    assert_eq!(light.lighting, object_lighting_from_radiosity(&light.radiosity, Some(&global), kind));
    assert_ne!(light.lighting, object_lighting_from_radiosity(&light.radiosity, None, kind), "the element maps differently from the fallback");
}

#[test]
fn kit_one_object_lit_alone_has_the_light_it_has_among_all() {
    let Some(lit) = Lit::earthcity_2() else { return };
    let mut compared = 0;
    for (index, object, light) in lit.roots().filter(|(_, _, light)| light.source == Halo2LightingSource::Lightmap).take(40) {
        let ObjectLight::Halo2(alone) = lit.level.lighter.light_one(&lit.level.objects, index, &object.transform) else {
            panic!("{index:?}: no Halo 2 light")
        };
        assert_eq!(*alone, *light, "{index:?}");
        compared += 1;
    }
    assert!(compared > 0);
}

/// Every object of a level moved far below the map, where no ray meets anything.
#[test]
fn kit_a_mean_light_goes_with_its_object() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let (mut kept, mut lost) = (0, 0);
    for bsp in 0..4 {
        let lit = Lit::of(kit.clone(), SENTINELWALLS, bsp);
        for (index, object, light) in lit.roots() {
            let mut away = object.transform;
            away[11] -= 100_000.0;
            let ObjectLight::Halo2(moved) = lit.level.lighter.light_one(&lit.level.objects, index, &away) else {
                panic!("bsp {bsp}, {index:?}: no Halo 2 light")
            };
            match light.source {
                Halo2LightingSource::Averaged => {
                    kept += 1;
                    assert_eq!(*moved, *light, "bsp {bsp}, {index:?}: the mean light is kept");
                }
                Halo2LightingSource::Lightmap => {
                    lost += 1;
                    assert_ne!(moved.source, Halo2LightingSource::Lightmap, "bsp {bsp}, {index:?}: nothing is below it there");
                }
                Halo2LightingSource::Transparent
                | Halo2LightingSource::Object
                | Halo2LightingSource::Sky
                | Halo2LightingSource::NoHit
                | Halo2LightingSource::NoLightmaps => {}
            }
        }
    }
    eprintln!("06a: {kept} objects keep a mean light, {lost} lose their sample");
    assert!(kept > 0 && lost > 0);
}

#[test]
fn kit_a_mean_light_survives_placement_reindexing() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let lit = (0..4).map(|bsp| Lit::of(kit.clone(), SENTINELWALLS, bsp))
        .find(|lit| lit.roots().any(|(_, _, light)| light.source == Halo2LightingSource::Averaged))
        .expect("06a has an averaged object");
    let (index, object, initial) = lit.roots().find(|(_, _, light)| light.source == Halo2LightingSource::Averaged)
        .expect("an averaged object in this BSP");
    let ObjectOrigin::Placed { created, placement } = object.origin else { panic!("averaged light comes from a placement") };
    let mut objects = (*lit.level.objects).clone();
    objects.objects[index.at()].origin = ObjectOrigin::Placed { created, placement: placement + 1 };
    let ObjectLight::Halo2(light) = lit.level.lighter.light_one(&objects, index, &object.transform) else { panic!("no Halo 2 light") };
    assert_eq!(*light, *initial);
}
