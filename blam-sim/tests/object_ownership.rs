//! The engine loads objects and decides what they carry without a renderer:
//! this crate does not depend on blam-render, so everything here runs through
//! blam-sim's own tag seam ([`Tags`](blam_sim::tag_files::Tags)).
//!
//! A Halo 3 kit object (the Master Chief biped) loads with its model and the
//! shaders of its materials; and a level's placed objects (Riverworld) are one
//! table over the same shared definitions, with the effects their attachments
//! start.
//!
//! Kit from `BLAM_TEST_H3EK` through `blam_tags::test_kits`; skips without it.

mod visibility_common;

use std::collections::BTreeSet;
use std::sync::Arc;

use blam_sim::objects::carried::carried;
use blam_sim::objects::object_definitions::ObjectDefinition;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::render_methods::surface_shader::surface_shader;
use blam_sim::tag_files::object_load::{ObjectLoadSettings, load_object};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;
use visibility_common::{kit, loaded_level};

#[test]
fn a_kit_object_loads_with_its_shaders_without_a_renderer() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let chief = TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: r"objects\characters\masterchief\masterchief".to_owned() };
    let loaded = load_object(&chief, &ObjectLoadSettings { game_shaders: true, ..ObjectLoadSettings::default() }, &tags).expect("the biped loads");
    let root = loaded.objects.get(ObjectIndex(0)).expect("the opened object is the first row");
    assert_eq!((root.origin, root.kind, root.root), (ObjectOrigin::Opened, ObjectType::Biped, ObjectIndex(0)));
    let model = loaded.objects.model_of(ObjectIndex(0)).expect("the biped has a model");
    assert!(!model.nodes.is_empty(), "the biped's model has its skeleton");
    assert_eq!(root.permutations.len(), model.regions.len(), "one choice a region");
    assert!(root.permutations.iter().any(Option::is_some), "it draws something");

    // What the tag names for its hands hangs on the biped's own nodes.
    for (index, held) in loaded.objects.iter().filter(|(_, object)| matches!(object.origin, ObjectOrigin::Held { .. })) {
        assert_eq!((held.parent, held.root), (Some(ObjectIndex(0)), ObjectIndex(0)), "{index:?}");
        assert!(held.attach.is_some_and(|attach| usize::from(attach.node) < model.nodes.len()), "{index:?}: {:?}", held.attach);
    }

    // The shaders of its materials: at least one binds a map.
    let render_model = tags.tag(&model.render_model).expect("the biped's render model reads");
    let materials = render_model.root().elements("materials");
    assert!(!materials.is_empty(), "the biped's model names its materials");
    let with_maps = materials.iter().filter(|material| surface_shader(&tags, material.reference("render method")).slots().slots.iter().any(Option::is_some)).count();
    assert!(with_maps > 0, "some of the biped's render methods bind their maps");
}

#[test]
fn a_levels_objects_share_their_definitions_and_carry_their_effects_without_a_renderer() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"levels\multi\riverworld\riverworld", None);
    let objects = &level.objects;

    // The created objects come first, in their order, each under its own index.
    let standing: Vec<_> = level.level.objects.iter().enumerate().filter(|(_, object)| !object.gone).map(|(created, object)| (created as u32, object.placement)).collect();
    assert!(!standing.is_empty(), "the level creates objects");
    let placed: Vec<_> = objects
        .iter()
        .filter_map(|(_, object)| match object.origin {
            ObjectOrigin::Placed { created, placement } => Some((created, placement)),
            _ => None,
        })
        .collect();
    assert_eq!(placed, standing);

    // Two copies of one tag are one definition, and it is the kit's own.
    let named = |index: usize| level.level.scenario.placements.get(standing[index].1 as usize).and_then(|row| row.definition.clone());
    let distinct: BTreeSet<_> = (0..standing.len()).filter_map(named).map(|tag| (tag.group, tag.path.to_ascii_lowercase())).collect();
    let mut failed = Vec::new();
    for (index, object) in objects.iter().take(standing.len()) {
        let Some(tag) = named(index.at()) else { continue };
        let Some(definition) = objects.definition_of(index) else {
            failed.push(tag.path);
            continue;
        };
        assert_eq!(definition.kind, object.kind, "{}", tag.path);
        let shared = tags.runtime::<ObjectDefinition>(&tag, &()).expect("a definition that was read is read again");
        assert!(Arc::ptr_eq(definition, &shared), "{}: a copy of its own", tag.path);
    }
    assert!(failed.len() * 4 < standing.len(), "most definitions load: {failed:?}");
    assert!(objects.definitions.len() >= distinct.len().saturating_sub(failed.len()), "{} definitions of {}", objects.definitions.len(), distinct.len());

    // What hangs on an object is in its family; a root is its own.
    for (index, object) in objects.iter() {
        assert_eq!(object.parent.is_none(), object.root == index, "{index:?}");
        if let Some(parent) = object.parent {
            assert!(objects.family(parent).contains(&index), "{index:?} hangs on {parent:?}");
        }
    }

    let things = carried(objects, &tags);
    assert!(!things.effects.is_empty(), "some placed objects start effects");
}

// ---------------------------------------------------------------- where an object is first found

use blam_sim::objects::object_placement::LevelObject;
use blam_sim::objects::objects::sphere_contact_cluster;
use blam_sim::scenario::scenario::Placement;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::cluster_partitions::{MAXIMUM_CLUSTERS_PER_OBJECT, ObjectLocationRetry, engine_point, object_stored_location, structure_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;

/// Where a placed object is found.
#[derive(Debug)]
struct Found {
    position: [f32; 3],
    /// The cluster its sphere's center is in.
    center: Option<ClusterReference>,
    /// The reconnect's retry alone: the rule before
    /// `object_find_initial_location` was followed.
    retry: Option<ClusterReference>,
    /// Where the sphere touches the structure.
    contact: Option<ClusterReference>,
    /// The game's: center, contact, position (`object_stored_location`).
    located: Option<ClusterReference>,
    /// The clusters its sphere reaches from there.
    listed: Vec<ClusterReference>,
}

/// Every placed object of `loaded` whose placement `chosen` picks, and where
/// it is found.
fn found_placed(loaded: &LoadedLevel, chosen: impl Fn(&Placement) -> bool) -> Vec<Found> {
    let level = &loaded.level;
    let retry = ObjectLocationRetry::for_game(level.scenario.game);
    let locate = |point: [f32; 3]| level.cluster_at(point);
    let contact = |center: [f32; 3], radius: f32| sphere_contact_cluster(&level.collision, level.active, center, radius);
    let found = |object: &LevelObject| {
        let position = [object.transform[9], object.transform[10], object.transform[11]];
        let sphere = &object.sphere;
        let touches: &dyn Fn([f32; 3], f32) -> Option<ClusterReference> = &contact;
        let located = object_stored_location(retry, Some(touches), &locate, sphere, position);
        let listed = located
            .map(|start| structure_clusters_in_sphere(&level.portals, start, engine_point(sphere.center), sphere.radius, MAXIMUM_CLUSTERS_PER_OBJECT))
            .unwrap_or_default();
        Found {
            position,
            center: locate(sphere.center),
            retry: retry.locate(&locate, sphere.center, position),
            contact: contact(sphere.center, sphere.radius),
            located,
            listed,
        }
    };
    loaded
        .objects
        .iter()
        .filter(|(_, object)| match object.origin {
            ObjectOrigin::Placed { placement, .. } => chosen(&level.scenario.placements[placement as usize]),
            _ => false,
        })
        .map(|(_, object)| found(object))
        .collect()
}

fn defined_as(placement: &Placement, name: &str) -> bool {
    placement.definition.as_ref().is_some_and(|definition| definition.path.to_ascii_lowercase().ends_with(name))
}

/// s3d_avalanche's man cannons (`avalanche_man_cannon_01`) have their sphere
/// centers in the ground, in no cluster, and so does the center the
/// reconnect's soft-surface retry raises. `object_find_initial_location`
/// (Halo 3 Sapien `0x14094B5E0`, its sphere test
/// `object_placement_find_initial_location` `0x14095ECE0`) finds each from
/// the ground its sphere touches; two are listed in the clusters a camera
/// near them saw them from. Control: the retry alone leaves each outside.
#[test]
fn avalanche_buried_man_cannons_join_the_clusters_around_them() {
    const BURIED: [([f32; 3], Option<u16>); 3] = [
        ([-26.997_9, -4.298_59, -4.365_41], None),
        ([27.039_4, -4.287_32, -4.352_309], Some(23)),
        ([48.102_92, 33.639_68, -0.241_519_8], Some(6)),
    ];
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, r"levels\multi\s3d_avalanche\s3d_avalanche", None);
    let objects = found_placed(&loaded, |_| true);
    for (at, cluster) in BURIED {
        let cannons: Vec<&Found> = objects.iter().filter(|found| (0..3).all(|k| (found.position[k] - at[k]).abs() < 1.0e-2)).collect();
        assert!(!cannons.is_empty(), "a cannon at {at:?}");
        for cannon in cannons {
            assert_eq!((cannon.center, cannon.retry), (None, None), "control: the cannon at {at:?} is outside by the retry alone: {cannon:?}");
            assert!(cannon.located.is_some() && cannon.located == cannon.contact, "the cannon at {at:?} is found where its sphere touches: {cannon:?}");
            assert!(!cannon.listed.is_empty(), "the cannon at {at:?} is listed: {cannon:?}");
            if let Some(cluster) = cluster {
                assert!(cannon.listed.iter().any(|listed| listed.cluster == cluster), "the cannon at {at:?} is listed in cluster {cluster}: {cannon:?}");
            }
        }
    }
}

/// Halo 2 Anniversary's ca_ascension: the ring sections
/// (`ca_ascension_halosections`, a machine at the origin) and the floating
/// rocks (`ca_ascension_spacepotatoes`, scenery) have their sphere centers in
/// the void outside every cluster. `object_find_initial_location` (MCC
/// `halo2a_tag_test` `0x140E41780`) finds them from the structure their
/// spheres touch, so each is listed in cluster 3, the one a camera saw them
/// from. Control: the retry alone leaves each outside.
#[test]
fn ca_ascension_ring_and_rocks_outside_the_structure_join_its_clusters() {
    let Some(kit) = kit(GameId::Halo2Amp) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, r"levels\sway\ca_ascension\ca_ascension", None);
    for name in ["ca_ascension_halosections", "ca_ascension_spacepotatoes"] {
        let found = found_placed(&loaded, |placement| defined_as(placement, name));
        assert!(!found.is_empty(), "{name} is placed");
        for object in found {
            assert_eq!((object.center, object.retry), (None, None), "control: {name} is outside by the retry alone: {object:?}");
            assert!(object.located.is_some(), "{name} is found where its sphere touches: {object:?}");
            assert!(object.listed.iter().any(|listed| listed.cluster == 3), "{name} is listed in cluster 3: {object:?}");
        }
    }
}

/// Reach 45_aftship: the small hall doors (`m45_hall_door_small01`) sit in
/// the hull's doorways. A door whose sphere's center is in a cluster is found
/// there; one whose center is just outside the hull is found where its
/// sphere touches it (Reach's `object_find_initial_location`, MCC
/// `reach_tag_test` `0x140D45E40`, `object_placement_find_initial_location`
/// `0x140D32630`), and at least one door is. Control: the retry alone leaves
/// every door whose center is outside outside.
#[test]
fn aftship_hall_doors_outside_the_hull_join_the_cluster_their_spheres_touch() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, r"levels\multi\45_aftship\45_aftship", None);
    let doors = found_placed(&loaded, |placement| defined_as(placement, "m45_hall_door_small01"));
    assert!(!doors.is_empty(), "the hall doors are placed");
    let mut by_contact = 0;
    for door in &doors {
        if let Some(inside) = door.center {
            assert_eq!(door.located, Some(inside), "a door is found at its center's cluster: {door:?}");
            continue;
        }
        assert_eq!(door.retry, None, "control: the retry alone leaves the door outside: {door:?}");
        if let Some(touched) = door.contact {
            assert_eq!(door.located, Some(touched), "the door is found where its sphere touches the hull: {door:?}");
            assert!(door.listed.contains(&touched), "the door is listed where it is found: {door:?}");
            by_contact += 1;
        }
    }
    assert!(by_contact > 0, "some door is found where its sphere touches the hull: {doors:?}");
}

// ---------------------------------------------------------------- light rays

use blam_sim::game::game_rules::GameRules;
use blam_sim::geometry::geometry_sampling::{Sh9Light, TestOutcome, geometry_test_vector, level_sampling_load, sampled_bsps};
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_objects_static_lighting::LightingSource;
use blam_tags::math::{RealPoint3d, RealVector3d};

/// The ray down of an object that casts only that one (`RayPlan::rays`, the
/// last case): `r` above the middle, `10·max(r, 0.4)` long in Halo 3.
fn ray_down(game: GameId, object: &LevelObject) -> (RealPoint3d, RealVector3d) {
    let rules = &GameRules::of(Some(game)).objects.lighting;
    let r = object.sphere.radius.max(0.05);
    let [x, y, z] = object.sphere.center;
    (RealPoint3d { x, y, z: z + r * rules.lift }, RealVector3d { i: 0.0, j: 0.0, k: -r.max(0.4) * rules.down_ray })
}

/// zanzibar sets `use eldo-like objects lighting sampling`: the light ray of
/// the territory marker on the grating platform (a crate,
/// `territory_static`, at (0.002, −8.03, 6.85), over instance 303 of
/// `platform_a_10x10`) tests the instance's render BSP (`geometry_test_vector`
/// with the render-only BSPs, halo3.dll `0x1802289E4`), whose surfaces run
/// parallel to the instance's triangle mapping: the hit lies in its mapped
/// triangle and takes its per-vertex light. Control: through the collision
/// shell the shell's surface index finds no mapped triangle the hit lies in.
#[test]
fn a_light_ray_tests_an_instance_through_its_render_bsp() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, r"levels\multi\zanzibar\zanzibar", None);
    let level = &loaded.level;
    let mut sampling = level_sampling_load(sampled_bsps(level), &tags);
    assert!(sampling.render_only_bsps, "zanzibar sets `use eldo-like objects lighting sampling`");
    let (_, marker) = loaded
        .objects
        .iter()
        .find(|(_, object)| {
            let ObjectOrigin::Placed { placement, .. } = object.origin else { return false };
            let at = [object.transform[9], object.transform[10], object.transform[11]];
            defined_as(&level.scenario.placements[placement as usize], "territory_static")
                && (at[0] - 0.002).abs() < 0.05
                && (at[1] + 8.026).abs() < 0.05
                && (at[2] - 6.85).abs() < 0.05
        })
        .expect("the territory marker on the grating");
    assert_eq!(marker.kind, ObjectType::Crate, "a crate casts the one ray down");
    let (start, along) = ray_down(GameId::Halo3, marker);
    let TestOutcome::Success(hit) = geometry_test_vector(level, &sampling, start, along, false) else {
        panic!("the marker's ray lights it from the grating")
    };
    assert_eq!(hit.instance, Some(303), "the grating platform: {hit:?}");
    assert!(hit.epsilon > -1.0e-4, "the hit lies in its mapped triangle: {hit:?}");
    assert!(hit.per_vertex.is_some(), "the per-vertex platform's light: {hit:?}");

    sampling.render_only_bsps = false;
    let shell = geometry_test_vector(level, &sampling, start, along, false);
    assert!(
        !matches!(shell, TestOutcome::Success(hit) if hit.instance == Some(303) && hit.epsilon > -1.0e-4),
        "control: the collision shell finds no mapped triangle under the hit: {shell:?}"
    );
}

/// riverworld's warthog stands on its spawn pad (scenery at the same
/// position). Halo 3's light rays meet objects
/// (`lights_distant_lighting_at_point_new`, halo3.dll `0x1803AEC3C`, samples
/// without ignoring objects; `c_geometry_sampler::sample` `0x18022BD70`
/// copies the met object's light), so the warthog's ray down meets the pad
/// and takes its light: the pad's stored scenery probe.
#[test]
fn a_light_ray_meets_the_scenery_under_a_vehicle() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, r"levels\multi\riverworld\riverworld", None);
    let level = &loaded.level;
    let near = |kind: ObjectType, within: f32| {
        loaded
            .objects
            .iter()
            .find(|(_, object)| {
                let ObjectOrigin::Placed { placement, .. } = object.origin else { return false };
                let placement = &level.scenario.placements[placement as usize];
                placement.kind == kind && (placement.position.x - 85.704).abs() < within && (placement.position.y + 153.858).abs() < within
            })
            .unwrap_or_else(|| panic!("riverworld's {kind:?} at (85.704, -153.858)"))
    };
    let (warthog, warthog_row) = near(ObjectType::Vehicle, 0.05);
    let (pad, pad_row) = near(ObjectType::Scenery, 0.01);
    let sample = |object: ObjectIndex, transform: &[f32; 12]| match loaded.lighter.light_one(&loaded.objects, object, transform) {
        ObjectLight::Halo3(light) => (light.sample, light.source),
        other => panic!("{object:?}: not a Halo 3 light: {other:?}"),
    };
    let (pad_light, pad_source) = sample(pad, &pad_row.transform);
    assert_eq!(pad_source, LightingSource::SceneryProbe, "the pad takes its stored probe");
    let (light, source) = sample(warthog, &warthog_row.transform);
    assert_eq!(source, LightingSource::Ray);
    assert_eq!(light, pad_light, "the warthog takes the pad's light");
    assert_ne!(light, Sh9Light::default_sample(), "control: the pad's light is not the default");
}
