//! `LevelAssembly` of whole levels, one table for every game: what an assembly
//! holds for each BSP, light, decal and decorator is asked of every level alike,
//! and beside it what is known of the level itself.
//!
//! Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`,
//! `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK`, `BLAM_TEST_H4EK`, `BLAM_TEST_H2AEK`
//! (kit roots); a kit that is not set is passed over.

mod visibility_common;

use std::collections::{BTreeMap, BTreeSet};

use blam_sim::decorators::decorator_bake::{DecoratorBlock, PlacedDecorators};
use blam_sim::geometry::geometry_sampling_halo4::halo4_air_probes;
use blam_sim::render::render_primitive_halo2::SectionKind;
use blam_sim::scenario::scenario::ScenarioModel;
use blam_sim::scenario::scenario_constants::PlacementSlot;
use blam_sim::scenario::scenario_fog_halo2::FogMode;
use blam_sim::scenario::scenario_layers::{Category, ScenarioLayers};
use blam_sim::scenario::scenario_level_assembly::{GameAssembly, LevelAssembly, LevelLightDefinition, LevelLightKind};
use blam_sim::scenario::scenario_level_assembly_halo1::Halo1ClusterFog;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{BspLightingInfo, Level, LoadedLevel};
use blam_sim::sky_atm::atmosphere_fog_halo4::halo4_atmosphere_load;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_lighting_info_halo4::Halo4LightMode;
use blam_sim::structures::structure_lighting_info_reach::StructureLightingInfo;
use blam_sim::structures::structure_runtime_decals_halo1::decal_direction;
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{distance, dot};
use blam_tags::math::unit_vector_quantization::unpack_uhend3n;
use visibility_common::{center_of, check_decals, kit, level, loaded_level, point};

/// One level, and what is known of it. `None`: nothing is.
struct Row {
    game: GameId,
    path: &'static str,
    /// The end of the path of a BSP that is loaded alone. `None`: Sapien's own
    /// first choice.
    bsp: Option<&'static str>,
    /// How many BSPs are active.
    bsps: Option<usize>,
    /// How many clusters the first of them has.
    clusters: Option<usize>,
    /// What this level alone has to show.
    own: fn(&LoadedLevel, &Tags),
}

const LEVELS: [Row; 19] = [
    Row { game: GameId::HaloCe, path: "levels\\test\\bloodgulch\\bloodgulch", bsp: None, bsps: None, clusters: None, own: bloodgulch },
    Row { game: GameId::HaloCe, path: "levels\\a30\\a30", bsp: Some("a30_a"), bsps: Some(1), clusters: None, own: a30_a },
    Row { game: GameId::HaloCe, path: "levels\\b30\\b30", bsp: Some("b30a"), bsps: Some(1), clusters: None, own: b30a },
    Row { game: GameId::HaloCe, path: "levels\\b40\\b40", bsp: Some("b40_a"), bsps: Some(1), clusters: None, own: b40_a },
    Row { game: GameId::Halo2, path: "scenarios\\multi\\ascension\\ascension", bsp: None, bsps: None, clusters: None, own: ascension },
    Row { game: GameId::Halo2, path: "scenarios\\multi\\lockout\\lockout", bsp: None, bsps: None, clusters: Some(16), own: lockout },
    Row { game: GameId::Halo2, path: "scenarios\\solo\\05a_deltaapproach\\05a_deltaapproach", bsp: None, bsps: None, clusters: None, own: delta_approach },
    Row { game: GameId::Halo3, path: "levels\\solo\\040_voi\\040_voi", bsp: None, bsps: Some(1), clusters: None, own: voi_intro },
    Row { game: GameId::Halo3, path: "levels\\multi\\guardian\\guardian", bsp: None, bsps: None, clusters: None, own: guardian },
    Row { game: GameId::Halo3Odst, path: "levels\\atlas\\sc100\\sc100", bsp: None, bsps: None, clusters: None, own: sc100 },
    Row { game: GameId::Halo3Odst, path: "levels\\atlas\\l200\\l200", bsp: None, bsps: None, clusters: None, own: l200 },
    Row { game: GameId::Halo3Odst, path: "levels\\atlas\\h100\\h100", bsp: None, bsps: None, clusters: None, own: h100 },
    Row { game: GameId::HaloReach, path: "levels\\multi\\forge_halo\\forge_halo", bsp: None, bsps: None, clusters: None, own: forge_halo },
    Row { game: GameId::HaloReach, path: "levels\\multi\\20_sword_slayer\\20_sword_slayer", bsp: None, bsps: None, clusters: None, own: each_image_once },
    Row { game: GameId::HaloReach, path: "levels\\solo\\m35\\m35", bsp: None, bsps: None, clusters: None, own: m35 },
    Row { game: GameId::Halo4, path: "levels\\multi\\ca_warhouse\\ca_warhouse", bsp: None, bsps: None, clusters: None, own: ca_warhouse },
    Row { game: GameId::Halo4, path: "levels\\multi\\ca_gore_valley\\ca_gore_valley", bsp: None, bsps: None, clusters: None, own: ca_gore_valley },
    Row { game: GameId::Halo4, path: "environments\\solo\\m60_rescue\\m60_rescue", bsp: Some("00_peak"), bsps: Some(1), clusters: None, own: m60_peak },
    Row { game: GameId::Halo2Amp, path: "levels\\sway\\ca_zanzibar\\ca_zanzibar", bsp: None, bsps: None, clusters: None, own: ca_zanzibar },
];

#[test]
fn halo_ce() {
    levels_of(GameId::HaloCe);
}

#[test]
fn halo_2() {
    levels_of(GameId::Halo2);
}

#[test]
fn halo_3() {
    levels_of(GameId::Halo3);
}

#[test]
fn odst() {
    levels_of(GameId::Halo3Odst);
}

#[test]
fn reach() {
    levels_of(GameId::HaloReach);
}

#[test]
fn halo_4() {
    levels_of(GameId::Halo4);
}

#[test]
fn halo_2_anniversary() {
    levels_of(GameId::Halo2Amp);
}

fn levels_of(game: GameId) {
    let Some(kit) = kit(game) else { return };
    for row in LEVELS.iter().filter(|row| row.game == game) {
        let tags = kit.tags();
        let loaded = load(&tags, row.path, row.bsp);
        print(row.path, &loaded);
        check(row, &loaded);
        (row.own)(&loaded, &tags);
    }
}

/// The level at `path` with the one BSP whose path ends in `bsp`, or as Sapien
/// opens it.
fn load(tags: &Tags, path: &str, bsp: Option<&str>) -> LoadedLevel {
    let selection = bsp.map(|name| {
        let scenario = ScenarioModel::load(tags, path).unwrap_or_else(|error| panic!("{path}: {error:?}"));
        let named = |structure: &str| structure.to_ascii_lowercase().ends_with(name);
        let index = scenario.bsps.iter().position(|row| row.structure.as_ref().is_some_and(|structure| named(&structure.path)));
        BspSelection::SingleBsp(index.unwrap_or_else(|| panic!("{path}: no BSP {name}")) as u8)
    });
    loaded_level(tags, path, selection)
}

fn print(name: &str, loaded: &LoadedLevel) {
    let assembly = &loaded.assembly;
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for light in &assembly.lights.lights {
        *kinds.entry(format!("{:?}", light.kind)).or_default() += 1;
    }
    let plants: usize = assembly.decorators.bsps.iter().flat_map(|bsp| &bsp.sets).map(|set| set.instances.len() / PLANT_BYTES).sum();
    eprintln!(
        "{name}: {:?}, BSPs {:#x}, {} objects, lights {kinds:?}, {} cones, {} decal meshes, {plants} plants, {} attached",
        loaded.selection,
        loaded.active.0,
        loaded.level.objects.len(),
        assembly.lights.cones.len(),
        assembly.decals.meshes.len(),
        assembly.attached.len(),
    );
    for bsp in &assembly.bsps {
        eprintln!("  BSP {}: {} clusters, stale {}, sun {:?}", bsp.index, bsp.palettes.clusters.len(), bsp.palettes.stale, bsp.sun);
    }
    eprintln!("  steps {:?}", assembly.steps);
    for note in assembly.notes.iter().take(20) {
        eprintln!("  note: {note}");
    }
}

// ---------------------------------------------------------------------------
// What holds for every level

fn check(row: &Row, loaded: &LoadedLevel) {
    let (name, assembly) = (row.path, &*loaded.assembly);
    assert_eq!(assembly.game, row.game, "{name}");
    let own = match row.game {
        GameId::HaloCe => matches!(assembly.own, GameAssembly::Halo1(_)),
        GameId::Halo2 => matches!(assembly.own, GameAssembly::Halo2(_)),
        GameId::Halo3 => matches!(assembly.own, GameAssembly::Halo3(_)),
        GameId::Halo3Odst => matches!(assembly.own, GameAssembly::Odst(_)),
        GameId::HaloReach => matches!(assembly.own, GameAssembly::Reach(_)),
        GameId::Halo4 | GameId::Halo2Amp => matches!(assembly.own, GameAssembly::Halo4(_)),
        GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => matches!(assembly.own, GameAssembly::None),
    };
    assert!(own, "{name}: another game's part");

    assert!(row.bsps.is_none_or(|count| loaded.bsps.len() == count), "{name}: {} BSPs", loaded.bsps.len());
    let clusters = loaded.bsps.first().map(|bsp| bsp.structure.clusters.len());
    assert!(row.clusters.is_none() || clusters == row.clusters, "{name}: {clusters:?} clusters");
    check_bsps(name, loaded);
    check_lights(name, loaded);
    check_decals(name, loaded, &assembly.decals);
    check_decorators(name, loaded, &assembly.decorators);
    match row.game {
        GameId::HaloCe | GameId::Halo2 => assert!(assembly.decals.meshes.is_empty(), "{name}: the classic decals are in the game's own part"),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {}
    }
    for thing in &assembly.attached {
        assert!(loaded.active.contains(thing.bsp) && (thing.flag as usize) < loaded.scenario.cutscene_flags.len(), "{name}: {thing:?}");
    }
}

/// One entry for each active BSP, and in it one for each cluster.
fn check_bsps(name: &str, loaded: &LoadedLevel) {
    let assembly = &loaded.assembly;
    let (ours, theirs): (Vec<u8>, Vec<u8>) = (assembly.bsps.iter().map(|bsp| bsp.index).collect(), loaded.bsps.iter().map(|bsp| bsp.index).collect());
    assert_eq!(ours, theirs, "{name}");
    for (bsp, held) in assembly.bsps.iter().zip(&loaded.bsps) {
        let clusters = held.structure.clusters.len();
        let lists = [bsp.palettes.clusters.len(), bsp.atmosphere.len(), bsp.camera_fx.len(), bsp.weather.len()];
        assert_eq!(lists, [clusters; 4], "{name}: BSP {}", bsp.index);
        if let Some(cubemaps) = &bsp.cubemaps {
            assert_eq!(cubemaps.clusters.len(), clusters, "{name}: BSP {}", bsp.index);
            for entry in cubemaps.clusters.iter().flatten() {
                let assigned = cubemaps.assigned.get(usize::from(entry.scenario_cubemap_index)).copied().flatten();
                assert_eq!(assigned, Some(entry.cubemap_bitmap_index), "{name}: BSP {}: {entry:?}", bsp.index);
            }
        }
        if let Some((to_sun, color)) = bsp.sun {
            assert!((dot(to_sun, to_sun) - 1.0).abs() < 1e-3 && color.iter().all(|part| part.is_finite() && *part >= 0.0), "{name}: BSP {}: {:?}", bsp.index, bsp.sun);
        }
    }
}

/// Every light is one the game has, of a BSP that is there.
fn check_lights(name: &str, loaded: &LoadedLevel) {
    let lights = &loaded.assembly.lights;
    for (index, light) in lights.lights.iter().enumerate() {
        let known = match light.definition {
            LevelLightDefinition::Tag(_) => true,
            LevelLightDefinition::Reach { .. } => loaded.assembly.game == GameId::HaloReach,
            LevelLightDefinition::Halo4 { .. } => matches!(loaded.assembly.game, GameId::Halo4 | GameId::Halo2Amp),
        };
        assert!(known, "{name}: light {index} is a {:?}", light.definition);
        let row = match &light.definition {
            LevelLightDefinition::Tag(_) => None,
            LevelLightDefinition::Reach { bsp, instance } | LevelLightDefinition::Halo4 { bsp, instance } => Some((*bsp, *instance as usize)),
        };
        if let Some((bsp, instance)) = row {
            let instances = match &loaded.bsp(bsp).unwrap_or_else(|| panic!("{name}: light {index} of BSP {bsp}")).lighting_info {
                BspLightingInfo::None => 0,
                BspLightingInfo::Reach(info) => info.instances.len(),
                BspLightingInfo::Halo4(info) => info.instances.len(),
            };
            assert!(instance < instances, "{name}: light {index} is instance {instance} of {instances}");
        }
        assert!(light.bsp.is_none_or(|bsp| loaded.active.contains(bsp)), "{name}: light {index} of BSP {:?}", light.bsp);
        if let Some(cluster) = light.cluster {
            let clusters = loaded.bsp(cluster.bsp).map_or(0, |bsp| bsp.structure.clusters.len());
            assert!(usize::from(cluster.cluster) < clusters, "{name}: light {index} in {cluster:?}");
        }
        let place = light.position.iter().chain(&light.forward).chain(&light.up);
        assert!(place.copied().all(f32::is_finite) && light.reach >= 0.0, "{name}: light {index} at {:?}, reach {}", light.position, light.reach);
    }
    for cone in &lights.cones {
        assert!(matches!(loaded.assembly.game, GameId::Halo4 | GameId::Halo2Amp) && loaded.active.contains(cone.bsp), "{name}: {cone:?}");
    }
}

/// The size of a packed plant.
const PLANT_BYTES: usize = 16;
/// The longest block: its numbers are drawn as 16 bits.
const BLOCK_PLANTS: u16 = 4096;

/// Where the shader puts a packed plant of `block`.
fn plant_position(game: GameId, bytes: &[u8], block: &DecoratorBlock) -> [f32; 3] {
    let shares: [f32; 3] = match game {
        GameId::Halo3 | GameId::Halo3Odst => std::array::from_fn(|axis| f32::from(u16::from_le_bytes([bytes[2 * axis], bytes[2 * axis + 1]])) / 65535.0),
        GameId::HaloReach | GameId::Halo4 => unpack_uhend3n(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => panic!("{game:?} packs no plants"),
    };
    std::array::from_fn(|axis| block.bounds_min[axis] + shares[axis] * block.bounds_size[axis])
}

/// The blocks of every set hold its plants one after the other, each inside its
/// block's sphere, by which the block is culled and faded.
fn check_decorators(name: &str, level: &Level, decorators: &PlacedDecorators) {
    let game = level.scenario.game;
    let sorted_by_mesh = match game {
        GameId::Halo3 | GameId::Halo3Odst => true,
        GameId::HaloReach | GameId::Halo4 => false,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            assert!(decorators.sets.is_empty() && decorators.bsps.is_empty(), "{name}: a game without common decorators");
            return;
        }
    };
    assert_eq!(decorators.sets.len(), level.scenario.decorators.len(), "{name}");
    assert!(decorators.bsps.is_sorted_by(|a, b| a.bsp < b.bsp), "{name}: the BSPs are not in their order");
    for bsp in &decorators.bsps {
        let clusters = level.bsp(bsp.bsp).unwrap_or_else(|| panic!("{name}: plants in BSP {}, which is not active", bsp.bsp)).structure.clusters.len();
        assert!(bsp.sets.is_sorted_by(|a, b| a.set < b.set), "{name}: the sets are not in their order");
        for set in &bsp.sets {
            let what = format!("{name}: BSP {}, set {}", bsp.bsp, set.set);
            assert!(decorators.sets[usize::from(set.set)].definition.is_some(), "{what}: planted without its tag");
            assert!(!set.blocks.is_empty(), "{what}: listed without a plant");
            let mut next = 0;
            for block in &set.blocks {
                assert_eq!(block.first, next, "{what}: a gap between blocks");
                assert!((1..=BLOCK_PLANTS).contains(&block.count), "{what}: a block of {}", block.count);
                next += u32::from(block.count);
                assert!(!block.clusters.is_empty() && block.clusters.iter().all(|at| at.bsp == bsp.bsp && usize::from(at.cluster) < clusters), "{what}: {:?}", block.clusters);
                assert_eq!(block.mesh_starts.is_empty(), !sorted_by_mesh, "{what}: {:?}", block.mesh_starts);
                assert!(block.mesh_starts.is_sorted() && block.mesh_starts.iter().all(|start| *start <= block.count), "{what}: {:?}", block.mesh_starts);
                // The packing cuts a position off by up to a step.
                let slack = 0.01 + block.bounds_size.iter().copied().fold(0.0, f32::max) / 1000.0;
                let bytes = &set.instances[block.first as usize * PLANT_BYTES..next as usize * PLANT_BYTES];
                for plant in bytes.as_chunks::<PLANT_BYTES>().0 {
                    let position = plant_position(game, plant, block);
                    assert!(distance(position, block.sphere.center) <= block.sphere.radius + slack, "{what}: a plant at {position:?} outside {:?}", block.sphere);
                }
            }
            assert_eq!(next as usize * PLANT_BYTES, set.instances.len(), "{what}: plants outside every block");
            assert!(set.lit <= next, "{what}: {} of {next} lit", set.lit);
        }
    }
}

fn plants(loaded: &LoadedLevel) -> usize {
    loaded.assembly.decorators.bsps.iter().flat_map(|bsp| &bsp.sets).map(|set| set.instances.len() / PLANT_BYTES).sum()
}

fn lit_plants(loaded: &LoadedLevel) -> u32 {
    loaded.assembly.decorators.bsps.iter().flat_map(|bsp| &bsp.sets).map(|set| set.lit).sum()
}

fn near(a: [f32; 3], b: [f32; 3], within: f32) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < within)
}

/// The workers share the BSPs and sets out among them; how many there are
/// changes nothing.
#[test]
fn one_worker_assembles_what_several_do() {
    for (game, path) in [
        (GameId::Halo3, "levels\\multi\\guardian\\guardian"),
        (GameId::HaloReach, "levels\\multi\\forge_halo\\forge_halo"),
        (GameId::Halo4, "levels\\multi\\ca_warhouse\\ca_warhouse"),
    ] {
        let Some(kit) = kit(game) else { continue };
        let tags = kit.tags();
        let several = loaded_level(&tags, path, None);
        let cubemaps = several.assembly.cluster_cubemaps();
        let one = LevelAssembly::build(&several.level, &cubemaps, &several.throttles, &tags, 1).unwrap_or_else(|error| panic!("{path}: {error}"));
        let decals = |assembly: &LevelAssembly| -> Vec<_> {
            assembly.decals.meshes.iter().map(|mesh| (mesh.scenario_decal, mesh.decal, mesh.cluster, mesh.vertices.len(), mesh.indices.len())).collect()
        };
        assert_eq!(decals(&several.assembly), decals(&one), "{path}");
        assert_eq!(several.assembly.lights.lights.len(), one.lights.lights.len(), "{path}");
        assert!(plants(&several) > 0, "{path}: nothing is planted");
        let (ours, theirs) = (&several.assembly.decorators.bsps, &one.decorators.bsps);
        assert_eq!(ours.len(), theirs.len(), "{path}");
        for (ours, theirs) in ours.iter().zip(theirs) {
            assert_eq!(ours.sets.len(), theirs.sets.len(), "{path}: BSP {}", ours.bsp);
            for (ours, theirs) in ours.sets.iter().zip(&theirs.sets) {
                assert!((ours.set, ours.lit) == (theirs.set, theirs.lit) && ours.instances == theirs.instances, "{path}: set {}", ours.set);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Halo CE

/// The sky's one light stands at yaw 0.175, pitch 0.698.
fn bloodgulch(loaded: &LoadedLevel, tags: &Tags) {
    halo1_decals(loaded, tags);
    let own = loaded.assembly.halo1().expect("Halo CE's part");
    let sky = own.skies.first().and_then(Option::as_ref).expect("sky 0");
    let (yaw, pitch) = (0.175f32, 0.698f32);
    let direction = [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()];
    let swapped = [pitch.cos() * yaw.cos(), pitch.sin() * yaw.cos(), yaw.sin()];
    assert!(sky.lights.iter().any(|light| near(light.direction, direction, 2e-3)), "no sky light along {direction:?}");
    assert!(!sky.lights.iter().any(|light| near(light.direction, swapped, 2e-3)), "control: yaw taken for pitch");
}

/// The decals made of the scenario's equal the BSP's own `runtime decals`,
/// which the same rule of the tools wrote: each stands 0.1 back along its
/// direction. 97 % of the entries in the kit are equal to the bit.
fn halo1_decals(loaded: &LoadedLevel, tags: &Tags) {
    type Decal = ([u32; 3], i8, i8);
    let bits = |position: [f32; 3], yaw: i8, pitch: i8| -> Decal { (position.map(f32::to_bits), yaw, pitch) };
    let own = &loaded.assembly.halo1().expect("Halo CE's part").decals;
    let structure = loaded.scenario.bsps[usize::from(loaded.bsps[0].index)].structure.as_ref().expect("a BSP's tag");
    let tag = tags.tag(structure).unwrap_or_else(|error| panic!("{error}"));
    let stored: Vec<Decal> = tag
        .root()
        .elements("runtime decals")
        .iter()
        .map(|row| {
            let raw = row.raw();
            let real = |at: usize| f32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
            bits([real(0), real(4), real(8)], raw[14] as i8, raw[15] as i8)
        })
        .collect();
    let equal = |made: Vec<Decal>| -> usize {
        let mut left = made;
        stored.iter().filter(|row| left.iter().position(|other| other == *row).map(|at| left.swap_remove(at)).is_some()).count()
    };
    let made = equal(own.runtime.iter().map(|decal| bits(decal.position, decal.yaw, decal.pitch)).collect());
    let forward = loaded.scenario.decals.iter().filter_map(|decal| {
        let (yaw, pitch) = decal.yaw_pitch?;
        let direction = decal_direction(yaw, pitch);
        let from = decal.position.to_array();
        Some(bits(std::array::from_fn(|axis| from[axis] + direction[axis] * 0.1), yaw, pitch))
    });
    let forward = equal(forward.collect());
    eprintln!("  {} runtime decals, {} stored, {made} equal, {forward} when moved forward", own.runtime.len(), stored.len());
    assert!(!stored.is_empty());
    assert_eq!(own.runtime.len(), stored.len());
    assert!(made * 10 >= stored.len() * 9, "{made} of {} equal", stored.len());
    assert!(forward * 4 < made, "control: moved forward, {forward} are equal");

    let built: BTreeSet<u32> = own.meshes.iter().map(|mesh| mesh.runtime_decal).collect();
    assert!(built.len() * 10 >= own.runtime.len() * 8, "{} of {} decals have a mesh", built.len(), own.runtime.len());
    for mesh in &own.meshes {
        assert!(!mesh.indices.is_empty() && mesh.indices.iter().all(|index| (*index as usize) < mesh.vertices.len()), "decal {}", mesh.runtime_decal);
        assert!(mesh.vertices.iter().flat_map(|vertex| vertex.texcoord).all(|part| (0.0..1.0).contains(&part)), "decal {}", mesh.runtime_decal);
        assert_eq!(mesh.against_polygon, 0, "decal {}: a clipped polygon that is not convex", mesh.runtime_decal);
    }
}

fn a30_a(loaded: &LoadedLevel, tags: &Tags) {
    halo1_decals(loaded, tags);
    let own = loaded.assembly.halo1().expect("Halo CE's part");
    let bsp = &own.bsps[0];
    let detail = &bsp.detail_objects;
    assert_eq!((detail.cells, detail.instances.len(), detail.bad_runs, detail.refused), (282, 89_233, 0, false));

    // The screen's color is the tag's second `color`, the planar fog's the
    // first.
    let valley = own.fogs.iter().find(|fog| fog.tag.path.to_ascii_lowercase().ends_with("a30\\valley")).expect("levels\\a30\\valley");
    let screen = &valley.screen;
    assert_eq!((screen.layer_count, screen.distance), (4, (4.0, 7.0)));
    assert!((screen.density.0 - 0.1).abs() < 1e-4 && (screen.density.1 - 0.25).abs() < 1e-4, "{:?}", screen.density);
    assert!((screen.start_distance_from_fog_plane - 0.25).abs() < 1e-6);
    let color = [0x45, 0x45, 0x5F].map(|part: u8| f32::from(part) / 255.0);
    assert!(near(screen.color.expect("a screen color"), color, 1e-3), "{:?}", screen.color);
    assert!(!near(valley.color, color, 1e-3), "control: {:?}", valley.color);
}

/// One cluster holds the eight mirrors of the glass floor at z = 9.95.
fn b30a(loaded: &LoadedLevel, _tags: &Tags) {
    let bsp = &loaded.assembly.halo1().expect("Halo CE's part").bsps[0];
    let mirrors: Vec<(usize, usize)> = bsp.clusters.iter().enumerate().filter(|(_, cluster)| !cluster.mirrors.is_empty()).map(|(index, cluster)| (index, cluster.mirrors.len())).collect();
    assert_eq!(mirrors, [(48, 8)]);
    for mirror in &bsp.clusters[48].mirrors {
        assert!((mirror.plane[2].abs() - 1.0).abs() < 1e-4 && (mirror.plane[3].abs() - 9.95).abs() < 1e-2, "{:?}", mirror.plane);
        assert_eq!(mirror.shader.as_ref().and_then(|shader| shader.group), Some(u32::from_be_bytes(*b"sgla")));
        assert!(mirror.vertices.len() >= 3);
    }
    let of_mirrors = bsp.materials.iter().filter(|material| material.shader_facts.mirror).count();
    assert!(of_mirrors > 0 && of_mirrors < bsp.materials.len(), "{of_mirrors} of {} materials", bsp.materials.len());
}

/// It snows in 30 of the 65 clusters.
fn b40_a(loaded: &LoadedLevel, _tags: &Tags) {
    let own = loaded.assembly.halo1().expect("Halo CE's part");
    let bsp = &own.bsps[0];
    assert_eq!(bsp.clusters.iter().filter(|cluster| cluster.weather == Some(0)).count(), 30);
    let system = bsp.weather_systems.first().copied().flatten().map(|system| &own.weather_systems[system]).expect("a system of weather 0");
    assert!(system.tag.path.to_ascii_lowercase().ends_with("b40\\snow"), "{}", system.tag.path);
    assert!(!system.types.is_empty(), "the snow system has particle types");

    // Over a fog plane, and without fog, a view has the cluster's weather; in
    // a fog region the region's, if it names one.
    for (index, cluster) in (0u16..).zip(&bsp.clusters).filter(|(_, cluster)| cluster.weather == Some(0)) {
        let (camera, weather) = match cluster.fog {
            Halo1ClusterFog::None => ([0.0; 3], Some(0)),
            Halo1ClusterFog::Plane(plane) => {
                let [i, j, k, d] = bsp.fog_planes[usize::from(plane)].plane;
                ([i, j, k].map(|part| part * (d + 10.0)), Some(0))
            }
            Halo1ClusterFog::Region(region) => ([0.0; 3], bsp.fog_regions[usize::from(region)].weather_palette.or(Some(0))),
        };
        let seen = own.weather_palette_for_view(ClusterReference { bsp: bsp.index, cluster: index }, camera).0;
        assert_eq!(seen, weather, "cluster {index}, fog {:?}", cluster.fog);
    }

    // The center of each polyhedron lies behind all of its planes.
    assert_eq!(bsp.weather_polyhedra.len(), 11);
    for polyhedron in bsp.weather_polyhedra.iter() {
        assert!(polyhedron.contains(polyhedron.center), "{:?}", polyhedron.center);
        let mut turned = polyhedron.clone();
        turned.planes.iter_mut().for_each(|plane| *plane = plane.map(|part| -part));
        assert!(!turned.contains(polyhedron.center), "control: planes turned round");
    }
}

// ---------------------------------------------------------------------------
// Halo 2

/// The parts name meshes and shaders that are there, and every decal hangs in
/// the list of the cluster it was cast into.
fn halo2_parts(loaded: &LoadedLevel) {
    let own = loaded.assembly.halo2().expect("Halo 2's part");
    for (bsp, held) in own.bsps.iter().zip(&loaded.bsps) {
        assert_eq!(bsp.index, held.index);
        assert_eq!(bsp.decals.len(), held.structure.clusters.len(), "BSP {}", bsp.index);
        for draw in &bsp.draws {
            let mesh = held.geometry.mesh(usize::from(draw.mesh)).unwrap_or_else(|| panic!("BSP {}: mesh {}", bsp.index, draw.mesh));
            assert!(mesh.pieces.iter().any(|piece| usize::from(draw.part) < piece.parts.len()), "BSP {}: {draw:?}", bsp.index);
            assert!(draw.shader.is_none_or(|shader| (shader as usize) < own.shaders.len()), "BSP {}: {draw:?}", bsp.index);
        }
    }
    for (index, decal) in (0u32..).zip(&own.decals) {
        let list = own.bsp(decal.bsp).and_then(|bsp| bsp.decals.get(usize::from(decal.cluster)));
        assert!(list.is_none_or(|list| list.contains(&index)), "decal {index} of cluster {}", decal.cluster);
        assert!(decal.triangles.iter().flatten().all(|vertex| usize::from(*vertex) < decal.vertices.len()), "decal {index}");
    }
}

fn ascension(loaded: &LoadedLevel, _tags: &Tags) {
    halo2_parts(loaded);
    let own = loaded.assembly.halo2().expect("Halo 2's part");
    let bsp = &own.bsps[0];
    assert!(bsp.lightmaps_available, "ascension has its lightmap");
    let clusters: Vec<_> = bsp.draws.iter().filter(|draw| matches!(draw.kind, SectionKind::Cluster(_))).collect();
    assert!(!clusters.is_empty() && clusters.iter().all(|draw| draw.lightmap_mode == 0), "clusters are lit by pixel");
    let with_image = clusters.iter().filter(|draw| draw.lightmap_image.is_some()).count();
    assert!(with_image * 2 > clusters.len(), "{with_image} of {} parts name a lightmap image", clusters.len());

    // The clusters a fog is gathered from start with the camera's own.
    for (index, cluster) in (0u16..).zip(&loaded.bsps[0].structure.clusters) {
        let Some(center) = center_of(cluster.bounds) else { continue };
        let fog = own.fog.render_fog(0, Some(index), center, [1.0, 0.0, 0.0]);
        assert_eq!(fog.queue.first().map(|entry| entry.0), Some(index));
    }

    // `big_fog`, opaque 18 below its plane at z = -1.888: an eye just under the
    // plane is as deep in it as it stands below, and the sky still draws.
    let plane = own.fog.bsps[0].fog_planes[0].plane;
    let below = own.fog.render_fog(0, Some(0), point(13.3, -1.1, -2.04), [0.0, 0.0, -1.0]);
    let depth = plane.d - plane.k * -2.04;
    assert_eq!(below.planar.tag.as_ref().map(|tag| tag.path.as_str()), Some(r"scenarios\multi\ascension\big_fog"));
    assert_eq!(below.mode, FogMode::Planar);
    assert!(below.planar.submerged && !below.planar.immersed);
    assert!((below.planar.eye_density - depth / 18.0).abs() < 1e-3, "{} at a depth of {depth}", below.planar.eye_density);
    assert!(below.draw_sky, "the sky draws");
    let above = own.fog.render_fog(0, Some(0), point(13.3, -1.1, -1.0), [0.0, 0.0, -1.0]);
    assert!(!above.planar.submerged, "control: over the plane");
}

fn lockout(loaded: &LoadedLevel, _tags: &Tags) {
    halo2_parts(loaded);
}

/// The decorators come from their resource, each inside its cell of 8 units.
fn delta_approach(loaded: &LoadedLevel, _tags: &Tags) {
    halo2_parts(loaded);
    let own = loaded.assembly.halo2().expect("Halo 2's part");
    let decorators = own.decorators.as_ref().expect("05a_deltaapproach has decorators");
    assert!(decorators.source.contains("resources"), "read from {}", decorators.source);
    let mut count = 0;
    for (cell, corner) in decorators.leaf_cells() {
        for plant in decorators.cell_instances(cell, corner) {
            count += 1;
            assert!((0..3).all(|axis| (-1e-3..=8.0 + 1e-3).contains(&(plant.position[axis] - corner[axis]))), "{:?} in the cell at {corner:?}", plant.position);
        }
    }
    eprintln!("  {count} plants, {} decal meshes of {} decals", own.decals.len(), loaded.scenario.decals.len());
    let [x, y, z] = decorators.instances().first().expect("a plant").position;
    assert!(!decorators.visible_cells([x, y, z], &[]).is_empty());
    assert!(decorators.visible_cells([x, y, z + 10_000.0], &[]).is_empty(), "control: from far above");
    assert!(!own.decals.is_empty());
    for decal in &own.decals {
        assert!(decal.vertices.iter().all(|vertex| distance(vertex.position, decal.center) <= decal.radius * 4.0 + 0.01), "decal {}", decal.scenario_decal);
    }
}

// ---------------------------------------------------------------------------
// Halo 3 and ODST

/// Every image of a BSP's cube map bitmap belongs to one of the scenario's cube
/// maps: the tool made them by the same walk.
fn images_are_assigned(loaded: &LoadedLevel, tags: &Tags) {
    let mut checked = 0;
    for bsp in &loaded.assembly.bsps {
        let Some(bitmap) = &bsp.cubemap_bitmap else { continue };
        let images = tags.tag(bitmap).unwrap_or_else(|error| panic!("{error}")).root().elements("bitmaps").len();
        let lists = bsp.cubemaps.as_ref().expect("the lists of a level with cube maps");
        assert_eq!(lists.assigned.iter().flatten().count(), images, "BSP {}: {}", bsp.index, bitmap.path);
        checked += 1;
    }
    assert!(checked > 0, "no BSP has a cube map bitmap");
}

/// The atmosphere of the intro's clusters: `type` is a row of the resource's
/// palette, which names the setting; NONE is setting 0.
fn voi_intro(loaded: &LoadedLevel, tags: &Tags) {
    assert_eq!((loaded.selection, loaded.active.0), (BspSelection::ZoneSet(0), 1));
    let bsp = &loaded.assembly.bsps[0];
    assert!(!bsp.palettes.stale, "its cluster data is of this BSP");
    let settings = loaded.assembly.halo3().and_then(|own| own.atmosphere.as_ref()).expect("040_voi names voi_atmosphere").settings.len();

    let resource = tags.tag((b"clu*", "levels\\solo\\040_voi\\resources\\040_voi")).unwrap_or_else(|error| panic!("{error}"));
    let rows = |block: &str, field: &str| -> Vec<Option<u16>> { resource.root().elements(block).iter().map(|row| row.index(field).and_then(|row| u16::try_from(row).ok())).collect() };
    let types = rows("cluster data[0]/atmospheric properties", "type");
    let palette = rows("atmosphere palette", "Atmosphere Setting Index");
    let named = |row: &Option<u16>| match row {
        None => Some(0),
        Some(row) => palette[usize::from(*row)].filter(|setting| usize::from(*setting) < settings),
    };
    let wanted: Vec<Option<u16>> = types.iter().map(named).collect();
    assert_eq!(bsp.atmosphere, wanted);
    assert!(wanted.contains(&Some(3)) && wanted.contains(&Some(0)), "rain (3) and basic_haze (0): {wanted:?}");
    assert_ne!(types, wanted, "control: the row taken for the setting");

    let camera_fx = loaded.scenario.cluster_palettes.camera_fx.len();
    assert_eq!(camera_fx, 2);
    let effects: Vec<Option<u16>> = rows("cluster data[0]/camera fx properties", "type").into_iter().map(|row| row.filter(|row| usize::from(*row) < camera_fx)).collect();
    assert_eq!(bsp.camera_fx, effects);
    images_are_assigned(loaded, tags);
}

/// Its atmosphere palette is empty: every cluster has setting 0.
fn guardian(loaded: &LoadedLevel, tags: &Tags) {
    let bsp = &loaded.assembly.bsps[0];
    assert!(!bsp.palettes.stale, "the cluster data resource is of this BSP; the scenario's own copy is not");
    assert!(loaded.scenario.cluster_palettes.atmosphere.is_empty());
    assert_eq!(loaded.assembly.halo3().and_then(|own| own.atmosphere.as_ref()).map(|atmosphere| atmosphere.settings.len()), Some(1));
    assert!(bsp.atmosphere.iter().all(|setting| *setting == Some(0)), "{:?}", bsp.atmosphere);
    assert!(bsp.camera_fx.iter().all(Option::is_none), "{:?}", bsp.camera_fx);
    images_are_assigned(loaded, tags);

    let decals: BTreeSet<u16> = loaded.assembly.decals.meshes.iter().map(|mesh| mesh.cluster.cluster).collect();
    assert!(decals.len() > 1, "decals in {decals:?}");
    assert!(plants(loaded) > 0 && lit_plants(loaded) > 0, "Halo 3 lights its plants");
}

/// One VISR class for each object, and the vision mode at `path`.
fn vision_mode(loaded: &LoadedLevel, path: &str, from_scenario: bool) {
    let own = loaded.assembly.odst().expect("ODST's part");
    assert_eq!(own.visr_classes.len(), loaded.level.objects.len());
    let mode = own.vision_mode.as_ref().expect("a vision mode");
    assert!(mode.tag.path.eq_ignore_ascii_case(path) && mode.from_scenario == from_scenario, "{}, from the scenario: {}", mode.tag.path, mode.from_scenario);
}

fn sc100(loaded: &LoadedLevel, _tags: &Tags) {
    vision_mode(loaded, "globals\\default_vision_mode", false);
}

/// It names a vision mode of its own.
fn l200(loaded: &LoadedLevel, _tags: &Tags) {
    vision_mode(loaded, "fx\\screen_fx\\vision_mode\\vision_mode_l200", true);
}

/// The hub's scripts place most of its objects, and no script runs.
fn h100(loaded: &LoadedLevel, _tags: &Tags) {
    let by_script = |slot: PlacementSlot| loaded.scenario.placements[slot].flags.not_automatically;
    assert!(loaded.level.objects.iter().all(|object| !by_script(PlacementSlot(object.placement))));
    assert!(loaded.scenario.placements.living().any(|(slot, _)| by_script(slot)), "control: the hub has such placements");
}

// ---------------------------------------------------------------------------
// Reach

/// A cube map finds its image by the checksum of its place; no two find one.
fn each_image_once(loaded: &LoadedLevel, _tags: &Tags) {
    let own = loaded.assembly.reach().expect("Reach's part");
    for bsp in &own.bsps {
        let images: Vec<u16> = bsp.cubemaps.images.iter().flatten().copied().collect();
        assert_eq!(images.iter().collect::<BTreeSet<_>>().len(), images.len(), "BSP {}: {images:?}", bsp.index);
    }
}

fn forge_halo(loaded: &LoadedLevel, tags: &Tags) {
    each_image_once(loaded, tags);
    let own = loaded.assembly.reach().expect("Reach's part");
    let bsp = own.bsp(0).expect("BSP 0 is active");
    let cubemaps = loaded.scenario.cubemaps.len();
    assert!(cubemaps > 0);
    assert_eq!(bsp.cubemaps.images.iter().flatten().count(), cubemaps, "every cube map has its image");
    assert!(!own.direction_lut.is_empty());
}

/// The lighting info fixes up the flare flag from the reference, not the tag's
/// stored flag (Reach Sapien's lighting-info load, `0x140647090`).
fn m35(loaded: &LoadedLevel, tags: &Tags) {
    each_image_once(loaded, tags);
    let address = (b"stli", r"levels\solo\m35\m35_080");
    let raw = tags.raw(address).unwrap_or_else(|error| panic!("{error}"));
    let stored = raw.root().elements("generic light instances");
    let info = tags.runtime::<StructureLightingInfo>(address, &()).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(info.instances.len(), stored.len());

    let mut fixed = 0;
    for (instance, raw) in info.instances.iter().zip(stored) {
        let flag = raw.read_flag_names("screen space specular").unwrap_or_default();
        let had_flare = flag.iter().any(|(_, name)| name == "has lens flare");
        assert_eq!(instance.flags.has_lens_flare, instance.lens_flare_reference.is_some());
        fixed += usize::from(!had_flare && instance.flags.has_lens_flare);
    }
    assert!(fixed > 0, "m35_080 has a flare reference without the stored flag");
}

// ---------------------------------------------------------------------------
// Halo 4 and Halo 2 Anniversary

/// The lightmap's sun goes along (0.594, 0.797, -0.110), as the light of the
/// lighting info that is marked as the sun looks down its up. Only dynamic
/// lighting-info instances run the full light pass.
fn ca_warhouse(loaded: &LoadedLevel, _tags: &Tags) {
    let own = loaded.assembly.halo4().expect("Halo 4's part");
    let travels = [0.594, 0.797, -0.110];
    let bsp = own.bsps.iter().find(|bsp| bsp.lighting.sun.is_some_and(|(direction, _)| near(direction, travels, 2e-3))).expect("the BSP with the sun");
    assert!(bsp.lighting.flags.floating_shadows);
    let (direction, color) = own.sun(bsp.index).expect("a sun");
    assert!((color[0] - 23.12).abs() < 0.05, "{color:?}");
    let to_sun = loaded.assembly.bsp(bsp.index).and_then(|bsp| bsp.sun).expect("a sun").0;
    assert!(near(to_sun, direction.map(|part| -part), 1e-3), "{to_sun:?} is the way to the sun");

    let BspLightingInfo::Halo4(info) = &loaded.bsp(bsp.index).expect("an active BSP").lighting_info else { panic!("no lighting info") };
    let is_sun = |definition: Option<u32>| definition.and_then(|definition| info.definitions.get(definition as usize)).is_some_and(|definition| definition.sun);
    let sun = info.instances.iter().find(|instance| is_sun(instance.definition)).expect("a light marked as the sun");
    assert!(dot(sun.up, direction) < -0.999 * dot(sun.up, sun.up).sqrt(), "{:?} against {direction:?}", sun.up);

    let running: Vec<_> = loaded.assembly.lights.lights.iter().filter(|light| {
        light.kind != LevelLightKind::Analytic
            && matches!(light.definition, LevelLightDefinition::Halo4 { bsp: index, .. } if index == bsp.index)
    }).collect();
    let dynamic = info.instances.iter().filter(|instance| instance.mode == Halo4LightMode::Dynamic && instance.definition.is_some()).count();
    assert!(dynamic > 0 && dynamic < info.instances.len());
    assert_eq!(running.len(), dynamic);
    assert!(running.iter().all(|light| light.kind == LevelLightKind::ScreenSpace));
    // Six dynamic spot definitions in the lighting info each name the same bitmap.
    assert_eq!(running.len(), 6);
    let gobo_path = r"levels\multi\ca_warhouse\bitmaps\ca_warhouse_gobo_square_diff";
    for light in running {
        assert_eq!(light.gobo.as_ref().map(|(tag, _)| tag.path.as_str()), Some(gobo_path));
    }
}

/// 220 air probes under 30 names, 89 of them in the sun.
fn ca_gore_valley(loaded: &LoadedLevel, _tags: &Tags) {
    let probes = halo4_air_probes(loaded);
    let names: BTreeSet<&str> = probes.iter().map(|probe| probe.name.as_str()).collect();
    let in_the_sun = probes.iter().filter(|probe| probe.analytical_light_index == 0xFFFF).count();
    assert_eq!((probes.len(), names.len(), in_the_sun), (220, 30, 89));
    assert!(plants(loaded) > 0);
}

/// The record of its clusters is of another build, with one centroid: every
/// cluster takes that one's camera effect.
fn m60_peak(loaded: &LoadedLevel, _tags: &Tags) {
    let bsp = &loaded.assembly.bsps[0];
    let record = &loaded.scenario.cluster_data[usize::from(bsp.index)];
    assert_eq!(record.centroids.len(), 1);
    assert!(bsp.palettes.stale);
    assert!(bsp.camera_fx.len() > 1);
    assert!(bsp.camera_fx.iter().all(|&row| row == Some(0)));
    let direct: Vec<Option<u16>> = (0..bsp.camera_fx.len()).map(|cluster| record.camera_fx.get(cluster).copied().flatten()).collect();
    assert_ne!(bsp.camera_fx, direct, "control: the record's rows taken by cluster");
}

/// Its levels plant nothing, though the scenarios name decorators.
fn ca_zanzibar(loaded: &LoadedLevel, tags: &Tags) {
    assert_eq!(plants(loaded), 0);
    let decorator_set = u32::from_be_bytes(*b"dctr");
    assert!(!tags.view().read_list().iter().any(|(tag, _)| tag.group == decorator_set), "Halo 2 Anniversary read a decorator set");
}

/// The fog volumes of Halo 4's child scenarios. Each names a row of its own
/// child's palette, and the merged palette has the rows of all children one
/// after the other. The tags store no center and no radius for any of them.
#[test]
fn a_childs_fog_volumes_keep_the_setting_they_name() {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let mut moved = 0;
    for path in [
        "environments\\solo\\m10_crash\\m10_crash",
        "environments\\solo\\m30_cryptum\\m30_cryptum",
        "environments\\solo\\m60_rescue\\m60_rescue",
        "levels\\multi\\ca_canyon\\ca_canyon",
    ] {
        let tags = kit.tags();
        let layers = ScenarioLayers::open(&tags, path).unwrap_or_else(|error| panic!("{path}: {error:?}"));
        // The row in the child, and the tag it names there.
        let mut named: Vec<Option<(usize, String)>> = Vec::new();
        for layer in layers.sources(Category::Dumplings) {
            let root = layer.tag.root();
            let palette = root.elements("atmosphere");
            for volume in root.elements("atmosphere dumplings") {
                let row = volume.index("atmosphere").filter(|row| *row < palette.len());
                named.push(row.and_then(|row| Some((row, palette[row].read_tag_ref_path("atmosphere")?))));
            }
        }
        let level = level(&tags, path, None);
        let atmosphere = halo4_atmosphere_load(&tags, &level);
        assert_eq!(atmosphere.dumplings.len(), named.len(), "{path}");
        for (index, (volume, named)) in atmosphere.dumplings.iter().zip(&named).enumerate() {
            assert!(volume.outer.is_empty() || volume.trivial_cull_radius_squared > 0.0, "{path}: volume {index} has no size");
            let Some((own, tag)) = named else { continue };
            let row = usize::from(volume.entry.expect("a volume that names a row"));
            let setting = level.scenario.cluster_palettes.atmosphere[row].tag.as_ref().map(|tag| tag.path.as_str());
            assert!(setting.is_some_and(|setting| setting.eq_ignore_ascii_case(tag)), "{path}: volume {index} names {tag}, row {row} is {setting:?}");
            moved += usize::from(row != *own);
        }
        eprintln!("{path}: {} volumes, {} rows of settings", named.len(), level.scenario.cluster_palettes.atmosphere.len());
    }
    assert!(moved > 0, "control: some child stands behind another palette");
}

/// Riverworld's plants near its first player spawn carry light: the colour
/// each one carries (its last four bytes, the RGBE the shader reads back) is
/// not black for nearly every plant, near the spawn and over the whole level.
/// The control: a zero colour reads black, so the check can fail. (Ported from
/// Baboon `next/games/halo3/decorators.rs`.)
#[test]
fn riverworld_decorators_carry_light_at_the_spawn() {
    use blam_tags::math::floating_point_tools::decode_rgbe;
    const SPAWN: [f32; 3] = [78.09, -56.76, 2.18];
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\riverworld\\riverworld", None);
    let (mut all, mut all_lit, mut near, mut near_lit) = (0usize, 0usize, 0usize, 0usize);
    for set in loaded.assembly.decorators.bsps.iter().flat_map(|bsp| &bsp.sets) {
        for block in &set.blocks {
            let close = distance(block.sphere.center, SPAWN) < 60.0 + block.sphere.radius;
            let start = block.first as usize * PLANT_BYTES;
            let bytes = &set.instances[start..start + usize::from(block.count) * PLANT_BYTES];
            for plant in bytes.as_chunks::<PLANT_BYTES>().0 {
                let light = decode_rgbe([plant[12], plant[13], plant[14], plant[15]]);
                let lit = light.iter().copied().fold(0.0f32, f32::max) > 1e-3;
                all += 1;
                all_lit += usize::from(lit);
                if close {
                    near += 1;
                    near_lit += usize::from(lit);
                }
            }
        }
    }
    eprintln!("riverworld plants: {all_lit} of {all} lit; within 60 wu of the spawn {near_lit} of {near}");
    assert_eq!(decode_rgbe([0; 4]), [0.0; 3], "the control: a zero colour reads black");
    assert!(near > 0, "riverworld has plants near its first spawn");
    assert!(near_lit * 10 >= near * 9, "plants near the spawn read black: {near_lit} of {near} lit");
    assert!(all_lit * 10 >= all * 9, "plants read black: {all_lit} of {all} lit");
}

// ---------------------------------------------------------------------------
// The light of objects and plants on kit levels

/// Every object of `loaded` lit as the level lights it.
fn lit_states(tags: &Tags, loaded: &LoadedLevel) -> blam_sim::objects::object_states::ObjectStates {
    use blam_sim::animations::clip_poses::ObjectClips;
    use blam_sim::objects::object_states::ObjectStates;
    let mut states = ObjectStates::new(std::sync::Arc::clone(&loaded.objects), &ObjectClips::new(tags));
    loaded.lighter.light_all(&mut states);
    states
}

/// The placement an object was made from.
fn placement_of<'a>(loaded: &'a LoadedLevel, object: &blam_sim::objects::object_placement::LevelObject) -> Option<&'a blam_sim::scenario::scenario::Placement> {
    use blam_sim::objects::object_placement::ObjectOrigin;
    let ObjectOrigin::Placed { placement, .. } = object.origin else { return None };
    loaded.scenario.placements.get(placement as usize).map(|placement| &**placement)
}

/// Spearman's rank correlation of two lists of one length.
fn rank_correlation(a: &[f32], b: &[f32]) -> f32 {
    let ranks = |values: &[f32]| {
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&x, &y| values[x].total_cmp(&values[y]));
        let mut ranks = vec![0.0f32; values.len()];
        for (rank, &at) in order.iter().enumerate() {
            ranks[at] = rank as f32;
        }
        ranks
    };
    let (ra, rb) = (ranks(a), ranks(b));
    let n = ra.len() as f32;
    let squares: f32 = ra.iter().zip(&rb).map(|(x, y)| (x - y) * (x - y)).sum();
    1.0 - 6.0 * squares / (n * (n * n - 1.0))
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f32::NAN)
}

/// What the shader reads from a lit plant's bytes 12 to 15 in Halo 3, ODST
/// and Reach: `rgb / 255 · 2^(a / 4 − 31.75)`.
fn plant_light(plant: &[u8]) -> [f32; 3] {
    [0, 1, 2].map(|channel| f32::from(plant[12 + channel]) / 255.0 * 2f32.powf(f32::from(plant[15]) / 4.0 - 31.75))
}

/// Halo 3 and ODST: a root scenery whose placement has a stored probe and no
/// air probe name is lit by that probe, unless an earlier rule (the sky, the
/// air probes first) took it; the rule order puts the stored probe before
/// every ray (`HALO3_LIGHTING`, Ares `render_objects_static_lighting.cpp:455`).
/// An object the probe rule lit carries the stored probe exactly. Scenery
/// without a stored probe never takes that rule (the control). On guardian
/// the probed scenery's first ray, straight down from a radius above its
/// middle, finds a texel whose light orders the objects as their stored probes
/// do; paired with another object's probe it does not (the control). The ray
/// samples the ground while the probe was baked at the object, so only the
/// order is compared.
#[test]
fn halo3_probed_scenery_take_their_stored_probe_and_the_rays_land_near_them() {
    use blam_sim::geometry::geometry_sampling::{SampleOutcome, Sh9Light, level_sampling_load, sample, sampled_bsps};
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::objects::object_states::ObjectLight;
    use blam_sim::render::render_objects_static_lighting::LightingSource;
    use blam_tags::math::RealVector3d;

    for (game, path) in [(GameId::Halo3, "levels\\multi\\guardian\\guardian"), (GameId::Halo3, "levels\\solo\\040_voi\\040_voi"), (GameId::Halo3Odst, "levels\\atlas\\h100\\h100")] {
        let Some(kit) = kit(game) else { continue };
        let tags = kit.tags();
        let loaded = loaded_level(&tags, path, None);
        let states = lit_states(&tags, &loaded);
        // The stored probe in the lightmap of the BSP the object stands in, as
        // the game's `object_new` looks it up (else its origin BSP).
        let stored_of = |object: &blam_sim::objects::object_placement::LevelObject, placement: &blam_sim::scenario::scenario::Placement| {
            let [x, y, z] = object.sphere.center;
            let bsp = loaded.collision.leaf_at(loaded.active, point(x, y, z)).map(|(bsp, _)| bsp).or(placement.origin_bsp).or_else(|| loaded.active.iter().next());
            let matches = |probe: &&blam_sim::scenario::scenario_lightmap::ObjectProbe| {
                probe.unique_id as u32 == placement.unique_id
                    && probe.object_type.as_deref().is_none_or(|kind| kind == "scenery")
                    && match (probe.origin_bsp, placement.origin_bsp) {
                        (Some(a), Some(b)) => a == u16::from(b),
                        _ => true,
                    }
            };
            let lightmap = loaded.bsps.iter().find(|held| Some(held.index) == bsp)?.lightmap.as_ref()?;
            lightmap.scenery_probes.iter().find(matches)?.probe.as_ref()
        };
        let (mut probed, mut took, mut scenery, mut sampled) = (0, 0, 0, Vec::new());
        for (index, object) in loaded.objects.iter() {
            let ObjectLight::Halo3(light) = &states.row(index).light else { continue };
            let Some(placement) = placement_of(&loaded, object) else { continue };
            if object.parent.is_some() || placement.kind != ObjectType::Scenery {
                continue;
            }
            scenery += 1;
            let stored = stored_of(object, placement);
            if light.source == LightingSource::SceneryProbe {
                let stored = stored.and_then(Sh9Light::from_stored_probe).unwrap_or_else(|| panic!("{path}: {index:?} took a probe it does not have"));
                assert_eq!(light.sample, stored, "{path}: {index:?} carries another light than its stored probe");
            }
            let Some(stored) = stored.and_then(Sh9Light::from_stored_probe) else { continue };
            if placement.light_airprobe.is_some() {
                continue;
            }
            probed += 1;
            assert!(
                matches!(light.source, LightingSource::SceneryProbe | LightingSource::Sky | LightingSource::AirProbes),
                "{path}: {index:?} has a stored probe and is lit by {:?}",
                light.source
            );
            if light.source == LightingSource::SceneryProbe {
                took += 1;
                sampled.push((object.sphere, stored.luminance0()));
            }
        }
        eprintln!("{path}: {scenery} scenery, {probed} with a stored probe, {took} lit by it");
        if path.ends_with("guardian") {
            assert!(scenery > 0 && probed > 0, "guardian has probed scenery");
        }
        if probed > 0 {
            assert!(took > 0, "{path}: no probed scenery took its probe");
        }

        if !path.ends_with("guardian") {
            continue;
        }
        let sampling = level_sampling_load(sampled_bsps(&loaded.level), &tags);
        let mut pairs: Vec<(f32, f32)> = Vec::new();
        for (sphere, stored) in sampled {
            let [x, y, z] = sphere.center;
            let start = point(x, y, z + sphere.radius);
            let along = RealVector3d { i: 0.0, j: 0.0, k: -10.0 * sphere.radius.max(0.4) };
            let (outcome, found) = sample(&loaded.level, &sampling, start, along, true, false);
            if outcome == SampleOutcome::Success {
                pairs.push((found.light.luminance0(), stored));
            }
        }
        let count = pairs.len();
        let rays: Vec<f32> = pairs.iter().map(|pair| pair.0).collect();
        let own: Vec<f32> = pairs.iter().map(|pair| pair.1).collect();
        let other: Vec<f32> = (0..count).map(|at| pairs[(at + count / 2) % count.max(1)].1).collect();
        let (matched, shuffled) = (rank_correlation(&rays, &own), rank_correlation(&rays, &other));
        eprintln!("{path}: {count} probed scenery sample a texel; rank correlation with their probes {matched:.3}, with others' {shuffled:.3}");
        assert!(count >= 10, "{path}: {count} probed scenery sample a texel");
        assert!(matched >= 0.5 && matched > shuffled + 0.3, "{path}: the rays order the objects as their stored probes do");
    }
}

/// guardian: the triangle a collision surface maps to holds the hit, for nine
/// in ten rays down onto the structure from the objects. The control: the
/// mapping's triangle numbers read as last indices (`3t + 2`) find far fewer.
#[test]
fn the_surface_mapping_finds_the_triangle_under_the_hit() {
    use blam_sim::geometry::geometry_sampling::{LevelSampling, TestOutcome, geometry_test_vector, level_sampling_load, sampled_bsps};
    use blam_tags::math::RealVector3d;

    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\guardian\\guardian", None);
    let rays: Vec<_> = loaded
        .objects
        .iter()
        .map(|(_, object)| {
            let ([x, y, z], radius) = (object.sphere.center, object.sphere.radius);
            (point(x, y, z + radius.max(0.05)), RealVector3d { i: 0.0, j: 0.0, k: -10.0 * radius.max(0.4) })
        })
        .collect();
    let inside = |sampling: &LevelSampling| {
        let (mut hits, mut found) = (0, 0);
        for (start, along) in &rays {
            match geometry_test_vector(&loaded.level, sampling, *start, *along, true) {
                TestOutcome::Success(result) if result.instance.is_none() => {
                    hits += 1;
                    found += usize::from(result.epsilon > -1e-3);
                }
                TestOutcome::HitBspButFailed(_) => hits += 1,
                TestOutcome::Success(_) | TestOutcome::HitInstanceButFailed(_) | TestOutcome::HitNothing => {}
            }
        }
        (hits, found)
    };
    let (hits, good) = inside(&level_sampling_load(sampled_bsps(&loaded.level), &tags));
    let mut misread = sampled_bsps(&loaded.level);
    for bsp in &mut misread {
        let structure = std::sync::Arc::make_mut(&mut bsp.structure);
        for (_, triangle) in structure.surfaces.triangles.iter_mut() {
            *triangle = triangle.saturating_mul(3).saturating_add(2);
        }
    }
    let (_, bad) = inside(&level_sampling_load(misread, &tags));
    eprintln!("guardian: {hits} rays hit the structure; the mapped triangle holds {good}; read as last indices {bad}");
    assert!(hits > 0);
    assert!(good * 10 >= hits * 9, "the mapped triangle holds the hit for {good} of {hits}");
    assert!(bad * 2 < good, "control: read as last indices the mapping finds {bad}");
}

/// guardian's decals lie on the level: most baked decals get a piece, and the
/// middle of each triangle of a piece on a cluster's surface has a surface
/// just under it along the triangle's normal. Lifted half a unit off, almost
/// none has (the control). A decal is baked into a BSP's runtime decals only
/// where its test point, 0.1 along its up, lies in a cluster of an active
/// BSP (`structure_bsp_build_runtime_decals`, T `0x140ADB9C0`); only those
/// make pieces, so the share is of them, not of every scenario decal.
#[test]
fn runtime_decals_take_the_offset_point_and_land_on_surfaces() {
    use blam_sim::physics::collision_bsp::CollisionTestFlags;
    use blam_sim::structures::structure_runtime_decals::structure_bsp_build_runtime_decals;
    use blam_tags::math::RealVector3d;
    use blam_tags::math::real_math::cross;

    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\guardian\\guardian", None);
    let decals = &loaded.assembly.decals;
    let placed: BTreeSet<u32> = decals.meshes.iter().map(|mesh| mesh.scenario_decal).collect();
    let placements = loaded.scenario.decals.len();
    let baked: BTreeSet<u32> = loaded.active.iter().flat_map(|bsp| structure_bsp_build_runtime_decals(&loaded, bsp)).map(|decal| decal.scenario_decal).collect();
    eprintln!("guardian: {placements} scenario decals, {} baked, {} with a piece, {} pieces", baked.len(), placed.len(), decals.meshes.len());
    assert!(placed.is_subset(&baked), "a piece of a decal that was not baked");
    assert!(!baked.is_empty() && placed.len() * 10 >= baked.len() * 8, "{} of {} baked decals have a piece", placed.len(), baked.len());

    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let on_surface = |lift: f32| {
        let (mut total, mut hit) = (0, 0);
        for mesh in decals.meshes.iter().filter(|mesh| mesh.instance.is_none()) {
            for corners in mesh.indices.windows(3) {
                if corners[0] == corners[1] || corners[1] == corners[2] || corners[0] == corners[2] {
                    continue;
                }
                let vertices = [0, 1, 2].map(|k| &mesh.vertices[usize::from(corners[k])]);
                let p = vertices.map(|vertex| vertex.position.to_array());
                let edge = |to: usize| [0, 1, 2].map(|axis| p[to][axis] - p[0][axis]);
                let normal = cross(edge(1), edge(2));
                let length = dot(normal, normal).sqrt();
                if length < 1e-6 {
                    continue;
                }
                // The strip turns its winding every triangle: face the vertex normals.
                let normals = [0, 1, 2].map(|axis| vertices.iter().map(|vertex| vertex.normal[axis]).sum::<f32>());
                let sign = if dot(normal, normals) < 0.0 { -1.0 } else { 1.0 };
                let normal = normal.map(|part| part * sign / length);
                let middle = [0, 1, 2].map(|axis| (p[0][axis] + p[1][axis] + p[2][axis]) / 3.0);
                let start = [0, 1, 2].map(|axis| middle[axis] + normal[axis] * (0.05 + lift));
                let along = RealVector3d { i: -normal[0] * 0.1, j: -normal[1] * 0.1, k: -normal[2] * 0.1 };
                total += 1;
                hit += usize::from(loaded.collision.test_vector(loaded.active, point(start[0], start[1], start[2]), along, flags).is_some());
            }
        }
        (total, hit)
    };
    let (total, hit) = on_surface(0.0);
    let (_, lifted) = on_surface(0.5);
    eprintln!("guardian decal triangles: {total}; on a surface {hit}; lifted half a unit {lifted}");
    assert!(total > 0);
    assert!(hit * 100 >= total * 95, "{hit} of {total} decal triangles lie on a surface");
    assert!(lifted * 10 < total, "control: {lifted} of {total} lifted triangles lie on a surface");
}

/// Halo CE: objects sample the lightmap, and every sampled shadow falls at
/// least 45° steep (`build_distant_lights`). The light sampled at a lit
/// structure material's centroid (`lights_distant_lighting_at_point`, MCC
/// `0x7FA2E0`) is the light the tag stores for that material, for most
/// materials; paired with the next material's sample it is not (the control).
#[test]
fn lighting_gate() {
    use blam_sim::geometry::geometry_sampling::sampled_bsps;
    use blam_sim::geometry::geometry_sampling_halo1::halo1_sampling_load;
    use blam_sim::objects::object_states::ObjectLight;
    use blam_sim::render::render_objects_static_lighting_halo1::{Halo1LightingSource, RenderLighting, lights_distant_lighting_at_point};

    let Some(kit) = kit(GameId::HaloCe) else { return };
    for (path, bsp) in [("levels\\test\\bloodgulch\\bloodgulch", None), ("levels\\a30\\a30", Some("a30_a"))] {
        let tags = kit.tags();
        let loaded = load(&tags, path, bsp);
        let own = loaded.assembly.halo1().expect("Halo CE's part");
        let assembled = &own.bsps[0];
        let collision = loaded.collision.bsp(assembled.index).expect("the BSP's collision");
        let sampling = halo1_sampling_load(sampled_bsps(&loaded.level), &tags);
        let lighting = sampling.bsp(assembled.index).expect("the BSP's light");
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 0.01);
        let alike = |a: &RenderLighting, b: &RenderLighting| {
            close(a.ambient, b.ambient) && close(a.distant[0].color, b.distant[0].color) && close(a.distant[1].color, b.distant[1].color)
        };
        let candidates: Vec<(usize, RenderLighting)> = assembled
            .materials
            .iter()
            .enumerate()
            .filter(|(_, material)| material.lightmap_bitmap.is_some() && material.lighting.ambient.iter().any(|&c| c != 0.0) && material.centroid.iter().any(|&c| c != 0.0))
            .map(|(index, material)| (index, lights_distant_lighting_at_point(lighting, collision, 0, material.centroid).1))
            .collect();
        let matched = candidates.iter().filter(|(index, sample)| alike(&assembled.materials[*index].lighting, sample)).count();
        let shuffled = candidates
            .iter()
            .enumerate()
            .filter(|(at, (index, _))| alike(&assembled.materials[*index].lighting, &candidates[(at + 1) % candidates.len()].1))
            .count();
        eprintln!("{path}: {} lit materials, {matched} match their centroid's sample, {shuffled} the next one's", candidates.len());
        if candidates.len() >= 10 {
            assert!(matched * 10 >= candidates.len() * 6, "{path}: {matched} of {} centroid samples match", candidates.len());
            assert!(shuffled * 2 < matched, "{path}: control: shuffled pairs matched {shuffled}");
        }

        let states = lit_states(&tags, &loaded);
        let lights: Vec<_> = loaded
            .objects
            .iter()
            .filter_map(|(index, _)| match &states.row(index).light {
                ObjectLight::Halo1(light) => Some(std::sync::Arc::clone(light)),
                _ => None,
            })
            .collect();
        let sampled: Vec<_> = lights.iter().filter(|light| matches!(light.source, Halo1LightingSource::Sampled(_))).collect();
        eprintln!("{path}: {} of {} objects sampled the lightmap", sampled.len(), lights.len());
        assert!(!sampled.is_empty(), "{path}: no object sampled the lightmap");
        assert!(sampled.iter().all(|light| light.lighting.shadow_vector[2] <= -0.7), "{path}: a sampled shadow falls flatter than 45°");
    }
}

/// ca_warhouse's per-pixel instances: the first lobe of a texel faces the
/// world normal of the vertex whose lightmap UV reads it, for most vertices;
/// read with v flipped it faces it less often (the control, a wrong tangent
/// frame or v). Every air probe blended at its own place is itself. With a
/// lightmap no object is drawn with the frame's defaults, and the sampled
/// ones are never more confident than 0.99.
#[test]
fn warhouse_assembles() {
    use blam_sim::geometry::geometry_sampling::sampled_bsps;
    use blam_sim::geometry::geometry_sampling_halo4::{halo4_air_probes, halo4_blend_air_probes, halo4_sampling_load};
    use blam_sim::objects::object_states::ObjectLight;
    use blam_sim::render::render_objects_static_lighting_halo4::Halo4LightingSource;
    use blam_sim::scenario::scenario_lightmap_halo4::{Halo4Entry, halo4_per_pixel_sample, uvs_of};

    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\ca_warhouse\\ca_warhouse", None);
    let sampling = halo4_sampling_load(sampled_bsps(&loaded.level), &tags);

    let (mut tested, mut facing, mut flipped) = (0usize, 0usize, 0usize);
    'bsps: for bsp in &loaded.bsps {
        let (Some(lightmap), Some(sampled)) = (bsp.lightmap.as_deref(), sampling.bsp(bsp.index)) else { continue };
        for (index, instance) in bsp.structure.instances.iter().enumerate() {
            let Some(binding) = sampled.lighting.instances.get(index) else { continue };
            if !matches!(binding.entry, Halo4Entry::StaticPerPixel | Halo4Entry::StaticPerPixelHybridRefinement | Halo4Entry::StaticPerPixelFloatingShadow) {
                continue;
            }
            let mesh = instance.definition.and_then(|definition| bsp.structure.definitions.get(usize::from(definition))?.mesh);
            let Some(view) = mesh.and_then(|mesh| bsp.geometry.mesh(usize::from(mesh))?.pieces.first().map(|piece| piece.view())) else { continue };
            let Some(uvs) = uvs_of(lightmap, index) else { continue };
            let m = &instance.transform;
            for vertex in (0..view.vertex_count()).step_by(7) {
                let at = vertex as usize * 8;
                let Some(bytes) = uvs.bytes().get(at..at + 8) else { continue };
                let real = |k: usize| f32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]]);
                let (u, v) = (real(0), real(4));
                let n = view.normal(vertex);
                let world = [0, 1, 2].map(|axis| {
                    let (f, l, up) = (m.forward.to_array()[axis], m.left.to_array()[axis], m.up.to_array()[axis]);
                    n[0] * f + n[1] * l + n[2] * up
                });
                let lobe = |uv: [f32; 2]| {
                    let vmf = halo4_per_pixel_sample(&sampled.texels, uv);
                    dot([vmf[0][0], vmf[0][1], vmf[0][2]], world) > 0.0
                };
                tested += 1;
                facing += usize::from(lobe([u, v]));
                flipped += usize::from(lobe([u, 1.0 - v]));
                if tested >= 20_000 {
                    break 'bsps;
                }
            }
        }
    }
    eprintln!("ca_warhouse: {facing} of {tested} texels face their vertices' normals; v flipped {flipped}");
    assert!(tested > 100);
    assert!(facing as f32 > 0.6 * tested as f32, "{facing} of {tested}");
    assert!(facing > flipped, "control: flipped in v, {flipped} face");

    probes_give_themselves_back("ca_warhouse", &halo4_air_probes(&loaded), &sampling, halo4_blend_air_probes);

    let states = lit_states(&tags, &loaded);
    let lights: Vec<_> = loaded
        .objects
        .iter()
        .filter_map(|(index, _)| match &states.row(index).light {
            ObjectLight::Halo4(light) => Some(std::sync::Arc::clone(light)),
            _ => None,
        })
        .collect();
    assert!(!lights.is_empty() && sampling.any_lightmap());
    assert!(lights.iter().all(|light| light.source != Halo4LightingSource::DefaultLighting), "an object with the frame's defaults");
    assert!(lights.iter().filter(|light| light.source == Halo4LightingSource::SurfaceWithProbeSh).all(|light| light.confidence <= 0.99));
}

/// How air probes are blended at a point: the sample and the nearest probe's distance.
type ProbeBlend = fn(
    &[blam_sim::geometry::geometry_sampling_halo4::Halo4AirProbe],
    blam_tags::math::RealPoint3d,
    f32,
    &blam_sim::geometry::geometry_sampling_halo4::Halo4Sampling,
) -> (Option<blam_sim::geometry::geometry_sampling_halo4::Halo4Sample>, f32);

/// Each air probe blended at its own place is that probe (the weight of a
/// probe at distance 0 is `1 / 0.01³`), its BSP's and pure.
fn probes_give_themselves_back(
    name: &str,
    probes: &[blam_sim::geometry::geometry_sampling_halo4::Halo4AirProbe],
    sampling: &blam_sim::geometry::geometry_sampling_halo4::Halo4Sampling,
    blend: ProbeBlend,
) {
    let mut itself = 0;
    for probe in probes {
        let (sample, closest) = blend(probes, probe.position, f32::MAX, sampling);
        let sample = sample.unwrap_or_else(|| panic!("{name}: no sample at a probe"));
        assert!(closest < 1e-3 && sample.pure_air_probe, "{name}: {closest}");
        let same = (0..3).all(|channel| (0..9).all(|term| (sample.sh[channel][term] - probe.sh[channel][term]).abs() <= 1e-3 * probe.sh[channel][term].abs().max(1.0)));
        itself += usize::from(same && sample.bsp == Some(probe.bsp));
    }
    eprintln!("{name}: {itself} of {} air probes give themselves back", probes.len());
    assert!(!probes.is_empty() && itself * 10 >= probes.len() * 9, "{name}: {itself} of {} probes", probes.len());
}

/// ca_gore_valley: its air probes give themselves back where they stand, and
/// none of its objects is drawn with the frame's defaults.
#[test]
fn gore_valley_probes_and_decorators() {
    use blam_sim::geometry::geometry_sampling::sampled_bsps;
    use blam_sim::geometry::geometry_sampling_halo4::{halo4_air_probes, halo4_blend_air_probes, halo4_sampling_load};
    use blam_sim::objects::object_states::ObjectLight;
    use blam_sim::render::render_objects_static_lighting_halo4::Halo4LightingSource;

    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\ca_gore_valley\\ca_gore_valley", None);
    let sampling = halo4_sampling_load(sampled_bsps(&loaded.level), &tags);
    probes_give_themselves_back("ca_gore_valley", &halo4_air_probes(&loaded), &sampling, halo4_blend_air_probes);
    let states = lit_states(&tags, &loaded);
    for (index, _) in loaded.objects.iter() {
        if let ObjectLight::Halo4(light) = &states.row(index).light {
            assert_ne!(light.source, Halo4LightingSource::DefaultLighting, "{index:?}");
        }
    }
    assert!(plants(&loaded) > 0);
}

/// ca_rattler's forward spot (lighting info instance 783): its `Intensity`,
/// `Distance Attenuation End` and `Outer Cone End` are functions, and the
/// read takes them (10, 3.5 to 30 and 40 to 160 in the kit). Without them
/// the light would have intensity 1 and no reach (the read's fallbacks).
#[test]
fn rattler_spot_reads_its_functions() {
    use blam_sim::structures::structure_lighting_info_halo4::{Halo4LightMode, Halo4LightType, Halo4LightingInfo};

    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let info = tags.runtime::<Halo4LightingInfo>((b"stli", "levels\\dlc\\ca_rattler\\ca_rattler"), &()).unwrap_or_else(|error| panic!("{error}"));
    let instance = &info.instances[783];
    let definition = &info.definitions[instance.definition.expect("instance 783 names a definition") as usize];
    eprintln!("ca_rattler 783: intensity {}, end {}, outer {}", definition.intensity, definition.attenuation_end, definition.outer_cone);
    assert_eq!((instance.mode, definition.light_type), (Halo4LightMode::Dynamic, Halo4LightType::Spot));
    let functions = &definition.functions;
    assert!(functions.intensity.is_some() && functions.attenuation_end.is_some() && functions.outer_cone.is_some());
    assert!((definition.intensity - 10.0).abs() < 1e-4, "intensity {}", definition.intensity);
    assert!((3.5..=30.0).contains(&definition.attenuation_end), "end {}", definition.attenuation_end);
    assert!((40.0..=160.0).contains(&definition.outer_cone), "outer {}", definition.outer_cone);
}

/// h100: ODST lights its plants on the lightmap's activation
/// (`structure_bsp_light_decorators_from_scenario`, `0x14092CAA0`). Unlit,
/// bytes 12 to 15 would hold the sRGB tint and the ground tint, which the
/// shader reads as RGBE: the floor litter (`hub_garbage_bits`) glowed about
/// 6.7 times its tint. Lit, every plant of a BSP with a lightmap is lit and
/// the night hub's litter is dim.
#[test]
fn h100_decorators_are_lit_before_they_draw() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\atlas\\h100\\h100", None);
    let decorators = &loaded.assembly.decorators;
    let mut litter = Vec::new();
    let mut lit = 0;
    for bsp in &decorators.bsps {
        let has_lightmap = loaded.bsp(bsp.bsp).is_some_and(|held| held.lightmap.is_some());
        for set in &bsp.sets {
            let count = (set.instances.len() / PLANT_BYTES) as u32;
            lit += set.lit;
            if !has_lightmap {
                continue;
            }
            assert_eq!(set.lit, count, "BSP {} set {}: every plant is lit", bsp.bsp, set.set);
            let tag = decorators.sets[usize::from(set.set)].tag.as_ref();
            if tag.is_some_and(|tag| tag.path.to_ascii_lowercase().ends_with("hub_garbage_bits")) {
                litter.extend(set.instances.as_chunks::<PLANT_BYTES>().0.iter().map(|plant| plant_light(plant).into_iter().fold(0.0, f32::max)));
            }
        }
    }
    let brightest = median(litter.clone());
    eprintln!("h100: {lit} plants lit; litter's brightest channel at the median {brightest} ({} plants)", litter.len());
    assert!(lit > 0, "the hub's plants are lit");
    assert!(!litter.is_empty(), "the hub's litter is lit");
    assert!(brightest < 1.0, "lit, the night hub's litter is dim ({brightest})");
}

/// forge_halo_shared: the packed light of each per-vertex instance's vertex
/// leans toward the vertex's world normal (the first lobe of
/// `per_vertex_sample_terms`); paired with another vertex's normal it leans
/// less (the control). The per-pixel clusters' texels face their vertices'
/// normals; read with v flipped they do not (the control).
#[test]
fn forge_halo_assembles() {
    use blam_sim::geometry::geometry_sampling::sampled_bsps;
    use blam_sim::geometry::geometry_sampling_reach::{per_vertex_sample_terms, reach_sampling_load};
    use blam_sim::scenario::scenario_lightmap_reach::{ReachInstanceLighting, decode_dual_vmf_texel};
    use blam_tags::math::real_math::unit_or_unchanged;

    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\forge_halo\\forge_halo", None);
    let shared = loaded
        .bsps
        .iter()
        .find(|bsp| loaded.scenario.bsps[usize::from(bsp.index)].structure.as_ref().is_some_and(|structure| structure.path.ends_with("forge_halo_shared")))
        .expect("forge_halo_shared is active");
    let sampling = reach_sampling_load(sampled_bsps(&loaded.level), &tags);
    let sampled = sampling.bsp(shared.index).expect("forge_halo_shared's sampling");
    let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len().max(1) as f32;
    let view_of = |mesh: Option<u16>| mesh.and_then(|mesh| shared.geometry.mesh(usize::from(mesh))?.pieces.first().map(|piece| piece.view()));

    let (mut directions, mut normals) = (Vec::new(), Vec::new());
    let vertex_light = sampled.lighting.per_vertex.as_ref().expect("forge_halo_shared has per-vertex light");
    for (index, (lighting, _)) in sampled.lighting.instances.iter().enumerate() {
        let ReachInstanceLighting::PerVertex { block, hdr_scale } = *lighting else { continue };
        let instance = &shared.structure.instances[index];
        let Some(view) = view_of(instance.definition.and_then(|definition| shared.structure.definitions.get(usize::from(definition))?.mesh)) else { continue };
        let m = &instance.transform;
        for vertex in 0..view.vertex_count() {
            let Some(bytes) = vertex_light.probe(usize::from(block), vertex as usize) else { continue };
            let n = view.normal(vertex);
            let world = unit_or_unchanged([0, 1, 2].map(|axis| n[0] * m.forward.to_array()[axis] + n[1] * m.left.to_array()[axis] + n[2] * m.up.to_array()[axis]));
            let terms = per_vertex_sample_terms(bytes, hdr_scale);
            directions.push([terms[0][0], terms[0][1], terms[0][2]]);
            normals.push(world);
        }
    }
    let count = directions.len();
    let own: Vec<f32> = directions.iter().zip(&normals).map(|(direction, normal)| dot(*direction, *normal)).collect();
    let other: Vec<f32> = (0..count).map(|at| dot(directions[at], normals[(at + count / 2) % count.max(1)])).collect();
    let (right, shuffled) = (mean(&own), mean(&other));
    eprintln!("forge_halo_shared per vertex: {count} vertices, mean dot(direction, normal) {right:.3}, with another's normal {shuffled:.3}");
    assert!(count > 1000);
    assert!(right > 0.6 && right > shuffled, "per vertex: {right} against {shuffled}");

    let (Some(direction), Some(intensity)) = (sampled.direction.as_ref(), sampled.intensity.as_ref()) else { panic!("forge_halo_shared's per-pixel bitmaps did not decode") };
    let terms = |uv: [f32; 2]| {
        let texels = [intensity.texel_at(0, uv, false)?, intensity.texel_at(1, uv, false)?, intensity.texel_at(2, uv, false)?];
        Some(decode_dual_vmf_texel(direction.texel_at(0, uv, false)?, texels, sampled.scale))
    };
    let (mut right, mut flipped) = (Vec::new(), Vec::new());
    for (index, cluster) in shared.structure.clusters.iter().enumerate() {
        if sampled.lighting.clusters.get(index).copied().flatten().is_some() {
            continue;
        }
        let Some(view) = view_of(cluster.mesh) else { continue };
        for vertex in 0..view.vertex_count() {
            let normal = unit_or_unchanged(view.normal(vertex));
            let [u, v] = view.lightmap_texcoord(vertex);
            if let (Some(a), Some(b)) = (terms([u, v]), terms([u, 1.0 - v])) {
                right.push(dot([a[0][0], a[0][1], a[0][2]], normal));
                flipped.push(dot([b[0][0], b[0][1], b[0][2]], normal));
            }
        }
    }
    let (r, f) = (mean(&right), mean(&flipped));
    eprintln!("forge_halo_shared per pixel: {} vertices, mean dot(direction, normal) {r:.3}, v flipped {f:.3}", right.len());
    assert!(right.len() > 1000);
    assert!(r > 0.8 && r > f + 0.3, "per pixel: {r} against {f}");
}

/// forge_halo's plants take the light of the ground under them: the rays meet
/// the structure and read its lightmap. Lit by the sky, as when the rays found
/// no triangle, the green light at the median was about 1.1; the ground's is
/// under 0.6.
#[test]
fn forge_halo_decorators_light_from_the_ground() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\forge_halo\\forge_halo", None);
    let lit = lit_plants(&loaded);
    let green: Vec<f32> = loaded
        .assembly
        .decorators
        .bsps
        .iter()
        .flat_map(|bsp| &bsp.sets)
        .flat_map(|set| set.instances.as_chunks::<PLANT_BYTES>().0.iter().map(|plant| plant_light(plant)[1]))
        .collect();
    let green = median(green);
    eprintln!("forge_halo: {lit} plants lit, median green light {green}");
    assert!(lit > 100_000, "{lit} plants lit");
    assert!(green < 0.6, "the ground's light, not the sky's ({green})");
}

/// A ray from a forge_halo plant down to the ground reads the ground's albedo
/// (`light_placement`, X `0x82797D00`, takes it as the plant's ground color):
/// nine in ten hits have one. The control: with the materials' albedo
/// dropped from the sampling none has.
#[test]
fn forge_halo_decorator_rays_read_the_ground_albedo() {
    use blam_sim::geometry::geometry_sampling::{level_sampling_load, sampled_bsps};
    use blam_sim::geometry::geometry_sampling_reach::{ReachSampleOutcome, reach_sample, reach_sampling_load};
    use blam_tags::math::RealVector3d;

    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\forge_halo\\forge_halo", None);
    let with = level_sampling_load(sampled_bsps(&loaded.level), &tags);
    let mut without = with.clone();
    for bsp in &mut without.bsps {
        bsp.albedo.clear();
    }
    let sampling = reach_sampling_load(sampled_bsps(&loaded.level), &tags);
    let (mut hits, mut colored, mut control) = (0usize, 0usize, 0usize);
    for bsp in &loaded.assembly.decorators.bsps {
        for set in &bsp.sets {
            for block in &set.blocks {
                let first = block.first as usize * PLANT_BYTES;
                let plants = &set.instances[first..first + usize::from(block.count) * PLANT_BYTES];
                for plant in plants.as_chunks::<PLANT_BYTES>().0.iter().step_by(97).take(60) {
                    let [x, y, z] = plant_position(GameId::HaloReach, plant, block);
                    let (start, down) = (point(x, y, z + 0.5), RealVector3d { i: 0.0, j: 0.0, k: -3.0 });
                    if let (ReachSampleOutcome::Success, Some(sample)) = reach_sample(&loaded.level, &with, &sampling, start, down) {
                        hits += 1;
                        colored += usize::from(sample.albedo.iter().any(|&channel| channel > 0.0));
                    }
                    if let (ReachSampleOutcome::Success, Some(sample)) = reach_sample(&loaded.level, &without, &sampling, start, down) {
                        control += usize::from(sample.albedo.iter().any(|&channel| channel > 0.0));
                    }
                }
            }
        }
    }
    eprintln!("forge_halo: {hits} ground hits, {colored} with an albedo; without the albedo {control}");
    assert!(hits > 100 && colored * 10 > hits * 9, "{colored} of {hits}");
    assert_eq!(control, 0, "control: no albedo loaded, none read");
}

/// The instance broad phase answers every ray from forge_halo's plants as the
/// scan of every instance does, bit for bit; the control: the rays do meet
/// instances. That one worker and several assemble the same plants is in
/// `one_worker_assembles_what_several_do`, which has forge_halo too.
#[test]
fn forge_halo_decorator_speed_work_changes_no_result() {
    use blam_sim::physics::collision_bsp::CollisionTestFlags;
    use blam_sim::physics::collision_instanced_geometry::InstanceHit;
    use blam_tags::math::RealVector3d;

    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\forge_halo\\forge_halo", None);
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let directions: [[f32; 3]; 10] =
        [[0.0, 0.0, -3.0], [0.0, 0.0, 3.0], [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, -3.0, 0.0], [2.0, 2.0, -1.0], [-40.0, 7.0, -2.0], [9.0, -60.0, 1.0], [0.3, 0.2, -90.0]];
    let starts: Vec<[f32; 3]> = loaded
        .assembly
        .decorators
        .bsps
        .iter()
        .flat_map(|bsp| &bsp.sets)
        .flat_map(|set| {
            set.blocks.iter().flat_map(move |block| {
                let first = block.first as usize * PLANT_BYTES;
                let plants = &set.instances[first..first + usize::from(block.count) * PLANT_BYTES];
                plants.as_chunks::<PLANT_BYTES>().0.iter().map(move |plant| plant_position(GameId::HaloReach, plant, block))
            })
        })
        .step_by(31)
        .take(4000)
        .collect();
    let key = |hit: Option<InstanceHit>| {
        hit.map(|hit| (hit.instance, hit.local.surface, hit.local.t.to_bits(), [hit.point.x, hit.point.y, hit.point.z, hit.normal.i, hit.normal.j, hit.normal.k].map(f32::to_bits)))
    };
    let (mut rays, mut instance_hits) = (0usize, 0usize);
    for bsp in loaded.bsps.iter().filter_map(|bsp| loaded.collision.bsp(bsp.index)) {
        for &[x, y, z] in &starts {
            for direction in directions {
                let start = point(x, y, z + 0.5);
                let along = RealVector3d { i: direction[0], j: direction[1], k: direction[2] };
                for max_t in [1.0f32, 0.37] {
                    let scan = bsp.instances.test_vector_scan(start, along, max_t, flags);
                    assert_eq!(key(bsp.instances.test_vector(start, along, max_t, flags)), key(scan), "a ray from {start:?} along {direction:?} to {max_t}");
                    rays += 1;
                    instance_hits += usize::from(scan.is_some());
                }
            }
        }
    }
    eprintln!("forge_halo: {rays} rays agree, {instance_hits} meet an instance");
    assert!(instance_hits > 500, "control: the rays reach instances ({instance_hits})");
}

/// 70_boneyard (409 stored scenery probes): a root scenery with a stored probe
/// in a BSP it touches and no air probe name is lit by that probe, terms and
/// analytical light equal, unless an earlier rule (the sky, the air probes
/// first) took it; the stored probe comes before any ray. The control:
/// scenery without a stored probe never takes the probe rule.
#[test]
fn boneyard_probed_scenery_take_their_stored_probe() {
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::objects::object_states::ObjectLight;
    use blam_sim::render::render_objects_static_lighting_reach::ReachLightingSource;
    use blam_sim::scenario::scenario_lightmap_reach::reach_probe;

    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\70_boneyard\\70_boneyard", None);
    let states = lit_states(&tags, &loaded);
    let (mut probed, mut took, mut unprobed) = (0, 0, 0);
    for (index, object) in loaded.objects.iter() {
        let ObjectLight::Reach(light) = &states.row(index).light else { continue };
        let Some(placement) = placement_of(&loaded, object) else { continue };
        if object.parent.is_some() || placement.kind != ObjectType::Scenery || placement.light_airprobe.is_some() {
            continue;
        }
        let stored = loaded
            .bsps
            .iter()
            .filter(|bsp| object.bsps.contains(bsp.index))
            .filter_map(|bsp| bsp.lightmap.as_ref())
            .find_map(|lightmap| lightmap.scenery_probes.iter().find(|probe| probe.unique_id as u32 == placement.unique_id)?.probe.as_ref().and_then(reach_probe));
        match stored {
            Some((terms, analytical)) => {
                probed += 1;
                assert!(
                    matches!(light.source, ReachLightingSource::SceneryProbe | ReachLightingSource::Sky | ReachLightingSource::AirProbes),
                    "{index:?} has a stored probe and is lit by {:?}",
                    light.source
                );
                if light.source == ReachLightingSource::SceneryProbe {
                    assert!(light.terms == terms && light.analytical_light_index == analytical, "{index:?}: not its stored probe");
                    took += 1;
                }
            }
            None => {
                unprobed += 1;
                assert_ne!(light.source, ReachLightingSource::SceneryProbe, "control: {index:?} has no stored probe");
            }
        }
    }
    eprintln!("70_boneyard: {probed} probed scenery, {took} lit by their probe, {unprobed} without one");
    assert!(probed > 0 && took * 10 >= probed * 9, "{took} of {probed}");
}

/// m10's sunk cliff rocks (set `tree_m10_cliffs`, placements 4827, 4829 and
/// 4830 near (181.34, 31.33, −8.78)): the plants there are owned by the BSP
/// the editor's last build stored for all three, `m10_000` (the first BSP in
/// connect order to find a leaf, `structure_bsp_build_decorators_from_scenario`
/// X `0x82FECD90`), and none of them is dark beside its neighbours (4829 was
/// a twentieth of them once, lit from back faces of an instance's collision
/// shell below the cliff).
#[test]
fn m10_sunk_rocks_are_owned_as_the_game_owns_them() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\solo\\m10\\m10", None);
    let decorators = &loaded.assembly.decorators;
    let cliffs = decorators
        .sets
        .iter()
        .position(|set| set.tag.as_ref().is_some_and(|tag| tag.path.eq_ignore_ascii_case("levels\\shared\\decorators\\tree_m10_cliffs\\tree_m10_cliffs")))
        .expect("m10 places tree_m10_cliffs");
    let rocks = [181.34, 31.33, -8.78];
    let luminance = |color: [f32; 3]| 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
    let mut near: Vec<(u8, f32)> = Vec::new();
    for bsp in &decorators.bsps {
        for set in bsp.sets.iter().filter(|set| usize::from(set.set) == cliffs) {
            for block in &set.blocks {
                let first = block.first as usize * PLANT_BYTES;
                let plants = &set.instances[first..first + usize::from(block.count) * PLANT_BYTES];
                for plant in plants.as_chunks::<PLANT_BYTES>().0 {
                    if distance(plant_position(GameId::HaloReach, plant, block), rocks) <= 8.0 {
                        near.push((bsp.bsp, luminance(plant_light(plant))));
                    }
                }
            }
        }
    }
    eprintln!("m10: {} cliff plants within 8 units of the rocks: {near:?}", near.len());
    assert!(near.len() >= 3, "the rocks are planted");
    let owner = loaded.scenario.bsps.iter().position(|bsp| bsp.structure.as_ref().is_some_and(|structure| structure.path.to_ascii_lowercase().ends_with("m10_000"))).expect("m10_000");
    assert!(near.iter().all(|(bsp, _)| usize::from(*bsp) == owner), "the plants are m10_000's, as the editor stored");
    let typical = median(near.iter().map(|(_, light)| *light).collect());
    assert!(near.iter().all(|(_, light)| *light * 10.0 > typical), "a rock is dark beside its neighbours: {typical} at the median");
}
