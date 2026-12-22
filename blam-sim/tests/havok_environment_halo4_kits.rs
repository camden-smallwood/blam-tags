//! Halo 4's Havok environment (`physics::havok_environment_halo4`) on
//! `z11_valhalla`:
//!
//! 1. every Havok blob of the BSP and its prefabs decodes, and the prefabs
//!    are placed;
//! 2. a ray down from each of the first 2,000 plants meets an instance
//!    within 0.1 wu of the plant's place. Control: the same ray without a
//!    Havok layer (the structure's collision BSP alone) meets the ground
//!    metres below, or nothing;
//! 3. rays of the particles' layer meet the play collision under the same
//!    plants.
//!
//! Kit from `BLAM_TEST_H4EK`. Counts print.

use blam_sim::decorators::decorator_bake::decorators_bake;
use blam_sim::decorators::decorator_rules::DecoratorRules;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::physics::havok_environment_halo4::{LAYER_DECAL, LAYER_PARTICLE};
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags::math::unit_vector_quantization::unpack_uhend3n;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

/// How near a plant's place a hit must be to count as its ground.
const TOLERANCE: f32 = 0.1;

const VALHALLA: &str = "levels\\multi\\z11_valhalla\\z11_valhalla";

fn load() -> Option<(Tags, Level)> {
    let root = kit_tags("BLAM_TEST_H4EK")?;
    let definitions = definitions_root();
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo4), definitions_root: definitions.clone() };
    let tags = TagKit::of_source(&source, &definitions).tags();
    let inputs = LevelInputs { scenario: VALHALLA, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
    let level = Level::load(&tags, &inputs).unwrap_or_else(|e| panic!("{VALHALLA}: {e:?}"));
    Some((tags, level))
}

/// The places of the level's first `most` plants, each with how far its
/// packed height can be off: a 1,023rd of its block's.
fn plants(tags: &Tags, level: &Level, most: usize) -> Vec<([f32; 3], f32)> {
    let placed = decorators_bake(level, &DecoratorRules::HALO4, None, tags, 4).unwrap_or_else(|e| panic!("{VALHALLA}: {e:?}"));
    let mut out = Vec::new();
    for set in placed.bsps.iter().flat_map(|bsp| &bsp.sets) {
        for block in &set.blocks {
            let packed = set.instances.as_chunks::<16>().0.iter().skip(block.first as usize).take(usize::from(block.count));
            out.extend(packed.map(|bytes| {
                let shares = unpack_uhend3n(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
                let place = std::array::from_fn(|axis| shares[axis] * block.bounds_size[axis] + block.bounds_min[axis]);
                (place, block.bounds_size[2] / 1023.0)
            }));
        }
        if out.len() >= most {
            break;
        }
    }
    out.truncate(most);
    out
}

#[test]
fn valhalla_havok_environment() {
    let Some((tags, level)) = load() else { return };
    for note in tags.report().notes().iter().filter(|note| note.to_lowercase().contains("havok")) {
        eprintln!("  note: {note}");
    }

    // 1. The decode.
    let (_, bsp) = &level.collision.bsps[0];
    let env = &bsp.instances.havok;
    assert!(bsp.instances.havok_error.is_none(), "{:?}", bsp.instances.havok_error);
    let instances: usize = env.compounds.iter().map(|c| c.instances.len()).sum();
    let triangles: usize = env.compounds.iter().flat_map(|c| c.meshes.iter()).map(|m| m.triangles.len()).sum();
    eprintln!(
        "valhalla havok: {} compounds, {instances} instances, {triangles} triangles; {} prefab BSPs, {} placements",
        env.compounds.len(),
        env.prefabs.len(),
        env.placements.len()
    );
    assert_eq!(env.compounds.len(), 4);
    assert_eq!(instances, 16 + 2 + 237 + 579);
    assert!(!env.placements.is_empty() && !env.prefabs.is_empty(), "no prefab placed");
    assert!(level.collision.havok_filter.is_some());

    // 2. Rays down from the plants.
    let plants = plants(&tags, &level, 2000);
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let down = |place: &[f32; 3], length: f32, layer: Option<u8>| {
        let start = RealPoint3d { x: place[0], y: place[1], z: place[2] + 1.0 };
        level.collision.test_vector_layer(level.active, start, RealVector3d { i: 0.0, j: 0.0, k: -length }, flags, layer)
    };
    let (mut near, mut control_near) = (0usize, 0usize);
    let (mut heights, mut control_heights) = (Vec::new(), Vec::new());
    for (place, step) in &plants {
        let hit = down(place, 2.0, Some(LAYER_DECAL));
        let height = hit.map_or(f32::MAX, |h| (h.point.z - place[2]).abs());
        if height < TOLERANCE + step {
            near += 1;
            assert!(hit.is_some_and(|h| h.havok.is_some() && h.instance.is_some()), "a Havok hit carries its instance");
        }
        heights.push(height);
        let control = down(place, 40.0, None).map_or(f32::MAX, |h| (h.point.z - place[2]).abs());
        control_near += usize::from(control < TOLERANCE + step);
        control_heights.push(control);
    }
    let tried = plants.len();
    assert!(tried >= 1000, "{tried} plants");
    let at = |heights: &mut Vec<f32>, share: f32| {
        heights.sort_by(f32::total_cmp);
        heights[((heights.len() - 1) as f32 * share) as usize]
    };
    eprintln!(
        "rays down: {near}/{tried} meet an instance within {TOLERANCE} wu (control, structure only: {control_near}); |dz| p50 {} p90 {} (control p50 {} p90 {})",
        at(&mut heights, 0.5),
        at(&mut heights, 0.9),
        at(&mut control_heights, 0.5),
        at(&mut control_heights, 0.9)
    );
    assert!(near * 100 >= tried * 90, "only {near} of {tried} rays met the ground at the plant");
    assert!(control_near * 100 <= tried * 50, "the structure-only control met {control_near} of {tried}");

    // 3. Particles (layer 2) meet the play-collision shell: most of the same
    // rays hit within half a unit.
    let particle_near = plants
        .iter()
        .filter(|(place, _)| down(place, 2.0, Some(LAYER_PARTICLE)).is_some_and(|h| h.havok.is_some() && (h.point.z - place[2]).abs() < 0.5))
        .count();
    eprintln!("particle rays: {particle_near}/{tried} meet the play collision within 0.5 wu");
    assert!(particle_near * 100 >= tried * 80, "particle rays: {particle_near}");
}
