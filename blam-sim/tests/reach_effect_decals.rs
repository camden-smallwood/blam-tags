//! The decals Halo: Reach's effects leave on a level: made where the cast meets
//! it, thinned out, faded and gone.
//!
//! Kit from `BLAM_TEST_HREK`; without it the test passes over.

mod visibility_common;

use blam_sim::effects::effect_globals::{DecalHoldback, EffectGlobals, EffectPriority};
use blam_sim::effects::effect_world::DecalRequest;
use blam_sim::structures::effect_decals_reach::{EffectDecalDefinitions, EffectDecals};
use blam_sim::structures::structure_runtime_decals::{DecalMesh, decals_place};
use blam_tags::game::GameId;
use visibility_common::{kit, level};

/// How far off the surface the effects stand.
const AWAY: f32 = 0.3;

/// Cast at surfaces of m10 that its own decals lie on: a system stands where
/// each hit, with the pieces of all its decals. Out of reach or with an
/// object in the way none is made (the controls). All are gone in the end, and a clock
/// that goes back makes the same ones again.
#[test]
fn an_effect_leaves_a_decal_where_it_points() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let level = level(&tags, r"levels\solo\m10\m10", None);
    let placed = decals_place(&level, &tags, 4).expect("the level's decals");
    let definitions = EffectDecalDefinitions::load(&tags, placed.systems.iter().map(|(tag, _)| tag.clone()));
    let requests: Vec<DecalRequest> = placed
        .meshes
        .iter()
        // The vertices of a piece on an instance are in the instance's space.
        .filter(|mesh| mesh.instance.is_none())
        .take(40)
        .filter_map(|mesh| {
            let normal = mesh.vertices.first()?.normal;
            Some(DecalRequest {
                decal: placed.systems.get(usize::from(mesh.system))?.0.clone(),
                origin: std::array::from_fn(|axis| mesh.center[axis] + AWAY * normal[axis]),
                direction: normal.map(|axis| -axis),
                up: if normal[2].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] },
                scale: 1.0,
                seed: 0,
                bsp: None,
                time: 1.0,
                owner: None,
                priority: EffectPriority::Normal,
                object_ahead: None,
            })
        })
        .collect();
    assert!(!requests.is_empty());

    let mut pool = EffectDecals::default();
    pool.advance(&definitions, &level, requests.clone(), 1.0);
    let centers: Vec<[f32; 3]> = pool.systems().map(|system| system.center).collect();
    eprintln!("m10: {} of {} casts left a decal system", centers.len(), requests.len());
    assert!(!centers.is_empty());
    for system in pool.systems() {
        assert!(!system.clusters.is_empty() && !system.decals.is_empty());
        assert!(system.decals.iter().flat_map(|decal| &decal.pieces).all(|piece| !piece.vertices.is_empty() && piece.indices.len() >= 3));
    }

    // One cast alone: nothing thins it out.
    let one = |change: &dyn Fn(&mut DecalRequest)| {
        let mut request = requests[0].clone();
        change(&mut request);
        let mut pool = EffectDecals::default();
        pool.advance(&definitions, &level, vec![request], 1.0);
        pool.systems().count()
    };
    let far_up = |request: &mut DecalRequest| request.origin[2] += 1000.0;
    assert_eq!(one(&far_up), 0, "nothing in reach");
    let blocked = |request: &mut DecalRequest| request.object_ahead = Some(0.0);
    assert_eq!(one(&blocked), 0, "an object is in the way");

    // More of one than the kit's budgets leave room for.
    let globals = EffectGlobals::of_kit(&tags).expect("the kit's effect globals");
    let room = |what| globals.available(what, EffectPriority::Normal);
    let asked = room(DecalHoldback::System) + 10;
    let mut full = EffectDecals::default();
    full.advance(&definitions, &level, vec![requests[0].clone(); asked], 1.0);
    let decals = || full.systems().flat_map(|system| &system.decals);
    let sum = |size: fn(&DecalMesh) -> usize| decals().flat_map(|decal| &decal.pieces).map(size).sum::<usize>();
    assert!(full.systems().count() <= room(DecalHoldback::System) && decals().count() <= room(DecalHoldback::Decal));
    assert!(sum(|piece| piece.vertices.len()) <= room(DecalHoldback::Vertex));
    assert!(sum(|piece| piece.indices.len()) <= room(DecalHoldback::Index));

    pool.advance(&definitions, &level, Vec::new(), 1.0e6);
    assert_eq!(pool.systems().count(), 0);
    pool.advance(&definitions, &level, requests, 1.0);
    assert_eq!(pool.systems().map(|system| system.center).collect::<Vec<_>>(), centers, "the map starts over");
}
