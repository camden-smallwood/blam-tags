//! Instance imposters built from the BSPs' `instance imposters` tags
//! (`structure_instance_imposters_reach`) on kit levels.
//!
//! - Reach `20_sword_slayer`: the imposters match, and a matched imposter's
//!   raw vertices lie on its own instance's world sphere (2 radii and 2 wu
//!   of slack), where against another instance's sphere most do not (the
//!   control); the transition distances the build leaves agree with the
//!   ones the tool stored on the sbsp for imposters whose checksum carries
//!   none (the tool ran the same rule), and Halo 4's rule on the same
//!   instances does not (the control).
//! - Reach `20_sword_slayer` again: the polygon imposters stay inside
//!   their own instance's world sphere (1.1 radii and 0.5 wu), so an
//!   imposter drawn wider than its instance on screen is the tool's hull,
//!   not a placement or scale error (the control: doubled about the center,
//!   most leave it).
//! - Halo 4 `ca_warhouse` (the merged level): the imposters match and lie
//!   on their instances; no rainbow box is built.
//!
//! Kits from `BLAM_TEST_HREK` / `BLAM_TEST_H4EK` (roots). Counts print.

mod visibility_common;

use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_instance_imposters_reach::{BspInstanceImposters, ImposterRule, InstanceImposter, InstanceImposterKind};
use blam_tags::game::GameId;
use visibility_common::{kit, level};

const SWORD_SLAYER: &str = "levels\\multi\\20_sword_slayer\\20_sword_slayer";
const WARHOUSE: &str = "levels\\multi\\ca_warhouse\\ca_warhouse";

/// What each active BSP that has the tag built.
fn imposters(level: &Level) -> Vec<&BspInstanceImposters> {
    level.bsps.iter().filter_map(|bsp| bsp.imposters.as_deref()).collect()
}

fn print(name: &str, found: &[&BspInstanceImposters]) {
    eprintln!("{name}: {} BSPs with imposters", found.len());
    for b in found {
        eprintln!("  bsp {} {}: {:?}; atlas {:?} scale {:?}; decompressed {}", b.bsp, b.tag.path, b.build.counts, b.atlas.as_ref().map(|a| a.path.as_str()), b.atlas_tile_scale, b.decompressed);
    }
}

/// Whether every vertex of `imposter` lies within 2 radii and 2 wu of
/// `center`.
fn lies_on(imposter: &InstanceImposter, center: [f32; 3], radius: f32) -> bool {
    let reach = 2.0 * radius + 2.0;
    imposter.vertices.iter().all(|v| {
        let d = (0..3).map(|k| (v.position[k] - center[k]).powi(2)).sum::<f32>().sqrt();
        d <= reach
    })
}

/// `(on their own instance, on the next imposter's instance)` over the
/// matched (non-box) imposters of `found`.
fn placement(found: &[&BspInstanceImposters]) -> (usize, usize, usize) {
    let (mut own, mut other, mut total) = (0, 0, 0);
    for b in found {
        let list: Vec<&InstanceImposter> = b.build.imposters.iter().filter(|i| i.kind != InstanceImposterKind::RainbowBox).collect();
        for (k, imposter) in list.iter().enumerate() {
            total += 1;
            own += usize::from(lies_on(imposter, imposter.world_center, imposter.world_radius));
            let next = list[(k + list.len() / 2) % list.len()];
            other += usize::from(lies_on(imposter, next.world_center, next.world_radius));
        }
    }
    (own, other, total)
}

#[test]
fn reach_sword_slayer_imposters_lie_on_their_instances() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let level = level(&kit.tags(), SWORD_SLAYER, None);
    let found = imposters(&level);
    print("20_sword_slayer", &found);
    assert!(!found.is_empty(), "no BSP built imposters");
    let matched: usize = found.iter().map(|b| b.build.counts.matched).sum();
    let members: usize = found.iter().map(|b| b.build.counts.members).sum();
    assert!(matched * 10 >= members * 9, "{matched} of {members} members matched");
    let (own, other, total) = placement(&found);
    eprintln!("NOTE 20_sword_slayer: {own} of {total} imposters lie on their instances, {other} on another's");
    assert!(total > 100 && own * 100 >= total * 95, "{own} of {total} on their own instances");
    assert!(other * 2 < total, "the control: {other} of {total} also lie on another instance");

    // The stored distances: where the checksum's is unset the tool ran
    // Reach's rule.
    let (mut agree, mut halo4_agree, mut compared) = (0, 0, 0);
    for b in &found {
        let Some(loaded) = level.bsp(b.bsp) else { continue };
        for imposter in b.build.imposters.iter().filter(|i| i.kind == InstanceImposterKind::Polygon) {
            let stored = loaded.structure.instances[usize::from(imposter.instance)].imposter_transition_distance;
            let r = imposter.world_radius;
            if (imposter.transition_distance - ImposterRule::Reach.transition_distance(0.0, imposter.policy, r)).abs() > 1e-3 {
                continue;
            }
            compared += 1;
            agree += usize::from((stored - imposter.transition_distance).abs() <= 1e-3 * stored.abs().max(1.0));
            let other = ImposterRule::Halo4.transition_distance(0.0, imposter.policy, r);
            halo4_agree += usize::from((stored - other).abs() <= 1e-3 * stored.abs().max(1.0));
        }
    }
    eprintln!("NOTE 20_sword_slayer distances: {agree} of {compared} agree with the stored; Halo 4's rule {halo4_agree}");
    assert!(compared > 100 && agree * 100 >= compared * 95, "{agree} of {compared} distances agree");
    assert!(halo4_agree * 2 < compared, "the control: Halo 4's rule agrees with {halo4_agree} of {compared}");
}

/// How far past its instance's world sphere a polygon imposter reaches:
/// `max |v − center| / radius` over its vertices, with `scaled` the
/// vertices moved `scaled` times as far from the center (1: as built).
fn reach_ratio(imposter: &InstanceImposter, scaled: f32) -> f32 {
    let c = imposter.world_center;
    imposter
        .vertices
        .iter()
        .map(|v| (0..3).map(|k| ((v.position[k] - c[k]) * scaled).powi(2)).sum::<f32>().sqrt() / imposter.world_radius.max(1e-3))
        .fold(0.0, f32::max)
}

/// Reach `20_sword_slayer`'s polygon imposters stay inside their own
/// instance's world sphere: the extent a camera sees comes from the tool's
/// hull, not from the placement. The game places the tag's raw world
/// vertices as they are, or moves them by `instance matrix ·
/// inverse(checksum matrix)` (`align_instance_imposters_to_instances` X
/// `0x833BD0A8`, the checksum's scale squared below version 1); a scale or
/// basis applied wrongly would carry the hull past the sphere by its
/// factor. The bound: every vertex within 1.1 radii and 0.5 wu of the
/// center, for 95% of the polygons (a hull of points inside a sphere lies
/// inside it; the slack is the tool's simplification). The control: the
/// same vertices twice as far from the center leave most outside.
#[test]
fn reach_sword_slayer_polygon_imposters_stay_inside_their_instances() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let level = level(&kit.tags(), SWORD_SLAYER, None);
    let found = imposters(&level);
    let polygons: Vec<&InstanceImposter> = found.iter().flat_map(|b| b.build.imposters.iter()).filter(|i| i.kind == InstanceImposterKind::Polygon && i.world_radius > 0.5).collect();
    let inside = |scaled: f32| polygons.iter().filter(|i| reach_ratio(i, scaled) * i.world_radius <= 1.1 * i.world_radius + 0.5).count();
    let mut ratios: Vec<f32> = polygons.iter().map(|i| reach_ratio(i, 1.0)).collect();
    ratios.sort_by(f32::total_cmp);
    let at = |q: f32| ratios.get(((ratios.len() as f32 - 1.0) * q) as usize).copied().unwrap_or(0.0);
    let moved: usize = found.iter().map(|b| b.build.counts.moved).sum();
    let (own, doubled) = (inside(1.0), inside(2.0));
    eprintln!(
        "NOTE 20_sword_slayer polygon extent: {own} of {} inside their sphere (doubled {doubled}); reach / radius median {:.2}, 95th {:.2}, max {:.2}; {moved} moved by the checksum",
        polygons.len(),
        at(0.5),
        at(0.95),
        at(1.0)
    );
    assert!(polygons.len() > 100, "{} polygon imposters", polygons.len());
    assert!(own * 100 >= polygons.len() * 95, "{own} of {} polygon imposters stay inside their instance's sphere", polygons.len());
    assert!(doubled * 2 < polygons.len(), "the control: doubled, {doubled} of {} still inside", polygons.len());
}

#[test]
fn halo4_warhouse_imposters_lie_on_their_instances() {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let level = level(&kit.tags(), WARHOUSE, None);
    let found = imposters(&level);
    print("ca_warhouse", &found);
    assert!(!found.is_empty(), "no BSP built imposters");
    let boxes: usize = found.iter().map(|b| b.build.counts.rainbow_boxes).sum();
    assert_eq!(boxes, 0, "Halo 4 builds no rainbow box");
    let (own, other, total) = placement(&found);
    eprintln!("NOTE ca_warhouse: {own} of {total} imposters lie on their instances, {other} on another's");
    assert!(total > 100 && own * 100 >= total * 95, "{own} of {total} on their own instances");
    assert!(other * 2 < total, "the control: {other} of {total} also lie on another instance");
}
