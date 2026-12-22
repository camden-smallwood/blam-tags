//! Collision queries against every kit level, over the three layouts
//! (classic: Halo CE and Halo 2; small: Halo 2's packed nodes and Halo 3
//! onward; large: MCC's `large collision bsp`).
//!
//! The gates, each with a case that must disagree:
//!
//! - **Points.** Every cluster portal of every BSP: a point 0.05 behind its
//!   plane from its centroid (along the normal) locates to the portal's back
//!   cluster, and 0.05 in front to its front cluster. The swapped sides must
//!   not agree.
//! - **Rays.** Sampled surfaces of every BSP: a short ray at the surface's
//!   centre, from the side it faces, hits that surface. The same ray from
//!   behind must not, for a one-sided surface.
//! - **The large layout** is exercised (Halo 3's `s3d_avalanche`, seven of
//!   ODST `h100`'s eleven BSPs), and node 0 of `040_voi` BSP 000 decodes to
//!   the value read in round 4.
//! - **CE rays** agree with the round-4 Python port of the engine's walk.
//! - **Placements.** A ray down from each placement of a few levels per game
//!   hits structure.
//!
//! Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`,
//! `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK` (kit roots or tags folders, through
//! `blam_tags::test_kits::kit_tags`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_sim::game::game_rules::GameRules;
use blam_sim::physics::collision_bsp::{CollisionBspModel, CollisionLayout, CollisionSurface, CollisionTestFlags};
use blam_sim::physics::collisions::{BspCollision, LevelCollision, structure_leaf_clusters};
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask};
use blam_sim::structures::structure_parts::StructurePartContext;
use blam_sim::tag_files::{LoadReport, TagKit, Tags};
use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

const SBSP: &str = "scenario_structure_bsp";

/// Surfaces aimed at per BSP, at an even stride.
const SURFACES_PER_BSP: usize = 400;

/// How near the crossing another face's hit counts as the same place, in
/// world units: the round-1 "misses" on Halo 3 and ODST instance
/// definitions were faces whose planes sit a few ten-thousandths apart
/// (`armory` definition 66: hit at t 0.49965 of a 0.02 ray).
const COINCIDENT: f32 = 0.0005;

/// How far off a portal plane the point tests go.
const PORTAL_STEP: f32 = 0.05;

/// The kit's tags folder and its tags; `None` when `var` is unset.
fn kit(var: &str, game: GameId) -> Option<(PathBuf, Tags)> {
    let root = kit_tags(var)?;
    let definitions = definitions_root();
    let source = TagSource::LooseFolder { root: root.clone(), game: Some(game), definitions_root: definitions.clone() };
    Some((root, TagKit::of_source(&source, &definitions).tags()))
}

/// A structure BSP's collision as its form reads it, and what the reader left
/// out.
fn read_collision(root: &TagStruct<'_>, game: GameId) -> (BspCollision, Vec<Arc<str>>) {
    let notes = LoadReport::default();
    let collision = BspCollision::read(root, &StructurePartContext { game, rules: GameRules::of(Some(game)), clusters: &[], notes: &notes });
    (collision, notes.notes())
}

/// Every structure BSP under the kit's tags folder, as tag paths.
fn structure_bsps(tags: &Path) -> Vec<String> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, root, out);
            } else if p.extension().is_some_and(|x| x == SBSP) {
                let rel = p.strip_prefix(root).unwrap().with_extension("");
                out.push(rel.to_string_lossy().replace('/', "\\"));
            }
        }
    }
    let mut out = Vec::new();
    walk(tags, tags, &mut out);
    out.sort();
    out
}

#[derive(Default, Debug, Clone)]
struct Tally {
    bsps: usize,
    by_layout: BTreeMap<String, usize>,
    unreadable: Vec<String>,
    portals: usize,
    back_ok: usize,
    front_ok: usize,
    swapped_ok: usize,
    any_back_ok: usize,
    any_front_ok: usize,
    wrong_back: usize,
    wrong_front: usize,
    outside: usize,
    portal_misses: Vec<String>,
    aimed: usize,
    own: usize,
    coplanar: usize,
    nearer: usize,
    missed: usize,
    buried: usize,
    unsealed: usize,
    open_rings: usize,
    ray_misses: Vec<String>,
    reverse_examples: Vec<String>,
    reverse_aimed: usize,
    reverse_own: usize,
    reverse_stale: usize,
    instances: usize,
    instance_definitions: usize,
    render_only: usize,
}

impl Tally {
    fn add(&mut self, o: Tally) {
        self.bsps += o.bsps;
        for (k, v) in o.by_layout {
            *self.by_layout.entry(k).or_default() += v;
        }
        self.unreadable.extend(o.unreadable);
        self.portals += o.portals;
        self.back_ok += o.back_ok;
        self.front_ok += o.front_ok;
        self.swapped_ok += o.swapped_ok;
        self.portal_misses.extend(o.portal_misses);
        self.aimed += o.aimed;
        self.own += o.own;
        self.coplanar += o.coplanar;
        self.nearer += o.nearer;
        self.missed += o.missed;
        self.buried += o.buried;
        self.unsealed += o.unsealed;
        self.any_back_ok += o.any_back_ok;
        self.any_front_ok += o.any_front_ok;
        self.wrong_back += o.wrong_back;
        self.wrong_front += o.wrong_front;
        self.outside += o.outside;
        self.open_rings += o.open_rings;
        self.ray_misses.extend(o.ray_misses);
        self.reverse_examples.extend(o.reverse_examples);
        self.reverse_aimed += o.reverse_aimed;
        self.reverse_own += o.reverse_own;
        self.reverse_stale += o.reverse_stale;
        self.instances += o.instances;
        self.instance_definitions += o.instance_definitions;
        self.render_only += o.render_only;
    }
}

fn pt(p: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: p[0], y: p[1], z: p[2] }
}

fn vec3(v: [f32; 3]) -> RealVector3d {
    RealVector3d { i: v[0], j: v[1], k: v[2] }
}

/// Which cluster a portal plane's normal points into.
///
/// Halo CE: the back cluster (5-ce §A.1, from the engine's portal hull side
/// test and 3 kit BSPs). Halo 2 onward: the front cluster. That is read from
/// the kit, not the engine: in round 1, with the CE reading, the swapped
/// sides agreed on 7,853 of 8,254 Halo 2 portals, 4,503 of 4,839 Halo 3 and
/// 9,076 of 9,924 ODST; with this orientation round 2 found no swapped side
/// in any of them, nor in Reach. Halo 4 is taken to follow.
fn normal_into_back(game: GameId) -> bool {
    game == GameId::HaloCe
}

/// Every cluster portal: centroid ± `PORTAL_STEP` along the plane normal,
/// oriented by [`normal_into_back`].
fn check_portals(name: &str, root: TagStruct<'_>, bsp: &CollisionBspModel, clusters: &[u16], into_back: bool, t: &mut Tally) {
    let Some(portals) = root.field("cluster portals").and_then(|f| f.as_block()) else {
        return;
    };
    let cluster_at = |p: [f32; 3]| bsp.bsp3d_test_point(pt(p)).and_then(|leaf| clusters.get(leaf as usize).copied());
    for (i, portal) in portals.iter().enumerate() {
        let (Some(back), Some(front), Some(plane)) =
            (portal.read_int_any("back cluster"), portal.read_int_any("front cluster"), portal.read_int_any("plane index"))
        else {
            continue;
        };
        let Some(plane) = bsp.planes.get(plane as usize) else {
            t.portal_misses.push(format!("{name} portal {i}: plane {plane} past {}", bsp.planes.len()));
            continue;
        };
        let c = portal.read_point3d("centroid");
        let n = [plane.i, plane.j, plane.k];
        let step = if into_back { PORTAL_STEP } else { -PORTAL_STEP };
        let at = |s: f32| [c.x + n[0] * s, c.y + n[1] * s, c.z + n[2] * s];
        let (in_back, in_front) = (cluster_at(at(step)), cluster_at(at(-step)));
        t.portals += 1;
        let back_ok = in_back == Some(back as u16);
        let front_ok = in_front == Some(front as u16);
        t.back_ok += usize::from(back_ok);
        t.front_ok += usize::from(front_ok);
        // The disagreeing case: the sides swapped.
        t.swapped_ok += usize::from(in_back == Some(front as u16) && in_front == Some(back as u16) && back != front);
        // Thin clusters and solid crossing a portal's centre move the
        // centroid's points elsewhere; points halfway from the centroid to
        // each vertex are tried as well, and a side passes on any of them.
        let verts: Vec<RealPoint3d> =
            portal.field("vertices").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| e.read_point3d("point")).collect()).unwrap_or_default();
        let samples: Vec<[f32; 3]> = std::iter::once([c.x, c.y, c.z])
            .chain(verts.iter().map(|v| [(c.x + v.x) * 0.5, (c.y + v.y) * 0.5, (c.z + v.z) * 0.5]))
            .collect();
        let side = |q: [f32; 3], s: f32| cluster_at([q[0] + n[0] * s, q[1] + n[1] * s, q[2] + n[2] * s]);
        // A side is wrong when no sample finds its cluster and some sample
        // finds another; samples that are all outside the BSP (solid across
        // the portal, or a portal on the level's edge) say nothing.
        let judge = |s: f32, want: u16| {
            let found: Vec<Option<u16>> = samples.iter().map(|&q| side(q, s)).collect();
            let ok = found.contains(&Some(want));
            (ok, !ok && found.iter().any(|f| f.is_some()))
        };
        let (back_any, back_wrong) = judge(step, back as u16);
        let (front_any, front_wrong) = judge(-step, front as u16);
        t.any_back_ok += usize::from(back_any);
        t.any_front_ok += usize::from(front_any);
        t.wrong_back += usize::from(back_wrong);
        t.wrong_front += usize::from(front_wrong);
        t.outside += usize::from(in_back.is_none()) + usize::from(in_front.is_none());
        if !(back_ok && front_ok) && t.portal_misses.len() < 40 {
            t.portal_misses.push(format!("{name} portal {i}: back {back} front {front}, found {in_back:?} / {in_front:?}"));
        }
    }
}

/// Sampled surfaces: a ray at the polygon's centre from the side it faces.
fn check_rays(name: &str, bsp: &CollisionBspModel, t: &mut Tally) {
    let n = bsp.surfaces.len();
    if n == 0 {
        return;
    }
    let stride = n.div_ceil(SURFACES_PER_BSP).max(1);
    let front = CollisionTestFlags::front_facing();
    for s in (0..n).step_by(stride) {
        let surface = bsp.surfaces[s];
        let ring = bsp.surface_polygon(s as u32);
        let Some(plane) = bsp.planes.get(surface.plane_index() as usize) else {
            continue;
        };
        if ring.len() < 3 {
            t.open_rings += 1;
            continue;
        }
        let k = ring.len() as f32;
        let c = ring.iter().fold([0.0f32; 3], |a, p| [a[0] + p.x / k, a[1] + p.y / k, a[2] + p.z / k]);
        let sgn = if surface.faces_back() { -1.0 } else { 1.0 };
        let nf = [plane.i * sgn, plane.j * sgn, plane.k * sgn];
        let start = [c[0] + nf[0] * 0.01, c[1] + nf[1] * 0.01, c[2] + nf[2] * 0.01];
        let v = [-nf[0] * 0.02, -nf[1] * 0.02, -nf[2] * 0.02];
        t.aimed += 1;
        match bsp.test_vector(pt(start), vec3(v), 1.0, front) {
            Some(hit) if hit.surface as usize == s => t.own += 1,
            // Another face within `COINCIDENT` (0.0005 world units) of the
            // crossing: near-coincident faces, of which the tree files one
            // (the game walks the same tree).
            Some(hit) if (hit.t - 0.5).abs() * 0.02 <= COINCIDENT => t.coplanar += 1,
            Some(hit) if hit.t < 0.5 => t.nearer += 1,
            other => {
                // Why the walk found nothing, by the engine's own rule (a
                // surface is searched for only where the vector goes from an
                // open leaf into solid): the face's front is solid (a buried
                // face), or both sides are open (the tree never seals it).
                let end = [start[0] + v[0], start[1] + v[1], start[2] + v[2]];
                let (from, to) = (bsp.bsp3d_test_point(pt(start)), bsp.bsp3d_test_point(pt(end)));
                if from.is_none() {
                    t.buried += 1;
                    continue;
                }
                if to.is_some() {
                    t.unsealed += 1;
                    continue;
                }
                t.missed += 1;
                if t.ray_misses.len() < 40 {
                    t.ray_misses.push(format!(
                        "{name} surface {s} (flags {:#x}, plane {:#x}): centre {c:?}, found {:?}",
                        surface.flags,
                        surface.plane,
                        other.map(|h| (h.surface, h.t))
                    ));
                }
            }
        }
        // The disagreeing case: from behind a one-sided surface, a front-face
        // ray cannot hit it.
        if surface.flags & CollisionSurface::TWO_SIDED == 0 {
            let behind = [c[0] - nf[0] * 0.01, c[1] - nf[1] * 0.01, c[2] - nf[2] * 0.01];
            t.reverse_aimed += 1;
            let back_v = vec3([-v[0], -v[1], -v[2]]);
            if let Some(h) = bsp.test_vector(pt(behind), back_v, 1.0, front).filter(|h| h.surface as usize == s) {
                // Reach onward the solid behind the face can begin at a kd
                // supernode split, and the supernode walk does not set the
                // split plane the leaf search reads (only the node walk
                // stores it: `reach_tag_test 0x1404B62C0` +280; the supernode
                // walks `0x1404B4D00`, `0x1404B2590` never do). The search
                // then reads the face's plane, crossed earlier, and the game
                // reports the face at the later split's t. Those hits are the
                // game's; a hit at the face's own crossing (t = 0.5) is not.
                if (h.t - 0.5).abs() > 1e-3 && bsp.super_nodes().is_some() {
                    t.reverse_stale += 1;
                    continue;
                }
                t.reverse_own += 1;
                if t.reverse_examples.len() < 40 {
                    // What the walk passed through, and what the leaf it
                    // searched says about the face: enough to tell a facing
                    // rule from a data quirk.
                    let leaves = bsp.vector_leaves(pt(behind), back_v, 1.0, front);
                    let flags: Vec<u16> = leaves.iter().map(|&l| bsp.leaves.get(l as usize).map_or(u16::MAX, |x| x.flags)).collect();
                    let refs: Vec<i32> = bsp
                        .leaves
                        .get(h.leaf as usize)
                        .map(|l| {
                            let first = l.first_bsp2d_reference as usize;
                            bsp.bsp2d_refs
                                .iter()
                                .skip(first)
                                .take(l.bsp2d_reference_count as usize)
                                .filter(|r| r.plane_index() == surface.plane_index())
                                .map(|r| r.plane)
                                .collect()
                        })
                        .unwrap_or_default();
                    t.reverse_examples.push(format!(
                        "{name} surface {s} (flags {:#x}, plane {:#x}): from behind hit at t {} in leaf {}; leaves {leaves:?} flags {flags:?}; that leaf's references on the plane {refs:x?}; start leaf {:?}",
                        surface.flags,
                        surface.plane,
                        h.t,
                        h.leaf,
                        bsp.bsp3d_test_point(pt(behind))
                    ));
                }
            }
        }
    }
}

fn layout_name(bsp: &CollisionBspModel) -> &'static str {
    match bsp.layout() {
        CollisionLayout::Classic => "classic",
        CollisionLayout::Small => "small",
        CollisionLayout::Large => "large",
    }
}

fn kit_gate(var: &str, game: GameId) -> Option<(Tally, BTreeMap<String, &'static str>)> {
    kit_gate_under(var, game, "")
}

/// [`kit_gate`] over the BSPs whose tag path starts with `prefix`.
fn kit_gate_under(var: &str, game: GameId, prefix: &str) -> Option<(Tally, BTreeMap<String, &'static str>)> {
    let (folder, tags) = kit(var, game)?;
    let mut total = Tally::default();
    let mut layouts = BTreeMap::new();
    let mut supernoded = 0usize;
    for path in structure_bsps(&folder).into_iter().filter(|p| p.starts_with(prefix)) {
        let tag = match tags.raw((SBSP, path.as_str())) {
            Ok(tag) => tag,
            Err(e) => {
                total.unreadable.push(format!("{path}: {e}"));
                continue;
            }
        };
        let root = tag.root();
        let (collision, left_out) = read_collision(&root, game);
        let mut t = Tally { bsps: 1, ..Tally::default() };
        t.unreadable.extend(left_out.iter().map(|note| format!("{path}: {note}")));
        let layout = layout_name(&collision.structure);
        *t.by_layout.entry(layout.to_string()).or_default() += 1;
        layouts.insert(path.clone(), layout);
        t.instances = collision.instances.instances.len();
        t.instance_definitions = collision.instances.definitions.iter().filter(|d| d.is_some()).count();
        t.render_only = collision.instances.render_only;
        supernoded += usize::from(collision.structure.super_nodes().is_some());
        check_portals(&path, root, &collision.structure, &collision.leaf_clusters, normal_into_back(game), &mut t);
        check_rays(&path, &collision.structure, &mut t);
        // Each instance definition's own collision, by the same rays.
        for (d, model) in collision.instances.definitions.iter().enumerate() {
            if let Some(model) = model {
                check_rays(&format!("{path} definition {d}"), model, &mut t);
            }
        }
        total.add(t);
    }
    eprintln!("{var}: {supernoded} BSPs walk kd supernodes");
    Some((total, layouts))
}

fn report(game: &str, t: &Tally) {
    eprintln!(
        "{game}: {} BSPs {:?}; {} unreadable; {} instances of {} definitions with collision ({} render-only left out)",
        t.bsps,
        t.by_layout,
        t.unreadable.len(),
        t.instances,
        t.instance_definitions,
        t.render_only
    );
    eprintln!(
        "{game}: portals {}: at the centroid back side {} ({:.2}%), front side {} ({:.2}%), {} centroid points outside the BSP; at any sample back {} ({:.2}%), front {} ({:.2}%); in another cluster back {} front {}; swapped sides agree {}",
        t.portals,
        t.back_ok,
        100.0 * t.back_ok as f64 / t.portals.max(1) as f64,
        t.front_ok,
        100.0 * t.front_ok as f64 / t.portals.max(1) as f64,
        t.outside,
        t.any_back_ok,
        100.0 * t.any_back_ok as f64 / t.portals.max(1) as f64,
        t.any_front_ok,
        100.0 * t.any_front_ok as f64 / t.portals.max(1) as f64,
        t.wrong_back,
        t.wrong_front,
        t.swapped_ok
    );
    eprintln!(
        "{game}: rays at {} surfaces: own {} ({:.3}%), coincident neighbour {}, nearer surface {}; no hit: buried (front solid) {}, unsealed (open both sides) {}, unexplained {}; open rings {}; from behind {} aimed, {} hit their surface ({} more at a later supernode split, as the game does)",
        t.aimed,
        t.own,
        100.0 * t.own as f64 / t.aimed.max(1) as f64,
        t.coplanar,
        t.nearer,
        t.buried,
        t.unsealed,
        t.missed,
        t.open_rings,
        t.reverse_aimed,
        t.reverse_own,
        t.reverse_stale
    );
    for u in t.unreadable.iter().take(20) {
        eprintln!("  unreadable: {u}");
    }
    for m in t.portal_misses.iter().take(20) {
        eprintln!("  portal: {m}");
    }
    for m in t.ray_misses.iter().take(20) {
        eprintln!("  ray: {m}");
    }
    for m in t.reverse_examples.iter().take(20) {
        eprintln!("  from behind: {m}");
    }
}

/// The shared bar for every kit: the readings must hold almost everywhere,
/// with the remainder listed above, and the disagreeing cases must not.
fn assert_gate(game: &str, t: &Tally) {
    assert!(t.bsps > 0, "{game}: no BSPs read");
    assert!(t.unreadable.is_empty(), "{game}: {} unreadable", t.unreadable.len());
    assert!(t.portals > 0 && t.aimed > 0, "{game}: nothing tested");
    let rate = |a: usize, n: usize| a as f64 / n.max(1) as f64;
    // Located sides must land in their own cluster. Round 2: CE 99.3% of
    // sides found at a sample; Halo 3, ODST and Reach 97.2–97.8%, the rest
    // mostly samples outside the BSP, which is no disagreement.
    assert!(rate(t.any_back_ok, t.portals) >= 0.95, "{game}: back sides {} of {}", t.any_back_ok, t.portals);
    assert!(rate(t.any_front_ok, t.portals) >= 0.95, "{game}: front sides {} of {}", t.any_front_ok, t.portals);
    assert!(rate(t.wrong_back, t.portals) <= 0.01, "{game}: back sides in another cluster {} of {}", t.wrong_back, t.portals);
    assert!(rate(t.wrong_front, t.portals) <= 0.01, "{game}: front sides in another cluster {} of {}", t.wrong_front, t.portals);
    assert!(rate(t.swapped_ok, t.portals) <= 0.01, "{game}: swapped sides agree {} of {}", t.swapped_ok, t.portals);
    // Every face whose front is open and whose back is solid answers the
    // ray; buried and unsealed faces the engine cannot hit either, and are
    // counted above, out of the denominator.
    let answerable = t.aimed - t.buried - t.unsealed;
    assert!(rate(t.own + t.coplanar + t.nearer, answerable) >= 0.999, "{game}: rays found {} of {answerable}", t.own + t.coplanar + t.nearer);
    assert!(rate(t.missed, t.aimed) <= 0.0005, "{game}: unexplained misses {} of {}", t.missed, t.aimed);
    assert_eq!(t.reverse_own, 0, "{game}: front-face rays from behind hit one-sided surfaces");
}

#[test]
fn halo_ce_collision_answers_its_portals_and_surfaces() {
    let Some((t, _)) = kit_gate("BLAM_TEST_HCEEK", GameId::HaloCe) else { return };
    report("haloce", &t);
    assert_eq!(t.by_layout.keys().collect::<Vec<_>>(), ["classic"]);
    assert_gate("haloce", &t);
}

#[test]
fn halo2_collision_answers_its_portals_and_surfaces() {
    let Some((t, _)) = kit_gate("BLAM_TEST_H2EK", GameId::Halo2) else { return };
    report("halo2", &t);
    assert_gate("halo2", &t);
}

#[test]
fn halo3_collision_answers_its_portals_and_surfaces_in_both_layouts() {
    let Some((t, layouts)) = kit_gate("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    report("halo3", &t);
    let avalanche = layouts.iter().find(|(p, _)| p.ends_with("s3d_avalanche")).map(|(_, l)| *l);
    assert_eq!(avalanche, Some("large"), "s3d_avalanche is the large layout");
    assert_gate("halo3", &t);
}

#[test]
fn odst_collision_answers_its_portals_and_surfaces_in_both_layouts() {
    let Some((t, layouts)) = kit_gate("BLAM_TEST_ODSTEK", GameId::Halo3Odst) else { return };
    report("odst", &t);
    let h100: Vec<_> = layouts.iter().filter(|(p, _)| p.contains("\\h100\\")).map(|(_, l)| *l).collect();
    eprintln!("odst: h100 {} BSPs, {} large", h100.len(), h100.iter().filter(|l| **l == "large").count());
    assert_eq!(h100.len(), 11);
    assert_eq!(h100.iter().filter(|l| **l == "large").count(), 7);
    assert_gate("odst", &t);
}

#[test]
fn reach_collision_answers_its_portals_and_surfaces() {
    let Some((t, _)) = kit_gate("BLAM_TEST_HREK", GameId::HaloReach) else { return };
    report("reach", &t);
    assert_gate("reach", &t);
}

#[test]
fn halo4_collision_answers_its_portals_and_surfaces_through_its_supernodes() {
    // The level BSPs only (`levels\`, 1,222 of the kit's 2,954; the rest
    // are shared environment pieces).
    let Some((t, _)) = kit_gate_under("BLAM_TEST_H4EK", GameId::Halo4, "levels\\") else { return };
    report("halo4", &t);
    assert_gate("halo4", &t);
}

#[test]
fn node_zero_of_040_voi_bsp_000_decodes_as_read_in_round_four() {
    let Some((_, tags)) = kit("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    let tag = tags.raw((SBSP, "levels\\solo\\040_voi\\040_bsp_000")).unwrap();
    let bsp = CollisionBspModel::from_structure_bsp(tag.root(), GameId::Halo3).unwrap();
    let node = bsp.nodes.node(0).unwrap();
    eprintln!("040_bsp_000: {} nodes, {} planes, {} leaves; node 0 = {node:?}", bsp.nodes.len(), bsp.planes.len(), bsp.leaves.len());
    assert_eq!(node, (3740, 1, 6874));
    // The disagreeing case: node 1 is another node.
    assert_ne!(bsp.nodes.node(1), Some(node));
}

/// One fixture row: the Python port's ray and its answer.
struct PortRay {
    sbsp: String,
    flags: u32,
    p: [f32; 3],
    v: [f32; 3],
    hit: Option<(f32, u32, u32)>,
}

fn port_rays() -> Vec<PortRay> {
    let text = include_str!("fixtures/ce_ray_port.tsv");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            let f = |i: usize| c[i].parse::<f64>().unwrap() as f32;
            PortRay {
                sbsp: c[0].to_string(),
                flags: c[1].parse().unwrap(),
                p: [f(2), f(3), f(4)],
                v: [f(5), f(6), f(7)],
                hit: (c[8] == "1").then(|| (f(9), c[10].parse().unwrap(), c[11].parse().unwrap())),
            }
        })
        .collect()
}

#[test]
fn halo_ce_rays_agree_with_the_round_four_python_port() {
    let Some((_, tags)) = kit("BLAM_TEST_HCEEK", GameId::HaloCe) else { return };
    let rays = port_rays();
    let mut models: BTreeMap<String, CollisionBspModel> = BTreeMap::new();
    let (mut hits, mut agree, mut misses_agree) = (0, 0, 0);
    let mut disagree = Vec::new();
    for r in &rays {
        let bsp = models.entry(r.sbsp.clone()).or_insert_with(|| {
            let tag = tags.raw((SBSP, r.sbsp.as_str())).unwrap();
            CollisionBspModel::from_structure_bsp(tag.root(), GameId::HaloCe).unwrap()
        });
        let ours = bsp.test_vector(pt(r.p), vec3(r.v), 1.0, CollisionTestFlags::new(r.flags));
        match (r.hit, ours) {
            (Some((t, plane, surface)), Some(h)) => {
                hits += 1;
                if h.surface == surface && h.plane == plane && (h.t - t).abs() < 1e-4 {
                    agree += 1;
                } else {
                    disagree.push(format!("{} {:?} {:?}: port ({t}, {plane}, {surface}), ours ({}, {}, {})", r.sbsp, r.p, r.v, h.t, h.plane, h.surface));
                }
            }
            (None, None) => misses_agree += 1,
            (port, ours) => {
                hits += usize::from(port.is_some());
                disagree.push(format!("{} {:?} {:?}: port {port:?}, ours {:?}", r.sbsp, r.p, r.v, ours.map(|h| (h.t, h.plane, h.surface))));
            }
        }
    }
    eprintln!("CE port: {} rays, {hits} port hits, {agree} agree hit for hit, {misses_agree} misses agree, {} disagree", rays.len(), disagree.len());
    for d in disagree.iter().take(20) {
        eprintln!("  {d}");
    }
    assert_eq!(hits, 1860, "the fixture holds the port's 1,860 hits");
    assert!(disagree.len() * 1000 <= rays.len(), "{} of {} rays disagree", disagree.len(), rays.len());

    // The disagreeing case: the same rays with the back-facing flag only
    // find other answers.
    let bsp = models.values().next().unwrap();
    let r = rays.iter().find(|r| r.hit.is_some() && r.flags == 1 && models.keys().next() == Some(&r.sbsp)).unwrap();
    let back = bsp.test_vector(pt(r.p), vec3(r.v), 1.0, CollisionTestFlags::new(CollisionTestFlags::BACK_FACING));
    assert_ne!(back.map(|h| h.surface), r.hit.map(|h| h.2));
}

/// A placement's position, wherever its struct keeps it.
fn placement_position(e: &TagStruct<'_>) -> Option<RealPoint3d> {
    if e.field("position").is_some() {
        return Some(e.read_point3d("position"));
    }
    e.field("object data").and_then(|f| f.as_struct()).filter(|s| s.field("position").is_some()).map(|s| s.read_point3d("position"))
}

const PLACEMENT_BLOCKS: &[&str] = &[
    "scenery", "bipeds", "vehicles", "equipment", "weapons", "machines", "controls", "light fixtures", "sound scenery", "crates",
    "creatures", "giants", "effect scenery",
];

/// A ray down from each placement of the scenario, against every BSP.
fn placements_hit_structure(tags: &Tags, game: GameId, scenario: &str) -> (usize, usize, usize) {
    let tag = tags.raw(("scenario", scenario)).unwrap();
    let root = tag.root();
    let mut level = LevelCollision::new();
    let bsps: Vec<String> = root
        .field("structure bsps")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().filter_map(|e| e.read_tag_ref_path("structure bsp")).collect())
        .unwrap_or_default();
    for (i, path) in bsps.iter().enumerate() {
        let sbsp = tags.raw((SBSP, path.as_str())).unwrap();
        let (collision, left_out) = read_collision(&sbsp.root(), game);
        assert!(left_out.is_empty(), "{path}: {left_out:?}");
        level.insert(i as BspIndex, Arc::new(collision));
    }
    let all = BspMask((1u64 << bsps.len()).wrapping_sub(1) as u32);
    let (mut placed, mut hit, mut instance) = (0, 0, 0);
    for name in PLACEMENT_BLOCKS {
        let Some(block) = root.field(name).and_then(|f| f.as_block()) else { continue };
        for e in block.iter() {
            let Some(p) = placement_position(&e) else { continue };
            placed += 1;
            let start = RealPoint3d { z: p.z + 0.25, ..p };
            if let Some(h) = level.test_vector(all, start, RealVector3d { i: 0.0, j: 0.0, k: -500.0 }, CollisionTestFlags::front_facing()) {
                hit += 1;
                instance += usize::from(h.instance.is_some());
            }
        }
    }
    // The disagreeing case: straight up from far below the level finds
    // nothing facing it.
    let below = RealPoint3d { x: 0.0, y: 0.0, z: -10_000.0 };
    let up = level.test_vector(all, below, RealVector3d { i: 0.0, j: 0.0, k: 1.0 }, CollisionTestFlags::front_facing());
    assert!(up.is_none(), "{scenario}: a ray in the void hit {up:?}");
    (placed, hit, instance)
}

#[test]
fn a_ray_down_from_each_placement_hits_structure() {
    let levels: &[(&str, GameId, &[&str])] = &[
        ("BLAM_TEST_HCEEK", GameId::HaloCe, &["levels\\a10\\a10", "levels\\test\\bloodgulch\\bloodgulch"]),
        ("BLAM_TEST_H2EK", GameId::Halo2, &["scenarios\\solo\\07a_highcharity\\07a_highcharity", "scenarios\\multi\\ascension\\ascension"]),
        ("BLAM_TEST_H3EK", GameId::Halo3, &["levels\\solo\\040_voi\\040_voi", "levels\\multi\\guardian\\guardian", "levels\\multi\\s3d_avalanche\\s3d_avalanche"]),
        ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, &["levels\\atlas\\h100\\h100"]),
        ("BLAM_TEST_HREK", GameId::HaloReach, &["levels\\solo\\m50\\m50"]),
    ];
    for (var, game, scenarios) in levels {
        let Some((_, tags)) = kit(var, *game) else { continue };
        for scenario in *scenarios {
            let (placed, hit, instance) = placements_hit_structure(&tags, *game, scenario);
            eprintln!("{scenario}: {placed} inline placements, {hit} hit structure below ({instance} on instances)");
            assert!(hit * 10 >= placed * 9, "{scenario}: only {hit} of {placed} placements have structure below");
        }
    }
}

#[test]
fn every_structure_leaf_has_a_collision_leaf() {
    // Halo CE: the render and collision leaf blocks have one count (5-ce
    // §A.1); a cluster lookup indexes one by the other.
    let Some((_, tags)) = kit("BLAM_TEST_HCEEK", GameId::HaloCe) else { return };
    let tag = tags.raw((SBSP, "levels\\a10\\a10a")).unwrap();
    let bsp = CollisionBspModel::from_structure_bsp(tag.root(), GameId::HaloCe).unwrap();
    let clusters = structure_leaf_clusters(tag.root());
    eprintln!("a10a: {} collision leaves, {} structure leaves", bsp.leaves.len(), clusters.len());
    assert_eq!(bsp.leaves.len(), clusters.len());
    assert_eq!(clusters.len(), 6216);
}
