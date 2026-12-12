//! What an editor's structure-debug views draw of a level's pathfinding and
//! PVS: a BSP's pathfinding sectors with their outlines and links (Halo 2
//! to Reach), Halo 4's navmesh records, and the PVS set seen from one
//! cluster. No Ares counterpart as a file: the sector outline is the
//! engine's link walk (Ares `runtime_link_iterator_next`, `ai/sector.cpp`).
//!
//! The pathfinding the engine reads is the structure BSP's `pathfinding
//! data[0]` (Ares `pathfinding_data_get`). The editing kits' BSP tags hold
//! none: the scenario's `ai pathfinding data[i]` holds BSP `i`'s (its
//! `structure checksum` is that BSP's `import info checksum`, checked by the
//! kit test), and [`read_level_pathfinding`] reads it where the BSP's is
//! empty. Halo CE's `pathfinding surfaces` are
//! opaque bytes and are not read. Halo 4's navmesh is Havok-serialized
//! (`navGraphData`, `navMediatorData`): [U] not decoded, its sizes and the
//! plain records are.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::scenario::scenario::{PlacementSource, ScenarioError, tag_ref};
use crate::scenario::scenario_ai_shapes::{AiHint, Notes, read_pathfinding_tag_hints};
use crate::scenario::scenario_constants::{BspIndex, LevelFamily};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::{TagProvider, TagRef};
use crate::visibility::visibility_collection::PortalGraph;

// ---------------------------------------------------------------------------
// Sectors and links

/// One pathfinding data element (Halo 2 to Reach).
#[derive(Debug, Clone, Default)]
pub struct PathfindingView {
    pub vertices: Vec<RealPoint3d>,
    pub sectors: Vec<PathSector>,
    pub links: Vec<PathLink>,
    pub hints: Vec<PathHint>,
    /// `structure checksum`: the BSP's `import info checksum` it was built
    /// for.
    pub checksum: Option<i32>,
    /// Where it was read.
    pub source: PathfindingSource,
    /// [`read_level_pathfinding`]: the scenario's copy was built for
    /// another import of its BSP (`structure checksum` differs from the
    /// BSP's `import info checksum`): the BSP was reimported since.
    pub stale: bool,
    /// A field a present element lacks (a genuine miss).
    pub unresolved: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PathfindingSource {
    /// The structure BSP's `pathfinding data[0]`.
    #[default]
    Bsp,
    /// The scenario's `ai pathfinding data[i]`.
    Scenario,
}

#[derive(Debug, Clone, Default)]
pub struct PathSector {
    /// `Path-finding sector flags`, by option name.
    pub walkable: bool,
    pub floor: bool,
    pub ceiling: bool,
    /// Any of `wall north/south/east/west`.
    pub wall: bool,
    pub breakable: bool,
    pub mobile: bool,
    /// `hint index`.
    pub hint: Option<u16>,
    /// The outline's vertex indices, in the engine's walk order (one per
    /// link the walk yields). Empty when the walk breaks.
    pub outline: Vec<u16>,
    /// The links the walk yielded, in order (`outline[i]` is from
    /// `links[i]`).
    pub links: Vec<u16>,
    /// The walk met a link that does not border the sector, an index out
    /// of range, or ran past the engine's 2000-step cutoff. A sector whose
    /// first link is NONE has no outline and is not broken (040_voi has
    /// one, a hint's sector).
    pub broken: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PathLink {
    /// `vertex 1`, `vertex 2`.
    pub vertices: [u16; 2],
    /// `left sector`, `right sector`.
    pub left: Option<u16>,
    pub right: Option<u16>,
    /// `forward link`, `reverse link`.
    pub forward: Option<u16>,
    pub reverse: Option<u16>,
    pub hint: Option<u16>,
    /// `link flags`, by option name.
    pub from_collision_edge: bool,
    pub ledge: bool,
    pub threshold: bool,
    pub wall_base: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PathHint {
    /// The `hint type` option's name (`jump link`, `climb link`, …).
    pub kind: String,
    pub next: Option<u16>,
}

impl PathfindingView {
    pub fn is_empty(&self) -> bool {
        self.sectors.is_empty() && self.links.is_empty() && self.vertices.is_empty()
    }

    /// The sector's outline points, in walk order.
    pub fn sector_outline(&self, sector: usize) -> Vec<RealPoint3d> {
        self.sectors.get(sector).map(|s| s.outline.iter().filter_map(|&v| self.vertices.get(v as usize).copied()).collect()).unwrap_or_default()
    }

    pub fn link_segment(&self, link: usize) -> Option<(RealPoint3d, RealPoint3d)> {
        let l = self.links.get(link)?;
        Some((*self.vertices.get(l.vertices[0] as usize)?, *self.vertices.get(l.vertices[1] as usize)?))
    }

    /// Sectors whose walk broke.
    pub fn broken_sectors(&self) -> usize {
        self.sectors.iter().filter(|s| s.broken).count()
    }

    /// Links no sector's walk reaches (the kits' pathfinding appends such
    /// links after the chained ones; they still name their sectors).
    pub fn unchained_links(&self) -> Vec<u16> {
        let mut reached = vec![false; self.links.len()];
        for s in &self.sectors {
            for &l in &s.links {
                if let Some(r) = reached.get_mut(l as usize) {
                    *r = true;
                }
            }
        }
        reached.iter().enumerate().filter(|(_, r)| !**r).map(|(i, _)| i as u16).collect()
    }
}

/// The engine's link walk around `sector` from `first` (Ares
/// `runtime_link_iterator_next`): a link whose right sector (`sectors[1]`)
/// is the sector is walked reversed (vertex `vertex 1`, next `reverse
/// link`), else forward (vertex `vertex 2`, next `forward link`); the walk
/// ends when the next link is the first, or NONE, or after 2000 steps.
fn walk_outline(links: &[PathLink], sector: u16, first: Option<u16>) -> Option<(Vec<u16>, Vec<u16>)> {
    let Some(first) = first else { return Some((Vec::new(), Vec::new())) };
    let mut next = Some(first);
    let mut out = Vec::new();
    let mut walked = Vec::new();
    let mut steps = 0;
    while let Some(i) = next {
        steps += 1;
        if steps > 2000 {
            return None;
        }
        let l = links.get(i as usize)?;
        let (vertex, after) = if l.right == Some(sector) {
            (l.vertices[0], l.reverse)
        } else if l.left == Some(sector) {
            (l.vertices[1], l.forward)
        } else {
            return None;
        };
        out.push(vertex);
        walked.push(i);
        next = after.filter(|&a| a != first);
    }
    Some((out, walked))
}

/// One structure BSP's pathfinding: its `pathfinding data[0]`. Empty for a
/// BSP without one (and for Halo CE, Halo 4).
pub fn read_pathfinding(bsp_root: TagStruct<'_>, game: GameId) -> PathfindingView {
    if !has_sector_pathfinding(game) {
        return PathfindingView::default();
    }
    match bsp_root.field("pathfinding data").and_then(|f| f.as_block()).and_then(|b| b.element(0)) {
        Some(e) => read_element(e, PathfindingSource::Bsp),
        None => PathfindingView::default(),
    }
}

/// The scenario's `ai pathfinding data[element]` (Halo 2 to Reach).
pub fn read_scenario_pathfinding(scenario_root: TagStruct<'_>, game: GameId, element: usize) -> Option<PathfindingView> {
    if !has_sector_pathfinding(game) {
        return None;
    }
    let e = scenario_root.field("ai pathfinding data")?.as_block()?.element(element)?;
    Some(read_element(e, PathfindingSource::Scenario))
}

fn has_sector_pathfinding(game: GameId) -> bool {
    matches!(LevelFamily::of(game), Some(LevelFamily::Halo2 | LevelFamily::Halo3 | LevelFamily::Reach))
}

fn read_element(e: TagStruct<'_>, source: PathfindingSource) -> PathfindingView {
    let mut r = Notes::default();
    let mut view = PathfindingView { source, ..Default::default() };
    view.checksum = e.read_int_any("structure checksum").map(|v| v as u32 as i32);
    // The tag stores these as signed shorts; the engine reads them as
    // unsigned 16-bit indices (Ares `sector_link`: `unsigned short`), NONE
    // being 0xFFFF. Levels past 32767 vertices or links need the bits.
    let idx = |v: Option<i128>| v.map(|v| v as u16);
    if let Some(vs) = r.block(e, "vertices", "vertices") {
        view.vertices = vs.iter().map(|v| r.point(v, "point", "vertices/point").position).collect();
    }
    if let Some(ls) = r.block(e, "links", "links") {
        for l in ls.iter() {
            let int = |name: &str, r: &mut Notes| {
                let v = l.read_int_any(name);
                if v.is_none() {
                    r.unresolved.push(format!("links/{name}"));
                }
                v
            };
            let flag = |name: &str| l.field("link flags").and_then(|f| f.flag(name)).is_some_and(|f| f.is_set());
            view.links.push(PathLink {
                vertices: [idx(int("vertex 1", &mut r)).unwrap_or(u16::MAX), idx(int("vertex 2", &mut r)).unwrap_or(u16::MAX)],
                left: idx(int("left sector", &mut r)).filter(|&s| s != u16::MAX),
                right: idx(int("right sector", &mut r)).filter(|&s| s != u16::MAX),
                forward: idx(int("forward link", &mut r)).filter(|&s| s != u16::MAX),
                reverse: idx(int("reverse link", &mut r)).filter(|&s| s != u16::MAX),
                hint: idx(int("hint index", &mut r)).filter(|&s| s != u16::MAX),
                from_collision_edge: flag("sector link from collision edge"),
                ledge: flag("sector link ledge"),
                threshold: flag("sector link threshold"),
                wall_base: flag("sector link wall base"),
            });
        }
    }
    if let Some(ss) = r.block(e, "sectors", "sectors") {
        for (si, s) in ss.iter().enumerate() {
            let flag = |name: &str| s.field("Path-finding sector flags").and_then(|f| f.flag(name)).is_some_and(|f| f.is_set());
            // The engine keeps the first link as 16 bits (Ares
            // `runtime_link_iterator_new`).
            let first = s.read_int_any("first link (do not set manually)");
            if first.is_none() {
                note_unresolved(&mut r, "sectors/first link (do not set manually)");
            }
            let first = first.map(|v| v as u16).filter(|&v| v != u16::MAX);
            let outline = walk_outline(&view.links, si as u16, first);
            view.sectors.push(PathSector {
                walkable: flag("sector walkable"),
                floor: flag("floor"),
                ceiling: flag("ceiling"),
                wall: ["wall north", "wall south", "wall east", "wall west"].iter().any(|w| flag(w)),
                breakable: flag("sector breakable"),
                mobile: flag("sector mobile"),
                hint: s.read_int_any("hint index").and_then(|v| u16::try_from(v).ok()),
                // A NONE first link yields no link (the engine's walk too):
                // no outline, not broken.
                broken: first.is_some() && outline.as_ref().is_none_or(|(o, _)| o.iter().any(|&v| v as usize >= view.vertices.len())),
                links: outline.as_ref().map(|(_, l)| l.clone()).unwrap_or_default(),
                outline: outline.map(|(o, _)| o).unwrap_or_default(),
            });
        }
    }
    if let Some(hs) = r.block(e, "pathfinding hints", "pathfinding hints") {
        for h in hs.iter() {
            view.hints.push(PathHint {
                kind: h.read_enum_name("hint type").unwrap_or_default(),
                next: h.read_int_any("Next hint index").and_then(|v| u16::try_from(v).ok()),
            });
        }
    }
    let mut unresolved = r.unresolved;
    unresolved.extend(r.absent);
    unresolved.dedup();
    view.unresolved = unresolved;
    view
}

fn note_unresolved(r: &mut Notes, path: &str) {
    if !r.unresolved.iter().any(|p| p == path) {
        r.unresolved.push(path.to_owned());
    }
}

// ---------------------------------------------------------------------------
// Halo 4 navmesh

/// Halo 4 / H2AMP: what the `pathfinding` tag holds that reads without
/// Havok.
#[derive(Debug, Clone, Default)]
pub struct NavMeshView {
    /// `bsp pathfinding data[]`.
    pub bsp_meshes: Vec<NavMeshBlob>,
    /// `mobileNavMeshes[]`.
    pub mobile_meshes: Vec<NavMeshBlob>,
    /// `navVolumes[]`.
    pub volumes: Vec<NavVolume>,
    /// `navClimbs[]`.
    pub climbs: Vec<NavMeshBlob>,
    /// `user edges[]`.
    pub user_edges: Vec<NavUserEdge>,
    /// `hints[]`.
    pub hints: Vec<AiHint>,
}

impl NavMeshView {
    pub fn is_empty(&self) -> bool {
        self.bsp_meshes.is_empty() && self.mobile_meshes.is_empty() && self.volumes.is_empty() && self.climbs.is_empty() && self.user_edges.is_empty() && self.hints.is_empty()
    }
}

/// A Havok navmesh record: the blobs' sizes ([U] contents) and its face
/// user data count.
#[derive(Debug, Clone, Default)]
pub struct NavMeshBlob {
    pub graph_bytes: usize,
    pub mediator_bytes: usize,
    /// `faceUserData[]` count.
    pub faces: usize,
    /// `zoneIndex` / `areaIndex` (nav climbs).
    pub zone: Option<i16>,
    pub area: Option<i16>,
}

#[derive(Debug, Clone, Default)]
pub struct NavVolume {
    pub zone: Option<i16>,
    pub area: Option<i16>,
    pub mediator_bytes: usize,
}

/// A navmesh user edge's `m_x`, `m_y`, `m_z` ([U] their meaning).
#[derive(Debug, Clone, Default)]
pub struct NavUserEdge {
    pub x: RealVector3d,
    pub y: RealVector3d,
    pub z: RealVector3d,
}

/// A Halo 4 `pathfinding` tag.
pub fn read_navmesh_halo4(pfnd_root: TagStruct<'_>, game: GameId) -> NavMeshView {
    let data = |e: TagStruct<'_>, name: &str| e.field(name).and_then(|f| f.as_data()).map_or(0, <[u8]>::len);
    let small = |e: TagStruct<'_>, name: &str| e.read_int_any(name).and_then(|v| i16::try_from(v).ok()).filter(|&v| v >= 0);
    let blob = |e: TagStruct<'_>| NavMeshBlob {
        graph_bytes: data(e, "navGraphData"),
        mediator_bytes: data(e, "navMediatorData"),
        faces: e.field("faceUserData").and_then(|f| f.as_block()).map_or(0, |b| b.len()),
        zone: small(e, "zoneIndex"),
        area: small(e, "areaIndex"),
    };
    let block = |name: &str| pfnd_root.field(name).and_then(|f| f.as_block());
    let mut view = NavMeshView::default();
    if let Some(b) = block("bsp pathfinding data") {
        view.bsp_meshes = b.iter().map(blob).collect();
    }
    if let Some(b) = block("mobileNavMeshes") {
        view.mobile_meshes = b.iter().map(blob).collect();
    }
    if let Some(b) = block("navClimbs") {
        view.climbs = b.iter().map(blob).collect();
    }
    if let Some(b) = block("navVolumes") {
        view.volumes = b.iter().map(|e| NavVolume { zone: small(e, "zoneIndex"), area: small(e, "areaIndex"), mediator_bytes: data(e, "navMediatorData") }).collect();
    }
    if let Some(b) = block("user edges") {
        view.user_edges = b.iter().map(|e| NavUserEdge { x: e.read_vec3("m_x"), y: e.read_vec3("m_y"), z: e.read_vec3("m_z") }).collect();
    }
    let mut r = Notes::default();
    view.hints = read_pathfinding_tag_hints(pfnd_root, game, PlacementSource::Scenario, &mut r);
    view
}

// ---------------------------------------------------------------------------
// The level

#[derive(Debug, Clone, Default)]
pub struct LevelPathfinding {
    /// Halo 2 to Reach: every BSP of the scenario, in its order: the BSP's
    /// own pathfinding, else the scenario's copy for it.
    pub bsps: Vec<(BspIndex, PathfindingView)>,
    /// Halo 4 / H2AMP.
    pub navmesh: Option<NavMeshView>,
    /// `(tag path, why)` for a BSP or `pathfinding` tag that would not read.
    pub missing: Vec<(String, String)>,
}

impl LevelPathfinding {
    pub fn is_empty(&self) -> bool {
        self.bsps.iter().all(|(_, v)| v.is_empty()) && self.navmesh.as_ref().is_none_or(NavMeshView::is_empty)
    }
}

/// Every BSP of the scenario (all of them, not only one zone set's): Halo 2
/// to Reach from each BSP tag, or where that holds none the scenario's `ai
/// pathfinding data[i]` (the kits' case); Halo 4 from the scenario's `ai pathfinding
/// data` tag; Halo CE none.
pub fn read_level_pathfinding(p: &mut dyn TagProvider, scenario_path: &str) -> Result<LevelPathfinding, ScenarioError> {
    let game = p.game();
    let family = LevelFamily::of(game).ok_or(ScenarioError::UnsupportedGame(game))?;
    let tag = p.read_tag_shared("scenario", scenario_path)?;
    let root = tag.root();
    let mut out = LevelPathfinding::default();
    match family {
        LevelFamily::Halo1 => {}
        LevelFamily::Halo4 => {
            if let Some(r) = root.field("ai pathfinding data").and_then(|f| f.value()).and_then(tag_ref_of) {
                match p.read_tag_shared(&r.group, &r.path) {
                    Ok(t) => out.navmesh = Some(read_navmesh_halo4(t.root(), game)),
                    Err(e) => out.missing.push((r.path, e.to_string())),
                }
            }
        }
        LevelFamily::Halo2 | LevelFamily::Halo3 | LevelFamily::Reach => {
            let refs: Vec<Option<TagRef>> = root
                .field("structure bsps")
                .and_then(|f| f.as_block())
                .map(|b| b.iter().map(|e| e.field("structure bsp").and_then(|f| f.value()).and_then(tag_ref_of)).collect())
                .unwrap_or_default();
            for (i, r) in refs.into_iter().enumerate() {
                let Some(r) = r else { continue };
                let (own, import) = match p.read_tag_shared(&r.group, &r.path) {
                    Ok(t) => (read_pathfinding(t.root(), game), t.root().read_int_any("import info checksum").map(|v| v as u32 as i32)),
                    Err(e) => {
                        out.missing.push((r.path, e.to_string()));
                        (PathfindingView::default(), None)
                    }
                };
                let view = if own.is_empty() {
                    match read_scenario_pathfinding(root, game, i) {
                        Some(mut copy) => {
                            copy.stale = !copy.is_empty() && import.is_some() && copy.checksum != import;
                            copy
                        }
                        None => own,
                    }
                } else {
                    own
                };
                out.bsps.push((i as BspIndex, view));
            }
        }
    }
    Ok(out)
}

fn tag_ref_of(v: blam_tags::TagFieldData) -> Option<TagRef> {
    let blam_tags::TagFieldData::TagReference(r) = v else { return None };
    let (group, path) = r.group_tag_and_name?;
    tag_ref(&blam_tags_definitions::runtime::TagReference { group: Some(group), path })
}

// ---------------------------------------------------------------------------
// PVS from a cluster

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PvsSource {
    /// The BSP's own `cluster data` (Halo CE, Halo 2).
    Bsp,
    /// The zone set's rows (Halo 3 on).
    ZoneSet,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvsSet {
    pub from: ClusterReference,
    pub clusters: Vec<ClusterReference>,
    pub source: PvsSource,
}

/// The clusters in `from`'s stored PVS row, doors open or closed
/// ([`PortalGraph::pvs_test`]); `None` where no PVS is stored or `from` is
/// not a cluster of the graph.
pub fn pvs_set_from_cluster(g: &PortalGraph, from: ClusterReference, doors_closed: bool) -> Option<PvsSet> {
    let b = g.bsp(from.bsp)?;
    if from.cluster as usize >= b.clusters.len() {
        return None;
    }
    let source = if g.zone_set_pvs.is_some() { PvsSource::ZoneSet } else { PvsSource::Bsp };
    // No row stored for `from`: no set (a BSP the rows lack reads as not
    // visible below).
    g.pvs_test(from, from, doors_closed)?;
    let mut clusters = Vec::new();
    for b in &g.bsps {
        for c in 0..b.clusters.len() as u16 {
            let to = ClusterReference { bsp: b.index, cluster: c };
            if g.pvs_test(from, to, doors_closed).unwrap_or(false) {
                clusters.push(to);
            }
        }
    }
    Some(PvsSet { from, clusters, source })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::scenario_ai_shapes::tests::kit;
    use crate::scenario::scenario_pvs::zone_set_pvs_read;
    use crate::scenario::scenario_zone_state::level_load;
    use crate::objects::object_placement::CreationOptions;

    fn link(v: [u16; 2], left: Option<u16>, right: Option<u16>, forward: Option<u16>, reverse: Option<u16>) -> PathLink {
        PathLink { vertices: v, left, right, forward, reverse, ..Default::default() }
    }

    /// A square split by its diagonal into sectors 0 and 1: vertices 0..4
    /// counter-clockwise, links 0 (0→1), 1 (1→2), 2 (2→3), 3 (3→0), 4 the
    /// diagonal (0→2) with sector 0 left of it.
    fn square() -> Vec<PathLink> {
        vec![
            link([0, 1], None, Some(1), None, Some(1)),
            link([1, 2], None, Some(1), None, Some(4)),
            link([2, 3], None, Some(0), None, Some(3)),
            link([3, 0], None, Some(0), None, Some(4)),
            link([0, 2], Some(1), Some(0), Some(0), Some(2)),
        ]
    }

    /// The walk yields each bordering link's vertex in turn and stops at
    /// the first link; **a link that does not border the sector breaks
    /// it**.
    #[test]
    fn the_link_walk_outlines_each_sector() {
        let links = square();
        // Sector 1: links 0, 1 reversed (vertex 1 each), then the diagonal forward.
        assert_eq!(walk_outline(&links, 1, Some(0)), Some((vec![0, 1, 2], vec![0, 1, 4])));
        // Sector 0: links 2, 3 reversed, then the diagonal reversed.
        assert_eq!(walk_outline(&links, 0, Some(2)), Some((vec![2, 3, 0], vec![2, 3, 4])));
        let mut bad = square();
        bad[1].right = Some(7);
        assert_eq!(walk_outline(&bad, 1, Some(0)), None);
        // A cycle that never returns to the first link stops at the cutoff.
        let mut cycle = square();
        cycle[1].reverse = Some(1);
        assert_eq!(walk_outline(&cycle, 1, Some(0)), None);
        // No first link: nothing to walk.
        assert_eq!(walk_outline(&links, 1, None), Some((Vec::new(), Vec::new())));
    }

    /// Links a walk reaches that some sector they name does not reach
    /// (each chained link borders its left and right sectors once).
    fn half_reached(v: &PathfindingView) -> usize {
        let mut reached = vec![0usize; v.links.len()];
        for s in &v.sectors {
            for &l in &s.links {
                reached[l as usize] += 1;
            }
        }
        let sides = |l: &PathLink| usize::from(l.left.is_some_and(|s| (s as usize) < v.sectors.len())) + usize::from(l.right.is_some_and(|s| (s as usize) < v.sectors.len()));
        v.links.iter().zip(&reached).filter(|(l, n)| **n > 0 && **n != sides(l)).count()
    }

    const GATES: [(&str, GameId, &[&str]); 5] = [
        ("BLAM_TEST_H2EK", GameId::Halo2, &["scenarios\\solo\\07a_highcharity\\07a_highcharity", "scenarios\\multi\\lockout\\lockout"]),
        ("BLAM_TEST_H3EK", GameId::Halo3, &["levels\\solo\\040_voi\\040_voi", "levels\\multi\\guardian\\guardian"]),
        (blam_tags::test_kits::ODST_KIT, GameId::Halo3Odst, &["levels\\atlas\\sc100\\sc100"]),
        ("BLAM_TEST_HREK", GameId::HaloReach, &["levels\\solo\\m60\\m60", "levels\\multi\\52_ivory_tower\\52_ivory_tower"]),
        ("BLAM_TEST_H4EK", GameId::Halo4, &["environments\\solo\\m10_crash\\m10_crash", "levels\\multi\\ca_warhouse\\ca_warhouse"]),
    ];

    /// The gate levels' pathfinding: every sector outline from the walk,
    /// the outlines covering every link side; counts printed. Halo 4's
    /// navmesh records read.
    #[test]
    fn gate_levels_read_their_pathfinding() {
        let mut failures = Vec::new();
        let mut ran = 0;
        for (var, game, paths) in GATES {
            let Some(mut k) = kit(var, game) else {
                eprintln!("{}: {var} unset, skipped", game.as_str());
                continue;
            };
            for path in paths {
                ran += 1;
                let level = read_level_pathfinding(&mut k, path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
                for (p, why) in &level.missing {
                    failures.push(format!("{path}: {p}: {why}"));
                }
                let scenario = k.read_tag_shared("scenario", path).expect("scenario");
                let (mut matched, mut imports) = (Vec::new(), Vec::new());
                let bsp_paths: Vec<String> = scenario
                    .root()
                    .field("structure bsps")
                    .and_then(|f| f.as_block())
                    .map(|b| b.iter().map(|e| e.field("structure bsp").and_then(|f| f.value()).and_then(tag_ref_of).map(|r| r.path).unwrap_or_default()).collect())
                    .unwrap_or_default();
                for (bsp, v) in &level.bsps {
                    let outlined: usize = v.sectors.iter().map(|s| s.outline.len()).sum();
                    // The scenario's copy is built for its BSP: the checksums agree.
                    let sbsp = k.read_tag_shared("scenario_structure_bsp", &bsp_paths[*bsp as usize]).expect("sbsp");
                    let import = sbsp.root().read_int_any("import info checksum").map(|v| v as u32 as i32);
                    eprintln!(
                        "{} {path} bsp {bsp}: {:?} {} sectors ({} broken), {} links ({} unchained), {} vertices, {} hints, {outlined} outline points; checksum {:?} / bsp {:?}{}",
                        game.as_str(),
                        v.source,
                        v.sectors.len(),
                        v.broken_sectors(),
                        v.links.len(),
                        v.unchained_links().len(),
                        v.vertices.len(),
                        v.hints.len(),
                        v.checksum,
                        import,
                        if v.stale { " STALE" } else { "" },
                    );
                    if v.stale != (v.source == PathfindingSource::Scenario && !v.is_empty() && import.is_some() && v.checksum != import) {
                        failures.push(format!("{path} bsp {bsp}: stale {} but checksum {:?}, bsp {import:?}", v.stale, v.checksum));
                    }
                    if !v.is_empty() && v.checksum == import {
                        matched.push((*bsp, v.checksum));
                    }
                    imports.push(import);
                    if half_reached(v) > 0 {
                        failures.push(format!("{path} bsp {bsp}: {} links reached from only some of their sectors", half_reached(v)));
                    }
                    if !v.unresolved.is_empty() {
                        failures.push(format!("{path} bsp {bsp}: unresolved {:?}", v.unresolved));
                    }
                    if v.broken_sectors() > 0 {
                        failures.push(format!("{path} bsp {bsp}: {} of {} sectors broken", v.broken_sectors(), v.sectors.len()));
                    }
                }
                // The copy for BSP i is built for BSP i: most checksums match,
                // and **none matches its neighbour BSP's**.
                // Halo 2's BSP has no `import info checksum` ([U] what its
                // copies' checksum is of): the mapping is by index only there.
                if level.bsps.iter().any(|(_, v)| !v.is_empty()) && imports.iter().any(Option::is_some) {
                    if matched.is_empty() {
                        failures.push(format!("{path}: no scenario copy's checksum matches its BSP"));
                    }
                    for (bsp, sum) in &matched {
                        let next = imports.get(*bsp as usize + 1).copied().flatten();
                        if next.is_some() && next == *sum {
                            failures.push(format!("{path} bsp {bsp}: checksum also matches bsp {}", bsp + 1));
                        }
                    }
                }
                if let Some(n) = &level.navmesh {
                    let graph: usize = n.bsp_meshes.iter().map(|m| m.graph_bytes).sum();
                    let faces: usize = n.bsp_meshes.iter().map(|m| m.faces).sum();
                    eprintln!(
                        "{} {path}: navmesh {} bsp meshes ({graph} graph bytes, {faces} faces), {} mobile, {} volumes, {} climbs, {} user edges, {} hints",
                        game.as_str(),
                        n.bsp_meshes.len(),
                        n.mobile_meshes.len(),
                        n.volumes.len(),
                        n.climbs.len(),
                        n.user_edges.len(),
                        n.hints.len()
                    );
                }
                if game != GameId::Halo4 && level.navmesh.is_some() {
                    failures.push(format!("{path}: a navmesh outside Halo 4"));
                }
            }
        }
        eprintln!("{ran} levels");
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// A campaign level reads sectors; **a multiplayer level with no AI
    /// (guardian) reads none**.
    #[test]
    fn a_level_without_ai_reads_no_pathfinding() {
        let Some(mut k) = kit("BLAM_TEST_H3EK", GameId::Halo3) else {
            eprintln!("BLAM_TEST_H3EK unset, skipped");
            return;
        };
        let voi = read_level_pathfinding(&mut k, "levels\\solo\\040_voi\\040_voi").expect("040_voi");
        assert!(voi.bsps.iter().any(|(_, v)| !v.sectors.is_empty()));
        let guardian = read_level_pathfinding(&mut k, "levels\\multi\\guardian\\guardian").expect("guardian");
        assert!(guardian.is_empty(), "{:?}", guardian.bsps.iter().map(|(_, v)| v.sectors.len()).collect::<Vec<_>>());
    }

    /// Halo CE has no sector pathfinding to read; **a BSP read as another
    /// game's (CE) reads none**.
    #[test]
    fn halo_ce_reads_no_sectors() {
        let Some(mut k) = kit("BLAM_TEST_HCEEK", GameId::HaloCe) else {
            eprintln!("BLAM_TEST_HCEEK unset, skipped");
            return;
        };
        let level = read_level_pathfinding(&mut k, "levels\\a10\\a10").expect("a10");
        assert!(level.is_empty() && level.bsps.is_empty() && level.navmesh.is_none());
    }

    /// The PVS set from a cluster equals the zone set's stored bits for it,
    /// read straight from the scenario; **another cluster's set differs**.
    #[test]
    fn pvs_set_from_a_cluster_is_the_stored_row() {
        let Some(mut k) = kit("BLAM_TEST_H3EK", GameId::Halo3) else {
            eprintln!("BLAM_TEST_H3EK unset, skipped");
            return;
        };
        let path = "levels\\solo\\040_voi\\040_voi";
        let level = level_load(&mut k, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let g = &level.portals;
        let scenario = k.read_tag_shared("scenario", path).expect("scenario");
        let stored = zone_set_pvs_read(scenario.root(), GameId::Halo3);
        let pvs = stored.iter().find(|p| p.mask == level.active).expect("a stored PVS for the active BSPs");
        let slots: Vec<BspIndex> = (0..32u8).filter(|&b| pvs.mask.contains(b)).collect();
        let mut sets = Vec::new();
        for b in &g.bsps {
            let slot = slots.iter().position(|&s| s == b.index).expect("slot");
            for c in [0u16, (b.clusters.len() / 2) as u16] {
                let from = ClusterReference { bsp: b.index, cluster: c };
                let set = pvs_set_from_cluster(g, from, false).expect("a set");
                assert_eq!(set.source, PvsSource::ZoneSet);
                // Straight from the stored words.
                let mut want = Vec::new();
                for (ts, &tb) in slots.iter().enumerate() {
                    let Some(bsp) = g.bsp(tb) else { continue };
                    let words = &pvs.bsps[slot].cluster_pvs[c as usize][ts];
                    for k in 0..bsp.clusters.len() as u16 {
                        if words.get(k as usize / 32).is_some_and(|w| w & (1 << (k % 32)) != 0) {
                            want.push(ClusterReference { bsp: tb, cluster: k });
                        }
                    }
                }
                assert_eq!(set.clusters, want, "{from:?}");
                assert_eq!(Some(set.clusters.clone()), g.pvs_row(from));
                let closed = pvs_set_from_cluster(g, from, true).expect("doors closed");
                assert!(closed.clusters.iter().all(|c| set.clusters.contains(c)) || closed.clusters != set.clusters);
                eprintln!("{from:?}: {} visible, {} with doors closed", set.clusters.len(), closed.clusters.len());
                sets.push(set);
            }
        }
        assert!(sets.windows(2).any(|w| w[0].clusters != w[1].clusters), "another cluster's set differs");
        // Not a cluster of the graph: no set.
        let b = &g.bsps[0];
        assert!(pvs_set_from_cluster(g, ClusterReference { bsp: b.index, cluster: b.clusters.len() as u16 }, false).is_none());
    }
}
