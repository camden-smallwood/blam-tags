//! Generating a zone set's PVS: the cluster-to-cluster rows (doors open and
//! closed), the attached and visible sky per cluster, the audio clusters,
//! the BSP checksums and the version, as Halo 3 MCC tool's
//! `scenario_pvs_builder.cpp` computes them (no Ares counterpart: Ares'
//! `scenario_pvs_builder.h` is empty). Owned by package P3-G.
//!
//! The builder (tool `0x140991EF0`, run at zone-set activation `0x140891D70`
//! and by the lightmapper's zone-set pass `0x140228200`):
//!
//! 1. sizes the rows (`0x14098D180`) and floods them (`0x140990FF0`): for
//!    every cluster of the set, doors open and then closed, an anti-penumbra
//!    portal flow (`0x14098E5A0` → `0x14098F3B0` ↔ `0x14098EFB0`): the
//!    source cluster and its seam twins, each portal out of them, the
//!    clusters past it and their twins, then every portal sequence whose
//!    windings survive clipping by the source and pass portals' planes and by
//!    the separating planes between them (`0x140991720`, `0x1409913F0`,
//!    polygon clip `0x14093C4E0`). A portal is crossed unless it is
//!    `no way`, a `door` with doors closed, or `one-way` (`one-way reversed`)
//!    leaving from its back (front) cluster (`0x14098E4C0`);
//! 2. fixes the rows (`0x140991920`): rows of clusters no one-way portal
//!    touched are made symmetric within their BSP (a bit stays only when the
//!    other row has the reverse bit), and clusters whose flood met no door
//!    take the doors-open row as their doors-closed row;
//! 3. sets version 8 and the BSPs' `import info checksum`s;
//! 4. always (stale or not) recomputes the skies (`0x14098F620`): the
//!    attached sky is the cluster's own `scenario sky index`; the visible
//!    sky is the sky with the most weight among the (at most 8) skies in the
//!    cluster's row, after five rounds of weight flowing from each portal
//!    neighbour by 0.025 × the portal's signed area; an index past the
//!    scenario's skies becomes the BSP's `default sky`. Run as a tool
//!    command (`byte_1588F4F93`, set by tool's command start-up
//!    `0x14084F090`), the attached sky is then overwritten with the visible
//!    one;
//! 5. outside a tool command, rebuilds the audio clusters (`0x14098E0A0`,
//!    [`crate::scenario::scenario_pvs::rebuild_audio_clusters`]).
//!
//! The `portal=>device mapping` is not part of this: the game fills it from
//! the placed machines at activation (`0x140AD73E0`, nearest `door` machine
//! within each door portal's radius). The writer keeps whatever is stored.
//!
//! Halo CE and Halo 2 keep the PVS in each BSP (`cluster data`, written by
//! tool's structure import); there is no zone-set PVS to generate. Reach
//! stores the same rows and skies with `bsp cluster mapings` instead of the
//! audio blocks, Halo 4 (and H2AMP) rows only; see [`zone_set_pvs_generate`]
//! for what is generated per game.

use blam_tags::{TagFile, TagStruct};
use blam_tags::game::GameId;
use blam_tags::math::RealPlane3d;
use blam_tags::{TagFieldData, TagStructMut};
use blam_tags_definitions::structures::structure_bsp_definitions::ClusterPortal;

use crate::physics::collisions::{BspCollision, LeafLocator, LevelCollision};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use blam_tags::game::GameFamily;
use crate::scenario::scenario_pvs::{CutsceneFlagInput, StoredBspPvs, StoredZoneSetPvs, rebuild_audio_clusters};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_seams::{SeamMap, SeamMapping};
use crate::tag_files::{BackendTags, decode_block};
use crate::visibility::visibility_collection::{Portal, PortalGraph, portal_graph_build_with};

/// `k_maximum_skies_visible_per_cluster` (tool `0x14098F620`: "cluster
/// #%d#%d can see more than %d skies").
pub const MAXIMUM_SKIES_PER_CLUSTER: usize = 8;

/// The polygon clip's output limit (`0x14093C4E0` called with 256).
const MAXIMUM_WINDING_POINTS: usize = 256;

/// The clip's point epsilon (`0x39800000`).
const CLIP_EPSILON: f32 = 2.441_406_3e-4;

/// The plane offset every flow clip adds (`d + 0.0099999998`).
const PLANE_OFFSET: f32 = 0.01;

/// The separating-plane side test (`±0.001`).
const SEPARATOR_EPSILON: f32 = 0.001;

/// The sky weight rounds (`v169 < 5`).
const SKY_WEIGHT_ROUNDS: usize = 5;

/// What runs the builder: tool's commands overwrite the attached sky with
/// the visible one and leave the audio clusters alone; the game and Sapien
/// keep the cluster's own sky attached and rebuild the audio clusters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PvsBuildContext {
    #[default]
    Game,
    Tool,
}

/// What generation needs beyond the portal graph.
#[derive(Debug, Clone, Default)]
pub struct PvsGenerateInputs {
    pub game: Option<GameId>,
    /// Per BSP of the graph: each portal's `plane index` (the flow compares
    /// planes by index). Where a BSP is missing, planes compare by value.
    pub plane_indices: Vec<(BspIndex, Vec<i32>)>,
    /// The scenario's sky count.
    pub sky_count: usize,
    /// Each BSP's `default sky`.
    pub default_skies: Vec<(BspIndex, Option<i16>)>,
    /// For the audio clusters (Halo 3, ODST, game context).
    pub cutscene_flags: Vec<CutsceneFlagInput>,
    pub context: PvsBuildContext,
}

/// A generated zone-set PVS: the tables as the scenario stores them, and
/// what the builder reported.
#[derive(Debug, Clone, Default)]
pub struct GeneratedZoneSetPvs {
    /// The tables. `device_maps` is empty (see the module docs); the writer
    /// keeps the stored ones.
    pub pvs: StoredZoneSetPvs,
    /// Clusters whose doors-open flood met a one-way portal it could not
    /// cross (the cluster's runtime flag 1; their rows are not symmetrized).
    pub one_way_clusters: Vec<ClusterReference>,
    /// Clusters whose doors-closed flood met a door (runtime flag 2).
    pub door_clusters: Vec<ClusterReference>,
    /// Clusters that see more than [`MAXIMUM_SKIES_PER_CLUSTER`] skies.
    pub sky_overflows: Vec<ClusterReference>,
    /// Whether the audio arrays were rebuilt (game context, Halo 3 and ODST).
    pub audio_rebuilt: bool,
}

/// The PVS version the game accepts as current: Halo 3 8 (tool
/// `0x140991EF0` writes 8), ODST 9, Reach 11 (see
/// [`crate::scenario::scenario_pvs::zone_set_pvs_validity`]).
pub fn zone_set_pvs_version(game: GameId) -> i16 {
    match game {
        GameId::Halo3 => 8,
        GameId::Halo3Odst => 9,
        _ => 11,
    }
}

/// Each portal's `plane index` in a structure BSP's root.
pub fn portal_plane_indices(game: GameId, bsp_root: TagStruct<'_>) -> Vec<i32> {
    let (portals, _) = decode_block::<ClusterPortal>(bsp_root, "cluster portals", game);
    portals.iter().map(|p| p.plane_index).collect()
}

/// Generate the zone-set PVS of `g`'s BSPs (built for the zone set, e.g. by
/// [`crate::visibility::visibility_collection::portal_graph_build_with`]
/// with no stored PVS; a stored one applied to it is ignored).
///
/// Per game: Halo 3 and ODST generate everything the block holds but the
/// door map (audio only in the game context); Reach the rows and skies (its
/// `bsp cluster mapings` are not generated: the writer keeps them); Halo 4
/// and H2AMP the rows. Halo CE and Halo 2 have no zone-set PVS: `None`.
pub fn zone_set_pvs_generate(g: &PortalGraph, inputs: &PvsGenerateInputs, loc: Option<&dyn LeafLocator>) -> Option<GeneratedZoneSetPvs> {
    let game = inputs.game.unwrap_or(GameId::Halo3);
    let family = game.family()?;
    if matches!(family, GameFamily::Halo1 | GameFamily::Halo2) {
        return None;
    }
    let builder = Builder::new(g, inputs);
    let (open, closed, one_way, door) = builder.rows();
    let mut out = GeneratedZoneSetPvs {
        pvs: StoredZoneSetPvs {
            mask: g.mask(),
            version: zone_set_pvs_version(game),
            empty_debug: false,
            checksums: g.bsps.iter().map(|b| b.import_checksum.unwrap_or(0)).collect(),
            bsps: (0..g.bsps.len())
                .map(|slot| StoredBspPvs { cluster_pvs: open[slot].clone(), cluster_pvs_doors_closed: closed[slot].clone(), ..StoredBspPvs::default() })
                .collect(),
            device_maps: Vec::new(),
        },
        ..GeneratedZoneSetPvs::default()
    };
    for (slot, b) in g.bsps.iter().enumerate() {
        for c in 0..b.clusters.len() {
            let r = ClusterReference { bsp: b.index, cluster: c as u16 };
            if one_way[slot][c] {
                out.one_way_clusters.push(r);
            }
            if door[slot][c] {
                out.door_clusters.push(r);
            }
        }
    }
    if matches!(family, GameFamily::Halo3 | GameFamily::Reach) {
        let (attached, visible, overflows) = builder.skies(&open);
        for (slot, b) in out.pvs.bsps.iter_mut().enumerate() {
            b.attached_sky.clone_from(&attached[slot]);
            b.visible_sky.clone_from(&visible[slot]);
        }
        out.sky_overflows = overflows;
    }
    if family == GameFamily::Halo3 && inputs.context == PvsBuildContext::Game {
        let audio = rebuild_audio_clusters(g, &inputs.cutscene_flags, loc);
        for (slot, b) in g.bsps.iter().enumerate() {
            if let Some(a) = audio.bsps.iter().find(|a| a.bsp == b.index) {
                out.pvs.bsps[slot].audio_bits.clone_from(&a.bits);
                out.pvs.bsps[slot].audio_neighbors.clone_from(&a.neighbors);
            }
        }
        out.audio_rebuilt = true;
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// The flow.

type Point = [f32; 3];

/// `[bsp slot][cluster]` → bit words over `[bsp slot]` (a `s_scenario_pvs_row`
/// per cluster).
type Rows = Vec<Vec<Vec<Vec<u32>>>>;

/// A portal winding (`s_pvs_portal_winding`, 12 + 256 × 12 bytes): the plane
/// by index in its BSP, the side it is seen from, and its points.
#[derive(Debug, Clone)]
struct Winding {
    plane_index: i32,
    plane: RealPlane3d,
    sign: i16,
    points: Vec<Point>,
}

impl Winding {
    /// The plane facing the way the flow uses it: negated where `sign` is -1
    /// (`0x140991720`).
    fn oriented_plane(&self) -> [f32; 4] {
        let p = [self.plane.i, self.plane.j, self.plane.k, self.plane.d];
        if self.sign == -1 { p.map(|v| -v) } else { p }
    }
}

/// Bit sets over every cluster of the set (`[bsp slot]` → words).
#[derive(Debug, Clone)]
struct ClusterBits {
    words: Vec<Vec<u32>>,
}

impl ClusterBits {
    fn new(counts: &[usize]) -> ClusterBits {
        ClusterBits { words: counts.iter().map(|&c| vec![0; c.div_ceil(32)]).collect() }
    }
    fn set(&mut self, slot: usize, c: u16, on: bool) {
        if let Some(w) = self.words.get_mut(slot).and_then(|w| w.get_mut(c as usize / 32)) {
            if on {
                *w |= 1 << (c % 32);
            } else {
                *w &= !(1 << (c % 32));
            }
        }
    }
    fn test(&self, slot: usize, c: u16) -> bool {
        self.words.get(slot).and_then(|w| w.get(c as usize / 32)).is_some_and(|w| w & (1 << (c % 32)) != 0)
    }
}

struct Builder<'a> {
    g: &'a PortalGraph,
    inputs: &'a PvsGenerateInputs,
    counts: Vec<usize>,
    /// Reach and Halo 4: the seam table after Reach's extra matching.
    reach_seams: Option<Vec<SeamMapping>>,
}

/// The flow state of one source cluster (`0x14098E5A0`'s locals).
struct Flow {
    row: ClusterBits,
    /// Clusters on the current portal path (`v103`).
    stack: ClusterBits,
    doors_closed: bool,
    one_way: bool,
    door: bool,
}

impl<'a> Builder<'a> {
    fn new(g: &'a PortalGraph, inputs: &'a PvsGenerateInputs) -> Builder<'a> {
        let family = inputs.game.and_then(GameId::family);
        let reach_seams = matches!(family, Some(GameFamily::Reach | GameFamily::Halo4)).then(|| reach_seam_table(&g.seams));
        Builder { g, inputs, counts: g.bsps.iter().map(|b| b.clusters.len()).collect(), reach_seams }
    }

    fn slot(&self, bsp: BspIndex) -> Option<usize> {
        self.g.bsps.iter().position(|b| b.index == bsp)
    }

    fn portal(&self, slot: usize, p: u16) -> Option<&Portal> {
        self.g.bsps.get(slot)?.portals.get(p as usize)
    }

    fn cluster_portals(&self, slot: usize, c: u16) -> &[u16] {
        self.g.bsps.get(slot).and_then(|b| b.clusters.get(c as usize)).map(|c| c.portals.as_slice()).unwrap_or(&[])
    }

    fn plane_index(&self, slot: usize, p: u16) -> i32 {
        let bsp = self.g.bsps[slot].index;
        match self.inputs.plane_indices.iter().find(|(b, _)| *b == bsp) {
            Some((_, v)) => v.get(p as usize).copied().unwrap_or(-1),
            // Without the indices, a plane's identity is its value's bits.
            None => {
                let pl = self.portal(slot, p).map(|p| p.plane).unwrap_or_default();
                (pl.i.to_bits() ^ pl.j.to_bits().rotate_left(8) ^ pl.k.to_bits().rotate_left(16) ^ pl.d.to_bits().rotate_left(24)) as i32
            }
        }
    }

    /// `structure_seams_connected_cluster_references_get` (tool
    /// `0x140992FA0`) as slots.
    ///
    /// Reach and Halo 4 take the whole seam-connected set instead: the
    /// zone set's `connected clusters`, the cluster first and then the
    /// clusters attached to it, breadth first
    /// (`structure_seams_connected_cluster_references_compute`, Reach MCC
    /// `0x140B50160`, read through `..._get` `0x140B50240`).
    fn seam_refs(&self, slot: usize, c: u16, include: bool) -> Vec<(usize, u16)> {
        let r = ClusterReference { bsp: self.g.bsps[slot].index, cluster: c };
        let refs = if let Some(table) = &self.reach_seams {
            let mut set = vec![r];
            let mut i = 0;
            while i < set.len() {
                for next in attached_clusters(table, &self.g.seams, set[i]) {
                    if !set.contains(&next) {
                        set.push(next);
                    }
                }
                i += 1;
            }
            if !include {
                set.remove(0);
            }
            set
        } else {
            self.g.seams.connected_cluster_references(r, include)
        };
        refs.into_iter().filter_map(|r| Some((self.slot(r.bsp)?, r.cluster))).collect()
    }

    /// `0x14098E4C0`: whether the flow crosses `p` leaving `from`, noting a
    /// blocking one-way portal and any door.
    fn portal_passes(&self, p: &Portal, from: u16, f: &mut Flow) -> bool {
        let door_closed = p.flags.door && f.doors_closed;
        f.door |= p.flags.door;
        let one_way = (p.flags.one_way && p.back == from) || (p.flags.one_way_reversed && p.front == from);
        f.one_way |= one_way;
        !door_closed && !one_way && !p.flags.no_way
    }

    fn winding(&self, slot: usize, pi: u16, from: u16) -> Option<Winding> {
        let p = self.portal(slot, pi)?;
        Some(Winding {
            plane_index: self.plane_index(slot, pi),
            plane: p.plane,
            sign: if p.back == from { 1 } else { -1 },
            points: p.vertices.iter().map(|v| [v.x, v.y, v.z]).collect(),
        })
    }

    /// The rows, doors open and closed, after the fix-up, and the one-way
    /// and door flags per cluster (`0x140990FF0`, `0x140991920`).
    #[allow(clippy::type_complexity)]
    fn rows(&self) -> (Rows, Rows, Vec<Vec<bool>>, Vec<Vec<bool>>) {
        let n = self.g.bsps.len();
        let mut open: Rows = vec![Vec::new(); n];
        let mut closed: Rows = vec![Vec::new(); n];
        let mut one_way = vec![Vec::new(); n];
        let mut door = vec![Vec::new(); n];
        for slot in 0..n {
            for c in 0..self.counts[slot] as u16 {
                let f = self.flood(slot, c, false);
                open[slot].push(f.row.words);
                one_way[slot].push(f.one_way);
                let f = self.flood(slot, c, true);
                closed[slot].push(f.row.words);
                door[slot].push(f.door);
            }
        }
        // Symmetric rows within a BSP for clusters no one-way portal stopped.
        for slot in 0..n {
            let count = self.counts[slot] as u16;
            for a in 0..count {
                if one_way[slot][a as usize] {
                    continue;
                }
                for b in 0..count {
                    if one_way[slot][b as usize] {
                        continue;
                    }
                    let test = |rows: &Rows, from: u16, to: u16| rows[slot][from as usize][slot].get(to as usize / 32).is_some_and(|w| w & (1 << (to % 32)) != 0);
                    if test(&open, a, b) && !test(&open, b, a) {
                        open[slot][a as usize][slot][b as usize / 32] &= !(1 << (b % 32));
                    }
                }
            }
        }
        for slot in 0..n {
            for c in 0..self.counts[slot] {
                if !door[slot][c] {
                    closed[slot][c].clone_from(&open[slot][c]);
                }
            }
        }
        (open, closed, one_way, door)
    }

    /// One source cluster's flood (`0x14098E5A0`).
    fn flood(&self, slot: usize, c: u16, doors_closed: bool) -> Flow {
        let mut f = Flow {
            row: ClusterBits::new(&self.counts),
            stack: ClusterBits::new(&self.counts),
            doors_closed,
            one_way: false,
            door: false,
        };
        for (ss, sc) in self.seam_refs(slot, c, true) {
            f.row.set(ss, sc, true);
            f.stack.set(ss, sc, true);
            for &pi in self.cluster_portals(ss, sc) {
                let Some(p) = self.portal(ss, pi) else { continue };
                if !self.portal_passes(p, sc, &mut f) {
                    continue;
                }
                let Some(source) = self.winding(ss, pi, sc) else { continue };
                let source_plane = source.oriented_plane();
                let next = if p.back == sc { p.front } else { p.back };
                for (ts, tc) in self.seam_refs(ss, next, true) {
                    f.row.set(ts, tc, true);
                    f.stack.set(ts, tc, true);
                    for &qi in self.cluster_portals(ts, tc) {
                        let Some(q) = self.portal(ts, qi) else { continue };
                        let m = if q.back == tc { q.front } else { q.back };
                        if (ts, m) == (ss, sc) {
                            continue;
                        }
                        if ts == ss && self.plane_index(ts, qi) == source.plane_index {
                            continue;
                        }
                        if !self.portal_passes(q, tc, &mut f) {
                            continue;
                        }
                        let Some(mut pass) = self.winding(ts, qi, tc) else { continue };
                        // The pass portal's plane faces back at the source.
                        let raw = [pass.plane.i, pass.plane.j, pass.plane.k, pass.plane.d];
                        let pass_plane = if pass.sign == 1 { raw.map(|v| -v) } else { raw };
                        pass.points = clip_or_keep(&pass.points, offset(source_plane));
                        if pass.points.is_empty() {
                            continue;
                        }
                        let src_points = clip_or_keep(&source.points, offset(pass_plane));
                        if src_points.is_empty() {
                            continue;
                        }
                        let clipped_source = Winding { points: src_points, ..source.clone() };
                        self.recurse(&mut f, ts, m, &clipped_source, &mut pass);
                    }
                    f.stack.set(ts, tc, false);
                }
            }
        }
        f
    }

    /// `0x14098F3B0`: the cluster past a pass portal and its seam twins.
    fn recurse(&self, f: &mut Flow, slot: usize, c: u16, source: &Winding, pass: &mut Winding) {
        let twins = self.seam_refs(slot, c, true);
        for &(s, x) in &twins {
            f.stack.set(s, x, true);
        }
        for &(s, x) in &twins {
            self.step(f, s, x, source, pass);
        }
        for &(s, x) in &twins {
            f.stack.set(s, x, false);
        }
    }

    /// `0x14098EFB0`: mark `c` visible and try every portal out of it.
    fn step(&self, f: &mut Flow, slot: usize, c: u16, source: &Winding, pass: &mut Winding) {
        f.row.set(slot, c, true);
        for &ri in self.cluster_portals(slot, c) {
            let Some(r) = self.portal(slot, ri) else { continue };
            let y = if r.back == c { r.front } else { r.back };
            if f.stack.test(slot, y) {
                continue;
            }
            if !self.portal_passes(r, c, f) {
                continue;
            }
            if self.plane_index(slot, ri) == pass.plane_index {
                continue;
            }
            // Tool tests scenario BSP 0's words of the path set here, whatever
            // BSP `c` is in (`a2 + 4 * (y >> 5)`): empty when BSP 0 is not
            // in the set.
            if self.slot(0).is_some_and(|s0| f.stack.test(s0, y)) {
                continue;
            }
            let Some(mut target) = self.winding(slot, ri, c) else { continue };
            let Some(points) = clip_through(source, pass, &target.points) else { continue };
            target.points = points;
            pass.sign = -pass.sign;
            target.sign = -target.sign;
            let new_source = clip_through(&target, pass, &source.points);
            pass.sign = -pass.sign;
            let Some(points) = new_source else { continue };
            target.sign = -target.sign;
            if target.points.is_empty() || points.is_empty() {
                continue;
            }
            let new_source = Winding { points, ..source.clone() };
            self.recurse(f, slot, y, &new_source, &mut target);
        }
    }

    // -----------------------------------------------------------------------
    // The skies (`0x14098F620`).

    /// Attached and visible sky per cluster per slot, and the clusters that
    /// see too many skies.
    #[allow(clippy::type_complexity)]
    fn skies(&self, open: &Rows) -> (Vec<Vec<Option<i16>>>, Vec<Vec<Option<i16>>>, Vec<ClusterReference>) {
        let n = self.g.bsps.len();
        let sky_of = |slot: usize, c: usize| self.g.bsps[slot].clusters[c].bsp_sky;
        // The skies each cluster's row reaches, in BSP and cluster order.
        let mut lists: Vec<Vec<Vec<i16>>> = vec![Vec::new(); n];
        let mut overflows = Vec::new();
        for slot in 0..n {
            for (c, rows) in open[slot].iter().enumerate() {
                let mut list: Vec<i16> = Vec::new();
                for (ds, row) in rows.iter().enumerate() {
                    for d in 0..self.counts[ds] {
                        if row.get(d / 32).is_none_or(|w| w & (1 << (d % 32)) == 0) {
                            continue;
                        }
                        let Some(sky) = sky_of(ds, d) else { continue };
                        if list.contains(&sky) {
                            continue;
                        }
                        if list.len() == MAXIMUM_SKIES_PER_CLUSTER {
                            let r = ClusterReference { bsp: self.g.bsps[slot].index, cluster: c as u16 };
                            if !overflows.contains(&r) {
                                overflows.push(r);
                            }
                        } else {
                            list.push(sky);
                        }
                    }
                }
                lists[slot].push(list);
            }
        }
        let mut weights: Vec<Vec<Vec<f32>>> = lists.iter().map(|b| b.iter().map(|l| vec![1.0; l.len()]).collect()).collect();
        for _ in 0..SKY_WEIGHT_ROUNDS {
            let mut accum: Vec<Vec<Vec<f32>>> = lists.iter().map(|b| b.iter().map(|l| vec![0.0; l.len()]).collect()).collect();
            for slot in 0..n {
                for c in 0..self.counts[slot] {
                    // Tool repeats the whole gather once per sky of the
                    // cluster (the loop's counter is not used inside).
                    for _ in 0..lists[slot][c].len() {
                        let mut visited: Vec<(usize, u16)> = vec![(slot, c as u16)];
                        for &pi in self.cluster_portals(slot, c as u16) {
                            let Some(p) = self.portal(slot, pi) else { continue };
                            let o = if p.front != c as u16 { p.front } else { p.back };
                            if visited.contains(&(slot, o)) {
                                continue;
                            }
                            visited.push((slot, o));
                            let area = portal_area(p);
                            transfer(&lists, &weights, &mut accum, (slot, c), (slot, o as usize), area);
                        }
                        for (ss, sc) in self.seam_refs(slot, c as u16, false) {
                            for &qi in self.cluster_portals(ss, sc) {
                                let Some(q) = self.portal(ss, qi) else { continue };
                                // Tool compares with the source cluster's
                                // index here, and marks the twin itself:
                                // only the twin's first portal counts.
                                let o = if q.front != c as u16 { q.front } else { q.back };
                                if visited.contains(&(ss, sc)) {
                                    continue;
                                }
                                visited.push((ss, sc));
                                let area = portal_area(q);
                                transfer(&lists, &weights, &mut accum, (slot, c), (ss, o as usize), area);
                            }
                        }
                    }
                }
            }
            for slot in 0..n {
                for c in 0..self.counts[slot] {
                    for k in 0..weights[slot][c].len() {
                        weights[slot][c][k] += accum[slot][c][k];
                    }
                }
            }
        }
        let mut attached = vec![Vec::new(); n];
        let mut visible = vec![Vec::new(); n];
        for slot in 0..n {
            let bsp = self.g.bsps[slot].index;
            let default_sky = self.inputs.default_skies.iter().find(|(b, _)| *b == bsp).and_then(|(_, s)| *s);
            let fix = |s: Option<i16>| match s {
                Some(v) if v < 0 || v as usize >= self.inputs.sky_count => default_sky,
                other => other,
            };
            for c in 0..self.counts[slot] {
                let own = sky_of(slot, c);
                let mut best: Option<usize> = None;
                let mut best_weight = f32::MIN;
                for (k, &w) in weights[slot][c].iter().enumerate() {
                    if w > best_weight {
                        best_weight = w;
                        best = Some(k);
                    }
                }
                let seen = best.map(|k| lists[slot][c][k]).or(own);
                attached[slot].push(fix(own));
                visible[slot].push(fix(seen));
            }
            if self.inputs.context == PvsBuildContext::Tool {
                attached[slot].clone_from(&visible[slot]);
            }
        }
        (attached, visible, overflows)
    }
}

/// Reach's seam table (`structure_seams_connect`, Reach MCC `0x140B4F0B0`,
/// read from its disassembly: Hex-Rays does not decompile it): Halo 3's
/// matching within 0.2 units, then two extra steps:
///
/// 1. an entry the second BSP adds for a cluster it could not match is
///    dropped when another entry of the same cluster on that seam matched;
/// 2. "matching structure seams with expanded distance": the closest pair
///    of a second-side-only and a first-side-only entry, closer than 13 units
///    (distance squared below 169), is merged into one entry, repeatedly.
fn reach_seam_table(seams: &SeamMap) -> Vec<SeamMapping> {
    let mut table = seams.seams.clone();
    for mapping in &mut table {
        let matched: Vec<u16> = mapping.clusters.iter().filter(|m| m.clusters[0].is_some()).filter_map(|m| m.clusters[1]).collect();
        mapping.clusters.retain(|m| m.clusters[0].is_some() || m.clusters[1].is_none_or(|c| !matched.contains(&c)));
        loop {
            let mut best: Option<(usize, usize)> = None;
            let mut best_distance = 169.0f32;
            for (i, a) in mapping.clusters.iter().enumerate() {
                if a.clusters[1].is_none() || a.clusters[0].is_some() {
                    continue;
                }
                for (j, b) in mapping.clusters.iter().enumerate() {
                    if b.clusters[1].is_some() || b.clusters[0].is_none() {
                        continue;
                    }
                    let d = b.center.distance_squared_to(a.center);
                    if best_distance > d {
                        best_distance = d;
                        best = Some((i, j));
                    }
                }
            }
            let Some((i, j)) = best else { break };
            mapping.clusters[i].clusters[0] = mapping.clusters[j].clusters[0];
            mapping.clusters.remove(j);
        }
    }
    table
}

/// `structure_seams_attached_cluster_references_compute` (Reach MCC
/// `0x140B4E7C0`, Halo 3's rule) over a seam table: matched partners, and
/// where `c`'s entry has none, every partnerless entry of the other side.
fn attached_clusters(table: &[SeamMapping], seams: &SeamMap, c: ClusterReference) -> Vec<ClusterReference> {
    let mut out = Vec::new();
    let Some(seam_indices) = seams.cluster_seam_indices.get(&c.bsp).and_then(|v| v.get(c.cluster as usize)) else { return out };
    let push = |out: &mut Vec<ClusterReference>, r: ClusterReference| {
        if !out.contains(&r) {
            out.push(r);
        }
    };
    for &seam_index in seam_indices {
        let Some(mapping) = table.get(seam_index as usize) else { continue };
        let above = usize::from(mapping.bsps[1] == Some(c.bsp));
        if mapping.bsps[above] != Some(c.bsp) {
            continue;
        }
        let Some(other_bsp) = mapping.bsps[1 - above] else { continue };
        let mut unmatched = false;
        for m in &mapping.clusters {
            if m.clusters[above] == Some(c.cluster) {
                match m.clusters[1 - above] {
                    Some(o) => push(&mut out, ClusterReference { bsp: other_bsp, cluster: o }),
                    None => unmatched = true,
                }
            }
        }
        if unmatched {
            for m in &mapping.clusters {
                if m.clusters[above].is_none()
                    && let Some(o) = m.clusters[1 - above]
                {
                    push(&mut out, ClusterReference { bsp: other_bsp, cluster: o });
                }
            }
        }
    }
    out
}

/// `0x14098DC60`: weight flowing into `c`'s skies from the same skies of its
/// neighbour `o`, by 0.025 × the portal's area.
fn transfer(lists: &[Vec<Vec<i16>>], weights: &[Vec<Vec<f32>>], accum: &mut [Vec<Vec<f32>>], c: (usize, usize), o: (usize, usize), area: f32) {
    let Some(theirs) = lists.get(o.0).and_then(|b| b.get(o.1)) else { return };
    let ours = &lists[c.0][c.1];
    for (k, sky) in ours.iter().enumerate() {
        for (m, other) in theirs.iter().enumerate() {
            if sky == other {
                accum[c.0][c.1][k] += area * 0.025 * weights[o.0][o.1][m];
            }
        }
    }
}

/// The portal polygon's area signed along its plane's normal (`0x140838850`:
/// a fan from the first point).
fn portal_area(p: &Portal) -> f32 {
    let v = &p.vertices;
    if v.len() <= 2 {
        return 0.0;
    }
    let n = [p.plane.i, p.plane.j, p.plane.k];
    let o = v[0];
    let mut area = 0.0f32;
    for i in 2..v.len() {
        let a = [v[i - 1].x - o.x, v[i - 1].y - o.y, v[i - 1].z - o.z];
        let b = [v[i].x - o.x, v[i].y - o.y, v[i].z - o.z];
        let cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        area += (cross[0] * n[0] + cross[1] * n[1] + cross[2] * n[2]) * 0.5;
    }
    area
}

fn offset(plane: [f32; 4]) -> [f32; 4] {
    [plane[0], plane[1], plane[2], plane[3] + PLANE_OFFSET]
}

/// The clip as `0x14098E5A0` uses it: an overflow (-1) keeps the points.
fn clip_or_keep(points: &[Point], plane: [f32; 4]) -> Vec<Point> {
    match clip_polygon(points, plane) {
        Clip::Overflow => points.to_vec(),
        Clip::Points(p) => p,
    }
}

/// `0x140991320`: clip by a plane pushed 0.01 along it; `None` when nothing
/// is left.
fn clip_offset(points: &[Point], plane: [f32; 4]) -> Option<Vec<Point>> {
    let out = clip_or_keep(points, offset(plane));
    (!out.is_empty()).then_some(out)
}

/// `0x140991720`: `input` clipped by `a`'s and `b`'s planes and then by every
/// separating plane between `a` and `b`; `None` when nothing is left.
fn clip_through(a: &Winding, b: &Winding, input: &[Point]) -> Option<Vec<Point>> {
    let mut out = clip_offset(input, a.oriented_plane())?;
    out = clip_offset(&out, b.oriented_plane())?;
    for i in 0..a.points.len() {
        for j in 0..b.points.len() {
            separate(a, i, b, j, &mut out)?;
            separate(b, j, a, i, &mut out)?;
        }
    }
    Some(out)
}

/// `0x1409913F0`: the plane through `a`'s edge at point `i` and `b`'s point
/// `j`; where it separates the two windings, `target` is clipped by it.
/// `None` when that leaves nothing.
fn separate(a: &Winding, i: usize, b: &Winding, j: usize, target: &mut Vec<Point>) -> Option<()> {
    let count = a.points.len();
    let k = if a.sign == 1 {
        if i + 1 == count { 0 } else { i + 1 }
    } else if i != 0 {
        i - 1
    } else {
        count - 1
    };
    let p0 = a.points[i];
    let e1 = sub(b.points[j], p0);
    let e2 = sub(a.points[k], p0);
    let ny = e1[0] * e2[2] - e1[2] * e2[0];
    let nx = e1[2] * e2[1] - e1[1] * e2[2];
    let nz = e1[1] * e2[0] - e1[0] * e2[1];
    let length = ((ny * ny + nx * nx) + nz * nz).sqrt();
    if (length - 0.0).abs() < 0.000_1 {
        return Some(());
    }
    let r = 1.0 / length;
    let (nx, ny, nz) = (nx * r, ny * r, nz * r);
    let d = (p0[1] * ny + p0[0] * nx) + p0[2] * nz;
    let dist = |p: &Point| ((ny * p[1] + nx * p[0]) + nz * p[2]) - d;
    let mut behind = false;
    for p in &a.points {
        let s = dist(p);
        if s > SEPARATOR_EPSILON {
            return Some(());
        }
        if s < -SEPARATOR_EPSILON {
            behind = true;
        }
    }
    if !behind {
        return Some(());
    }
    let mut ahead = false;
    for p in &b.points {
        let s = dist(p);
        if s < -SEPARATOR_EPSILON {
            return Some(());
        }
        if s > SEPARATOR_EPSILON {
            ahead = true;
        }
    }
    if !ahead {
        return Some(());
    }
    *target = clip_offset(target, [nx, ny, nz, d])?;
    Some(())
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

enum Clip {
    /// More points than the clip holds (-1): the caller keeps the input.
    Overflow,
    Points(Vec<Point>),
}

/// `0x14093C4E0` with no split flag and `a8` false: the part of a convex
/// polygon on the plane's positive side. Empty when fewer than three points
/// remain or no point lies more than the epsilon in front; the input as it is
/// when no point lies more than the epsilon behind.
fn clip_polygon(points: &[Point], plane: [f32; 4]) -> Clip {
    let n = points.len();
    if n == 0 {
        return Clip::Points(Vec::new());
    }
    let [nx, ny, nz, d] = plane;
    let eps = CLIP_EPSILON;
    let mut out: Vec<Point> = Vec::with_capacity(n + 2);
    let mut prev = points[n - 1];
    let mut prev_front = ((prev[1] * ny + nx * prev[0]) + prev[2] * nz) - d >= 0.0;
    let mut above = false;
    let mut below = false;
    let near = |a: &Point, b: &Point| eps > (a[0] - b[0]).abs() && eps > (a[1] - b[1]).abs() && eps > (a[2] - b[2]).abs();
    // A point equal (within the epsilon) to the first or the previous one is
    // dropped again.
    let dedupe = |out: &mut Vec<Point>| {
        let len = out.len();
        if len > 1 && (near(&out[len - 1], &out[0]) || near(&out[len - 1], &out[len - 2])) {
            out.pop();
        }
    };
    for &v in points {
        let dist = ((v[0] * nx + v[1] * ny) + v[2] * nz) - d;
        let front = dist >= 0.0;
        if dist <= eps {
            if -eps > dist {
                below = true;
            }
        } else {
            above = true;
        }
        if front != prev_front {
            if out.len() == MAXIMUM_WINDING_POINTS {
                return Clip::Overflow;
            }
            let e = sub(prev, v);
            let denom = (e[0] * nx + e[1] * ny) + e[2] * nz;
            let mut t = if denom == 0.0 { 0.0 } else { -((((ny * v[1]) + (nx * v[0])) + (nz * v[2])) - d) / denom };
            t = t.max(0.0);
            if t >= 1.0 {
                t = 1.0;
            }
            out.push([e[0] * t + v[0], e[1] * t + v[1], e[2] * t + v[2]]);
            dedupe(&mut out);
        }
        if front {
            if out.len() >= MAXIMUM_WINDING_POINTS {
                return Clip::Overflow;
            }
            out.push(v);
            dedupe(&mut out);
        }
        prev = v;
        prev_front = front;
    }
    if !above {
        return Clip::Points(Vec::new());
    }
    if !below {
        return Clip::Points(points.to_vec());
    }
    if out.len() < 3 {
        out.clear();
    }
    Clip::Points(out)
}

// ---------------------------------------------------------------------------
// The writer.

/// Why a generated PVS could not be written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PvsWriteError {
    NoZoneSet(usize),
    MissingBlock(&'static str),
}

/// Write `generated` into the scenario root as zone set `zone_set`'s PVS:
/// into the element its `pvs index` names, or a new element (the index then
/// set to it). Rows, checksums, version, flags and the sky and audio blocks
/// the game has are replaced; `portal=>device mapping` (and Reach's and Halo
/// 4's `bsp cluster mapings`) are kept. Blocks a game lacks are skipped.
/// Returns the `zone set pvs` element written.
pub fn zone_set_pvs_write(root: &mut TagStructMut<'_>, zone_set: usize, generated: &StoredZoneSetPvs) -> Result<usize, PvsWriteError> {
    let index = {
        let r = root.as_ref();
        let zs = r.field("zone sets").and_then(|f| f.as_block()).ok_or(PvsWriteError::MissingBlock("zone sets"))?;
        let e = zs.element(zone_set).ok_or(PvsWriteError::NoZoneSet(zone_set))?;
        e.read_block_index("pvs index")
    };
    let index = {
        let mut f = root.field_mut("zone set pvs").ok_or(PvsWriteError::MissingBlock("zone set pvs"))?;
        let mut block = f.as_block_mut().ok_or(PvsWriteError::MissingBlock("zone set pvs"))?;
        match usize::try_from(index).ok().filter(|&i| i < block.len()) {
            Some(i) => i,
            None => block.add_element(),
        }
    };
    {
        let mut f = root.field_mut("zone sets").ok_or(PvsWriteError::MissingBlock("zone sets"))?;
        let mut block = f.as_block_mut().ok_or(PvsWriteError::MissingBlock("zone sets"))?;
        let mut e = block.element_mut(zone_set).ok_or(PvsWriteError::NoZoneSet(zone_set))?;
        set_int(&mut e, "pvs index", index as i64);
    }
    let mut f = root.field_mut("zone set pvs").ok_or(PvsWriteError::MissingBlock("zone set pvs"))?;
    let mut block = f.as_block_mut().ok_or(PvsWriteError::MissingBlock("zone set pvs"))?;
    let mut e = block.element_mut(index).ok_or(PvsWriteError::MissingBlock("zone set pvs"))?;
    set_int(&mut e, "structure bsp mask", generated.mask.0 as i64);
    set_int(&mut e, "version", generated.version as i64);
    if let Some(mut flags) = e.field_mut("flags")
        && let Some(mut bit) = flags.flag_mut("empty debug pvs")
    {
        let _ = bit.set(generated.empty_debug);
    }
    write_ints(&mut e, "bsp checksums", "bsp checksum", generated.checksums.iter().map(|&c| c as i64));
    if let Some(mut f) = e.field_mut("structure bsp pvs")
        && let Some(mut bsps) = f.as_block_mut()
    {
        bsps.resize(generated.bsps.len());
        for (slot, b) in generated.bsps.iter().enumerate() {
            let Some(mut be) = bsps.element_mut(slot) else { continue };
            write_rows(&mut be, "cluster pvs", &b.cluster_pvs);
            write_rows(&mut be, "cluster pvs doors closed", &b.cluster_pvs_doors_closed);
            write_skies(&mut be, "attached sky indices", &b.attached_sky);
            write_skies(&mut be, "visible sky indices", &b.visible_sky);
            // Tool leaves the overflow vector empty (sized, then emptied).
            write_ints(&mut be, "mutiple skies visible bitvector", "bitvector", std::iter::empty());
            if be.as_ref().field("cluster audio bitvector").is_some() {
                write_ints(&mut be, "cluster audio bitvector", "bitvector", b.audio_bits.iter().map(|&w| w as i32 as i64));
                write_neighbors(&mut be, &b.audio_neighbors);
            }
        }
    }
    Ok(index)
}

/// Set an integer-shaped field (any width, block index or enum) by name.
fn set_int(e: &mut TagStructMut<'_>, name: &str, value: i64) {
    let Some(mut field) = e.field_mut(name) else { return };
    let replacement = match field.as_ref().value() {
        Some(TagFieldData::CharInteger(_)) => TagFieldData::CharInteger(value as i8),
        Some(TagFieldData::ByteInteger(_)) => TagFieldData::ByteInteger(value as u8),
        Some(TagFieldData::ShortInteger(_)) => TagFieldData::ShortInteger(value as i16),
        Some(TagFieldData::WordInteger(_)) => TagFieldData::WordInteger(value as u16),
        Some(TagFieldData::LongInteger(_)) => TagFieldData::LongInteger(value as i32),
        Some(TagFieldData::DwordInteger(_)) => TagFieldData::DwordInteger(value as u32),
        Some(TagFieldData::CharBlockIndex(_)) => TagFieldData::CharBlockIndex(value as i8),
        Some(TagFieldData::ShortBlockIndex(_)) => TagFieldData::ShortBlockIndex(value as i16),
        Some(TagFieldData::LongBlockIndex(_)) => TagFieldData::LongBlockIndex(value as i32),
        Some(TagFieldData::CustomCharBlockIndex(_)) => TagFieldData::CustomCharBlockIndex(value as i8),
        Some(TagFieldData::CustomShortBlockIndex(_)) => TagFieldData::CustomShortBlockIndex(value as i16),
        Some(TagFieldData::CustomLongBlockIndex(_)) => TagFieldData::CustomLongBlockIndex(value as i32),
        Some(TagFieldData::LongBlockFlags(_)) => TagFieldData::LongBlockFlags(value as u32),
        _ => return,
    };
    let _ = field.set(replacement);
}

/// Replace block `block` with one element per value, each setting `field`.
fn write_ints(e: &mut TagStructMut<'_>, block: &str, field: &str, values: impl Iterator<Item = i64>) {
    let values: Vec<i64> = values.collect();
    let Some(mut f) = e.field_mut(block) else { return };
    let Some(mut b) = f.as_block_mut() else { return };
    b.resize(values.len());
    for (i, &v) in values.iter().enumerate() {
        if let Some(mut el) = b.element_mut(i) {
            set_int(&mut el, field, v);
        }
    }
}

/// `cluster pvs[]` → `cluster pvs bit vectors[]` → `bits[]` → `dword`.
fn write_rows(e: &mut TagStructMut<'_>, block: &str, rows: &[Vec<Vec<u32>>]) {
    let Some(mut f) = e.field_mut(block) else { return };
    let Some(mut clusters) = f.as_block_mut() else { return };
    clusters.resize(rows.len());
    for (c, per_bsp) in rows.iter().enumerate() {
        let Some(mut ce) = clusters.element_mut(c) else { continue };
        let Some(mut f) = ce.field_mut("cluster pvs bit vectors") else { continue };
        let Some(mut bsps) = f.as_block_mut() else { continue };
        bsps.resize(per_bsp.len());
        for (s, words) in per_bsp.iter().enumerate() {
            if let Some(mut be) = bsps.element_mut(s) {
                write_ints(&mut be, "bits", "dword", words.iter().map(|&w| w as i32 as i64));
            }
        }
    }
}

fn write_skies(e: &mut TagStructMut<'_>, block: &str, skies: &[Option<i16>]) {
    write_ints(e, block, "sky index", skies.iter().map(|s| s.map_or(-1, i64::from)));
}

fn write_neighbors(e: &mut TagStructMut<'_>, neighbors: &[Vec<u8>]) {
    let Some(mut f) = e.field_mut("cluster audio cluster neighbors") else { return };
    let Some(mut b) = f.as_block_mut() else { return };
    b.resize(neighbors.len());
    for (c, list) in neighbors.iter().enumerate() {
        let Some(mut el) = b.element_mut(c) else { continue };
        write_ints(&mut el, "clusters", "cluster indices", list.iter().map(|&n| n as i8 as i64));
    }
}

/// The BSP mask of a generated PVS's slots, for callers that index by slot.
pub fn generated_bsps(pvs: &StoredZoneSetPvs) -> Vec<BspIndex> {
    let mask: BspMask = pvs.mask;
    mask.iter().collect()
}


/// The zone sets of a scenario `document`.
pub fn zone_set_count(document: &TagFile) -> usize {
    document.root().field("zone sets").and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

/// Zone set `zone_set`'s `pvs index` (negative: none).
pub fn zone_set_pvs_index(root: TagStruct<'_>, zone_set: usize) -> Option<i16> {
    root.field("zone sets")?.as_block()?.element(zone_set).map(|e| e.read_block_index("pvs index"))
}

/// The BSPs zone set `zone_set` loads.
fn zone_set_mask(root: TagStruct<'_>, zone_set: usize) -> Option<BspMask> {
    let e = root.field("zone sets")?.as_block()?.element(zone_set)?;
    Some(BspMask(e.read_int_any("bsp zone flags")? as u32))
}

/// What [`zone_sets_pvs_generate`] made: a copy of the scenario with each
/// chosen zone set's PVS written into it, which `zone set pvs` elements it
/// wrote (sorted; those at or past `original_len` are new), and per zone set
/// what the log says (Sapien's "recomputing zone set (%d) pvs").
pub struct ZoneSetsPvsWritten {
    pub copy: TagFile,
    pub written: Vec<usize>,
    pub original_len: usize,
    pub notes: Vec<String>,
}

/// Each of `zone_sets`' PVS generated from scenario `document` and its BSPs
/// read through `provider` ([`zone_set_pvs_generate`] over the portal graph),
/// written into a copy by [`zone_set_pvs_write`]. Refused (nothing
/// generated) for a zone set past the block, one with no BSPs or whose BSPs
/// would not read, and a game without a zone-set PVS (Halo CE and Halo 2).
pub fn zone_sets_pvs_generate(document: &TagFile, game: GameId, provider: &BackendTags, zone_sets: &[usize]) -> Result<ZoneSetsPvsWritten, String> {
    let root = document.root();
    let count = zone_set_count(document);
    let bsp_paths: Vec<Option<(String, String)>> = root
        .field("structure bsps")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| e.read_tag_ref_path("structure bsp").filter(|p| !p.is_empty()).map(|p| ("scenario_structure_bsp".to_owned(), p)))
                .collect()
        })
        .unwrap_or_default();
    let sky_count = root.field("skies").and_then(|f| f.as_block()).map_or(0, |b| b.len());
    let default_skies: Vec<(BspIndex, Option<i16>)> = root
        .field("structure bsps")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().enumerate().map(|(i, e)| (i as BspIndex, e.field("default sky").map(|_| e.read_block_index("default sky")).filter(|&s| s >= 0))).collect())
        .unwrap_or_default();
    let cutscene_flags: Vec<CutsceneFlagInput> = root
        .field("cutscene flags")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| CutsceneFlagInput { name: e.read_string_id("name").or_else(|| e.read_string("name")).unwrap_or_default(), position: e.read_point3d("position") })
                .collect()
        })
        .unwrap_or_default();
    let original_len = root.field("zone set pvs").and_then(|f| f.as_block()).map_or(0, |b| b.len());
    let mut copy = document.clone();
    let mut written: Vec<usize> = Vec::new();
    let mut notes = Vec::new();
    for &zone_set in zone_sets {
        if zone_set >= count {
            return Err(format!("zone set {zone_set} is past the scenario's {count}"));
        }
        let mask = zone_set_mask(document.root(), zone_set).ok_or_else(|| format!("zone set {zone_set} names no BSPs"))?;
        let mut bsps: Vec<(BspIndex, TagFile)> = Vec::new();
        let mut collision = LevelCollision::default();
        for (i, path) in bsp_paths.iter().enumerate() {
            let i = i as BspIndex;
            if !mask.contains(i) {
                continue;
            }
            let Some((group, path)) = path else { continue };
            let tag = provider.read_tag(group, path).map_err(|e| format!("zone set {zone_set}: BSP {i} {path}: {e}"))?;
            let bsp = BspCollision::from_structure_bsp(i, tag.root(), game).map_err(|e| format!("zone set {zone_set}: BSP {i} {path}: {e:?}"))?;
            collision.insert(bsp);
            bsps.push((i, tag));
        }
        if bsps.is_empty() {
            return Err(format!("zone set {zone_set} loads no BSP"));
        }
        let planes = |i: BspIndex| collision.bsp(i).map_or(&[][..], |b| b.structure.planes.as_slice());
        let graph_inputs: Vec<(BspIndex, TagStruct<'_>, &[RealPlane3d])> = bsps.iter().map(|(i, t)| (*i, t.root(), planes(*i))).collect();
        let graph = portal_graph_build_with(game, &graph_inputs, None, None);
        let inputs = PvsGenerateInputs {
            game: Some(game),
            plane_indices: bsps.iter().map(|(i, t)| (*i, portal_plane_indices(game, t.root()))).collect(),
            sky_count,
            default_skies: default_skies.clone(),
            cutscene_flags: cutscene_flags.clone(),
            context: PvsBuildContext::Game,
        };
        let generated = zone_set_pvs_generate(&graph, &inputs, Some(&collision)).ok_or_else(|| format!("{game:?} has no zone-set PVS"))?;
        let clusters: usize = generated.pvs.bsps.iter().map(|b| b.cluster_pvs.len()).sum();
        let index = zone_set_pvs_write(&mut copy.root_mut(), zone_set, &generated.pvs).map_err(|e| format!("zone set {zone_set}: {e:?}"))?;
        notes.push(format!("recomputing zone set ({zone_set}) pvs: {clusters} clusters over {} BSPs, written to zone set pvs[{index}]", bsps.len()));
        if !written.contains(&index) {
            written.push(index);
        }
    }
    written.sort_unstable();
    Ok(ZoneSetsPvsWritten { copy, written, original_len, notes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visibility::visibility_collection::{BspPortals, ClusterPortals, PortalFlags};
    use blam_tags::math::RealPoint3d;

    /// A unit-square portal in the plane `x = x`, spanning `y0..y0 + 1`,
    /// facing +x (from `back` into `front`).
    fn portal(x: f32, y0: f32, back: u16, front: u16) -> Portal {
        let p = |y: f32, z: f32| RealPoint3d { x, y, z };
        Portal {
            back,
            front,
            plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x },
            vertices: vec![p(y0, 0.0), p(y0 + 1.0, 0.0), p(y0 + 1.0, 1.0), p(y0, 1.0)],
            flags: PortalFlags::default(),
            centroid: p(y0 + 0.5, 0.5),
            radius: 0.8,
        }
    }

    /// Clusters 0-1-2-3 along x; the last portal (2|3) at `last_y`.
    fn corridor(last_y: f32) -> PortalGraph {
        let portals = vec![portal(1.0, 0.0, 0, 1), portal(2.0, 0.0, 1, 2), portal(3.0, last_y, 2, 3)];
        let cluster = |p: Vec<u16>, sky: Option<i16>| ClusterPortals { portals: p, bsp_sky: sky, attached_sky: sky, visible_sky: sky, ..ClusterPortals::default() };
        PortalGraph {
            family: Some(GameFamily::Halo3),
            bsps: vec![BspPortals {
                index: 0,
                portals,
                clusters: vec![cluster(vec![0], None), cluster(vec![0, 1], None), cluster(vec![1, 2], None), cluster(vec![2], Some(0))],
                import_checksum: Some(1234),
                ..BspPortals::default()
            }],
            ..PortalGraph::default()
        }
    }

    fn inputs() -> PvsGenerateInputs {
        PvsGenerateInputs {
            game: Some(GameId::Halo3),
            plane_indices: vec![(0, vec![0, 1, 2])],
            sky_count: 1,
            context: PvsBuildContext::Game,
            ..PvsGenerateInputs::default()
        }
    }

    fn row(g: &GeneratedZoneSetPvs, c: usize) -> Vec<usize> {
        (0..4).filter(|&d| g.pvs.bsps[0].cluster_pvs[c][0][0] & (1 << d) != 0).collect()
    }

    /// Through three aligned windows every cluster sees every other; move
    /// the last window aside and cluster 0 loses cluster 3 (its line of
    /// sight through the first two windows cannot reach it) while cluster 1
    /// still sees it, and the rows stay symmetric.
    #[test]
    fn the_flow_sees_through_aligned_windows_and_not_round_a_corner() {
        let g = zone_set_pvs_generate(&corridor(0.0), &inputs(), None).unwrap();
        for c in 0..4 {
            assert_eq!(row(&g, c), vec![0, 1, 2, 3], "aligned: cluster {c}");
        }
        assert_eq!(g.pvs.version, 8);
        assert_eq!(g.pvs.checksums, vec![1234]);
        let g = zone_set_pvs_generate(&corridor(5.0), &inputs(), None).unwrap();
        assert_eq!(row(&g, 0), vec![0, 1, 2]);
        assert_eq!(row(&g, 1), vec![0, 1, 2, 3]);
        assert_eq!(row(&g, 3), vec![1, 2, 3]);
        assert_eq!(g.pvs.bsps[0].cluster_pvs_doors_closed, g.pvs.bsps[0].cluster_pvs, "no door: closed rows are the open ones");
        // The sky lives in cluster 3: attached there only; visible from the
        // clusters whose rows reach it.
        assert_eq!(g.pvs.bsps[0].attached_sky, vec![None, None, None, Some(0)]);
        assert_eq!(g.pvs.bsps[0].visible_sky, vec![None, Some(0), Some(0), Some(0)]);
    }

    /// A door portal: open, the far side is seen; closed, it is not, and the
    /// clusters that met it are listed. A `no way` portal blocks both.
    #[test]
    fn doors_close_only_the_closed_rows_and_no_way_blocks_both() {
        let mut graph = corridor(0.0);
        graph.bsps[0].portals[1].flags.door = true;
        let g = zone_set_pvs_generate(&graph, &inputs(), None).unwrap();
        assert_eq!(row(&g, 0), vec![0, 1, 2, 3]);
        let closed: Vec<usize> = (0..4).filter(|&d| g.pvs.bsps[0].cluster_pvs_doors_closed[0][0][0] & (1 << d) != 0).collect();
        assert_eq!(closed, vec![0, 1]);
        assert!(!g.door_clusters.is_empty());
        graph.bsps[0].portals[1].flags = PortalFlags { no_way: true, ..PortalFlags::default() };
        let g = zone_set_pvs_generate(&graph, &inputs(), None).unwrap();
        assert_eq!(row(&g, 0), vec![0, 1]);
    }

    /// The clip keeps the positive side; a plane missing the polygon keeps
    /// all of it or none of it.
    #[test]
    fn the_polygon_clip_keeps_the_positive_side() {
        let square = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let Clip::Points(half) = clip_polygon(&square, [1.0, 0.0, 0.0, 0.5]) else { panic!("overflow") };
        assert_eq!(half.len(), 4);
        assert!(half.iter().all(|p| p[0] >= 0.5));
        let Clip::Points(all) = clip_polygon(&square, [1.0, 0.0, 0.0, -1.0]) else { panic!("overflow") };
        assert_eq!(all, square);
        let Clip::Points(none) = clip_polygon(&square, [1.0, 0.0, 0.0, 2.0]) else { panic!("overflow") };
        assert!(none.is_empty());
    }
}
