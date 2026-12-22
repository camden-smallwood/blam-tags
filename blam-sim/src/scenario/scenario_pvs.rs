//! A zone set's PVS: read from the scenario, tested against its BSPs, and
//! made again where it is stale or missing (Ares `scenario/scenario_pvs.cpp`).
//!
//! From Halo 3 on the scenario stores, per set of BSPs, a PVS (`zone set
//! pvs[]`): bit rows, the attached and visible sky per cluster, the audio
//! clusters (Halo 3, ODST) and the door portals (`portal=>device mapping`).
//! The camera floods portals and does not draw from the rows; weather, lens
//! flares and sound ask them.
//!
//! When a zone set becomes active, Halo 3's Sapien (`0x1403E0550`) looks for
//! the stored PVS with the zone set's BSP mask and makes one if there is none;
//! `0x1406175C0` makes it again when its version is old or a BSP was
//! reimported since. Then both sky lists are written (`0x140614CF0`): the
//! attached sky is the cluster's own `scenario sky index`, where NONE stays
//! NONE and only an index past the scenario's skies becomes the BSP's `default
//! sky`; the visible sky is the one that weighs most among those the cluster
//! sees. A set that is current holds the same lists already, so
//! `scenario_zone_set_pvs_repair` gives it as it is stored.

use std::sync::Arc;

use blam_tags::game::{GameFamily, GameId};
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::scenario::scenario_definitions::{
    ScenarioZoneSetClusterPvs, ScenarioZoneSetClusterSkyIndicesBlock, ScenarioZoneSetPvs, ScenarioZoneSetPvsFlags,
};

use crate::game::game_rules::GameRules;
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario::{CutsceneFlag, ScenarioModel, ZoneSet};
use crate::scenario::scenario_constants::{BspIndex, BspMask, ZoneSetIndex};
use crate::scenario::scenario_pvs_generate::{PvsBuildContext, PvsGenerateInputs, zone_set_pvs_generate};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::decode_block;
use crate::visibility::structure_visibility::{StructureVisibility, portal_graph};
use crate::visibility::visibility_collection::{AudioClusters, BspAudioClusters, PortalGraph};
use crate::visibility::visibility_portal_activation::DoorPortals;

/// One BSP's attached and visible sky per cluster.
pub type BspSkies = (BspIndex, Vec<Option<i16>>, Vec<Option<i16>>);

/// One zone set's PVS (`s_scenario_zone_set_pvs`), stored or generated.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ZoneSetPvs {
    /// `structure bsp mask`.
    pub mask: BspMask,
    pub version: i16,
    /// `empty debug pvs`: built with PVS building off (every bit set).
    pub empty_debug: bool,
    /// `bsp checksums[]`, one per BSP of the mask in index order.
    pub checksums: Vec<i32>,
    /// Halo 3 to Reach; a BSP without sky lists is not in here.
    pub skies: Vec<BspSkies>,
    /// Halo 3 and ODST; a BSP without audio arrays is not in here.
    pub audio: AudioClusters,
    /// `portal=>device mapping[]`, indexed by the BSP's scenario index.
    pub device_maps: Vec<StoredPortalDeviceMap>,
    rows: PvsRows,
}

/// One BSP's door portals: device associations and the game-portal map.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredPortalDeviceMap {
    /// (device unique id, first game portal, game portal count).
    pub associations: Vec<(i32, i16, i16)>,
    /// `game portal to portal map[]`.
    pub game_portals: Vec<i16>,
    /// `occluding portal to portal map[]`: Reach numbers these portals on from
    /// the end of [`Self::game_portals`] (`0x140459D30`).
    pub occluding_portals: Vec<i16>,
}

/// Rows as the tag nests them: `[bsp of the set][cluster][bsp of the set]` →
/// bit words.
pub(crate) type NestedRows = Vec<Vec<Vec<Vec<u32>>>>;

/// Every cluster's row in one block of words. A row holds one bit for each
/// cluster of the set, BSPs in index order, each BSP starting at a word.
#[derive(Debug, Clone, Default, PartialEq)]
struct PvsRows {
    bsps: Vec<RowBsp>,
    /// Words in one row.
    stride: usize,
    open: Vec<u32>,
    /// Empty where no rows with the doors closed are stored: the open rows
    /// answer.
    closed: Vec<u32>,
}

/// Where a BSP of the set stands in the rows.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RowBsp {
    bsp: BspIndex,
    clusters: usize,
    /// The row of the BSP's first cluster.
    first_row: usize,
    /// The word within each row where the BSP's clusters begin.
    first_word: usize,
}

impl RowBsp {
    /// Bit words over the BSP's clusters.
    fn words(&self) -> usize {
        self.clusters.div_ceil(32)
    }
}

impl PvsRows {
    /// Empty rows over `bsps` and their cluster counts.
    fn sized(bsps: impl Iterator<Item = (BspIndex, usize)>) -> PvsRows {
        let mut rows = PvsRows::default();
        let mut first_row = 0;
        for (bsp, clusters) in bsps {
            let placed = RowBsp { bsp, clusters, first_row, first_word: rows.stride };
            first_row += clusters;
            rows.stride += placed.words();
            rows.bsps.push(placed);
        }
        rows
    }

    /// No rows at all when `open` is not whole (a BSP, a cluster or words of a
    /// row are missing): such a set cannot answer.
    fn new(bsps: &[BspIndex], open: &NestedRows, closed: &NestedRows) -> PvsRows {
        if open.len() != bsps.len() {
            return PvsRows::default();
        }
        let mut rows = PvsRows::sized(bsps.iter().copied().zip(open.iter().map(Vec::len)));
        let Some(flat) = rows.flatten(open) else { return PvsRows::default() };
        rows.open = flat;
        rows.closed = rows.flatten(closed).unwrap_or_default();
        rows
    }

    fn flatten(&self, nested: &NestedRows) -> Option<Vec<u32>> {
        if nested.len() != self.bsps.len() {
            return None;
        }
        let clusters: usize = self.bsps.iter().map(|b| b.clusters).sum();
        let mut out = Vec::with_capacity(clusters * self.stride);
        for (from, rows) in self.bsps.iter().zip(nested) {
            if rows.len() != from.clusters {
                return None;
            }
            for row in rows {
                for (slot, to) in self.bsps.iter().enumerate() {
                    out.extend_from_slice(row.get(slot)?.get(..to.words())?);
                }
            }
        }
        Some(out)
    }

    fn bsp(&self, bsp: BspIndex) -> Option<&RowBsp> {
        self.bsps.iter().find(|b| b.bsp == bsp)
    }

    /// The word and the bit that say whether `from` sees `to`; `None` for a
    /// cluster the rows do not cover.
    fn place(&self, from: ClusterReference, to: ClusterReference) -> Option<(usize, u32)> {
        let covered = |c: ClusterReference| self.bsp(c.bsp).filter(|b| usize::from(c.cluster) < b.clusters);
        let (row, column) = (covered(from)?, covered(to)?);
        let word = (row.first_row + usize::from(from.cluster)) * self.stride + column.first_word + usize::from(to.cluster) / 32;
        Some((word, 1 << (to.cluster % 32)))
    }

    fn words(&self, doors_closed: bool) -> &[u32] {
        if doors_closed && !self.closed.is_empty() { &self.closed } else { &self.open }
    }
}

impl ZoneSetPvs {
    /// Every element of a scenario's `zone set pvs` block, in order: a zone
    /// set's `pvs index` counts in it.
    pub fn read(scenario_root: &TagStruct<'_>, game: GameId) -> Vec<Arc<ZoneSetPvs>> {
        let (stored, _) = decode_block::<ScenarioZoneSetPvs>(*scenario_root, "zone set pvs", game);
        let occluding = occluding_portal_maps(scenario_root);
        stored
            .iter()
            .enumerate()
            .map(|(element, z)| {
                let mask = BspMask(z.structure_bsp_mask as u32);
                let bsps: Vec<BspIndex> = mask.iter().collect();
                let words = |rows: &[ScenarioZoneSetClusterPvs]| -> Vec<Vec<Vec<u32>>> {
                    rows.iter().map(|c| c.pvs.iter().map(|b| b.bit_vector.iter().map(|w| w.dword as u32).collect()).collect()).collect()
                };
                let sky = |s: &Option<Vec<ScenarioZoneSetClusterSkyIndicesBlock>>| -> Vec<Option<i16>> {
                    s.as_ref().map(|v| v.iter().map(|e| e.sky_index.index.map(|i| i as i16)).collect()).unwrap_or_default()
                };
                let open: NestedRows = z.structure_bsp_pvs.iter().map(|b| words(&b.cluster_pvs)).collect();
                let closed: NestedRows = z.structure_bsp_pvs.iter().map(|b| words(&b.cluster_pvs_doors_closed)).collect();
                let mut skies = Vec::new();
                let mut audio = AudioClusters::default();
                for (&bsp, b) in bsps.iter().zip(&z.structure_bsp_pvs) {
                    let (attached, visible) = (sky(&b.cluster_attached_sky_indices), sky(&b.cluster_visible_sky_indices));
                    if !attached.is_empty() || !visible.is_empty() {
                        skies.push((bsp, attached, visible));
                    }
                    let bits: Vec<u32> = b.cluster_audio_bit_vector.iter().flatten().map(|w| w.bitvector as u32).collect();
                    let neighbors: Vec<Vec<u8>> = b.cluster_audio_cluster_neighbors.iter().flatten().map(|n| n.clusters.0.clone()).collect();
                    if !bits.is_empty() || !neighbors.is_empty() {
                        audio.bsps.push(BspAudioClusters { bsp, bits, neighbors });
                    }
                }
                Arc::new(ZoneSetPvs {
                    mask,
                    version: z.version,
                    empty_debug: z.flags.contains(ScenarioZoneSetPvsFlags::EmptyDebugPvs),
                    checksums: z.structure_bsp_import_info_checksum_block.iter().map(|c| c.bsp_checksum).collect(),
                    skies,
                    audio,
                    device_maps: z
                        .structure_portal_device_mapping_block
                        .iter()
                        .enumerate()
                        .map(|(bsp, m)| StoredPortalDeviceMap {
                            associations: m
                                .device_to_portal_map
                                .iter()
                                .map(|a| (a.device_id.unique_id, a.first_game_portal_index, a.game_portal_index_count))
                                .collect(),
                            game_portals: m.game_portal_to_portal_map.iter().map(|g| g.portal_index).collect(),
                            occluding_portals: occluding.get(element).and_then(|maps| maps.get(bsp)).cloned().unwrap_or_default(),
                        })
                        .collect(),
                    rows: PvsRows::new(&bsps, &open, &closed),
                })
            })
            .collect()
    }

    /// Whether `to` is in `from`'s row, with every door open or closed.
    /// `None` where the set does not cover one of them.
    pub fn test(&self, from: ClusterReference, to: ClusterReference, doors_closed: bool) -> Option<bool> {
        let (word, bit) = self.rows.place(from, to)?;
        self.rows.words(doors_closed).get(word).map(|w| w & bit != 0)
    }

    /// Every cluster of `from`'s row (doors open), BSPs in index order. `None`
    /// where the set does not cover `from`.
    pub fn row(&self, from: ClusterReference) -> Option<Vec<ClusterReference>> {
        self.rows.bsp(from.bsp).filter(|b| usize::from(from.cluster) < b.clusters)?;
        let mut out = Vec::new();
        for b in &self.rows.bsps {
            for cluster in 0..b.clusters as u16 {
                let to = ClusterReference { bsp: b.bsp, cluster };
                if self.test(from, to, false)? {
                    out.push(to);
                }
            }
        }
        Some(out)
    }

    /// The clusters of `bsp` the rows cover.
    pub fn cluster_count(&self, bsp: BspIndex) -> usize {
        self.rows.bsp(bsp).map_or(0, |b| b.clusters)
    }

    /// A set of `mask`'s BSPs with these rows, and no skies, audio clusters or
    /// doors yet.
    pub(crate) fn of_rows(mask: BspMask, version: i16, checksums: Vec<i32>, open: &NestedRows, closed: &NestedRows) -> ZoneSetPvs {
        let bsps: Vec<BspIndex> = mask.iter().collect();
        ZoneSetPvs { mask, version, checksums, rows: PvsRows::new(&bsps, open, closed), ..ZoneSetPvs::default() }
    }

    /// The words of `from`'s row over the clusters of `to`, as the tag stores
    /// them; none where the set does not cover them.
    pub(crate) fn row_words(&self, from: ClusterReference, to: BspIndex, doors_closed: bool) -> &[u32] {
        let Some(column) = self.rows.bsp(to) else { return &[] };
        let Some((first, _)) = self.rows.place(from, ClusterReference { bsp: to, cluster: 0 }) else { return &[] };
        self.rows.words(doors_closed).get(first..first + column.words()).unwrap_or(&[])
    }

    /// The door portals of every association (`portal=>device mapping`).
    pub fn door_portals(&self) -> Vec<DoorPortals> {
        let mut out = Vec::new();
        // Indexed by the BSP's scenario index, not its place in the mask
        // (`portal_activation_door_portal_search_for_doors`, Ares).
        for bsp in self.mask.iter() {
            let Some(map) = self.device_maps.get(bsp as usize) else { continue };
            for &(id, first, count) in &map.associations {
                let portals = (first.max(0)..first.max(0).saturating_add(count.max(0)))
                    .filter_map(|i| map.game_portals.get(i as usize).copied())
                    .filter_map(|p| u16::try_from(p).ok())
                    .collect();
                out.push(DoorPortals { bsp, portals, device_id: Some(id as u32) });
            }
        }
        out
    }

    /// A set over `bsps` and their cluster counts in which no cluster sees
    /// another, for tests that fill it with [`Self::set_visible`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn of_clusters(bsps: &[(BspIndex, usize)]) -> ZoneSetPvs {
        let mut bsps = bsps.to_vec();
        bsps.sort_by_key(|(bsp, _)| *bsp);
        let mut rows = PvsRows::sized(bsps.iter().copied());
        let words = rows.stride * bsps.iter().map(|(_, clusters)| clusters).sum::<usize>();
        rows.open = vec![0; words];
        rows.closed = vec![0; words];
        ZoneSetPvs { mask: bsps.iter().fold(BspMask::EMPTY, |mask, (bsp, _)| mask.with(*bsp)), rows, ..ZoneSetPvs::default() }
    }

    /// Whether `from` sees `to`, with the doors open and closed alike.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_visible(&mut self, from: ClusterReference, to: ClusterReference, visible: bool) {
        let Some((word, bit)) = self.rows.place(from, to) else { return };
        for words in [&mut self.rows.open, &mut self.rows.closed] {
            if let Some(w) = words.get_mut(word) {
                *w = if visible { *w | bit } else { *w & !bit };
            }
        }
    }
}

/// Reach's `occluding portal to portal map`, per PVS and per BSP; empty in a
/// game without the block.
fn occluding_portal_maps(scenario_root: &TagStruct<'_>) -> Vec<Vec<Vec<i16>>> {
    let Some(sets) = scenario_root.field("zone set pvs").and_then(|f| f.as_block()) else { return Vec::new() };
    sets.iter()
        .map(|set| {
            let Some(maps) = set.field("portal=>device mapping").and_then(|f| f.as_block()) else { return Vec::new() };
            maps.iter()
                .map(|map| {
                    let Some(portals) = map.field("occluding portal to portal map").and_then(|f| f.as_block()) else { return Vec::new() };
                    portals.iter().map(|p| p.read_int_any("portal index").map_or(-1, |v| v as i16)).collect()
                })
                .collect()
        })
        .collect()
}

/// Why a stored PVS was judged stale, or that it was not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PvsValidity {
    Valid,
    /// Older than the game's PVS version.
    Version(i16),
    /// Its checksum count differs from its BSP count.
    ChecksumCount,
    /// A BSP's import checksum differs from the stored one.
    Checksum(BspIndex),
    /// Built with PVS building off (Halo 4 rebuilds it; others keep it).
    EmptyDebug,
    /// Halo 4's tag builds rebuild every zone set's PVS at activation,
    /// whatever it holds.
    AlwaysRebuilt,
}

/// The staleness rule of `game`:
/// - Halo 3: version below 8, a checksum count other than the mask's BSP
///   count, or a checksum other than that BSP's `import info checksum`
///   (tool `0x140991EF0`, called from zone-set activation `0x140891D70`);
/// - ODST: the same with version 9 (`scenario_zone_set_pvs_validate_or_recompute_mcc`,
///   MCC `0x1404F8CC0`);
/// - Reach: a version other than 11 (360 `0x83301A60`);
/// - Halo 4: always rebuilt in a tag build (`ScenarioZoneSetBuildPvsAndFog`,
///   MCC `0x14009EAA0`); the validity it would have is reported first;
/// - a game without a version of its own keeps what is stored.
pub fn zone_set_pvs_validity(game: GameId, pvs: &ZoneSetPvs, import_checksums: &[(BspIndex, Option<i32>)]) -> PvsValidity {
    let rules = GameRules::of(Some(game)).visibility;
    let Some(version) = rules.pvs_version else { return PvsValidity::Valid };
    let version_ok = match rules.family {
        GameFamily::Halo1 | GameFamily::Halo2 | GameFamily::Halo3 => pvs.version >= version,
        GameFamily::Reach | GameFamily::Halo4 => pvs.version == version,
    };
    if !version_ok {
        return PvsValidity::Version(pvs.version);
    }
    let bsps: Vec<BspIndex> = pvs.mask.iter().collect();
    if pvs.checksums.len() != bsps.len() {
        return PvsValidity::ChecksumCount;
    }
    for (&bsp, &stored) in bsps.iter().zip(&pvs.checksums) {
        let import = import_checksums.iter().find(|(b, _)| *b == bsp).and_then(|(_, c)| *c);
        if import != Some(stored) {
            return PvsValidity::Checksum(bsp);
        }
    }
    if rules.family == GameFamily::Halo4 {
        return if pvs.empty_debug { PvsValidity::EmptyDebug } else { PvsValidity::AlwaysRebuilt };
    }
    PvsValidity::Valid
}

/// Zone set `zone_set`'s PVS as the game has it once the set is active:
/// [`portal_graph`] takes it. `bsps`: the zone set's BSPs; `loc` places the
/// `audio_cluster…` cutscene flags. A stale or missing one is generated, which
/// takes a while on a large level: call it on a worker. `None` for a game that
/// keeps its PVS in the BSPs, and for a zone set the scenario does not have.
pub(crate) fn scenario_zone_set_pvs_repair(
    scenario: &ScenarioModel,
    zone_set: ZoneSetIndex,
    bsps: &[(BspIndex, &StructureVisibility)],
    seams: Option<&TagFile>,
    loc: &dyn LeafLocator,
) -> Option<Arc<ZoneSetPvs>> {
    let zone = scenario.zone_sets.get(usize::from(zone_set))?;
    let stored = stored_for_zone(zone, &scenario.zone_set_pvs);
    let inputs = PvsGenerateInputs {
        game: Some(scenario.game),
        plane_indices: Vec::new(),
        sky_count: scenario.skies.len(),
        default_skies: scenario
            .bsps
            .iter()
            .enumerate()
            .map(|(i, b)| (i as BspIndex, b.default_sky.and_then(|s| i16::try_from(s).ok())))
            .collect(),
        cutscene_flags: scenario.cutscene_flags.to_vec(),
        context: PvsBuildContext::Game,
    };
    repair(stored, &inputs, bsps, seams, Some(loc))
}

fn stored_for_zone<'a>(zone: &ZoneSet, stored: &'a [Arc<ZoneSetPvs>]) -> Option<&'a Arc<ZoneSetPvs>> {
    // Honor the authored index when it fits. Editor-generated sets may have
    // no index; Sapien finds their table by BSP mask (H3 0x1403E0550).
    zone.pvs_index.and_then(|index| stored.get(usize::from(index))).filter(|pvs| pvs.mask == zone.bsps)
        .or_else(|| stored.iter().find(|pvs| pvs.mask == zone.bsps))
}

/// `stored` itself where it is current, else one generated from `bsps`.
fn repair(
    stored: Option<&Arc<ZoneSetPvs>>,
    inputs: &PvsGenerateInputs,
    bsps: &[(BspIndex, &StructureVisibility)],
    seams: Option<&TagFile>,
    loc: Option<&dyn LeafLocator>,
) -> Option<Arc<ZoneSetPvs>> {
    let game = inputs.game?;
    let rules = GameRules::of(inputs.game).visibility;
    if rules.pvs_version.is_none() {
        return stored.cloned();
    }
    if let Some(stored) = stored {
        let checksums: Vec<(BspIndex, Option<i32>)> = bsps.iter().map(|(bsp, b)| (*bsp, b.portals.import_checksum)).collect();
        match zone_set_pvs_validity(game, stored, &checksums) {
            // From the same BSPs Halo 4 makes the same rows again.
            PvsValidity::Valid | PvsValidity::AlwaysRebuilt => return Some(stored.clone()),
            PvsValidity::Version(_) | PvsValidity::ChecksumCount | PvsValidity::Checksum(_) | PvsValidity::EmptyDebug => {}
        }
    }
    let graph = portal_graph(rules, bsps, None, seams);
    let mut pvs = zone_set_pvs_generate(&graph, inputs, loc)?.pvs;
    if let Some(stored) = stored {
        // The builder has no part in the door map.
        pvs.device_maps.clone_from(&stored.device_maps);
    }
    Some(Arc::new(pvs))
}

/// The audio clusters by tool's rule: clusters holding an `audio_cluster…`
/// cutscene flag, and per cluster its audio neighbors across portals.
///
/// Each flag is tested in each BSP alone, as the game's point query on that
/// BSP does; without `loc`, a flag is in a cluster whose bounds hold it.
pub fn rebuild_audio_clusters(g: &PortalGraph, flags: &[CutsceneFlag], loc: Option<&dyn LeafLocator>) -> AudioClusters {
    let mut audio = AudioClusters::default();
    for b in &g.bsps {
        let count = b.clusters.len();
        let mut bits = vec![0u32; count.div_ceil(32)];
        for f in flags.iter().filter(|f| f.name.starts_with("audio_cluster")) {
            let cluster = match loc {
                Some(loc) => loc.cluster_at(BspMask::single(b.index), f.position).filter(|c| c.bsp == b.index).map(|c| c.cluster),
                None => b
                    .clusters
                    .iter()
                    .position(|c| c.bounds.is_some_and(|[x, y, z]| x.contains(f.position.x) && y.contains(f.position.y) && z.contains(f.position.z)))
                    .map(|c| c as u16),
            };
            if let Some(c) = cluster.filter(|&c| (c as usize) < count) {
                bits[c as usize / 32] |= 1 << (c % 32);
            }
        }
        let is_audio = |c: u16| bits.get(c as usize / 32).is_some_and(|w| w & (1 << (c % 32)) != 0);
        let neighbors = (0..count as u16)
            .map(|c| {
                // One entry per portal into an audio cluster, in portal
                // order: a cluster reached through several portals repeats
                // (as 040_voi's stored arrays do).
                let mut list: Vec<u8> = Vec::new();
                for &p in &b.clusters[c as usize].portals {
                    let portal = &b.portals[p as usize];
                    let other = if portal.back == c { portal.front } else { portal.back };
                    if is_audio(other) {
                        list.push(other as u8);
                    }
                }
                list
            })
            .collect();
        audio.bsps.push(BspAudioClusters { bsp: b.index, bits, neighbors });
    }
    audio
}

/// Whether two audio arrays agree for every cluster of the graph (bits and
/// neighbor lists, in order).
pub fn audio_clusters_agree(g: &PortalGraph, a: &AudioClusters, b: &AudioClusters) -> bool {
    g.bsps.iter().all(|bsp| {
        (0..bsp.clusters.len() as u16).all(|c| {
            let r = ClusterReference { bsp: bsp.index, cluster: c };
            a.is_audio(r) == b.is_audio(r) && a.neighbors(r) == b.neighbors(r)
        })
    })
}

// ---------------------------------------------------------------------------
// The PVS debug's cluster and its set

/// The clusters `from`'s stored PVS row holds (doors open): the engine's
/// bits. `None` when the level stores no PVS for it.
pub fn pvs_set(level: &crate::scenario::scenario_zone_state::Level, from: ClusterReference) -> Option<Vec<ClusterReference>> {
    level.portals.pvs_row(from)
}

/// Where the PVS debug takes its cluster from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PvsSource {
    /// The cluster the camera stands in (the walk's start).
    #[default]
    Camera,
    /// The first cluster in the selection (a structure click selects one).
    Selection,
    /// A cluster the card names.
    Fixed(ClusterReference),
}

impl PvsSource {
    /// The cluster it names now.
    /// `selected` is the host's selection, in order.
    pub fn resolve(self, camera: Option<ClusterReference>, selected: &[crate::scenario::scenario_subjects::SubjectRef]) -> Option<ClusterReference> {
        match self {
            PvsSource::Camera => camera,
            PvsSource::Selection => selected.iter().find_map(|s| match *s {
                crate::scenario::scenario_subjects::SubjectRef::Cluster { bsp, cluster } => Some(ClusterReference { bsp, cluster }),
                _ => None,
            }),
            PvsSource::Fixed(c) => Some(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags};
    use blam_tags::math::{RealPlane3d, RealPoint3d};

    fn at(bsp: BspIndex, cluster: u16) -> ClusterReference {
        ClusterReference { bsp, cluster }
    }

    #[test]
    fn zone_activation_prefers_the_index_with_the_correct_mask() {
        let mask = BspMask::single(3);
        let stored = [
            Arc::new(ZoneSetPvs { mask, ..Default::default() }),
            Arc::new(ZoneSetPvs { mask, ..Default::default() }),
            Arc::new(ZoneSetPvs { mask: BspMask::single(1), ..Default::default() }),
        ];
        let zone = |pvs_index| ZoneSet { bsps: mask, pvs_index, ..Default::default() };
        assert!(Arc::ptr_eq(stored_for_zone(&zone(Some(1)), &stored).expect("indexed PVS"), &stored[1]));
        for index in [None, Some(2), Some(7)] {
            assert!(Arc::ptr_eq(stored_for_zone(&zone(index), &stored).expect("PVS by mask"), &stored[0]));
        }
    }

    /// Rows over two BSPs of 33 and 2 clusters: each BSP's bits start at a
    /// word, and a cluster past its BSP is not covered.
    #[test]
    fn a_row_is_one_block_over_every_bsp_of_the_set() {
        let mut pvs = ZoneSetPvs::of_clusters(&[(4, 2), (1, 33)]);
        assert_eq!(pvs.mask, BspMask::EMPTY.with(1).with(4));
        for to in [at(1, 32), at(4, 1)] {
            pvs.set_visible(at(4, 0), to, true);
        }
        assert_eq!(pvs.test(at(4, 0), at(1, 32), false), Some(true));
        assert_eq!(pvs.test(at(4, 0), at(1, 0), false), Some(false));
        assert_eq!(pvs.test(at(1, 32), at(4, 0), false), Some(false));
        assert_eq!(pvs.row(at(4, 0)), Some(vec![at(1, 32), at(4, 1)]));
        assert_eq!(pvs.row_words(at(4, 0), 1, false), [0, 1]);
        assert_eq!(pvs.test(at(4, 0), at(4, 2), false), None);
        assert_eq!(pvs.test(at(0, 0), at(4, 0), false), None);
        assert_eq!(pvs.row(at(4, 2)), None);
    }

    /// A set without doors-closed rows answers from the open ones; one whose
    /// rows were cut short answers nothing.
    #[test]
    fn missing_rows_answer_as_the_open_ones_or_not_at_all() {
        let set = |open: NestedRows| ZoneSetPvs::of_rows(BspMask::single(0), 8, vec![1], &open, &Vec::new());
        let pvs = set(vec![vec![vec![vec![0b11]], vec![vec![0b10]]]]);
        assert_eq!(pvs.test(at(0, 0), at(0, 1), true), Some(true));
        assert_eq!(pvs.test(at(0, 1), at(0, 0), true), Some(false));
        let pvs = set(vec![vec![vec![vec![0b11]], Vec::new()]]);
        assert_eq!(pvs.test(at(0, 0), at(0, 1), false), None);
        assert_eq!(pvs.cluster_count(0), 0);
    }

    /// Three clusters in a line, sky 0 in the last.
    fn riverworld_like() -> StructureVisibility {
        let portal = |x: f32, back: u16| {
            let p = |y: f32, z: f32| RealPoint3d { x, y, z };
            Portal {
                back,
                front: back + 1,
                plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x },
                vertices: vec![p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
                flags: PortalFlags::default(),
                centroid: p(0.5, 0.5),
                radius: 0.8,
            }
        };
        let cluster = |portals: Vec<u16>, sky: Option<i16>| ClusterPortals { portals, attached_sky: sky, bsp_sky: sky, visible_sky: sky, ..ClusterPortals::default() };
        StructureVisibility {
            portals: BspPortals {
                portals: vec![portal(1.0, 0), portal(2.0, 1)],
                clusters: vec![cluster(vec![0], None), cluster(vec![0, 1], None), cluster(vec![1], Some(0))],
                import_checksum: Some(270_403_843),
                ..BspPortals::default()
            },
            ..StructureVisibility::default()
        }
    }

    /// A stale PVS (riverworld's: its checksum is not the BSP's) is made again
    /// from the BSP: the sky object lives in cluster 2, not in the stale
    /// table's cluster 1, a cluster without a sky stays without one though the
    /// BSP has a `default sky`, and each cluster that sees cluster 2 sees its
    /// sky. A missing PVS gives the same; a current one stays as stored.
    #[test]
    fn a_stale_or_missing_pvs_is_made_again_and_a_current_one_kept() {
        let bsp = riverworld_like();
        let bsps = [(0, &bsp)];
        let inputs = PvsGenerateInputs {
            game: Some(GameId::Halo3),
            sky_count: 1,
            default_skies: vec![(0, Some(0))],
            ..PvsGenerateInputs::default()
        };
        let map = StoredPortalDeviceMap { associations: vec![(7, 0, 1)], game_portals: vec![1], occluding_portals: Vec::new() };
        let stored = |checksum: i32| {
            Arc::new(ZoneSetPvs {
                mask: BspMask::single(0),
                version: 8,
                checksums: vec![checksum],
                skies: vec![(0, vec![None, Some(0), None], vec![Some(0); 3])],
                device_maps: vec![map.clone()],
                ..ZoneSetPvs::default()
            })
        };
        let checksums = [(0, Some(270_403_843))];
        let rebuilt = vec![(0, vec![None, None, Some(0)], vec![Some(0); 3])];

        let stale = stored(503_976_223);
        assert_eq!(zone_set_pvs_validity(GameId::Halo3, &stale, &checksums), PvsValidity::Checksum(0));
        let pvs = repair(Some(&stale), &inputs, &bsps, None, None).expect("Halo 3 has a zone set PVS");
        assert_eq!(pvs.skies, rebuilt);
        assert_eq!(pvs.checksums, [270_403_843]);
        assert_eq!(pvs.device_maps.as_slice(), std::slice::from_ref(&map), "the door map is kept");
        assert_eq!(pvs.row(at(0, 0)), Some(vec![at(0, 0), at(0, 1), at(0, 2)]));

        let made = repair(None, &inputs, &bsps, None, None).expect("a missing PVS is made");
        assert_eq!(made.skies, rebuilt);

        let current = stored(270_403_843);
        let kept = repair(Some(&current), &inputs, &bsps, None, None).expect("a current PVS");
        assert!(Arc::ptr_eq(&kept, &current));
    }

    /// Halo CE and Halo 2 keep their PVS in the BSPs.
    #[test]
    fn a_game_without_a_zone_set_pvs_makes_none() {
        let bsp = riverworld_like();
        let inputs = PvsGenerateInputs { game: Some(GameId::Halo2), ..PvsGenerateInputs::default() };
        assert!(repair(None, &inputs, &[(0, &bsp)], None, None).is_none());
    }
}
