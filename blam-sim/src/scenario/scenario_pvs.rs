//! The stored PVS: the stale-PVS test and the audio-cluster and attached-sky
//! repair (Ares `scenario/scenario_pvs.cpp`). Halo 3 and ODST follow tool's
//! rule (`0x140991EF0`); Reach checks version 11. Owned by package E-D.
//!
//! From Halo 3 on the scenario stores, per zone set, a PVS for the set's BSPs
//! (`zone set pvs[]`). The camera never draws from its rows (every game
//! floods portals), but the walk reads three things from it: the audio
//! clusters (Halo 3, ODST), the attached and visible sky per cluster, and
//! the door portals (`portal=>device mapping`). A stored PVS is stale when
//! its BSPs were reimported since it was built; the game then rebuilds it at
//! zone-set activation. This module reads the stored PVS, applies the
//! staleness rule of each game, and rebuilds the arrays the walk needs:
//!
//! - audio clusters: a cluster is one when a scenario `cutscene flags[]`
//!   element named `audio_cluster…` lies in it; its neighbours are the audio
//!   clusters across its portals (tool `0x14098E0A0`; ODST
//!   `scenario_zone_set_pvs_build_audio_clusters_mcc`, `0x1404F4E70`);
//! - attached skies: the cluster's `scenario sky index`, or its BSP's
//!   `default sky` where that is no sky of the scenario (tool `0x14098F620`;
//!   ODST `0x1404F63F0`). The visible sky's weighted flood was not read; a
//!   rebuilt visible sky is the attached one.
//!
//! The PVS rows themselves (a portal-to-portal flow, tool `0x1409F4200`) are
//! not rebuilt: nothing a renderer draws reads them.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::scenario::scenario_definitions::{ScenarioZoneSetPvs, ScenarioZoneSetPvsFlags};

use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily, ZoneSetIndex};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::decode_block;
use crate::visibility::visibility_collection::{AudioClusters, BspAudioClusters, PortalGraph, ZoneSetPvsRows};
use crate::visibility::visibility_portal_activation::DoorPortals;

/// One zone set's PVS as the scenario stores it (`s_scenario_zone_set_pvs`).
#[derive(Debug, Clone, Default)]
pub struct StoredZoneSetPvs {
    /// `structure bsp mask`.
    pub mask: BspMask,
    pub version: i16,
    /// `empty debug pvs`: built with PVS building off (every bit set).
    pub empty_debug: bool,
    /// `bsp checksums[]`, one per BSP of the mask in index order.
    pub checksums: Vec<i32>,
    /// `structure bsp pvs[]`, one per BSP of the mask in index order.
    pub bsps: Vec<StoredBspPvs>,
    /// `portal=>device mapping[]`, indexed by the BSP's scenario index.
    pub device_maps: Vec<StoredPortalDeviceMap>,
}

/// One BSP's part of a zone set's PVS.
#[derive(Debug, Clone, Default)]
pub struct StoredBspPvs {
    /// `[cluster][bsp of the mask]` → bit words.
    pub cluster_pvs: Vec<Vec<Vec<u32>>>,
    pub cluster_pvs_doors_closed: Vec<Vec<Vec<u32>>>,
    /// Halo 3 to Reach.
    pub attached_sky: Vec<Option<i16>>,
    pub visible_sky: Vec<Option<i16>>,
    /// Halo 3 and ODST.
    pub audio_bits: Vec<u32>,
    pub audio_neighbors: Vec<Vec<u8>>,
}

/// One BSP's door portals: device associations and the game-portal map.
#[derive(Debug, Clone, Default)]
pub struct StoredPortalDeviceMap {
    /// (device unique id, first game portal, game portal count).
    pub associations: Vec<(i32, i16, i16)>,
    /// `game portal to portal map[]`.
    pub game_portals: Vec<i16>,
}

/// Every zone set PVS of a scenario's root struct.
pub fn zone_set_pvs_read(scenario_root: TagStruct<'_>, game: GameId) -> Vec<StoredZoneSetPvs> {
    let (pvs, _) = decode_block::<ScenarioZoneSetPvs>(scenario_root, "zone set pvs", game);
    pvs.iter()
        .map(|z| {
            let words = |rows: &[blam_tags_definitions::scenario::scenario_definitions::ScenarioZoneSetClusterPvs]| {
                rows.iter()
                    .map(|c| c.pvs.iter().map(|b| b.bit_vector.iter().map(|w| w.dword as u32).collect()).collect())
                    .collect::<Vec<Vec<Vec<u32>>>>()
            };
            let sky = |s: &Option<Vec<blam_tags_definitions::scenario::scenario_definitions::ScenarioZoneSetClusterSkyIndicesBlock>>| {
                s.as_ref()
                    .map(|v| v.iter().map(|e| e.sky_index.index.map(|i| i as i16)).collect())
                    .unwrap_or_default()
            };
            StoredZoneSetPvs {
                mask: BspMask(z.structure_bsp_mask as u32),
                version: z.version,
                empty_debug: z.flags.contains(ScenarioZoneSetPvsFlags::EmptyDebugPvs),
                checksums: z.structure_bsp_import_info_checksum_block.iter().map(|c| c.bsp_checksum).collect(),
                bsps: z
                    .structure_bsp_pvs
                    .iter()
                    .map(|b| StoredBspPvs {
                        cluster_pvs: words(&b.cluster_pvs),
                        cluster_pvs_doors_closed: words(&b.cluster_pvs_doors_closed),
                        attached_sky: sky(&b.cluster_attached_sky_indices),
                        visible_sky: sky(&b.cluster_visible_sky_indices),
                        audio_bits: b
                            .cluster_audio_bit_vector
                            .as_ref()
                            .map(|v| v.iter().map(|w| w.bitvector as u32).collect())
                            .unwrap_or_default(),
                        audio_neighbors: b
                            .cluster_audio_cluster_neighbors
                            .as_ref()
                            .map(|v| v.iter().map(|n| n.clusters.0.clone()).collect())
                            .unwrap_or_default(),
                    })
                    .collect(),
                device_maps: z
                    .structure_portal_device_mapping_block
                    .iter()
                    .map(|m| StoredPortalDeviceMap {
                        associations: m
                            .device_to_portal_map
                            .iter()
                            .map(|a| (a.device_id.unique_id, a.first_game_portal_index, a.game_portal_index_count))
                            .collect(),
                        game_portals: m.game_portal_to_portal_map.iter().map(|g| g.portal_index).collect(),
                    })
                    .collect(),
            }
        })
        .collect()
}

/// Zone set `zs`'s stored PVS, from the scenario model's (package E-A's
/// `ZoneSetPvs`, read from the same blocks as [`zone_set_pvs_read`]); `None`
/// when the zone set names no PVS.
pub fn stored_zone_set_pvs(m: &ScenarioModel, zs: ZoneSetIndex) -> Option<StoredZoneSetPvs> {
    let index = m.zone_sets.get(zs as usize)?.pvs_index?;
    let z = m.zone_set_pvs.get(index as usize)?;
    let sky = |v: &[Option<u16>]| v.iter().map(|s| s.and_then(|s| i16::try_from(s).ok())).collect();
    Some(StoredZoneSetPvs {
        mask: z.bsps,
        version: z.version,
        empty_debug: z.empty_debug_pvs,
        checksums: z.checksums.clone(),
        bsps: z
            .bsp_pvs
            .iter()
            .map(|b| StoredBspPvs {
                cluster_pvs: b.cluster_pvs.clone(),
                cluster_pvs_doors_closed: b.cluster_pvs_doors_closed.clone(),
                attached_sky: sky(&b.attached_sky),
                visible_sky: sky(&b.visible_sky),
                audio_bits: b.audio_bit_vector.clone(),
                audio_neighbors: b.audio_neighbors.clone(),
            })
            .collect(),
        device_maps: z
            .portal_device_map
            .iter()
            .map(|d| StoredPortalDeviceMap {
                associations: d.devices.iter().map(|a| (a.unique_id as i32, a.first_game_portal, a.game_portal_count)).collect(),
                game_portals: d.game_portal_to_portal.clone(),
            })
            .collect(),
    })
}

impl StoredZoneSetPvs {
    /// The index in [`Self::bsps`] of a BSP of the mask.
    pub fn bsp_slot(&self, bsp: BspIndex) -> Option<usize> {
        self.mask.contains(bsp).then(|| self.mask.iter().take_while(|&b| b < bsp).count())
    }

    /// Put the stored arrays into a graph as they are: the rows, audio
    /// clusters, skies and door portals.
    pub(crate) fn apply_stored(&self, g: &mut PortalGraph) {
        let set: Vec<BspIndex> = self.mask.iter().collect();
        g.zone_set_pvs = Some(ZoneSetPvsRows {
            bsps: set.clone(),
            open: self.bsps.iter().map(|b| b.cluster_pvs.clone()).collect(),
            closed: self.bsps.iter().map(|b| b.cluster_pvs_doors_closed.clone()).collect(),
        });
        let mut audio = AudioClusters::default();
        for (slot, &bsp) in set.iter().enumerate() {
            let Some(b) = self.bsps.get(slot) else { continue };
            if !b.audio_bits.is_empty() || !b.audio_neighbors.is_empty() {
                audio.bsps.push(BspAudioClusters { bsp, bits: b.audio_bits.clone(), neighbors: b.audio_neighbors.clone() });
            }
            if !b.attached_sky.is_empty() || !b.visible_sky.is_empty() {
                g.set_skies(bsp, &b.attached_sky, &b.visible_sky);
            }
        }
        g.set_audio(audio);
        g.doors = self.door_portals();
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
///   MCC `0x14009EAA0`); the validity it would have is reported first.
pub fn zone_set_pvs_validity(game: GameId, pvs: &StoredZoneSetPvs, import_checksums: &[(BspIndex, Option<i32>)]) -> PvsValidity {
    let family = LevelFamily::of(game);
    let version_ok = match game {
        GameId::Halo3 => pvs.version >= 8,
        GameId::Halo3Odst => pvs.version >= 9,
        _ => pvs.version == 11,
    };
    if !version_ok {
        return PvsValidity::Version(pvs.version);
    }
    let bsps: Vec<BspIndex> = pvs.mask.iter().collect();
    if pvs.checksums.len() != bsps.len() {
        return PvsValidity::ChecksumCount;
    }
    for (slot, &bsp) in bsps.iter().enumerate() {
        let import = import_checksums.iter().find(|(b, _)| *b == bsp).and_then(|(_, c)| *c);
        if import != Some(pvs.checksums[slot]) {
            return PvsValidity::Checksum(bsp);
        }
    }
    if family == Some(LevelFamily::Halo4) {
        return if pvs.empty_debug { PvsValidity::EmptyDebug } else { PvsValidity::AlwaysRebuilt };
    }
    PvsValidity::Valid
}

/// A cutscene flag, for the audio-cluster rule.
#[derive(Debug, Clone)]
pub struct CutsceneFlagInput {
    pub name: String,
    pub position: RealPoint3d,
}

/// What a PVS repair needs beyond the graph.
#[derive(Debug, Clone, Default)]
pub struct PvsRepairInputs {
    pub game: Option<GameId>,
    pub stored: Option<StoredZoneSetPvs>,
    pub cutscene_flags: Vec<CutsceneFlagInput>,
    /// The scenario's sky count.
    pub sky_count: usize,
    /// Each BSP's `default sky`.
    pub default_skies: Vec<(BspIndex, Option<i16>)>,
}

/// A zone set's PVS arrays as stored, or rebuilt where stale.
/// One BSP's attached and visible sky per cluster.
pub type BspSkies = (BspIndex, Vec<Option<i16>>, Vec<Option<i16>>);

#[derive(Debug, Clone, Default)]
pub struct RepairedPvs {
    pub validity: Option<PvsValidity>,
    /// Whether the arrays below were rebuilt.
    pub rebuilt: bool,
    pub audio: AudioClusters,
    /// Per BSP of the graph: attached and visible sky per cluster.
    pub skies: Vec<BspSkies>,
}

impl RepairedPvs {
    /// Put the arrays into the graph the walk reads.
    pub fn apply(&self, g: &mut PortalGraph) {
        g.set_audio(self.audio.clone());
        for (bsp, attached, visible) in &self.skies {
            g.set_skies(*bsp, attached, visible);
        }
    }
}

/// Zone set `zs`'s audio arrays and attached skies, rebuilt from the portal
/// graph where the stored ones are stale.
///
/// The frozen signature has no locator, so the `audio_cluster…` cutscene
/// flags are placed by cluster bounds; [`scenario_zone_set_pvs_repair_with`]
/// with a [`LeafLocator`] places them as the game does. With no PVS stored
/// for the zone set there is nothing to judge, and the result is empty.
pub fn scenario_zone_set_pvs_repair(m: &ScenarioModel, zs: ZoneSetIndex, g: &PortalGraph) -> RepairedPvs {
    scenario_zone_set_pvs_repair_with(&pvs_repair_inputs(m, zs), g, None)
}

/// A repair's inputs from the scenario model: the zone set's stored PVS, the
/// cutscene flags, the sky count and each BSP's `default sky`.
pub fn pvs_repair_inputs(m: &ScenarioModel, zs: ZoneSetIndex) -> PvsRepairInputs {
    PvsRepairInputs {
        game: Some(m.game),
        stored: stored_zone_set_pvs(m, zs),
        cutscene_flags: m.cutscene_flags.iter().map(|f| CutsceneFlagInput { name: f.name.clone(), position: f.position }).collect(),
        sky_count: m.skies.len(),
        default_skies: m
            .bsps
            .iter()
            .enumerate()
            .map(|(i, b)| (i as BspIndex, b.default_sky.and_then(|s| i16::try_from(s).ok())))
            .collect(),
    }
}

/// The repair with its inputs given. Audio clusters are located with `loc`
/// (each flag tested in each BSP alone, as the game's point query on that
/// BSP); without one, a flag is in a cluster whose bounds hold it.
pub fn scenario_zone_set_pvs_repair_with(inputs: &PvsRepairInputs, g: &PortalGraph, loc: Option<&dyn LeafLocator>) -> RepairedPvs {
    let Some(stored) = &inputs.stored else { return RepairedPvs::default() };
    let game = inputs.game.unwrap_or(GameId::Halo3);
    let checksums: Vec<(BspIndex, Option<i32>)> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
    let validity = zone_set_pvs_validity(game, stored, &checksums);
    let family = LevelFamily::of(game);
    let mut out = RepairedPvs { validity: Some(validity), ..RepairedPvs::default() };
    if validity == PvsValidity::Valid || validity == PvsValidity::EmptyDebug {
        for (slot, bsp) in stored.mask.iter().enumerate() {
            let Some(b) = stored.bsps.get(slot) else { continue };
            if !b.audio_bits.is_empty() || !b.audio_neighbors.is_empty() {
                out.audio.bsps.push(BspAudioClusters { bsp, bits: b.audio_bits.clone(), neighbors: b.audio_neighbors.clone() });
            }
            if !b.attached_sky.is_empty() {
                out.skies.push((bsp, b.attached_sky.clone(), b.visible_sky.clone()));
            }
        }
        return out;
    }
    out.rebuilt = true;
    if family == Some(LevelFamily::Halo3) {
        out.audio = rebuild_audio_clusters(g, &inputs.cutscene_flags, loc);
    }
    if matches!(family, Some(LevelFamily::Halo3 | LevelFamily::Reach)) {
        for b in &g.bsps {
            let default_sky = inputs.default_skies.iter().find(|(i, _)| *i == b.index).and_then(|(_, s)| *s);
            // The BSP's own `scenario sky index`, never the stale stored
            // array the graph may already hold (`apply_stored` writes it
            // over `attached_sky`; riverworld's stale 23-cluster PVS
            // attaches its sky to cluster 1, its 26-cluster BSP to 2).
            let attached: Vec<Option<i16>> = b
                .clusters
                .iter()
                .map(|c| match c.bsp_sky {
                    Some(s) if (s as usize) < inputs.sky_count => Some(s),
                    _ => default_sky,
                })
                .collect();
            out.skies.push((b.index, attached.clone(), attached));
        }
    }
    out
}

/// The audio clusters by tool's rule: clusters holding an `audio_cluster…`
/// cutscene flag, and per cluster its audio neighbours across portals.
pub fn rebuild_audio_clusters(g: &PortalGraph, flags: &[CutsceneFlagInput], loc: Option<&dyn LeafLocator>) -> AudioClusters {
    let mut audio = AudioClusters::default();
    for b in &g.bsps {
        let count = b.clusters.len();
        let mut bits = vec![0u32; count.div_ceil(32)];
        for f in flags.iter().filter(|f| f.name.starts_with("audio_cluster")) {
            let cluster = match loc {
                Some(loc) => loc.cluster_at(BspMask::single(b.index), f.position).filter(|c| c.bsp == b.index).map(|c| c.cluster),
                None => b.clusters.iter().position(|c| c.bounds.is_some_and(|[x, y, z]| x.contains(f.position.x) && y.contains(f.position.y) && z.contains(f.position.z))).map(|c| c as u16),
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
/// neighbour lists, in order).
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
    use crate::visibility::visibility_collection::{BspPortals, ClusterPortals};

    /// A one-BSP graph whose BSP attaches sky 0 to cluster 2 and whose
    /// stored PVS (three clusters) attaches it to cluster 1, sees it from
    /// every cluster, and carries `checksum`; the stored arrays applied
    /// first, as `portal_graph_build_with` does.
    fn riverworld_like(checksum: i32) -> (PvsRepairInputs, PortalGraph) {
        let bsp_sky = [None, None, Some(0)];
        let mut g = PortalGraph {
            family: Some(LevelFamily::Halo3),
            bsps: vec![BspPortals {
                index: 0,
                clusters: bsp_sky
                    .iter()
                    .map(|&s| ClusterPortals { attached_sky: s, bsp_sky: s, visible_sky: s, ..ClusterPortals::default() })
                    .collect(),
                import_checksum: Some(270_403_843),
                ..BspPortals::default()
            }],
            ..PortalGraph::default()
        };
        let stored = StoredZoneSetPvs {
            mask: BspMask::single(0),
            version: 8,
            checksums: vec![checksum],
            bsps: vec![StoredBspPvs { attached_sky: vec![None, Some(0), None], visible_sky: vec![Some(0); 3], ..StoredBspPvs::default() }],
            ..StoredZoneSetPvs::default()
        };
        stored.apply_stored(&mut g);
        let inputs = PvsRepairInputs { game: Some(GameId::Halo3), stored: Some(stored), sky_count: 1, ..PvsRepairInputs::default() };
        (inputs, g)
    }

    fn attached(g: &PortalGraph) -> Vec<Option<i16>> {
        g.bsps[0].clusters.iter().map(|c| c.attached_sky).collect()
    }

    /// A stale PVS (riverworld's: its checksum is not the BSP's) is rebuilt
    /// from the BSP's own cluster skies, not from the stale arrays the graph
    /// already holds: the sky object lives in cluster 2. The control: the
    /// same PVS with the BSP's checksum is valid and its stored arrays stay
    /// (cluster 1).
    #[test]
    fn a_stale_pvs_attaches_the_sky_from_the_bsp_not_the_stale_arrays() {
        let (inputs, mut g) = riverworld_like(503_976_223);
        assert_eq!(attached(&g), vec![None, Some(0), None], "the stored arrays applied first");
        let repaired = scenario_zone_set_pvs_repair_with(&inputs, &g, None);
        assert_eq!(repaired.validity, Some(PvsValidity::Checksum(0)));
        repaired.apply(&mut g);
        assert_eq!(attached(&g), vec![None, None, Some(0)]);
        assert_eq!(g.clusters_attached_to_sky(0), vec![ClusterReference { bsp: 0, cluster: 2 }]);

        let (inputs, mut g) = riverworld_like(270_403_843);
        let repaired = scenario_zone_set_pvs_repair_with(&inputs, &g, None);
        assert_eq!(repaired.validity, Some(PvsValidity::Valid));
        repaired.apply(&mut g);
        assert_eq!(attached(&g), vec![None, Some(0), None], "a valid PVS keeps its stored arrays");
    }
}
