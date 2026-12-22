//! Which palette entries the clusters of Halo 2's kit levels take from the
//! scenario's record of each BSP (Sapien `0x5D2570`, `0x5EB430`): a record
//! saved for the BSP as it is gives each cluster its own element, another one
//! the element whose centroid is nearest the cluster's bounds. The BSP tag
//! alone names no fog.
//!
//! Kit from `BLAM_TEST_H2EK` (root). Counts print.

mod visibility_common;

use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_fog_halo2::{Halo2FogBsp, Halo2FogLevel};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::structure_cluster_palettes::{ClusterBounds, ClusterPaletteEntry, ClusterPaletteKind, cluster_data_source, cluster_palettes};
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use visibility_common::{BspSet, kit, level};

/// The fog of BSP `index` of `scenario`, and of the level.
fn fog(tags: &Tags, scenario: &str, index: BspIndex) -> (Halo2FogBsp, Halo2FogLevel) {
    let level = level(tags, scenario, Some(BspSelection::SingleBsp(index)));
    let fog = Halo2FogLevel::read(&level, tags);
    let bsp = fog.bsp(index).unwrap_or_else(|| panic!("{scenario}: BSP {index} is not active")).clone();
    (bsp, fog)
}

#[test]
fn clusters_take_their_fog_from_the_cluster_data() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();

    let (bsp, level) = fog(&tags, "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", 2);
    let tunnel = bsp.clusters.iter().filter(|c| c.atmospheric_fog == 1).count();
    let none = bsp.clusters.iter().filter(|c| c.atmospheric_fog < 0).count();
    eprintln!(
        "03a earthcity_3: {} clusters, {tunnel} tunnel_fog, {none} none; palette {:?}",
        bsp.clusters.len(),
        level.palette.iter().map(|e| e.name.as_deref()).collect::<Vec<_>>()
    );
    assert_eq!(level.palette.len(), 2);
    assert_eq!(level.palette[1].name.as_deref(), Some("tunnel_fog"));
    assert_eq!((bsp.clusters.len(), tunnel, none), (38, 37, 1));

    let (bsp, level) = fog(&tags, "scenarios\\solo\\06a_sentinelwalls\\06a_sentinelwalls", 1);
    let patchy = |entry: i8| usize::try_from(entry).ok().and_then(|entry| level.palette.get(entry)).is_some_and(|e| e.patchy.tag.is_some());
    let patchy = bsp.clusters.iter().filter(|c| patchy(c.atmospheric_fog)).count();
    eprintln!("06a sentinelhq_1b: {} clusters, {patchy} name patchy fog", bsp.clusters.len());
    assert!(patchy >= 200, "06a sentinelhq_1b: {patchy} clusters name patchy fog");
}

/// The control: the BSP tag of 03a's `earthcity_3` alone names no palette
/// entry, so the fog above is the scenario's.
#[test]
fn a_bsp_tag_alone_names_no_fog() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let path = "scenarios\\solo\\03a_oldmombasa\\earthcity_3";
    let bsp = kit.tags().runtime::<StructureBspModel>((b"sbsp", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    let rows = &bsp.parts.palettes.rows;
    assert_eq!(rows.len(), 38);
    // NONE, or the 0xFF its char field holds.
    let named = rows.iter().filter_map(|row| row[ClusterPaletteKind::AtmosphericFog.slot()]).filter(|entry| *entry != 0xFF).count();
    assert_eq!(named, 0, "{path}: clusters that name a fog entry");
}

/// The record of these BSPs was saved for another build of them. Taking its
/// elements by the cluster's number, as if it were current, would give
/// `differing` clusters another weather than the nearest centroid does.
#[test]
fn a_stale_record_is_read_by_centroid() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    for (path, bsp_name, clusters, differing) in [
        ("scenarios\\multi\\lockout\\lockout", "", 16, 4),
        ("scenarios\\solo\\05a_deltaapproach\\05a_deltaapproach", "bsp_00", 76, 24),
        ("scenarios\\solo\\08b_deltacontrol\\08b_deltacontrol", "deltacontrolroom_bsp0", 91, 19),
    ] {
        let set = BspSet::whole(&tags, path).unwrap_or_else(|| panic!("{path}"));
        let named = |index: BspIndex| set.scenario.bsps[usize::from(index)].structure.as_ref().is_some_and(|bsp| bsp.path.ends_with(bsp_name));
        let (index, bsp) = set.bsps.iter().find(|(index, _)| named(*index)).unwrap_or_else(|| panic!("{path}: no BSP {bsp_name}"));
        let record = cluster_data_source(&set.scenario, *index).unwrap_or_else(|| panic!("{path}: no record of BSP {index}"));
        let palettes = bsp.parts.palettes.as_ref();
        let taken = cluster_palettes(&set.scenario, *index, palettes);
        assert!(taken.stale, "{path}");
        assert_eq!(taken.clusters.len(), clusters, "{path}");

        // The same record as if it had been saved for this BSP. Clusters past
        // its end keep nothing.
        let mut as_current = palettes.clone();
        as_current.import_checksum = record.bsp_checksum;
        as_current.bounds.resize(record.centroids.len(), ClusterBounds { x: (0.0, 0.0), y: (0.0, 0.0), z: (0.0, 0.0) });
        let by_index = cluster_palettes(&set.scenario, *index, &as_current);
        assert!(!by_index.stale, "{path}");
        let nothing = ClusterPaletteEntry::default();
        let numbered = |c: usize| by_index.clusters.get(c).unwrap_or(&nothing);
        let other = (0..clusters).filter(|&c| taken.clusters[c].weather != numbered(c).weather).count();
        eprintln!("{path} BSP {index}: {other} of {clusters} clusters have another weather than their number's element");
        assert_eq!(other, differing, "{path}");
    }
}

/// Lockout snows in clusters 0 and 9 and not in 11 and 13, which their
/// numbers' elements have the other way around.
#[test]
fn lockout_snows_where_its_centroids_say() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = level(&tags, "scenarios\\multi\\lockout\\lockout", Some(BspSelection::SingleBsp(0)));
    let bsp = level.bsp(0).expect("lockout BSP");
    let taken = cluster_palettes(&level.scenario, bsp.index, &bsp.structure.parts.palettes);
    let fog = Halo2FogLevel::read(&level, &tags);
    let fog_bsp = fog.bsp(bsp.index).expect("lockout BSP fog");
    assert_eq!(taken.clusters.len(), 16);
    assert_eq!(fog_bsp.clusters.len(), taken.clusters.len());
    for (fog, cluster) in fog_bsp.clusters.iter().zip(&taken.clusters) {
        assert_eq!(fog.atmospheric_fog, cluster.atmosphere.map_or(-1, |entry| entry as i8));
    }
    let weather = [0, 9, 11, 13].map(|c: usize| taken.clusters[c].weather);
    eprintln!("lockout weather of clusters 0, 9, 11, 13: {weather:?}");
    assert!(weather[0].is_some() && weather[1].is_some(), "clusters 0 and 9 snow");
    assert!(weather[2].is_none() && weather[3].is_none(), "clusters 11 and 13 do not");
}
