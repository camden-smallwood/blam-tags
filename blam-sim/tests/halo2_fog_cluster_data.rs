//! F-H2's gates for Sapien's cluster data copy (`Halo2FogBsp::apply_cluster_data`,
//! Sapien `sub_5D2570` / `sub_5EB430`):
//!
//! - the stored data fits: each cluster takes its own entry; a stored short
//!   is cut to its low byte; NONE stays −1;
//! - the data is stale (a centroid moved, or the counts differ): each cluster
//!   takes the entry of the centroid nearest its bounds centre, the first
//!   one on a tie; no centroids gives −1 (the control: the same clusters
//!   with fitting data keep their own entries);
//! - the kit: 03a's `earthcity_3` reads −1 in every loose sbsp cluster (the
//!   control) and 37 clusters of `tunnel_fog` (palette 1) once assembled;
//!   06a's `sentinelhq_1b` has clusters whose entry names patchy fog.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_fog_halo2::{ClusterFog, ClusterFogData, Halo2FogBsp};
use blam_sim::scenario::scenario_level_assembly_halo2::{Halo2AssemblyOptions, halo2_level_assembly_with};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn bsp(centres: &[[f32; 3]]) -> Halo2FogBsp {
    let cluster = ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: -1, visible_fog_plane: -1 };
    Halo2FogBsp { clusters: vec![cluster; centres.len()], centres: centres.to_vec(), ..Halo2FogBsp::default() }
}

fn fog(b: &Halo2FogBsp) -> Vec<i8> {
    b.clusters.iter().map(|c| c.atmospheric_fog).collect()
}

#[test]
fn fitting_data_is_taken_by_index() {
    let centres = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let mut b = bsp(&centres);
    b.apply_cluster_data(&ClusterFogData { bsp: None, centroids: centres.to_vec(), atmospheric_fog: vec![2, -1, 0x0105] });
    // Clusters 1 and 2 share a centre: fitting data still gives each its own.
    assert_eq!(fog(&b), vec![2, -1, 5]);
}

#[test]
fn stale_data_takes_the_nearest_centroid() {
    let centres = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
    let mut b = bsp(&centres);
    // Two centroids for three clusters: stale.
    b.apply_cluster_data(&ClusterFogData { bsp: None, centroids: vec![[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]], atmospheric_fog: vec![3, 7] });
    assert_eq!(fog(&b), vec![3, 7, 3]);
    // A tie goes to the first centroid.
    let mut tie = bsp(&[[5.0, 0.0, 0.0]]);
    tie.apply_cluster_data(&ClusterFogData { bsp: None, centroids: vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], atmospheric_fog: vec![1, 2] });
    assert_eq!(fog(&tie), vec![1]);
    // No centroids: −1.
    let mut none = bsp(&centres);
    none.clusters[0].atmospheric_fog = 4;
    none.apply_cluster_data(&ClusterFogData::default());
    assert_eq!(fog(&none), vec![-1, -1, -1]);
    // The control: the same clusters with fitting data keep their own entries.
    let mut fits = bsp(&centres);
    fits.apply_cluster_data(&ClusterFogData { bsp: None, centroids: centres.to_vec(), atmospheric_fog: vec![3, 7, 9] });
    assert_eq!(fog(&fits), vec![3, 7, 9]);
}

#[test]
fn kit_clusters_take_their_fog_from_the_cluster_data() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let mut assembled = |path: &str, index: u8| {
        let level = level_load(&mut kit, path, Some(BspSelection::SingleBsp(index)), &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let assembly = halo2_level_assembly_with(&level, &mut kit, &Halo2AssemblyOptions::default());
        let b = assembly.fog.bsp(index).unwrap_or_else(|| panic!("{path}: bsp {index} not assembled")).clone();
        (b, assembly.fog.palette)
    };

    let (b, palette) = assembled("scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", 2);
    let tunnel = b.clusters.iter().filter(|c| c.atmospheric_fog == 1).count();
    let none = b.clusters.iter().filter(|c| c.atmospheric_fog < 0).count();
    eprintln!("03a earthcity_3: {} clusters, {tunnel} tunnel_fog, {none} none; palette {:?}", b.clusters.len(), palette.iter().map(|e| e.name.clone()).collect::<Vec<_>>());
    assert_eq!(palette.len(), 2);
    assert_eq!(palette[1].name.as_deref(), Some("tunnel_fog"));
    assert_eq!((b.clusters.len(), tunnel, none), (38, 37, 1));

    let (b, palette) = assembled("scenarios\\solo\\06a_sentinelwalls\\06a_sentinelwalls", 1);
    let patchy = b.clusters.iter().filter(|c| c.atmospheric_fog >= 0 && palette.get(c.atmospheric_fog as usize).is_some_and(|e| e.patchy.tag.is_some())).count();
    eprintln!("06a sentinelhq_1b: {} clusters, {patchy} name patchy fog", b.clusters.len());
    assert!(patchy >= 200, "06a sentinelhq_1b: {patchy} clusters name patchy fog");
}

#[test]
fn kit_loose_sbsp_keeps_no_fog_index() {
    // The control: the loose sbsp alone names no palette entry.
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let path = "scenarios\\solo\\03a_oldmombasa\\earthcity_3";
    let tag = blam_sim::tag_files::TagProvider::read_tag(&mut kit, "scenario_structure_bsp", path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let b = Halo2FogBsp::read(2, &tag.root(), &[], None);
    eprintln!("{path}: {} clusters, fog indices {:?}", b.clusters.len(), fog(&b).iter().collect::<std::collections::BTreeSet<_>>());
    assert_eq!(b.clusters.len(), 38);
    assert!(b.clusters.iter().all(|c| c.atmospheric_fog == -1));
    assert_eq!(b.centres.len(), 38);
}
