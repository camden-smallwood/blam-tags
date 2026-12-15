//! The structure BSP's per-cluster palette selections, built from the
//! scenario as tool builds them when it loads a BSP (Halo 3 MCC `tool.exe`
//! `structure_bsp_build_cluster_data_from_scenario` `0x140938200`, staleness
//! test `scenario_cluster_data_is_stale` `0x1408157F0`).
//!
//! The game reads each cluster's `atmosphere index`, `camera fx index`,
//! `weather`, `acoustics`, `background sound` and `sound environment` and
//! the sbsp's six palettes. Loose sbsps hold none of them (atmosphere −1 in
//! all 2,320 Halo 3 kit clusters, palettes empty): the authored data is the
//! scenario's `scenario cluster data[bsp index]` and its palettes, which
//! tool copies across. The palettes are copied whole, so the indices built
//! here index the scenario's `acoustics palette`, `OLD background sound
//! palette`, `sound environment palette`, `weather palette`, `atmosphere`
//! and `camera fx palette`.
//!
//! ODST's tool (`halo3odst_mcc_tool.exe` `0x14099CB50`) runs the same rule.

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::DecodeReport;
use blam_tags_definitions::scenario::scenario_definitions::ScenarioClusterData;
use blam_tags_definitions::structures::structure_bsp_definitions::StructureCluster;

use crate::scenario::scenario::ScenarioModel;
use crate::structures::structures::StructureBspModel;
use crate::tag_files::decode_block;

/// A cluster's `bounds x/y/z`: `(lower, upper)` per axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterBounds {
    pub x: (f32, f32),
    pub y: (f32, f32),
    pub z: (f32, f32),
}

impl ClusterBounds {
    /// The six values in tag order: x lower, x upper, y lower, y upper, z
    /// lower, z upper.
    pub fn values(&self) -> [f32; 6] {
        [self.x.0, self.x.1, self.y.0, self.y.1, self.z.0, self.z.1]
    }

    /// The midpoint, as tool computes it (`(upper + lower) · 0.5`).
    pub fn centre(&self) -> RealPoint3d {
        RealPoint3d { x: (self.x.1 + self.x.0) * 0.5, y: (self.y.1 + self.y.0) * 0.5, z: (self.z.1 + self.z.0) * 0.5 }
    }
}

/// One `scenario cluster data` element: the per-cluster authoring blocks,
/// each element's `type` (a palette index, `None` for NONE).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterDataSource {
    /// `bsp checksum`: the sbsp `import info checksum` the data was saved
    /// against.
    pub bsp_checksum: i32,
    pub centroids: Vec<RealPoint3d>,
    pub acoustics: Vec<Option<u32>>,
    pub background_sounds: Vec<Option<u32>>,
    pub sound_environments: Vec<Option<u32>>,
    pub weather: Vec<Option<u32>>,
    pub atmospheric: Vec<Option<u32>>,
    pub camera_fx: Vec<Option<u32>>,
}

/// One sbsp cluster's selections after the build. Every index is into the
/// scenario's matching palette; `None` is NONE.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClusterPaletteEntry {
    /// The `scenario cluster data` element this cluster took, if any.
    pub source: Option<u32>,
    /// cluster `acoustics` (short).
    pub acoustics: Option<u32>,
    /// cluster `background sound` (short).
    pub background_sound: Option<u32>,
    /// cluster `sound environment` (short).
    pub sound_environment: Option<u32>,
    /// cluster `weather` (short).
    pub weather: Option<u32>,
    /// cluster `atmosphere index`: a byte (the low byte of the palette
    /// index; 0xFF is NONE).
    pub atmosphere: Option<u8>,
    /// cluster `camera fx index`: a byte, as `atmosphere`.
    pub camera_fx: Option<u8>,
}

/// The palette selections of one BSP's clusters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterPalettes {
    /// Whether the scenario's cluster data was stale for this BSP (checksum
    /// or centroid count differs), so clusters matched by nearest centroid.
    pub stale: bool,
    /// Per sbsp cluster, in order.
    pub clusters: Vec<ClusterPaletteEntry>,
}

/// `scenario_cluster_data_is_stale` (tool `0x1408157F0`): the stored
/// checksum differs from the sbsp's `import info checksum`, or the centroid
/// count from its cluster count.
pub fn cluster_data_is_stale(data: &ClusterDataSource, sbsp_checksum: i32, cluster_count: usize) -> bool {
    data.bsp_checksum != sbsp_checksum || data.centroids.len() != cluster_count
}

/// A per-cluster block resized to `n`, as `tag_block_resize` leaves it: a
/// new element's block index is NONE.
fn resized(v: &[Option<u32>], n: usize) -> Vec<Option<u32>> {
    (0..n).map(|i| v.get(i).copied().flatten()).collect()
}

/// The low byte of a palette index, as tool stores it in a char field; 0xFF
/// (NONE) is `None`.
fn byte_index(v: Option<u32>) -> Option<u8> {
    let b = v.map_or(0xFF, |i| (i & 0xFF) as u8);
    (b != 0xFF).then_some(b)
}

/// The nearest-centroid search of the stale branch: the cluster's bounds
/// centre against every centroid whose components are all below 1.8e19,
/// squared distance summed y, x, z as tool does, first strictly smallest
/// wins. A cluster with any bound at `f32::MAX` takes none.
fn nearest_centroid(bounds: &ClusterBounds, centroids: &[RealPoint3d]) -> Option<u32> {
    if bounds.values().contains(&f32::MAX) {
        return None;
    }
    let c = bounds.centre();
    let mut best = f32::MAX;
    let mut found = None;
    for (i, p) in centroids.iter().enumerate() {
        if p.x < 1.8e19 && p.y < 1.8e19 && p.z < 1.8e19 {
            let d = (p.y - c.y) * (p.y - c.y) + (p.x - c.x) * (p.x - c.x) + (p.z - c.z) * (p.z - c.z);
            if best > d {
                best = d;
                found = Some(i as u32);
            }
        }
    }
    found
}

/// `structure_bsp_build_cluster_data_from_scenario` (tool `0x140938200`)
/// for one BSP. `data` is `scenario cluster data[bsp index]` of the scenario
/// as tool sees it (the cluster data resource, where the scenario has one,
/// replaces the inline block); `None` when the scenario has no element at
/// that index, in which case tool leaves the clusters and palettes as the
/// sbsp holds them and this returns `None`.
///
/// - stale ([`cluster_data_is_stale`]): each cluster takes the element of
///   the nearest centroid to its bounds' centre ([`nearest_centroid`]);
///   otherwise cluster `c` takes element `c`;
/// - the six per-cluster blocks are first resized to the centroid count
///   (new elements NONE); a source at or past the counts of background
///   sounds, sound environments, weather or atmospheric properties (or none)
///   sets all six selections NONE;
/// - otherwise each selection is that element's `type`; atmosphere and
///   camera fx keep only the low byte.
pub fn cluster_palettes_build(data: Option<&ClusterDataSource>, sbsp_checksum: i32, bounds: &[ClusterBounds]) -> Option<ClusterPalettes> {
    let data = data?;
    let stale = cluster_data_is_stale(data, sbsp_checksum, bounds.len());
    let n = data.centroids.len();
    let acoustics = resized(&data.acoustics, n);
    let background = resized(&data.background_sounds, n);
    let environments = resized(&data.sound_environments, n);
    let weather = resized(&data.weather, n);
    let atmospheric = resized(&data.atmospheric, n);
    let camera_fx = resized(&data.camera_fx, n);
    let clusters = bounds
        .iter()
        .enumerate()
        .map(|(c, b)| {
            let source = if stale { nearest_centroid(b, &data.centroids) } else { Some(c as u32) };
            match source {
                Some(s) if (s as usize) < n => {
                    let s_ = s as usize;
                    ClusterPaletteEntry {
                        source,
                        acoustics: acoustics[s_],
                        background_sound: background[s_],
                        sound_environment: environments[s_],
                        weather: weather[s_],
                        atmosphere: byte_index(atmospheric[s_]),
                        camera_fx: byte_index(camera_fx[s_]),
                    }
                }
                _ => ClusterPaletteEntry::default(),
            }
        })
        .collect();
    Some(ClusterPalettes { stale, clusters })
}

/// The palette indices of a decoded per-cluster block.
fn types<T>(v: &[T], get: impl Fn(&T) -> Option<u32>) -> Vec<Option<u32>> {
    v.iter().map(get).collect()
}

impl ClusterDataSource {
    /// From a decoded `scenario cluster data` element.
    pub fn from_definition(d: &ScenarioClusterData) -> ClusterDataSource {
        ClusterDataSource {
            bsp_checksum: d.bsp_checksum,
            centroids: d.cluster_centroids.iter().map(|c| c.centroid).collect(),
            acoustics: types(&d.acoustics, |e| e.r#type.index),
            background_sounds: types(d.background_sounds.as_deref().unwrap_or_default(), |e| e.r#type.index),
            sound_environments: types(d.sound_environments.as_deref().unwrap_or_default(), |e| e.r#type.index),
            weather: types(&d.weather_block, |e| e.r#type.index),
            atmospheric: types(d.atmospheric_block.as_deref().unwrap_or_default(), |e| e.r#type.index),
            camera_fx: types(d.camera_fx_block.as_deref().unwrap_or_default(), |e| e.r#type.index),
        }
    }
}

/// `scenario cluster data` as tool sees it: the cluster data resource's
/// `cluster data` block when the scenario names one (`resource`), else the
/// scenario's inline block (2-h3 §1.8: the resource replaces the inline
/// block at load).
pub fn read_cluster_data(scenario: TagStruct<'_>, resource: Option<TagStruct<'_>>, game: GameId) -> (Vec<ClusterDataSource>, DecodeReport) {
    let (elements, report) = match resource {
        Some(r) => decode_block::<ScenarioClusterData>(r, "cluster data", game),
        None => decode_block::<ScenarioClusterData>(scenario, "scenario cluster data", game),
    };
    (elements.iter().map(ClusterDataSource::from_definition).collect(), report)
}

/// The sbsp's `import info checksum` and each cluster's bounds, decoding
/// only the `clusters` block.
pub fn read_cluster_bounds(sbsp: TagStruct<'_>, game: GameId) -> (i32, Vec<ClusterBounds>, DecodeReport) {
    // One scalar of the root: read raw rather than decoding the whole sbsp.
    let checksum = match sbsp.field_path("import info checksum").and_then(|f| f.value()) {
        Some(TagFieldData::LongInteger(v)) => v,
        _ => 0,
    };
    let (clusters, report) = decode_block::<StructureCluster>(sbsp, "clusters", game);
    let bounds = clusters
        .iter()
        .map(|c| {
            let b = |v: &Option<blam_tags::math::Bounds<f32>>| v.map_or((0.0, 0.0), |b| (b.lower, b.upper));
            ClusterBounds { x: b(&c.bounds_x), y: b(&c.bounds_y), z: b(&c.bounds_z) }
        })
        .collect();
    (checksum, bounds, report)
}

/// The palette selections of a loaded BSP's clusters: the frozen adapter
/// over [`cluster_palettes_build`] (design §5, E-F).
///
/// The scenario's element is `scenario.cluster_data[sbsp.bsp_index]`, by
/// index as tool picks it (`0x140938200`). A model whose `bsp_index` the
/// loader has not set takes the element whose `bsp checksum` equals the
/// structure's import checksum `[inferred]`; that element is then current
/// by construction unless its centroid count differs. With no element at
/// all, tool leaves the structure as it is: the clusters keep their stored
/// selections, with no source.
///
/// [`ScenarioClusterData`](crate::scenario::scenario::ScenarioClusterData)
/// carries the atmosphere, camera fx and weather blocks, so the acoustics,
/// background sound and sound environment selections come out NONE here;
/// the raw readers ([`read_cluster_data`]) have all six.
pub fn cluster_palettes(scenario: &ScenarioModel, sbsp: &StructureBspModel) -> ClusterPalettes {
    let bounds: Vec<ClusterBounds> = sbsp
        .clusters
        .iter()
        .map(|c| ClusterBounds {
            x: (c.bounds[0].lower, c.bounds[0].upper),
            y: (c.bounds[1].lower, c.bounds[1].upper),
            z: (c.bounds[2].lower, c.bounds[2].upper),
        })
        .collect();
    let checksum = sbsp.import_checksum as i32;
    let entry = match sbsp.bsp_index {
        Some(i) => scenario.cluster_data.get(usize::from(i)),
        None => scenario.cluster_data.iter().find(|d| d.bsp_checksum == checksum),
    };
    let data = entry.map(|d| {
        let n = d.centroids.len();
        let widen = |v: &[Option<u16>]| v.iter().map(|i| i.map(u32::from)).collect::<Vec<_>>();
        ClusterDataSource {
            bsp_checksum: d.bsp_checksum,
            centroids: d.centroids.clone(),
            acoustics: vec![None; n],
            background_sounds: vec![None; n],
            sound_environments: vec![None; n],
            weather: widen(&d.weather),
            atmospheric: widen(&d.atmosphere),
            camera_fx: widen(&d.camera_fx),
        }
    });
    cluster_palettes_build(data.as_ref(), checksum, &bounds).unwrap_or_else(|| ClusterPalettes {
        stale: false,
        clusters: sbsp
            .clusters
            .iter()
            .map(|c| ClusterPaletteEntry {
                source: None,
                weather: c.weather.and_then(|w| u32::try_from(w).ok()),
                atmosphere: c.atmosphere.and_then(|a| u8::try_from(a).ok()).filter(|&a| a != 0xFF),
                camera_fx: c.camera_fx.and_then(|a| u8::try_from(a).ok()).filter(|&a| a != 0xFF),
                ..ClusterPaletteEntry::default()
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(c: (f32, f32, f32)) -> ClusterBounds {
        ClusterBounds { x: (c.0 - 1.0, c.0 + 1.0), y: (c.1 - 1.0, c.1 + 1.0), z: (c.2 - 1.0, c.2 + 1.0) }
    }

    fn data(checksum: i32, centroids: &[(f32, f32, f32)], atmospheric: &[Option<u32>]) -> ClusterDataSource {
        let n = centroids.len();
        ClusterDataSource {
            bsp_checksum: checksum,
            centroids: centroids.iter().map(|&(x, y, z)| RealPoint3d { x, y, z }).collect(),
            acoustics: vec![None; n],
            background_sounds: vec![None; n],
            sound_environments: vec![None; n],
            weather: vec![None; n],
            atmospheric: atmospheric.to_vec(),
            camera_fx: vec![Some(0); n],
        }
    }

    #[test]
    fn current_data_indexes_directly_and_stale_data_by_centroid() {
        let b = [bounds((0.0, 0.0, 0.0)), bounds((10.0, 0.0, 0.0))];
        // Centroids listed in the other order: direct indexing and nearest
        // centroid must disagree.
        let d = data(7, &[(10.0, 0.0, 0.0), (0.0, 0.0, 0.0)], &[Some(1), Some(2)]);
        let current = cluster_palettes_build(Some(&d), 7, &b).unwrap();
        assert!(!current.stale);
        assert_eq!(current.clusters.iter().map(|c| c.atmosphere).collect::<Vec<_>>(), [Some(1), Some(2)]);
        let stale = cluster_palettes_build(Some(&d), 8, &b).unwrap();
        assert!(stale.stale);
        assert_eq!(stale.clusters.iter().map(|c| c.atmosphere).collect::<Vec<_>>(), [Some(2), Some(1)]);
        assert_eq!(stale.clusters[0].camera_fx, Some(0));
    }

    #[test]
    fn short_blocks_and_open_bounds_give_none() {
        let b = [bounds((0.0, 0.0, 0.0)), ClusterBounds { x: (f32::MAX, f32::MAX), ..bounds((0.0, 0.0, 0.0)) }];
        // Atmospheric shorter than the centroids: resized with NONE.
        let d = data(1, &[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)], &[Some(3)]);
        let p = cluster_palettes_build(Some(&d), 2, &b).unwrap();
        assert_eq!(p.clusters[0].atmosphere, Some(3));
        assert_eq!(p.clusters[1], ClusterPaletteEntry::default());
        assert!(cluster_palettes_build(None, 2, &b).is_none());
    }
}
