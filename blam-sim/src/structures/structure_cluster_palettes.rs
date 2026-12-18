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
    nearest_of(bounds.centre(), centroids.iter().enumerate().filter(|(_, p)| p.x < 1.8e19 && p.y < 1.8e19 && p.z < 1.8e19))
}

/// Halo 2's nearest-centroid search (`structure_bsp_postprocess`,
/// `halo2_tag_test` `0x4C0210`; tool `0x6ACF30`): the cluster's bounds
/// centre against every centroid, with neither of Halo 3's tests (no
/// centroid bound, no open-bounds cluster).
fn nearest_centroid_halo2(bounds: &ClusterBounds, centroids: &[RealPoint3d]) -> Option<u32> {
    nearest_of(bounds.centre(), centroids.iter().enumerate())
}

/// The first of `centroids` (with their indices) at the strictly smallest
/// squared distance from `c`, summed y, x, z as both titles do.
fn nearest_of<'a>(c: RealPoint3d, centroids: impl Iterator<Item = (usize, &'a RealPoint3d)>) -> Option<u32> {
    let mut best = f32::MAX;
    let mut found = None;
    for (i, p) in centroids {
        let d = (p.y - c.y) * (p.y - c.y) + (p.x - c.x) * (p.x - c.x) + (p.z - c.z) * (p.z - c.z);
        if best > d {
            best = d;
            found = Some(i as u32);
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
    Some(build_cluster_palettes(data, stale, bounds, nearest_centroid))
}

/// Halo 2's build of one BSP's cluster selections at load
/// (`structure_bsp_postprocess`, `halo2_tag_test` `0x4C0210`; tool
/// `0x6ACF30` runs the same code): as [`cluster_palettes_build`], with
/// `stale` decided by the caller (Halo 2 compares the element with the
/// scenario BSP at the element's own index, `0x4BC710`) and the nearest
/// centroid found among all of them ([`nearest_centroid_halo2`]).
pub fn halo2_cluster_palettes_build(data: &ClusterDataSource, stale: bool, bounds: &[ClusterBounds]) -> ClusterPalettes {
    build_cluster_palettes(data, stale, bounds, nearest_centroid_halo2)
}

fn build_cluster_palettes(data: &ClusterDataSource, stale: bool, bounds: &[ClusterBounds], nearest: fn(&ClusterBounds, &[RealPoint3d]) -> Option<u32>) -> ClusterPalettes {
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
            let source = if stale { nearest(b, &data.centroids) } else { Some(c as u32) };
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
    ClusterPalettes { stale, clusters }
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
/// All six selections come from
/// [`ScenarioClusterData`](crate::scenario::scenario::ScenarioClusterData)
/// (acoustics, background sound, sound environment, weather, atmosphere,
/// camera fx), the same arrays the raw readers ([`read_cluster_data`])
/// return, so a consumer never reads a false NONE for a cluster's audio
/// (acoustics.md #1: an all-NONE sound slot looks right and plays nothing).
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
        let widen = |v: &[Option<u16>]| v.iter().map(|i| i.map(u32::from)).collect::<Vec<_>>();
        ClusterDataSource {
            bsp_checksum: d.bsp_checksum,
            centroids: d.centroids.clone(),
            acoustics: widen(&d.acoustics),
            background_sounds: widen(&d.background_sounds),
            sound_environments: widen(&d.sound_environments),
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

/// One per-cluster palette a game's Sapien paints (the union over the
/// games; [`Self::of_game`] lists each game's, from the census):
/// - Halo CE "Cluster properties": Fog, Background sound, Sound
///   environment, Weather (`haloce.md` §3.3), the sbsp clusters' `fog`,
///   `background sound`, `sound environment`, `weather`;
/// - Halo 2 "Cluster palettes": Background sound, Sound environment,
///   Weather, Atmospheric fog (`halo2.md` §3.2), the sbsp clusters'
///   `background sound`, `sound environment`, `weather`, `scenario
///   atmospheric fog index`;
/// - Halo 3, ODST, Reach: Acoustics, Weather, Atmosphere, CameraFX
///   (`halo3.md` §3.1, `halo3odst.md` §3.1, `haloreach.md` §3.1), the
///   scenario's `scenario cluster data`;
/// - Halo 4 and H2AMP: Acoustics, Atmosphere, CameraFX (`halo4.md` §3.2,
///   `halo2amp.md` §3.2).
///
/// (The plan's C14 row lists "H2+ acoustics / weather / atmosphere /
/// camera FX"; the Halo 2 census names Halo 2's own four, which this
/// follows.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ClusterPaletteKind {
    Fog,
    BackgroundSound,
    SoundEnvironment,
    Weather,
    AtmosphericFog,
    Acoustics,
    Atmosphere,
    CameraFx,
}

impl ClusterPaletteKind {
    pub const ALL: [ClusterPaletteKind; 8] = [
        ClusterPaletteKind::Fog,
        ClusterPaletteKind::BackgroundSound,
        ClusterPaletteKind::SoundEnvironment,
        ClusterPaletteKind::Weather,
        ClusterPaletteKind::AtmosphericFog,
        ClusterPaletteKind::Acoustics,
        ClusterPaletteKind::Atmosphere,
        ClusterPaletteKind::CameraFx,
    ];

    /// The palettes `game`'s Sapien paints, in its hierarchy's order.
    pub fn of_game(game: GameId) -> &'static [ClusterPaletteKind] {
        use ClusterPaletteKind::*;
        match game {
            GameId::HaloCe => &[Fog, BackgroundSound, SoundEnvironment, Weather],
            GameId::Halo2 => &[BackgroundSound, SoundEnvironment, Weather, AtmosphericFog],
            GameId::Halo3 | GameId::Halo3Odst => &[Acoustics, Weather, Atmosphere, CameraFx],
            GameId::HaloReach => &[Acoustics, Atmosphere, CameraFx, Weather],
            GameId::Halo4 | GameId::Halo2Amp => &[Acoustics, Atmosphere, CameraFx],
            _ => &[],
        }
    }

    /// Its slot in a per-cluster row ([`Self::ALL`] order).
    pub fn slot(self) -> usize {
        self as usize
    }

    /// The palette's name, as Sapien's hierarchy shows it.
    pub fn label(self) -> &'static str {
        match self {
            ClusterPaletteKind::Fog => "Fog",
            ClusterPaletteKind::BackgroundSound => "Background sound",
            ClusterPaletteKind::SoundEnvironment => "Sound environment",
            ClusterPaletteKind::Weather => "Weather",
            ClusterPaletteKind::AtmosphericFog => "Atmospheric fog",
            ClusterPaletteKind::Acoustics => "Acoustics",
            ClusterPaletteKind::Atmosphere => "Atmosphere",
            ClusterPaletteKind::CameraFx => "CameraFX",
        }
    }

    /// The colouring's name in the colouring lists.
    pub fn colouring_label(self) -> &'static str {
        match self {
            ClusterPaletteKind::Fog => "Cluster palette: Fog",
            ClusterPaletteKind::BackgroundSound => "Cluster palette: Background sound",
            ClusterPaletteKind::SoundEnvironment => "Cluster palette: Sound environment",
            ClusterPaletteKind::Weather => "Cluster palette: Weather",
            ClusterPaletteKind::AtmosphericFog => "Cluster palette: Atmospheric fog",
            ClusterPaletteKind::Acoustics => "Cluster palette: Acoustics",
            ClusterPaletteKind::Atmosphere => "Cluster palette: Atmosphere",
            ClusterPaletteKind::CameraFx => "Cluster palette: CameraFX",
        }
    }

    /// The key [`Self::key`] gives back, for the level shot's
    /// `BABOON_LEVEL_COLOUR` and the hierarchy.
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_key(key: &str) -> Option<ClusterPaletteKind> {
        Self::ALL.into_iter().find(|k| k.key() == key)
    }

    /// A short key: `fog`, `background_sound`, `sound_environment`,
    /// `weather`, `atmospheric_fog`, `acoustics`, `atmosphere`, `camera_fx`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn key(self) -> &'static str {
        match self {
            ClusterPaletteKind::Fog => "fog",
            ClusterPaletteKind::BackgroundSound => "background_sound",
            ClusterPaletteKind::SoundEnvironment => "sound_environment",
            ClusterPaletteKind::Weather => "weather",
            ClusterPaletteKind::AtmosphericFog => "atmospheric_fog",
            ClusterPaletteKind::Acoustics => "acoustics",
            ClusterPaletteKind::Atmosphere => "atmosphere",
            ClusterPaletteKind::CameraFx => "camera_fx",
        }
    }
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

    /// Halo 2 (`0x4C0210`): the caller's staleness decides, and the
    /// nearest centroid is searched among all of them: a centroid past
    /// Halo 3's 1.8e19 bound and a cluster with open bounds both match.
    #[test]
    fn halo2_matches_every_centroid_and_every_cluster() {
        // Cluster 1's bounds hold `f32::MAX` but centre on the origin.
        let b = [bounds((1.82e19, 0.0, 0.0)), ClusterBounds { x: (-f32::MAX, f32::MAX), ..bounds((0.0, 0.0, 0.0)) }];
        let d = data(1, &[(1.82e19, 0.0, 0.0), (5.0, 0.0, 0.0)], &[Some(3), Some(4)]);
        let h3 = cluster_palettes_build(Some(&d), 2, &b).unwrap();
        assert_eq!(h3.clusters.iter().map(|c| c.source).collect::<Vec<_>>(), [Some(1), None]);
        let h2 = halo2_cluster_palettes_build(&d, true, &b);
        assert_eq!(h2.clusters.iter().map(|c| c.source).collect::<Vec<_>>(), [Some(0), Some(1)]);
        assert_eq!(h2.clusters[0].atmosphere, Some(3));
        // Not stale: each cluster takes its own element, whatever the
        // checksum.
        let current = halo2_cluster_palettes_build(&d, false, &[b[1], b[0]]);
        assert_eq!(current.clusters.iter().map(|c| c.source).collect::<Vec<_>>(), [Some(0), Some(1)]);
        // No centroids: every cluster NONE.
        assert!(halo2_cluster_palettes_build(&data(1, &[], &[]), true, &b).clusters.iter().all(|c| *c == ClusterPaletteEntry::default()));
    }

    /// acoustics.md #1: the three sound selections pass through like the
    /// other three, so a painted cluster never reads as NONE.
    #[test]
    fn sound_selections_pass_through() {
        let b = [bounds((0.0, 0.0, 0.0)), bounds((10.0, 0.0, 0.0))];
        let mut d = data(3, &[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)], &[None, None]);
        d.acoustics = vec![Some(4), None];
        d.background_sounds = vec![Some(1), Some(2)];
        d.sound_environments = vec![None, Some(5)];
        let p = cluster_palettes_build(Some(&d), 3, &b).unwrap();
        assert_eq!(p.clusters.iter().map(|c| (c.acoustics, c.background_sound, c.sound_environment)).collect::<Vec<_>>(), [(Some(4), Some(1), None), (None, Some(2), Some(5))]);
    }
}

// ---------------------------------------------------------------------------
// The cluster palette table the debug views and the clusters card read: every
// active cluster's entry of each palette, as the game reads it (Halo CE /
// Halo 2 from each sbsp's `clusters`, Halo 3 on from the scenario's cluster
// data by `cluster_palettes_build`, with all six per-cluster blocks, as
// `cluster_palettes` also carries them).

/// The palettes a row holds, one slot per [`ClusterPaletteKind`].
pub const PALETTE_SLOTS: usize = ClusterPaletteKind::ALL.len();

/// One cluster's palette entries, by [`ClusterPaletteKind::slot`]; `None` is
/// NONE (unpainted) or a palette the game does not have.
pub type ClusterPaletteRow = [Option<u32>; PALETTE_SLOTS];

/// One active BSP's rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BspPaletteRows {
    pub bsp: crate::scenario::scenario_constants::BspIndex,
    /// Halo 3 on: the scenario's cluster data was stale for this BSP, so
    /// clusters took the element of the nearest centroid (tool's rule).
    pub stale: bool,
    /// Per cluster, in the BSP's order.
    pub clusters: Vec<ClusterPaletteRow>,
}

/// Every active cluster's palette entries, and the entries' names.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterPaletteTable {
    pub game: Option<GameId>,
    pub bsps: Vec<BspPaletteRows>,
    /// Per palette slot: the entries' names, in palette order, where read
    /// (an entry past the list is shown by its index).
    pub names: [Vec<String>; PALETTE_SLOTS],
    /// What could not be read, for the card and the log.
    pub notes: Vec<String>,
    /// Whether the table was read with a tag provider (Halo CE and Halo 2
    /// need one for their sbsp palettes; without, only the engine model's
    /// weather is known).
    pub with_provider: bool,
}

/// How many clusters take each entry of one palette, and how many take
/// none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PaletteCounts {
    pub entries: std::collections::BTreeMap<u32, usize>,
    pub unpainted: usize,
}

impl ClusterPaletteTable {
    /// The entry of `kind` that cluster `c` takes.
    pub fn entry(&self, c: crate::structures::structure_bsp_constants::ClusterReference, kind: ClusterPaletteKind) -> Option<u32> {
        self.row(c).and_then(|row| row[kind.slot()])
    }

    /// Cluster `c`'s row.
    pub fn row(&self, c: crate::structures::structure_bsp_constants::ClusterReference) -> Option<&ClusterPaletteRow> {
        self.bsps.iter().find(|b| b.bsp == c.bsp)?.clusters.get(usize::from(c.cluster))
    }

    /// Every cluster and its row.
    pub fn clusters(&self) -> impl Iterator<Item = (crate::structures::structure_bsp_constants::ClusterReference, &ClusterPaletteRow)> + '_ {
        self.bsps
            .iter()
            .flat_map(|b| b.clusters.iter().enumerate().map(move |(c, row)| (crate::structures::structure_bsp_constants::ClusterReference { bsp: b.bsp, cluster: c as u16 }, row)))
    }

    /// How many clusters take each entry of `kind`.
    pub fn counts(&self, kind: ClusterPaletteKind) -> PaletteCounts {
        let mut out = PaletteCounts::default();
        for (_, row) in self.clusters() {
            match row[kind.slot()] {
                Some(e) => *out.entries.entry(e).or_default() += 1,
                None => out.unpainted += 1,
            }
        }
        out
    }

    /// The clusters that take no entry of `kind`.
    pub fn unpainted(&self, kind: ClusterPaletteKind) -> Vec<crate::structures::structure_bsp_constants::ClusterReference> {
        self.clusters().filter(|(_, row)| row[kind.slot()].is_none()).map(|(c, _)| c).collect()
    }

    /// Entry `index` of `kind` as the card names it.
    pub fn entry_name(&self, kind: ClusterPaletteKind, index: u32) -> String {
        match self.names[kind.slot()].get(index as usize).filter(|n| !n.is_empty()) {
            Some(name) => format!("{index}: {name}"),
            None => format!("{index}"),
        }
    }

    /// The table of `level`'s active BSPs. `provider` reads the Halo CE and
    /// Halo 2 sbsps (and Halo 2's scenario, for its atmospheric fog names);
    /// without one those games fall back to the engine model's per-cluster
    /// weather. Halo 3 on read the level, and with a provider the sbsp of a
    /// BSP the scenario's cluster data has no element for (its stored sound
    /// selections).
    pub fn read(level: &crate::scenario::scenario_zone_state::Level, provider: Option<&crate::tag_files::BackendTags>) -> ClusterPaletteTable {
        let game = level.scenario.game;
        let mut table = ClusterPaletteTable { game: Some(game), with_provider: provider.is_some(), ..Default::default() };
        match game {
            GameId::HaloCe | GameId::Halo2 => {
                for b in &level.bsps {
                    let reference = level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.as_ref());
                    let read = match (provider, reference) {
                        (Some(p), Some(r)) => match p.read_reference(r) {
                            Ok(tag) => Some(read_sbsp_palettes(game, tag.root())),
                            Err(error) => {
                                table.notes.push(format!("BSP {}: {} would not read: {error}", b.index, r.path));
                                None
                            }
                        },
                        _ => None,
                    };
                    match read {
                        Some((clusters, names)) => {
                            for (slot, list) in names.into_iter().enumerate() {
                                if table.names[slot].is_empty() {
                                    table.names[slot] = list;
                                }
                            }
                            table.bsps.push(BspPaletteRows { bsp: b.index, stale: false, clusters });
                        }
                        None => table.bsps.push(BspPaletteRows { bsp: b.index, stale: false, clusters: model_rows(b) }),
                    }
                }
                if table.with_provider && game == GameId::Halo2 {
                    let path = level.scenario.path.clone();
                    if let Some(p) = provider
                        && let Ok(tag) = p.read_tag("scenario", &path)
                    {
                        table.names[ClusterPaletteKind::AtmosphericFog.slot()] = palette_names(tag.root(), "atmospheric fog palette");
                    }
                } else if !table.with_provider {
                    table.notes.push("Read without the kit's tags: only each cluster's weather (and Halo 2's atmospheric fog) is known.".to_owned());
                }
            }
            _ => {
                for b in &level.bsps {
                    let data = level.scenario.cluster_data.get(usize::from(b.index));
                    let (stale, mut clusters, from_scenario) = cluster_data_rows(data, b);
                    // No scenario element: tool leaves the sbsp's own sound
                    // selections, which the engine model does not carry, so
                    // read them from the sbsp (spec §5.1).
                    let reference = level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.as_ref());
                    if !from_scenario
                        && let Some(p) = provider
                        && let Some(r) = reference
                    {
                        match p.read_reference(r) {
                            Ok(tag) => stored_sound_slots(tag.root(), &mut clusters),
                            Err(error) => table.notes.push(format!("BSP {}: {} would not read for its stored sound selections: {error}", b.index, r.path)),
                        }
                    }
                    table.bsps.push(BspPaletteRows { bsp: b.index, stale, clusters });
                }
                let file = |r: &blam_tags_definitions::runtime::TagReference| r.path.rsplit('\\').next().unwrap_or(&r.path).to_owned();
                table.names[ClusterPaletteKind::Weather.slot()] = level.scenario.weather_palette.iter().map(file).collect();
                table.names[ClusterPaletteKind::Atmosphere.slot()] = level.scenario.atmosphere_palette.iter().map(file).collect();
                table.names[ClusterPaletteKind::CameraFx.slot()] = level.scenario.camera_fx_palette.iter().map(file).collect();
                // Acoustics names: not on the engine model ([U] until a reader
                // keeps the acoustics palette); entries show by index.
            }
        }
        table
    }
}

/// A NONE-able index as read: negative is NONE.
fn index_of(v: Option<i128>) -> Option<u32> {
    v.and_then(|v| u32::try_from(v).ok())
}

/// The names of `block`'s elements (`name`), in order.
fn palette_names(root: TagStruct<'_>, block: &str) -> Vec<String> {
    let Some(block) = root.field(block).and_then(|f| f.as_block()) else { return Vec::new() };
    block.iter().map(|e| e.read_string("name").unwrap_or_default()).collect()
}

/// The sbsp's per-cluster palette fields (Halo CE: `fog`, `background
/// sound`, `sound environment`, `weather`; Halo 2: `background sound`,
/// `sound environment`, `weather`, `scenario atmospheric fog index`), and
/// the sbsp palettes' names.
pub fn read_sbsp_palettes(game: GameId, root: TagStruct<'_>) -> (Vec<ClusterPaletteRow>, [Vec<String>; PALETTE_SLOTS]) {
    use ClusterPaletteKind::*;
    let fields: &[(ClusterPaletteKind, &str)] = match game {
        GameId::HaloCe => &[(Fog, "fog"), (BackgroundSound, "background sound"), (SoundEnvironment, "sound environment"), (Weather, "weather")],
        GameId::Halo2 => &[
            (BackgroundSound, "background sound"),
            (SoundEnvironment, "sound environment"),
            (Weather, "weather"),
            (AtmosphericFog, "scenario atmospheric fog index"),
        ],
        _ => &[],
    };
    let rows = root
        .field("clusters")
        .and_then(|f| f.as_block())
        .map(|clusters| {
            clusters
                .iter()
                .map(|cluster| {
                    let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
                    for &(kind, field) in fields {
                        row[kind.slot()] = index_of(cluster.read_int_any(field));
                    }
                    row
                })
                .collect()
        })
        .unwrap_or_default();
    let mut names: [Vec<String>; PALETTE_SLOTS] = Default::default();
    let palettes: &[(ClusterPaletteKind, &str)] = match game {
        GameId::HaloCe => &[
            (Fog, "fog palette"),
            (BackgroundSound, "background sound palette"),
            (SoundEnvironment, "sound environment palette"),
            (Weather, "weather palette"),
        ],
        GameId::Halo2 => &[(BackgroundSound, "background sound palette"), (SoundEnvironment, "sound environment palette"), (Weather, "weather palette")],
        _ => &[],
    };
    for &(kind, block) in palettes {
        names[kind.slot()] = palette_names(root, block);
    }
    (rows, names)
}

/// Without the sbsp: the engine model's per-cluster weather (Halo CE and
/// Halo 2 read it from the sbsp's `weather`) and Halo 2's atmospheric fog.
fn model_rows(b: &crate::scenario::scenario_zone_state::LoadedBsp) -> Vec<ClusterPaletteRow> {
    b.structure
        .clusters
        .iter()
        .map(|c| {
            let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
            row[ClusterPaletteKind::Weather.slot()] = c.weather.and_then(|w| u32::try_from(w).ok());
            if b.structure.game == GameId::Halo2 {
                // The model's `atmosphere` is Halo 2's `scenario atmospheric fog index`.
                row[ClusterPaletteKind::AtmosphericFog.slot()] = c.atmosphere.and_then(|a| u32::try_from(a).ok());
            }
            row
        })
        .collect()
}

/// The sbsp clusters' stored sound selections, into `rows` (Halo 3 on, for
/// a BSP with no `scenario cluster data` element, where tool leaves the
/// sbsp as it is). Every gen3 sbsp `clusters` element stores `acoustics`
/// (definitions: `halo3_mcc`, `halo3odst_mcc`, `haloreach_mcc`,
/// `halo4_mcc`, `halo2amp_mcc` `scenario_structure_bsp` → `clusters`);
/// Halo 3 and ODST also store `background sound` and `sound environment`.
/// These index the **sbsp's** own `acoustics palette` (and Halo 3 / ODST
/// `background sound palette`, `sound environment palette`), not the
/// scenario's, as this table's weather, atmosphere and camera fx do in the
/// same case. Loose kit sbsps hold NONE here (Reach `forge_halo`: every
/// cluster's `acoustics` is −1, reach-cluster-defaults.md).
fn stored_sound_slots(sbsp: TagStruct<'_>, rows: &mut [ClusterPaletteRow]) {
    use ClusterPaletteKind::*;
    let Some(clusters) = sbsp.field("clusters").and_then(|f| f.as_block()) else { return };
    for (row, cluster) in rows.iter_mut().zip(clusters.iter()) {
        row[Acoustics.slot()] = index_of(cluster.read_int_any("acoustics"));
        row[BackgroundSound.slot()] = index_of(cluster.read_int_any("background sound"));
        row[SoundEnvironment.slot()] = index_of(cluster.read_int_any("sound environment"));
    }
}

/// Halo 3 on: each cluster's element of the scenario's cluster data, by
/// tool's rule (`cluster_palettes_build`), with all six per-cluster blocks
/// (as the engine's `cluster_palettes` adapter does). With no element
/// for the BSP, the sbsp's stored atmosphere, camera fx and weather (as
/// tool leaves them); its stored sound selections need the sbsp tag
/// ([`stored_sound_slots`]). The third value: whether the rows came from
/// the scenario's element.
fn cluster_data_rows(data: Option<&crate::scenario::scenario::ScenarioClusterData>, b: &crate::scenario::scenario_zone_state::LoadedBsp) -> (bool, Vec<ClusterPaletteRow>, bool) {
    use ClusterPaletteKind::*;
    let bounds: Vec<ClusterBounds> = b
        .structure
        .clusters
        .iter()
        .map(|c| ClusterBounds { x: (c.bounds[0].lower, c.bounds[0].upper), y: (c.bounds[1].lower, c.bounds[1].upper), z: (c.bounds[2].lower, c.bounds[2].upper) })
        .collect();
    let widen = |v: &[Option<u16>]| v.iter().map(|i| i.map(u32::from)).collect::<Vec<_>>();
    let source = data.filter(|d| !d.centroids.is_empty()).map(|d| ClusterDataSource {
        bsp_checksum: d.bsp_checksum,
        centroids: d.centroids.clone(),
        acoustics: widen(&d.acoustics),
        background_sounds: widen(&d.background_sounds),
        sound_environments: widen(&d.sound_environments),
        weather: widen(&d.weather),
        atmospheric: widen(&d.atmosphere),
        camera_fx: widen(&d.camera_fx),
    });
    match cluster_palettes_build(source.as_ref(), b.structure.import_checksum as i32, &bounds) {
        Some(built) => {
            let rows = built
                .clusters
                .iter()
                .map(|e| {
                    let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
                    row[Acoustics.slot()] = e.acoustics;
                    row[BackgroundSound.slot()] = e.background_sound;
                    row[SoundEnvironment.slot()] = e.sound_environment;
                    row[Weather.slot()] = e.weather;
                    row[Atmosphere.slot()] = e.atmosphere.map(u32::from);
                    row[CameraFx.slot()] = e.camera_fx.map(u32::from);
                    row
                })
                .collect();
            (built.stale, rows, true)
        }
        None => {
            let stored = |v: Option<i16>| v.and_then(|i| u32::try_from(i).ok());
            let rows = b
                .structure
                .clusters
                .iter()
                .map(|c| {
                    let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
                    row[Weather.slot()] = stored(c.weather);
                    // Stored as bytes: 0xFF is NONE.
                    row[Atmosphere.slot()] = stored(c.atmosphere).filter(|&a| a != 0xFF);
                    row[CameraFx.slot()] = stored(c.camera_fx).filter(|&a| a != 0xFF);
                    row
                })
                .collect();
            (false, rows, false)
        }
    }
}
