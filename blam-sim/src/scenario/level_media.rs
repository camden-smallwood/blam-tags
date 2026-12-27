//! The water of a level's fog: what debris, drips and bubbles meet at its
//! surface and are slowed by below it.
//!
//! - **Halo CE**: a fog region is water when its `fog` has `is water`; the
//!   surface lies `distance to water plane` behind the fog plane that bounds
//!   the region.
//! - **Halo 2**: a cluster's fog is a medium when its planar fog names a
//!   `global material name` the globals know (0x5054F0).
//! - **Halo 3 on**: water is geometry of its own
//!   ([`WaterVolumes`](crate::physics::water_physics::WaterVolumes)); nothing
//!   is held here.

use std::collections::HashSet;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_fog_halo2::{StructureFog, fog_designator};
use crate::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, Halo1FogRegion};
use crate::scenario::scenario_zone_state::LoadedBsp;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::Halo1StructureEnvironment;
use crate::tag_files::Tags;

/// Fog planes and regions that are water, by cluster. Empty from Halo 3 on.
#[derive(Debug, Default)]
pub struct LevelMedia {
    bsps: Vec<(BspIndex, BspMedia)>,
}

#[derive(Debug)]
enum BspMedia {
    Halo1(CeFogRegions),
    /// By cluster.
    Halo2(Vec<ClusterMedia>),
}

/// What of a Halo 2 cluster is in a medium.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ClusterMedia {
    Dry,
    /// All behind this plane, `n·p < w`.
    Behind([f32; 4]),
    Whole,
}

impl LevelMedia {
    /// The media of `scenario` with `bsps` active. A tag that cannot be read
    /// gives none, with a note.
    pub fn read(scenario: &ScenarioModel, bsps: &[Arc<LoadedBsp>], tags: &Tags) -> Self {
        match scenario.game {
            GameId::HaloCe => {
                let regions = |bsp: &Arc<LoadedBsp>| {
                    let environment = bsp.structure.parts.palettes.halo1.as_ref()?;
                    Some((bsp.index, BspMedia::Halo1(CeFogRegions::read(environment, tags))))
                };
                Self { bsps: bsps.iter().filter_map(regions).collect() }
            }
            GameId::Halo2 => {
                let media = halo2_media(scenario, tags);
                if !media.contains(&true) {
                    return Self::default();
                }
                let clusters = |bsp: &Arc<LoadedBsp>| {
                    let structure = scenario.bsps.get(usize::from(bsp.index))?.structure.as_ref()?;
                    let fog = tags.noted(tags.runtime::<StructureFog>(structure, &()))?;
                    Some((bsp.index, BspMedia::Halo2(halo2_clusters(&fog, &media))))
                };
                Self { bsps: bsps.iter().filter_map(clusters).collect() }
            }
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::default(),
        }
    }

    fn bsp(&self, bsp: BspIndex) -> Option<&BspMedia> {
        self.bsps.iter().find(|(index, _)| *index == bsp).map(|(_, media)| media)
    }

    /// Whether the point, in `cluster`, is under water (Halo CE
    /// `scenario_location_underwater`, tag_test 0x8719D0).
    pub fn in_water(&self, cluster: Option<ClusterReference>, point: [f32; 3]) -> bool {
        let Some(cluster) = cluster else { return false };
        match self.bsp(cluster.bsp) {
            Some(BspMedia::Halo1(regions)) => regions.region_at(cluster.cluster, point).is_some_and(|region| regions.is_water(region)),
            Some(BspMedia::Halo2(clusters)) => match clusters.get(usize::from(cluster.cluster)) {
                Some(ClusterMedia::Behind(plane)) => plane_distance(*plane, point) < 0.0,
                Some(ClusterMedia::Whole) => true,
                Some(ClusterMedia::Dry) | None => false,
            },
            None => false,
        }
    }

    /// Whether the current at the point is water's: what drag and buoyancy
    /// ask. Halo CE answers only in a region that names a weather palette
    /// entry, whatever its fog (0x5E65B0); elsewhere [`Self::in_water`].
    pub fn water_current(&self, cluster: Option<ClusterReference>, point: [f32; 3]) -> bool {
        let no_current = cluster.is_some_and(|cluster| match self.bsp(cluster.bsp) {
            Some(BspMedia::Halo1(regions)) => regions.region_weather(cluster.cluster, point).is_none(),
            Some(BspMedia::Halo2(_)) | None => false,
        });
        !no_current && self.in_water(cluster, point)
    }

    /// First crossing of the segment `from .. from + step` with a water plane
    /// of `cluster`: fraction and normal, turned toward `from`.
    pub fn first_hit(&self, cluster: ClusterReference, from: [f32; 3], step: [f32; 3]) -> Option<(f32, [f32; 3])> {
        let plane = match self.bsp(cluster.bsp)? {
            BspMedia::Halo1(regions) => regions.water_plane(cluster.cluster)?,
            BspMedia::Halo2(clusters) => match clusters.get(usize::from(cluster.cluster))? {
                ClusterMedia::Behind(plane) => *plane,
                ClusterMedia::Whole | ClusterMedia::Dry => return None,
            },
        };
        plane_crossing(plane, from, step)
    }
}

/// Per `planar fog palette` entry of a Halo 2 scenario: whether its fog is a
/// medium.
fn halo2_media(scenario: &ScenarioModel, tags: &Tags) -> Vec<bool> {
    let palette = &scenario.cluster_palettes.planar_fog;
    if palette.iter().all(Option::is_none) {
        return Vec::new();
    }
    let Some(globals) = tags.noted(tags.tag((b"matg", r"globals\globals"))) else { return Vec::new() };
    let materials: HashSet<&str> = globals.root().elements("materials").into_iter().map(|material| material.string_id("name")).filter(|name| !name.is_empty()).collect();
    let is_medium = |fog: &TagReference| {
        tags.noted(tags.tag(fog)).is_some_and(|tag| materials.contains(tag.root().string_id("global material name")))
    };
    palette.iter().map(|fog| fog.as_ref().is_some_and(is_medium)).collect()
}

/// The cluster's planar fog designator names a fog plane of the BSP, or the
/// fog the whole cluster lies in.
fn halo2_clusters(fog: &StructureFog, media: &[bool]) -> Vec<ClusterMedia> {
    let is_medium = |planar: Option<u16>| planar.and_then(|planar| media.get(usize::from(planar))).copied().unwrap_or(false);
    let of_cluster = |&(designator, _): &(i8, i8)| {
        let (planar, plane) = fog_designator(designator, &fog.planes);
        match plane {
            _ if !is_medium(planar) => ClusterMedia::Dry,
            Some(plane) => ClusterMedia::Behind([plane.i, plane.j, plane.k, plane.d]),
            None => ClusterMedia::Whole,
        }
    };
    fog.clusters.iter().map(of_cluster).collect()
}

/// Halo CE's fog regions of one BSP.
#[derive(Debug)]
pub(super) struct CeFogRegions {
    environment: Arc<Halo1StructureEnvironment>,
    /// Per region: how far behind its fog plane the water begins. `None`: its
    /// fog is not water.
    water: Vec<Option<f32>>,
}

impl CeFogRegions {
    pub(super) fn read(environment: &Arc<Halo1StructureEnvironment>, tags: &Tags) -> Self {
        let water = |region: &Halo1FogRegion| {
            let fog = environment.fogs.get(usize::from(region.fog_palette?))?.as_ref()?;
            let tag = tags.noted(tags.tag(fog))?;
            let root = tag.root();
            root.has_flag("flags", "is water").then(|| root.real("distance to water plane"))
        };
        Self { water: environment.fog_regions.iter().map(water).collect(), environment: Arc::clone(environment) }
    }

    fn is_water(&self, region: u16) -> bool {
        self.water_depth(region).is_some()
    }

    fn water_depth(&self, region: u16) -> Option<f32> {
        self.water.get(usize::from(region)).copied().flatten()
    }

    /// The fog plane that cuts the cluster, moved back to the water's surface
    /// where the fog behind it is water, and the region behind it.
    fn bounding_plane(&self, plane: u16) -> Option<([f32; 4], u16)> {
        let plane = self.environment.fog_planes.get(usize::from(plane))?;
        let region = plane.front_region?;
        let [a, b, c, d] = plane.plane;
        Some(([a, b, c, d - self.water_depth(region).unwrap_or(0.0)], region))
    }

    /// The region the point is in (`scenario_fog_region_index_from_location`,
    /// tag_test 0x870B20): the cluster's, or in a cluster cut by a fog plane
    /// the plane's where the point is behind it.
    fn region_at(&self, cluster: u16, point: [f32; 3]) -> Option<u16> {
        match self.environment.clusters.get(usize::from(cluster))?.fog {
            Halo1ClusterFog::None => None,
            Halo1ClusterFog::Region(region) => Some(region),
            Halo1ClusterFog::Plane(plane) => {
                let (plane, region) = self.bounding_plane(plane)?;
                (plane_distance(plane, point) < 0.0).then_some(region)
            }
        }
    }

    /// The weather palette entry the point's own region names.
    fn region_weather(&self, cluster: u16, point: [f32; 3]) -> Option<u16> {
        let region = self.region_at(cluster, point)?;
        self.environment.fog_regions.get(usize::from(region))?.weather_palette
    }

    /// The weather palette entry at the point (0x5E65B0): its region's, else
    /// its cluster's.
    pub(super) fn weather_at(&self, cluster: u16, point: [f32; 3]) -> Option<u16> {
        self.region_weather(cluster, point).or_else(|| self.environment.clusters.get(usize::from(cluster))?.weather)
    }

    /// The water's surface in the cluster.
    fn water_plane(&self, cluster: u16) -> Option<[f32; 4]> {
        let Halo1ClusterFog::Plane(plane) = self.environment.clusters.get(usize::from(cluster))?.fog else { return None };
        let (plane, region) = self.bounding_plane(plane)?;
        self.is_water(region).then_some(plane)
    }
}

fn plane_distance([a, b, c, w]: [f32; 4], point: [f32; 3]) -> f32 {
    a * point[0] + b * point[1] + c * point[2] - w
}

/// Where the segment `from .. from + step` crosses the plane `n·p = w`, as
/// `collision_test_vector` tests a medium (Halo 2 0x503440): the fraction, and
/// the normal turned toward `from`.
fn plane_crossing([a, b, c, w]: [f32; 4], from: [f32; 3], step: [f32; 3]) -> Option<(f32, [f32; 3])> {
    let distance = plane_distance([a, b, c, w], from);
    let along = a * step[0] + b * step[1] + c * step[2];
    if (distance > 0.0) == (along > 0.0) || along.abs() <= distance.abs() || along.abs() < 0.0001 {
        return None;
    }
    let normal = if distance < 0.0 { [-a, -b, -c] } else { [a, b, c] };
    Some((-distance / along, normal))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::scenario_fog_halo2::FogPlane;
    use crate::scenario::scenario_level_assembly_halo1::{Halo1Cluster, Halo1FogPlane};
    use blam_tags::math::RealPlane3d;

    fn at(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    #[test]
    fn a_water_plane_is_met_where_the_step_crosses_it() {
        let water = [0.0, 0.0, 1.0, 2.0];
        assert_eq!(plane_crossing(water, [0.0, 0.0, 3.0], [0.0, 0.0, -2.0]), Some((0.5, [0.0, 0.0, 1.0])));
        assert_eq!(plane_crossing(water, [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]), Some((0.5, [0.0, 0.0, -1.0])), "from below");
        assert_eq!(plane_crossing(water, [0.0, 0.0, 3.0], [0.0, 0.0, -0.5]), None, "ends short");
        assert_eq!(plane_crossing(water, [0.0, 0.0, 3.0], [1.0, 0.0, 0.0]), None, "stays above");
    }

    /// Halo 2: a designator with bit 7 names a fog plane, one without the fog
    /// of the whole cluster; a fog without a material is no medium.
    #[test]
    fn halo2_media_follow_the_designator() {
        let plane = |planar_fog, d| FogPlane { planar_fog, plane: RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d } };
        let fog = StructureFog { clusters: vec![(-128, 0), (-127, 1), (0, -1), (1, -1), (-1, -1)], planes: vec![plane(0, 2.0), plane(1, 5.0)], sky_owners: Vec::new() };
        let media = LevelMedia { bsps: vec![(0, BspMedia::Halo2(halo2_clusters(&fog, &[true, false])))] };
        let wet = |cluster, z| media.in_water(Some(at(cluster)), [0.0, 0.0, z]);
        assert!(wet(0, 1.0) && !wet(0, 3.0), "cut by the plane at 2");
        assert!(wet(2, 9.0), "all of the cluster");
        assert!(!wet(1, 1.0) && !wet(3, 1.0) && !wet(4, 1.0));
        assert!(media.first_hit(at(0), [0.0, 0.0, 3.0], [0.0, 0.0, -2.0]).is_some());
        assert!(media.first_hit(at(1), [0.0, 0.0, 6.0], [0.0, 0.0, -2.0]).is_none());
    }

    /// Halo CE: the water begins behind the fog's plane, and slows only where
    /// its region names a weather entry, which also wins over the cluster's.
    #[test]
    fn halo_ce_water_lies_behind_the_fog_plane() {
        let environment = Halo1StructureEnvironment {
            clusters: vec![
                Halo1Cluster { fog: Halo1ClusterFog::Plane(0), weather: Some(4), ..Halo1Cluster::default() },
                Halo1Cluster { fog: Halo1ClusterFog::Region(1), weather: Some(4), ..Halo1Cluster::default() },
            ],
            fog_planes: vec![Halo1FogPlane { front_region: Some(0), plane: [0.0, 0.0, 1.0, 2.0] }],
            fog_regions: vec![Halo1FogRegion { fog_palette: Some(0), weather_palette: Some(7) }, Halo1FogRegion { fog_palette: Some(0), weather_palette: None }],
            ..Halo1StructureEnvironment::default()
        };
        let regions = CeFogRegions { environment: Arc::new(environment), water: vec![Some(0.5); 2] };
        assert_eq!((regions.weather_at(0, [0.0; 3]), regions.weather_at(0, [0.0, 0.0, 1.8])), (Some(7), Some(4)));
        assert_eq!(regions.weather_at(1, [0.0; 3]), Some(4));
        let media = LevelMedia { bsps: vec![(0, BspMedia::Halo1(regions))] };
        let wet = |cluster, z| media.in_water(Some(at(cluster)), [0.0, 0.0, z]);
        assert!(wet(0, 1.4) && !wet(0, 1.8), "the surface is at 1.5");
        assert!(media.water_current(Some(at(0)), [0.0; 3]));
        assert!(wet(1, 9.0) && !media.water_current(Some(at(1)), [0.0; 3]));
        assert_eq!(media.first_hit(at(0), [0.0, 0.0, 2.5], [0.0, 0.0, -2.0]).map(|hit| hit.0), Some(0.5));
        assert!(media.first_hit(at(1), [0.0, 0.0, 2.5], [0.0, 0.0, -2.0]).is_none());
    }
}
