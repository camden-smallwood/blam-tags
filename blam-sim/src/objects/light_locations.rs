//! Where a level's lights are, and which of them a view collects: the
//! cluster a light is located in (Ares `objects/lights.cpp:1390`,
//! `light_reconnect_to_map`), the clusters its bounding sphere lists it in
//! (`cluster_partition_reconnect`), and the visible clusters' lights
//! (Ares `visibility/visibility_collection_objects.cpp:189`).

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, length, minus, plus_scaled, unit_or_unchanged};

use crate::game::game_rules::GameRules;
use crate::objects::objects::sphere_contact_cluster;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::cluster_partitions::{
    MAXIMUM_CLUSTERS_PER_OBJECT, ObjectLocationRetry, engine_point, object_stored_location, structure_clusters_in_sphere,
};
use crate::structures::structure_bsp_constants::ClusterReference;

/// The object an attached light (or an effect's) hangs on, by its ultimate
/// parent, since a child keeps no location of its own: the parent's sphere
/// and position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightOwner {
    pub sphere: BoundingSphere,
    pub position: [f32; 3],
}

/// The cluster `owner`'s stored location names in `level`
/// ([`object_stored_location`]).
pub(super) fn owner_cluster(level: &Level, owner: &LightOwner) -> Option<ClusterReference> {
    let retry = ObjectLocationRetry::for_game(level.scenario.game);
    let contact = |centre: [f32; 3], radius: f32| sphere_contact_cluster(&level.collision, level.active, centre, radius);
    object_stored_location(
        retry,
        retry.finds_by_contact().then_some(&contact as &dyn Fn([f32; 3], f32) -> Option<ClusterReference>),
        &|p| level.cluster_at(p),
        &owner.sphere,
        owner.position,
    )
}

/// The first step of a scenario light's march toward its target.
const LIGHT_MARCH_FIRST_STEP: f32 = 0.001;
/// The longest step of that march.
const LIGHT_MARCH_LONGEST_STEP: f32 = 0.1;

/// The first point inside the world on the way from a scenario light to its
/// target, and how far along it is (`light_find_valid_point`, Ares
/// `lights.cpp:624`; Halo 2 Sapien `0x9F58C0`, and inlined in
/// `light_reconnect_to_map`: Halo 3 Sapien `0x1409672D0`, ODST Sapien
/// `0x140A03F60`, MCC Reach `0x1410A0680`, MCC Halo 4 `0x1412FB0C0`): the
/// light's own position first, then steps that double from 0.001 up to 0.1,
/// while short of the target.
pub fn light_find_valid_point(locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>, position: [f32; 3], target: [f32; 3]) -> Option<([f32; 3], f32)> {
    let delta = minus(target, position);
    let distance = length(delta);
    let toward = unit_or_unchanged(delta);
    let (mut offset, mut step) = (0.0f32, LIGHT_MARCH_FIRST_STEP);
    while offset < distance {
        let point = plus_scaled(position, toward, offset);
        if locate(point).is_some() {
            return Some((point, offset));
        }
        offset += step;
        step = (step * 2.0).min(LIGHT_MARCH_LONGEST_STEP);
    }
    None
}

/// The radius of the sphere a light is last looked for with.
const LIGHT_CONTACT_RADIUS: f32 = 0.01;

/// Where a light is looked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightSearch {
    /// Its own point: its position, or the point its march found.
    pub point: [f32; 3],
    /// Its bounding sphere.
    pub bounds: BoundingSphere,
    /// Whether, its point being in no cluster, it takes its owner's
    /// location, or an ownerless one its bounds' centre's. Halo 2, Halo 3,
    /// ODST and Halo 4 deny that to a light that casts shadows.
    pub falls_back: bool,
    pub owner: Option<LightOwner>,
    /// How far its `light` tag reaches past its bounds' centre along its
    /// forward: the last point Halo 4 looks for it at. None for a light with
    /// no tag, and in the games that never look there.
    pub end: Option<[f32; 3]>,
}

/// The order a game looks for a light in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightLocationRule {
    /// Halo CE: where its owner is, and an ownerless light where its bounds'
    /// centre is (MCC haloce_tag_test `0x7F9E50`).
    Owner,
    /// Halo 2: at its own point, else as [`Self::Owner`] (Sapien
    /// `0x9F7640`).
    PointThenOwner,
    /// Halo 3, ODST and Reach: as [`Self::PointThenOwner`], else where a
    /// sphere of 0.01 about its point touches the structure (Sapien
    /// `0x1409672D0` and `0x140A03F60`, MCC Reach `0x1410A0680`).
    PointThenOwnerThenContact,
    /// Halo 4 and Halo 2 Anniversary: as [`Self::PointThenOwner`], else at
    /// [`LightSearch::end`] (Sapien `0x1412FB0C0` and `0x1412F9C40`; only
    /// the editor then puts it in the first cluster).
    PointThenOwnerThenEnd,
}

impl LightLocationRule {
    /// The order `game`'s `light_reconnect_to_map` follows.
    pub fn for_game(game: GameId) -> Self {
        GameRules::of(Some(game)).lights.location
    }

    /// The cluster the light is located in: `locate` gives the cluster
    /// holding a point, `at_owner` an owner's stored location, `contact`
    /// the cluster of the first surface a sphere touches.
    pub fn locate(
        self,
        search: &LightSearch,
        locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>,
        at_owner: &dyn Fn(&LightOwner) -> Option<ClusterReference>,
        contact: &dyn Fn([f32; 3], f32) -> Option<ClusterReference>,
    ) -> Option<ClusterReference> {
        let owned = || match &search.owner {
            Some(owner) => at_owner(owner),
            None => locate(search.bounds.center),
        };
        let point_then_owner = || locate(search.point).or_else(|| if search.falls_back { owned() } else { None });
        match self {
            LightLocationRule::Owner => owned(),
            LightLocationRule::PointThenOwner => point_then_owner(),
            LightLocationRule::PointThenOwnerThenContact => point_then_owner().or_else(|| contact(search.point, LIGHT_CONTACT_RADIUS)),
            LightLocationRule::PointThenOwnerThenEnd => point_then_owner().or_else(|| locate(search.end?)),
        }
    }
}

/// The cluster a light is located in, by `level`'s game's rule; none for a
/// light the game never draws.
fn light_cluster(level: &Level, search: &LightSearch) -> Option<ClusterReference> {
    LightLocationRule::for_game(level.scenario.game).locate(
        search,
        &|p| level.cluster_at(p),
        &|owner| owner_cluster(level, owner),
        &|centre, radius| sphere_contact_cluster(&level.collision, level.active, centre, radius),
    )
}

/// The most clusters one light joins: 64 in Halo CE (MCC haloce_tag_test
/// `0x88DE30`), as many as any object after it.
fn most_clusters(game: GameId) -> usize {
    match game {
        GameId::HaloCe => 64,
        GameId::Halo2
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => MAXIMUM_CLUSTERS_PER_OBJECT,
    }
}

/// Where a light is listed: the sphere it is drawn in, and every cluster that
/// sphere reaches from the light's own.
#[derive(Debug, Clone, PartialEq)]
pub struct LightListing {
    pub bounds: BoundingSphere,
    pub clusters: Arc<[ClusterReference]>,
}

impl LightListing {
    /// The clusters `cluster_partition_reconnect` lists the light in, from the
    /// one it is located in. `None`: in no cluster, never drawn. For level
    /// lights at load and for lights that move.
    pub fn of_level(level: &Level, search: &LightSearch) -> Option<Self> {
        let start = light_cluster(level, search)?;
        let BoundingSphere { center, radius } = search.bounds;
        let clusters = structure_clusters_in_sphere(&level.portals, start, engine_point(center), radius, most_clusters(level.scenario.game));
        Some(Self { bounds: search.bounds, clusters: clusters.into() })
    }
}

/// Which lights each cluster lists. It knows no view, no hidden flags and no
/// color, so any number of views read one, and a clone is two counts.
#[derive(Debug, Clone, Default)]
pub struct LightPartition {
    /// Per light, where it is listed; none for a light in no cluster.
    listings: Arc<Vec<Option<LightListing>>>,
    /// Per cluster (its BSP, then its number), its lights in the game's order:
    /// the last listed first (`cluster_partition_reconnect` puts each new
    /// reference at the head).
    by_cluster: Arc<BTreeMap<(u8, u16), Vec<u32>>>,
    /// Lights of a preview, which has no clusters.
    everywhere: u32,
}

impl LightPartition {
    /// Lists the lights in their order. `None`: in no cluster, never drawn.
    pub fn new(listings: impl IntoIterator<Item = Option<LightListing>>) -> Self {
        let listings: Vec<Option<LightListing>> = listings.into_iter().collect();
        let mut by_cluster: BTreeMap<(u8, u16), Vec<u32>> = BTreeMap::new();
        // Each light goes to the head of its lists, so the last one is first.
        for (index, listing) in listings.iter().enumerate().rev() {
            let light = index as u32;
            for cluster in listing.iter().flat_map(|listing| listing.clusters.iter()) {
                by_cluster.entry((cluster.bsp, cluster.cluster)).or_default().push(light);
            }
        }
        Self { listings: Arc::new(listings), by_cluster: Arc::new(by_cluster), everywhere: 0 }
    }

    /// A preview: `count` lights that every view sees.
    pub fn everywhere(count: u32) -> Self {
        Self { everywhere: count, ..Self::default() }
    }

    /// Lists `light` where it is now, as `light_reconnect_to_map` does to one
    /// that moved: off its old lists, and at the head of its new ones. A light
    /// past the last one is added; `None` is one that is gone or in no
    /// cluster. Does nothing in a preview.
    pub fn relist(&mut self, light: u32, listing: Option<LightListing>) {
        if self.everywhere > 0 {
            return;
        }
        let listings = Arc::make_mut(&mut self.listings);
        let index = light as usize;
        if listings.len() <= index {
            listings.resize(index + 1, None);
        }
        let Some(place) = listings.get_mut(index) else { return };
        let old = std::mem::replace(place, listing);
        let by_cluster = Arc::make_mut(&mut self.by_cluster);
        for cluster in old.iter().flat_map(|listing| listing.clusters.iter()) {
            if let Some(listed) = by_cluster.get_mut(&(cluster.bsp, cluster.cluster)) {
                listed.retain(|&other| other != light);
            }
        }
        for cluster in place.iter().flat_map(|listing| listing.clusters.iter()) {
            by_cluster.entry((cluster.bsp, cluster.cluster)).or_default().insert(0, light);
        }
    }

    /// Whether `light` may draw: the game never draws one in no cluster
    /// (`light_theoretically_produces_light` asks for a location).
    pub fn is_located(&self, light: u32) -> bool {
        light < self.everywhere || self.listings.get(light as usize).is_some_and(Option::is_some)
    }

    /// The lights of the clusters `visible`, given in the walk's order: each
    /// cluster's in its list's order, a light the first time `seen(cluster,
    /// sphere)` says the cluster's volumes (`cluster` a place in `visible`)
    /// meet its sphere. A light one cluster does not see waits for the next
    /// that lists it. A preview gives all of its lights, unasked. `out` is
    /// emptied first.
    pub fn collect(&self, visible: &[ClusterReference], seen: &dyn Fn(usize /* in `visible` */, &BoundingSphere) -> bool, out: &mut Vec<u32>) {
        out.clear();
        out.extend(0..self.everywhere);
        let mut taken = vec![false; self.listings.len()];
        for (at, cluster) in visible.iter().enumerate() {
            for &light in self.by_cluster.get(&(cluster.bsp, cluster.cluster)).into_iter().flatten() {
                let index = light as usize;
                let (Some(taken), Some(Some(listing))) = (taken.get_mut(index), self.listings.get(index)) else { continue };
                if !*taken && seen(at, &listing.bounds) {
                    *taken = true;
                    out.push(light);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cluster(index: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster: index }
    }

    fn sphere(x: f32, radius: f32) -> BoundingSphere {
        BoundingSphere { center: [x, 0.0, 0.0], radius }
    }

    /// A light whose own point, bounds' centre, owner and end are each in a
    /// cluster of their own: which one each game takes, and what is left
    /// when the first ones are in none. Control: an ownerless light takes
    /// its bounds' centre where an owned one takes its owner.
    #[test]
    fn each_game_looks_for_a_light_in_its_own_order() {
        const POINT: u16 = 1;
        const CENTRE: u16 = 2;
        const OWNER: u16 = 3;
        const TOUCHED: u16 = 4;
        const END: u16 = 5;
        let owner = LightOwner { sphere: sphere(30.0, 1.0), position: [31.0, 0.0, 0.0] };
        let find = |game: GameId, holds: &[u16], owned: bool, falls_back: bool| {
            let at = |index: u16| holds.contains(&index).then(|| cluster(index));
            let search = LightSearch { point: [10.0, 0.0, 0.0], bounds: sphere(20.0, 5.0), falls_back, owner: owned.then_some(owner), end: Some([40.0, 0.0, 0.0]) };
            LightLocationRule::for_game(game)
                .locate(
                    &search,
                    &|p| match p[0] {
                        10.0 => at(POINT),
                        20.0 => at(CENTRE),
                        40.0 => at(END),
                        other => panic!("{game:?} looked at {other}"),
                    },
                    &|asked| {
                        assert_eq!(*asked, owner);
                        at(OWNER)
                    },
                    &|centre, radius| {
                        assert_eq!((centre, radius), ([10.0, 0.0, 0.0], LIGHT_CONTACT_RADIUS), "{game:?}");
                        at(TOUCHED)
                    },
                )
                .map(|found| found.cluster)
        };
        for (game, first, last) in [
            (GameId::HaloCe, OWNER, None),
            (GameId::Halo2, POINT, None),
            (GameId::Halo3, POINT, Some(TOUCHED)),
            (GameId::Halo3Odst, POINT, Some(TOUCHED)),
            (GameId::HaloReach, POINT, Some(TOUCHED)),
            (GameId::Halo4, POINT, Some(END)),
            (GameId::Halo2Amp, POINT, Some(END)),
        ] {
            assert_eq!(find(game, &[POINT, CENTRE, OWNER, TOUCHED, END], true, true), Some(first), "{game:?}: every place holds it");
            assert_eq!(find(game, &[CENTRE, OWNER, TOUCHED, END], true, true), Some(OWNER), "{game:?}: its owner's");
            assert_eq!(find(game, &[CENTRE, OWNER, TOUCHED, END], false, true), Some(CENTRE), "{game:?}: ownerless, its bounds' centre");
            assert_eq!(find(game, &[CENTRE, TOUCHED, END], true, true), last, "{game:?}: an owned light never takes its bounds' centre");
            if first == POINT {
                assert_eq!(find(game, &[CENTRE, OWNER, TOUCHED, END], true, false), last, "{game:?}: no fallback asked for");
            }
            assert_eq!(find(game, &[], true, true), None, "{game:?}: nowhere");
        }
    }

    /// A light buried a tenth under a floor that aims up out of it is found
    /// from the first step past the floor; one that aims down, or whose
    /// target is still buried, is not. Control: in the open it is found
    /// where it stands.
    #[test]
    fn a_scenario_light_marches_toward_its_target_until_it_is_inside() {
        let above_floor = |p: [f32; 3]| (p[2] > 0.0).then(|| cluster(0));
        let (point, offset) = light_find_valid_point(&above_floor, [0.0, 0.0, -0.1], [0.0, 0.0, 5.0]).expect("found on the way up");
        assert!(point[2] > 0.0 && point[2] < LIGHT_MARCH_LONGEST_STEP, "{point:?}");
        assert!((offset - (point[2] + 0.1)).abs() < 1e-5, "{offset}");
        assert_eq!(light_find_valid_point(&above_floor, [0.0, 0.0, -0.1], [0.0, 0.0, -5.0]), None);
        assert_eq!(light_find_valid_point(&above_floor, [0.0, 0.0, -1.0], [0.0, 0.0, -0.5]), None, "short of the target");
        assert_eq!(light_find_valid_point(&above_floor, [0.0, 0.0, 1.0], [0.0, 0.0, 5.0]), Some(([0.0, 0.0, 1.0], 0.0)));
        assert_eq!(light_find_valid_point(&above_floor, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]), None, "no way to go");
    }

    fn listed(x: f32, clusters: &[u16]) -> Option<LightListing> {
        Some(LightListing { bounds: sphere(x, 1.0), clusters: clusters.iter().map(|&index| cluster(index)).collect() })
    }

    /// What a walk over `clusters` collects when every volume meets every
    /// light.
    fn walked(partition: &LightPartition, clusters: &[u16]) -> Vec<u32> {
        let visible: Vec<ClusterReference> = clusters.iter().map(|&index| cluster(index)).collect();
        // What an earlier walk left goes.
        let mut out = vec![77];
        partition.collect(&visible, &|_, _| true, &mut out);
        out
    }

    /// Lights 0 to 3 in clusters {5}, {5, 6}, {6} and none: the walk takes
    /// its clusters in order, each cluster's newest light first, a light
    /// once; one the first cluster's volumes miss is taken by the next that
    /// lists it. Control: a preview gives every light, whatever is visible.
    #[test]
    fn a_walk_collects_the_lights_of_its_clusters_in_order() {
        let partition = LightPartition::new([listed(0.0, &[5]), listed(1.0, &[5, 6]), listed(2.0, &[6]), None]);
        assert_eq!(walked(&partition, &[6, 5]), [2, 1, 0]);
        assert_eq!(walked(&partition, &[5]), [1, 0], "light 2 is in no walked cluster");
        assert!(walked(&partition, &[]).is_empty(), "no cluster, no light");
        let mut out = Vec::new();
        partition.collect(&[cluster(5), cluster(6)], &|at, sphere| at == 1 || sphere.center[0] == 0.0, &mut out);
        assert_eq!(out, [0, 2, 1], "cluster 5's volumes miss light 1, cluster 6's meet it");
        assert_eq!([0, 1, 2, 3, 4].map(|light| partition.is_located(light)), [true, true, true, false, false]);
        let preview = LightPartition::everywhere(2);
        assert_eq!(walked(&preview, &[]), [0, 1]);
        assert_eq!([1, 2].map(|light| preview.is_located(light)), [true, false]);
    }

    /// Light 1 moves from cluster 5 to 6, light 0 is gone and light 3 is
    /// new: each leaves its old lists, and joins its new ones at the head.
    /// The lists it was copied from stay as they were.
    #[test]
    fn a_moved_light_is_listed_where_it_went() {
        let loaded = LightPartition::new([listed(0.0, &[5]), listed(1.0, &[5]), listed(2.0, &[6])]);
        let mut edited = loaded.clone();
        for (light, listing) in [(1, listed(9.0, &[6])), (0, None), (3, listed(3.0, &[5]))] {
            edited.relist(light, listing);
        }
        assert_eq!(walked(&edited, &[5, 6]), [3, 1, 2]);
        assert_eq!([0, 1, 2, 3].map(|light| edited.is_located(light)), [false, true, true, true]);
        assert_eq!(walked(&loaded, &[5]), [1, 0], "control: the loaded lists");
    }
}
