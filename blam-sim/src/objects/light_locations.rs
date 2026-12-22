//! Where a level's lights are, and which of them a view collects: the
//! cluster a light is located in (Ares `objects/lights.cpp:1390`,
//! `light_reconnect_to_map`), the clusters its bounding sphere lists it in
//! (`cluster_partition_reconnect`), and the visible clusters' lights
//! (Ares `visibility/visibility_collection_objects.cpp:189`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, length, minus, plus_scaled, sphere_test, unit_or_unchanged};

use crate::objects::object_edits::ObjectMove;
use crate::objects::objects::sphere_contact_cluster;
use crate::physics::collisions::LeafLocator;
use crate::render::render_objects_static_lighting::placement_bounding_sphere;
use crate::render::render_view::View;
use crate::scenario::scenario::Placement;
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

impl LightOwner {
    /// The object `placement` makes, in a game whose placements name no
    /// parent.
    pub fn of_placement(placement: &Placement) -> Self {
        let (center, radius) = placement_bounding_sphere(placement);
        Self { sphere: BoundingSphere { center: center.to_array(), radius }, position: placement.position.to_array() }
    }

    /// The object after an edit's move.
    pub fn moved(&self, by: &ObjectMove) -> Self {
        Self { sphere: by.sphere(&self.sphere), position: by.point(self.position) }
    }
}

/// The cluster `owner`'s stored location names in `level`
/// ([`object_stored_location`]).
pub fn level_object_location(level: &Level, owner: &LightOwner) -> Option<ClusterReference> {
    let retry = ObjectLocationRetry::for_game(level.scenario.game);
    let contact = |centre: [f32; 3], radius: f32| sphere_contact_cluster(&level.collision, level.active, centre, radius);
    object_stored_location(
        retry,
        retry.finds_by_contact().then_some(&contact as &dyn Fn([f32; 3], f32) -> Option<ClusterReference>),
        &|p| level.collision.cluster_at(level.active, engine_point(p)),
        &owner.sphere,
        owner.position,
    )
}

/// The clusters that list `owner` in `level` (`cluster_partition_reconnect`
/// from its stored location); none for an object in no cluster.
pub fn level_object_clusters(level: &Level, owner: &LightOwner) -> Vec<(u8, u16)> {
    let Some(start) = level_object_location(level, owner) else { return Vec::new() };
    level_light_reach(level, start, &owner.sphere).into_iter().map(|cluster| (cluster.bsp, cluster.cluster)).collect()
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

impl LightSearch {
    /// Where the light is looked for after its object's move. Its tag gives
    /// its size, so no change of the object's does.
    pub fn moved(&self, by: &ObjectMove) -> Self {
        let center = by.point(self.bounds.center);
        Self {
            point: by.point(self.point),
            bounds: BoundingSphere { center, ..self.bounds },
            falls_back: self.falls_back,
            owner: self.owner.map(|owner| owner.moved(by)),
            end: self.end.map(|end| plus_scaled(center, by.direction(minus(end, self.bounds.center)), 1.0)),
        }
    }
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
        match game {
            GameId::HaloCe => LightLocationRule::Owner,
            GameId::Halo2 => LightLocationRule::PointThenOwner,
            GameId::Halo4 | GameId::Halo2Amp => LightLocationRule::PointThenOwnerThenEnd,
            _ => LightLocationRule::PointThenOwnerThenContact,
        }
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
pub fn level_light_location(level: &Level, search: &LightSearch) -> Option<ClusterReference> {
    LightLocationRule::for_game(level.scenario.game).locate(
        search,
        &|p| level.collision.cluster_at(level.active, engine_point(p)),
        &|owner| level_object_location(level, owner),
        &|centre, radius| sphere_contact_cluster(&level.collision, level.active, centre, radius),
    )
}

/// The clusters a light or an object located in `start` is listed in
/// (`cluster_partition_reconnect`).
pub fn level_light_reach(level: &Level, start: ClusterReference, bounds: &BoundingSphere) -> Vec<ClusterReference> {
    structure_clusters_in_sphere(&level.portals, start, engine_point(bounds.center), bounds.radius, MAXIMUM_CLUSTERS_PER_OBJECT)
}

/// Which clusters list each of a level's lights, and what the last region
/// walk collected of them. A clone shares the collection.
#[derive(Debug, Clone, Default)]
pub struct LightPartition {
    /// Per light, its bounding sphere; none for a light in no cluster.
    /// Empty where no level listed the lights.
    bounds: Vec<Option<BoundingSphere>>,
    /// Per cluster, its lights in the game's order: the last listed first
    /// (`cluster_partition_reconnect` puts each new reference at the head).
    clusters: HashMap<(u8, u16), Vec<u32>>,
    /// The lights the last walk collected, in its order; none while every
    /// cluster is shown.
    collected: Arc<Mutex<Option<Arc<[u32]>>>>,
}

impl LightPartition {
    /// List each of `lights` (its location and bounding sphere; none for a
    /// light in no cluster) in the clusters `reach(start, centre, radius)`
    /// gives.
    pub fn new(lights: Vec<Option<(ClusterReference, BoundingSphere)>>, reach: &dyn Fn(ClusterReference, &BoundingSphere) -> Vec<ClusterReference>) -> Self {
        let mut out = Self { bounds: vec![None; lights.len()], ..Self::default() };
        for (index, light) in lights.into_iter().enumerate() {
            out.list(index as u32, light, reach);
        }
        out
    }

    /// List light `index` at the head of the clusters it reaches.
    fn list(&mut self, index: u32, light: Option<(ClusterReference, BoundingSphere)>, reach: &dyn Fn(ClusterReference, &BoundingSphere) -> Vec<ClusterReference>) {
        if let Some((start, bounds)) = &light {
            for cluster in reach(*start, bounds) {
                self.clusters.entry((cluster.bsp, cluster.cluster)).or_default().insert(0, index);
            }
        }
        if let Some(to) = self.bounds.get_mut(index as usize) {
            *to = light.map(|(_, bounds)| bounds);
        }
    }

    /// These lists with each light of `changed` taken off them and listed
    /// again, as `light_reconnect_to_map` does to one that moved: at the
    /// head, from its new location and sphere (none for one in no cluster
    /// now). An index past the last adds a light. No walk has collected from
    /// the copy yet. Lights no level listed stay so.
    pub fn relisted(&self, changed: Vec<(u32, Option<(ClusterReference, BoundingSphere)>)>, reach: &dyn Fn(ClusterReference, &BoundingSphere) -> Vec<ClusterReference>) -> Self {
        let mut out = Self { bounds: self.bounds.clone(), clusters: self.clusters.clone(), ..Self::default() };
        if out.bounds.is_empty() || changed.is_empty() {
            return out;
        }
        let moved: std::collections::HashSet<u32> = changed.iter().map(|&(index, _)| index).collect();
        for listed in out.clusters.values_mut() {
            listed.retain(|light| !moved.contains(light));
        }
        let count = moved.iter().max().map_or(0, |&last| last as usize + 1).max(out.bounds.len());
        out.bounds.resize(count, None);
        for (index, light) in changed {
            out.list(index, light, reach);
        }
        out
    }

    /// [`Self::relisted`] over `level`'s portals: each search located by the
    /// level's game's rule, none for a light that is gone.
    pub fn relisted_in(&self, level: &Level, changed: impl IntoIterator<Item = (u32, Option<LightSearch>)>) -> Self {
        let located = changed.into_iter().map(|(index, search)| (index, search.and_then(|search| Some((level_light_location(level, &search)?, search.bounds))))).collect();
        self.relisted(located, &|start, bounds| level_light_reach(level, start, bounds))
    }

    /// [`Self::new`] over `level`'s portals: each search located by the
    /// level's game's rule, none for a light the game keeps in no cluster.
    pub fn of_level(level: &Level, searches: impl IntoIterator<Item = Option<LightSearch>>) -> Self {
        let lights = searches.into_iter().map(|search| search.and_then(|search| Some((level_light_location(level, &search)?, search.bounds)))).collect();
        Self::new(lights, &|start, bounds| level_light_reach(level, start, bounds))
    }

    /// Collect the lights of `region`'s clusters, given in the walk's order:
    /// each cluster's in its list's order, a light the first time
    /// `seen(cluster, sphere)` says the cluster's volumes (`cluster` a place
    /// in `region`) meet its sphere. A light one cluster does not see waits
    /// for the next that lists it. With no region every light is left to the
    /// view's own test.
    pub fn collect(&self, region: Option<&[(u8, u16)]>, seen: &dyn Fn(usize, &BoundingSphere) -> bool) {
        let collected = region.map(|region| {
            let mut taken = vec![false; self.bounds.len()];
            let mut out = Vec::new();
            for (at, cluster) in region.iter().enumerate() {
                for &light in self.clusters.get(cluster).into_iter().flatten() {
                    let Some(bounds) = &self.bounds[light as usize] else { continue };
                    if !taken[light as usize] && seen(at, bounds) {
                        taken[light as usize] = true;
                        out.push(light);
                    }
                }
            }
            Arc::<[u32]>::from(out)
        });
        *self.collected.lock().unwrap_or_else(PoisonError::into_inner) = collected;
    }

    /// The lights the last walk collected, in its order; none while every
    /// cluster is shown, or where no level listed the lights.
    pub fn collected(&self) -> Option<Arc<[u32]>> {
        if self.bounds.is_empty() {
            return None;
        }
        self.collected.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Whether `light` may draw: the game never draws one in no cluster
    /// (`light_theoretically_produces_light` asks for a location). Every
    /// light passes where no level listed them.
    pub fn is_located(&self, light: u32) -> bool {
        self.bounds.is_empty() || self.bounds.get(light as usize).is_some_and(Option::is_some)
    }

    /// Whether the last walk collected `light`, or with no walk some cluster
    /// lists it.
    pub fn draws(&self, light: u32) -> bool {
        match self.collected() {
            Some(collected) => collected.contains(&light),
            None => self.is_located(light),
        }
    }

    /// Which lights `view` considers: those its walk collected, or with no
    /// walk those in some cluster whose sphere it meets. Every light passes
    /// where no level listed them.
    pub fn considered(&self, view: &View) -> impl Fn(usize) -> bool {
        let collected = self.collected();
        let planes = view.frustum();
        move |light| {
            self.bounds.is_empty()
                || match &collected {
                    Some(collected) => collected.contains(&(light as u32)),
                    None => self.bounds.get(light).copied().flatten().is_some_and(|bounds| sphere_test(&planes, &bounds) != SphereTest::Outside),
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

    /// A light, the object it hangs on and its end all go where an edit put
    /// the object; the light keeps its tag's size on a grown one.
    #[test]
    fn a_moved_light_is_looked_for_where_its_object_went() {
        let owner = LightOwner { sphere: sphere(30.0, 1.0), position: [31.0, 0.0, 0.0] };
        let search = LightSearch { point: [10.0, 0.0, 0.0], bounds: sphere(20.0, 5.0), falls_back: true, owner: Some(owner), end: Some([40.0, 0.0, 0.0]) };
        let doubled = ObjectMove([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 100.0, 0.0, 0.0]);
        let moved = search.moved(&doubled);
        assert_eq!((moved.point, moved.bounds, moved.end), ([120.0, 0.0, 0.0], sphere(140.0, 5.0), Some([160.0, 0.0, 0.0])));
        assert_eq!(moved.owner, Some(owner.moved(&doubled)));
        assert_eq!(LightSearch { owner: None, end: None, ..search }.moved(&doubled).end, None);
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

    /// Lights 0 to 3 in clusters {5}, {5, 6}, {6} and none: the walk takes
    /// its clusters in order, each cluster's newest light first, a light
    /// once; one the first cluster's volumes miss is taken by the next that
    /// lists it. Control: with every cluster shown nothing is collected and
    /// only the light in no cluster is left out.
    #[test]
    fn a_walk_collects_the_lights_of_its_clusters_in_order() {
        let lists: [&[u16]; 4] = [&[5], &[5, 6], &[6], &[]];
        let lights = (0..4).map(|i| (i < 3).then(|| (cluster(i as u16), sphere(i as f32, 1.0)))).collect();
        let partition = LightPartition::new(lights, &|start, _| lists[usize::from(start.cluster)].iter().map(|&c| cluster(c)).collect());
        let shared = partition.clone();
        let collected = || shared.collected().map(|lights| lights.to_vec());
        assert_eq!(collected(), None, "no walk yet");
        partition.collect(Some(&[(0, 6), (0, 5)]), &|_, _| true);
        assert_eq!(collected(), Some(vec![2, 1, 0]));
        partition.collect(Some(&[(0, 5)]), &|_, _| true);
        assert_eq!(collected(), Some(vec![1, 0]), "light 2 is in no walked cluster");
        assert_eq!((0..4).map(|i| partition.draws(i)).collect::<Vec<_>>(), [true, true, false, false]);
        partition.collect(Some(&[(0, 5), (0, 6)]), &|at, sphere| at == 1 || sphere.center[0] == 0.0);
        assert_eq!(collected(), Some(vec![0, 2, 1]), "cluster 5's volumes miss light 1, cluster 6's meet it");
        partition.collect(Some(&[]), &|_, _| true);
        assert_eq!(collected(), Some(Vec::new()), "no cluster, no light");
        partition.collect(None, &|_, _| true);
        assert_eq!(collected(), None);
        assert_eq!((0..4).map(|i| partition.is_located(i)).collect::<Vec<_>>(), [true, true, true, false]);
        assert_eq!((0..4).map(|i| partition.draws(i)).collect::<Vec<_>>(), [true, true, true, false]);
        assert!(LightPartition::default().is_located(9) && LightPartition::default().draws(9), "control: lights no level listed");
    }

    /// Light 1 moves from cluster 5 to 6, light 0 is gone and light 3 is
    /// new: each leaves its old lists, and joins its new ones at the head.
    /// The lists it was copied from stay as they were.
    #[test]
    fn a_moved_light_is_listed_where_it_went() {
        let own = |start: ClusterReference, _: &BoundingSphere| vec![start];
        let loaded = LightPartition::new(vec![Some((cluster(5), sphere(0.0, 1.0))), Some((cluster(5), sphere(1.0, 1.0))), Some((cluster(6), sphere(2.0, 1.0)))], &own);
        loaded.collect(Some(&[(0, 5)]), &|_, _| true);
        let edited = loaded.relisted(vec![(1, Some((cluster(6), sphere(9.0, 1.0)))), (0, None), (3, Some((cluster(5), sphere(3.0, 1.0))))], &own);
        assert_eq!(edited.collected(), None, "no walk has collected from the copy");
        edited.collect(Some(&[(0, 5), (0, 6)]), &|_, _| true);
        assert_eq!(edited.collected().as_deref(), Some(&[3, 1, 2][..]));
        assert_eq!((0..4).map(|i| edited.is_located(i)).collect::<Vec<_>>(), [false, true, true, true]);
        assert_eq!(loaded.collected().as_deref(), Some(&[1, 0][..]), "control: the loaded lists");
        assert!(LightPartition::default().relisted(vec![(0, None)], &own).is_located(0), "lights no level listed stay so");
    }
}
