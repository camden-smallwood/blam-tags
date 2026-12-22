//! Which owners of the level's flares a view's visibility collection keeps.
//!
//! The game submits the `lens` attachments of each object in the view's
//! collection (H4 Sapien 0x140C9AF70, H2AMP Sapien 0x140C9E1F0). An object
//! is collected through the clusters its attached sphere reaches, its
//! children with it, and stays collected with no mesh to draw: one with no
//! render model, past its last level of detail or behind its imposter (H4
//! Sapien 0x140B46CA0). It submits a `light`'s flare for each light the view
//! collected (H4 Sapien 0x140C7F680, H2AMP Sapien 0x140C7DD00), whatever the
//! light's object draws. A light is collected through the clusters its own
//! bounds reach from where it is located (`light_reconnect_to_map`, H4 Sapien
//! 0x1412FB0C0, H2AMP Sapien 0x1412F9C40).
//!
//! An effect is in no collection: its flares are submitted while the
//! cluster of its location is in the PVS of the camera's cluster, whichever
//! way the camera looks (H4 Sapien 0x140653A90 by the rows 0x14052A9A0
//! keeps, H2AMP Sapien 0x140651970; [`EffectVisibility`]). An effect on an
//! object has the location of the object's ultimate parent, or where that
//! cluster is not active the first active one listing it (H4 Sapien
//! 0x14064CEC0); one of the level's own has that of its point.

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use blam_sim::objects::light_locations::{LightLocationRule, LightOwner, LightSearch};
use blam_sim::objects::object_placement::LevelObjects;
use blam_sim::objects::objects::sphere_contact_cluster;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::render::render_lens_flares_halo4::{EffectVisibility, H4LevelFlareSource};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::{
    MAXIMUM_CLUSTERS_PER_OBJECT, ObjectGroup, ObjectLocationRetry, engine_point, object_stored_location,
    partition_object_groups, structure_clusters_in_sphere,
};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

use crate::render::render_visibility::{RegionCluster, VisibilityRegionView, seen_through};

use super::level::object_owner;

/// What a source is collected with.
#[derive(Debug, Clone, Copy)]
enum FlareCollector {
    /// Its owner's ultimate parent, a place in [`FlareCollection::roots`].
    Object { root: usize },
    Light(LightSearch),
    /// An effect on an object, whose ultimate parent locates it.
    ObjectEffect { root: usize },
    /// An effect of the level's own, at its point.
    LevelEffect([f32; 3]),
}

impl FlareCollector {
    fn is_effect(&self) -> bool {
        matches!(self, Self::ObjectEffect { .. } | Self::LevelEffect(_))
    }
}

/// What a walk found for the flares of its view.
#[derive(Debug, Clone)]
pub(super) struct FlareRegion {
    /// The clusters it reached.
    reached: Arc<[RegionCluster]>,
    /// The PVS row of the camera's cluster, for the level's effects.
    pvs: Arc<[(u8, u16)]>,
}

impl FlareRegion {
    /// A view that reached and sees nothing.
    #[cfg(test)]
    pub(super) fn nowhere() -> Self {
        Self { reached: Arc::from([]), pvs: Arc::from([]) }
    }
}

pub(super) struct FlareCollection {
    /// Per source; `None` for one nothing collects (a sky's, a cutscene
    /// flag's, an effect's that is always visible).
    collectors: Vec<Option<FlareCollector>>,
    /// Each root object: its attached sphere, its position and, as its only
    /// instance, its index.
    roots: Vec<ObjectGroup>,
    /// Per source, the clusters listing its collector, set at the first walk.
    listed: OnceLock<Vec<Vec<(u8, u16)>>>,
    /// The last walk's view and what it found.
    region: Mutex<Option<(View, FlareRegion)>>,
}

impl FlareCollection {
    pub(super) fn new(sources: &[H4LevelFlareSource], objects: &LevelObjects) -> Self {
        let mut roots: Vec<ObjectGroup> = Vec::new();
        let collectors = sources
            .iter()
            .map(|source| {
                if let Some(search) = source.light_search {
                    return Some(FlareCollector::Light(search));
                }
                if source.effect_visibility == Some(EffectVisibility::Always) {
                    return None;
                }
                let Some(owner) = object_owner(source.owner) else {
                    return source.effect_visibility.map(|_| FlareCollector::LevelEffect(source.rest.position));
                };
                let index = objects.objects.get(owner as usize)?.root;
                let root = match roots.iter().position(|group| group.instances == [index]) {
                    Some(known) => known,
                    None => {
                        roots.push(root_group(objects, index)?);
                        roots.len() - 1
                    }
                };
                Some(if source.effect_visibility.is_some() { FlareCollector::ObjectEffect { root } } else { FlareCollector::Object { root } })
            })
            .collect();
        Self { collectors, roots, listed: OnceLock::new(), region: Mutex::new(None) }
    }

    /// Keep the clusters `view`'s walk from the camera's cluster `camera`
    /// reached; `None` with every cluster shown.
    pub(super) fn set_region(&self, level: &Level, view: &View, camera: Option<ClusterReference>, region: Option<&VisibilityRegionView>) {
        self.listed.get_or_init(|| {
            self.list(
                level.scenario.game,
                &|centre, radius| sphere_contact_cluster(&level.collision, level.active, centre, radius),
                &|point| level.collision.cluster_at(level.active, engine_point(point)),
                &|start, centre, radius, most| structure_clusters_in_sphere(&level.portals, start, engine_point(centre), radius, most),
            )
        });
        let held = region.map(|region| {
            // Outside the map the row is empty. A level that stores no PVS
            // has the clusters the walk reached stand for it.
            let row: Vec<(u8, u16)> = match camera.filter(|_| self.collectors.iter().flatten().any(FlareCollector::is_effect)) {
                Some(camera) => match level.portals.pvs_row(camera) {
                    Some(row) => row.into_iter().map(|cluster| (cluster.bsp, cluster.cluster)).collect(),
                    None => region.clusters.iter().map(|cluster| cluster.cluster).collect(),
                },
                None => Vec::new(),
            };
            (*view, FlareRegion { reached: Arc::from(region.clusters.as_slice()), pvs: Arc::from(row) })
        });
        *self.region.lock().unwrap_or_else(PoisonError::into_inner) = held;
    }

    /// What `view`'s own walk found; `None` when it had none, and the whole
    /// view then stands for it.
    pub(super) fn region(&self, view: &View) -> Option<FlareRegion> {
        let held = self.region.lock().unwrap_or_else(PoisonError::into_inner);
        held.as_ref().filter(|(walked, _)| walked == view).map(|(_, found)| found.clone())
    }

    /// Per source, the clusters listing its collector. An object is found
    /// and listed as the object partition does it
    /// ([`partition_object_groups`]). A light is found by `game`'s rule
    /// ([`LightLocationRule`]) and listed in the clusters its bounds reach.
    /// An effect on an object is listed with the object, the level's own in
    /// its point's cluster.
    fn list(
        &self,
        game: GameId,
        contact: &dyn Fn([f32; 3], f32) -> Option<ClusterReference>,
        locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>,
        reach: &dyn Fn(ClusterReference, [f32; 3], f32, usize) -> Vec<ClusterReference>,
    ) -> Vec<Vec<(u8, u16)>> {
        let retry = ObjectLocationRetry::for_game(game);
        let partition = partition_object_groups(self.roots.clone(), retry, Some(contact), locate, reach);
        let at_owner = |owner: &LightOwner| object_stored_location(retry, Some(contact), locate, &owner.sphere, owner.position);
        let clusters_of = |collector: &FlareCollector| -> Vec<(u8, u16)> {
            match *collector {
                FlareCollector::LevelEffect(point) => locate(point).into_iter().map(|cluster| (cluster.bsp, cluster.cluster)).collect(),
                FlareCollector::Object { root } | FlareCollector::ObjectEffect { root } => {
                    let object = self.roots[root].instances[0];
                    partition.clusters.iter().filter(|(_, listed)| listed.contains(&object)).map(|(&cluster, _)| cluster).collect()
                }
                FlareCollector::Light(search) => LightLocationRule::for_game(game)
                    .locate(&search, locate, &at_owner, contact)
                    .map(|start| reach(start, search.bounds.center, search.bounds.radius, MAXIMUM_CLUSTERS_PER_OBJECT))
                    .unwrap_or_default()
                    .into_iter()
                    .map(|cluster| (cluster.bsp, cluster.cluster))
                    .collect(),
            }
        };
        self.collectors.iter().map(|collector| collector.as_ref().map(clusters_of).unwrap_or_default()).collect()
    }

    /// Whether `view` collects source `index`'s owner, seen through
    /// `region` ([`Self::region`]), or sees its effect. `delta` is where the
    /// editor moved the owner: the clusters it was listed in no longer hold,
    /// so every cluster reached is asked.
    pub(super) fn keeps(&self, index: usize, delta: Option<&[f32; 12]>, region: Option<&FlareRegion>, view: &View) -> bool {
        let Some(collector) = self.collectors.get(index).and_then(Option::as_ref) else { return true };
        let listed = self.listed.get().and_then(|listed| listed.get(index)).map(Vec::as_slice).unwrap_or_default();
        let sphere = match *collector {
            FlareCollector::ObjectEffect { .. } | FlareCollector::LevelEffect(_) if delta.is_none() => {
                return region.is_none_or(|region| listed.iter().any(|cluster| region.pvs.contains(cluster)));
            }
            FlareCollector::Object { root } | FlareCollector::ObjectEffect { root } => self.roots[root].sphere,
            FlareCollector::Light(search) => search.bounds,
            FlareCollector::LevelEffect(center) => BoundingSphere { center, radius: 0.0 },
        };
        let sphere = delta.map_or(sphere, |delta| sphere.transformed(delta));
        let Some(region) = region else {
            return collector.is_effect() || sphere_test(&view.frustum(), &sphere) != SphereTest::Outside;
        };
        region.reached.iter().any(|cluster| (delta.is_some() || listed.contains(&cluster.cluster)) && seen_through(&cluster.volumes, &sphere))
    }
}

/// Root object `index` as the map lists it, by the sphere holding every
/// object attached to it, drawn or not.
fn root_group(objects: &LevelObjects, index: u32) -> Option<ObjectGroup> {
    let LightOwner { sphere, position } = objects.light_owner(index as usize)?;
    Some(ObjectGroup { sphere, position, instances: vec![index] })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_visibility::ClusterVolume;
    use blam_sim::objects::object_placement::test_placed_object;
    use blam_sim::render::render_lens_flares::FlareOwner;
    use blam_sim::render::render_lens_flares_halo4::{H4FlareInput, bare_flare};
    use blam_sim::render::render_lens_flares_reach::ListedLight;
    use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    fn at(x: f32, y: f32) -> [f32; 12] {
        let mut transform = IDENTITY_TRANSFORM;
        (transform[9], transform[10]) = (x, y);
        transform
    }

    fn cluster(index: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster: index }
    }

    /// A source of `owner` at `x`; an object's light reaches 2 from it.
    fn source(owner: FlareOwner, x: f32) -> H4LevelFlareSource {
        let mut flare = bare_flare();
        flare.flags.no_occlusion_test = true;
        let position = [x, 0.0, 0.0];
        let rest = H4FlareInput {
            position, forward: [1.0, 0.0, 0.0], scale: 1.0, tint: [1.0; 3],
            time: 0.0, age: 0.0, object_attached: false, effect_autofades: None,
        };
        let mut source = H4LevelFlareSource::new(owner, Arc::new(flare), rest);
        if matches!(owner, FlareOwner::ObjectLight { .. }) {
            let sphere = BoundingSphere { center: position, radius: 2.0 };
            source.listed_light = Some(ListedLight { sphere, priority: None });
            source.light_search = Some(LightSearch { point: position, bounds: sphere, falls_back: true, owner: None, end: None });
        }
        source
    }

    /// The map: cluster 0 up to x = 10, cluster 1 up to 20, 2 past it, and
    /// nothing below y = -50. A sphere reaches the clusters it overlaps.
    fn collection(sources: &[H4LevelFlareSource], objects: &LevelObjects) -> FlareCollection {
        let made = FlareCollection::new(sources, objects);
        let place = |x: f32| cluster(if x < 10.0 { 0 } else if x < 20.0 { 1 } else { 2 });
        let listed = made.list(
            GameId::Halo4,
            &|_, _| None,
            &|point| (point[1] > -50.0).then(|| place(point[0])),
            &|_, centre, radius, _| (place(centre[0] - radius).cluster..=place(centre[0] + radius).cluster).map(cluster).collect(),
        );
        assert!(made.listed.set(listed).is_ok());
        made
    }

    fn view() -> View {
        let forward = [1.0, 0.0, 0.0];
        View {
            position: [0.0; 3],
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.05),
            size: [64, 64],
            forward,
            depth: DepthConvention::Direct,
        }
    }

    /// The clusters `reached`, each seen up to y = 5, with the clusters `pvs`
    /// in the camera's row.
    fn sees(reached: &[u16], pvs: &[u16]) -> FlareRegion {
        let reached: Vec<_> = reached
            .iter()
            .map(|&cluster| RegionCluster {
                cluster: (0, cluster),
                volumes: vec![ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 5.0]] }],
                ..RegionCluster::default()
            })
            .collect();
        FlareRegion { reached: Arc::from(reached), pvs: pvs.iter().map(|&cluster| (0, cluster)).collect() }
    }

    fn region(reached: &[u16]) -> FlareRegion {
        sees(reached, reached)
    }

    /// No object here has a model: an attachment and a light flare are kept
    /// by the clusters their object and their light are in, not by a mesh.
    #[test]
    fn owners_are_collected_by_their_clusters_not_their_meshes() {
        // Object 0 at x = 5 with its child 1 at 14; object 2 at 30.
        let mut objects = LevelObjects {
            objects: vec![test_placed_object(0, "", at(5.0, 0.0)), test_placed_object(0, "", at(14.0, 0.0)), test_placed_object(0, "", at(30.0, 0.0))],
            ..LevelObjects::default()
        };
        for (index, object) in objects.objects.iter_mut().enumerate() {
            object.model = None;
            object.root = index as u32;
        }
        (objects.objects[1].parent, objects.objects[1].root) = (Some(0), 0);
        let sources = [
            source(FlareOwner::Object { object: 1, attachment: 0 }, 14.0),
            source(FlareOwner::Object { object: 2, attachment: 0 }, 30.0),
            // The light at 9 reaches cluster 1; its object is in cluster 2.
            source(FlareOwner::ObjectLight { object: 2, light: 0 }, 9.0),
            source(FlareOwner::Sky { sky: 0, attachment: 0 }, 0.0),
        ];
        let made = collection(&sources, &objects);
        let view = view();
        let kept = |reached: &[u16]| [0, 1, 2, 3].map(|index| made.keeps(index, None, Some(&region(reached)), &view));
        assert_eq!(kept(&[0]), [true, false, true, true]);
        assert_eq!(kept(&[1]), [true, false, true, true], "the child is listed with its root, the light where its bounds reach");
        assert_eq!(kept(&[2]), [false, true, false, true]);
        assert_eq!(kept(&[]), [false, false, false, true], "only a sky's flare asks for no owner");
        // Moved out of what the clusters are seen through, and back into a
        // cluster that never listed it.
        assert!(!made.keeps(1, Some(&at(0.0, 40.0)), Some(&region(&[2])), &view));
        assert!(made.keeps(1, Some(&at(-28.0, 0.0)), Some(&region(&[0])), &view));
        // Every cluster shown: the view alone.
        assert!(made.keeps(1, None, None, &view));
        assert!(!made.keeps(1, Some(&at(-60.0, 0.0)), None, &view), "behind the eye");
    }

    /// A light whose position is outside the map is found where its object
    /// is, unless it casts shadows, else at its attenuation's end; with none
    /// of them there, it is in no cluster.
    #[test]
    fn a_light_outside_the_map_is_found_by_its_object_or_its_end() {
        for (object_y, falls_back, end_y, kept) in [
            (0.0, true, -60.0, true),
            (0.0, false, -60.0, false),
            (0.0, false, 0.0, true),
            (-60.0, true, 0.0, true),
            (-60.0, true, -60.0, false),
        ] {
            let mut objects = LevelObjects { objects: vec![test_placed_object(0, "", at(15.0, object_y))], ..LevelObjects::default() };
            objects.objects[0].model = None;
            let mut light = source(FlareOwner::ObjectLight { object: 0, light: 0 }, 15.0);
            let search = light.light_search.as_mut().unwrap();
            search.point[1] = -60.0;
            (search.falls_back, search.owner, search.end) = (falls_back, objects.light_owner(0), Some([15.0, end_y, 0.0]));
            let made = collection(&[light], &objects);
            assert_eq!(
                made.keeps(0, None, Some(&region(&[1])), &view()),
                kept,
                "the object at y = {object_y}, falling back to it {falls_back}, the end at y = {end_y}"
            );
        }
    }

    /// A walk's clusters answer for its own view only.
    #[test]
    fn a_region_belongs_to_the_view_it_was_walked_for() {
        let made = FlareCollection::new(&[], &LevelObjects::default());
        let walked = view();
        *made.region.lock().unwrap() = Some((walked, region(&[4])));
        assert_eq!(made.region(&walked).map(|region| region.reached.len()), Some(1));
        assert!(made.region(&View { size: [32, 32], ..walked }).is_none());
    }

    /// An effect's flares ask only that a cluster of its location is in the
    /// camera's PVS: not that the walk reached it, nor that the view faces
    /// it. An attachment of the same object asks for both.
    #[test]
    fn an_effect_is_seen_by_its_location_not_by_its_object() {
        // Object 0 at x = 30, off to the side of every volume, and its
        // child 1.
        let mut objects = LevelObjects { objects: vec![test_placed_object(0, "", at(30.0, 40.0)), test_placed_object(0, "", at(30.0, 41.0))], ..LevelObjects::default() };
        objects.objects.iter_mut().for_each(|object| object.model = None);
        objects.objects[1].parent = Some(0);
        let effect = |object, x, visibility| {
            let mut made = source(FlareOwner::Effect { object, attachment: 0, part: 0 }, x);
            made.effect_visibility = Some(visibility);
            made
        };
        let own = blam_sim::render::render_lens_flares_halo4::FLAG_OWNER_OBJECT;
        let sources = [
            source(FlareOwner::Object { object: 0, attachment: 0 }, 30.0),
            effect(0, 30.0, EffectVisibility::CameraPvs),
            effect(1, 30.0, EffectVisibility::CameraPvs),
            effect(own, 15.0, EffectVisibility::CameraPvs),
            effect(0, 30.0, EffectVisibility::Always),
            effect(own, 15.0, EffectVisibility::Always),
        ];
        let made = collection(&sources, &objects);
        let view = view();
        let kept = |region: Option<FlareRegion>| [0, 1, 2, 3, 4, 5].map(|index| made.keeps(index, None, region.as_ref(), &view));
        assert_eq!(kept(Some(sees(&[0], &[0, 2]))), [false, true, true, false, true, true], "the PVS, past what the walk reached");
        assert_eq!(kept(Some(sees(&[0, 2], &[0, 2]))), [false, true, true, false, true, true], "the attachment is out of the volumes");
        assert_eq!(kept(Some(sees(&[0, 1], &[0, 1]))), [false, false, false, true, true, true]);
        assert_eq!(kept(Some(FlareRegion::nowhere())), [false, false, false, false, true, true], "a camera outside the map");
        assert_eq!(kept(None)[1..], [true; 5], "every cluster shown");
    }

    /// The level's own effect is located by its point, one on an object by
    /// the clusters of the object's root.
    #[test]
    fn effects_are_listed_where_they_are_located() {
        let mut objects = LevelObjects { objects: vec![test_placed_object(0, "", at(15.0, 0.0))], ..LevelObjects::default() };
        objects.objects[0].model = None;
        let own = blam_sim::render::render_lens_flares_halo4::FLAG_OWNER_OBJECT;
        let sources = [(own, 5.0), (own, 25.0), (0, 25.0)].map(|(object, x)| {
            let mut made = source(FlareOwner::Effect { object, attachment: 0, part: 0 }, x);
            made.effect_visibility = Some(EffectVisibility::CameraPvs);
            made
        });
        let made = collection(&sources, &objects);
        let listed = made.listed.get().unwrap();
        assert_eq!(listed[..2], [vec![(0, 0)], vec![(0, 2)]]);
        assert!(listed[2].contains(&(0, 1)), "{:?}", listed[2]);
        // Outside the map it is in no cluster, so no camera sees it.
        let mut lost = source(FlareOwner::Effect { object: own, attachment: 0, part: 0 }, 5.0);
        lost.rest.position[1] = -60.0;
        lost.effect_visibility = Some(EffectVisibility::CameraPvs);
        let made = collection(&[lost], &objects);
        assert!(!made.keeps(0, None, Some(&region(&[0, 1, 2])), &view()));
    }
}
