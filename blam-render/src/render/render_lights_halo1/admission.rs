//! Per-window light datum admission and the current structure receiver volumes.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::objects::lights_halo1::dynamic_light::CeDynamicLight;
use blam_sim::objects::light_locations::{LightOwner, LightSearch, level_light_location};
use blam_sim::objects::object_attachments_halo1::{HALO1_SPECULAR_RADIUS_SCALE, halo1_light_bounding_sphere};
use blam_sim::objects::object_edits::ObjectEdit;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use blam_tags::math::real_math::BoundingSphere;

use super::light_is_active;
use crate::render::render_structure_halo1::receiver_surfaces::ReceiverVolume;
use crate::render::render_visibility::CeVisibility;

// MCC 0x88DE30 and Sapien 0x500020, respectively.
const MAX_LIGHT_CLUSTERS: usize = 64;
const MAX_WINDOW_LIGHTS: usize = 128;

#[derive(Clone)]
struct LightPartition {
    sphere: BoundingSphere,
    clusters: Vec<ClusterReference>,
}

#[derive(Clone, Default)]
pub(crate) struct CeLightAdmission {
    lights: Vec<Arc<CeDynamicLight>>,
    /// Per light, its tag's `lens flare only radius`; none for a tag that
    /// did not load, whose light is listed nowhere.
    flare_radii: Vec<Option<f32>>,
    partitions: Vec<Option<LightPartition>>,
    by_cluster: HashMap<ClusterReference, Vec<usize>>,
    hidden: HiddenObjects,
}

impl CeLightAdmission {
    /// Uses the same light order as the two receiver builders' `per_light`.
    /// Cache the source's conservative sphere and portal links, as in
    /// `sub_7F9880` and `sub_7F9E50`. The changing radius is sampled below.
    /// `spheres`: each level object's bounding sphere. A light of an object
    /// in `hidden` takes no slot.
    pub(crate) fn new(level: &Level, lights: &[Arc<CeDynamicLight>], spheres: &[([f32; 3], f32)], reader: &TagLoader, hidden: &HiddenObjects) -> Self {
        let flare_radii = flare_only_radii(reader, lights);
        let partitions: Vec<_> = lights.iter().zip(&flare_radii).map(|(light, &flare_radius)| {
            let search = light_search(light, flare_radius?, light_owner(level, spheres, light))?;
            partition(level, &search)
        }).collect();
        let by_cluster = by_cluster(&partitions);
        Self { lights: lights.to_vec(), flare_radii, partitions, by_cluster, hidden: hidden.clone() }
    }

    /// These lights and those of `lights` past them, which an edit placed
    /// (their tags' `flare_radii` with them), each of `changed` (its index
    /// in `lights`, and the light as the edit leaves it) listed where it is
    /// now: the game links a light to its clusters again whenever its object
    /// moves. `owner` finds the object a light hangs on after the edit.
    pub(crate) fn edited(
        &self,
        level: &Level,
        lights: &[Arc<CeDynamicLight>],
        flare_radii: Vec<Option<f32>>,
        changed: &[(usize, &CeDynamicLight)],
        owner: &dyn Fn(&CeDynamicLight) -> Option<LightOwner>,
    ) -> Self {
        self.relisted(lights, flare_radii, changed, &|light, flare_radius| partition(level, &light_search(light, flare_radius, owner(light))?))
    }

    /// [`Self::edited`], `list` finding where a light is listed by its flare
    /// radius.
    fn relisted(
        &self,
        lights: &[Arc<CeDynamicLight>],
        flare_radii: Vec<Option<f32>>,
        changed: &[(usize, &CeDynamicLight)],
        list: &dyn Fn(&CeDynamicLight, f32) -> Option<LightPartition>,
    ) -> Self {
        let mut out = self.clone();
        out.lights = lights.to_vec();
        out.flare_radii.extend(flare_radii);
        out.flare_radii.resize(lights.len(), None);
        out.partitions.resize(lights.len(), None);
        for &(index, light) in changed {
            let there = light.edit.get() != Some(ObjectEdit::Gone);
            out.partitions[index] = out.flare_radii[index].filter(|_| there).and_then(|flare_radius| list(light, flare_radius));
        }
        out.by_cluster = by_cluster(&out.partitions);
        out
    }

    /// `lights_preprocess_scene` (Sapien 0x500020) gathers up to 128 datums
    /// through `structure_visibility_find_objects` (0x66FAC0), then submits
    /// dynamic lighting and flares separately. A dark light or a light with
    /// only a flare still occupies one slot in the gather.
    pub(crate) fn select(&self, visibility: Option<&CeVisibility>, time: f32) -> CeLightSelection<'_> {
        let mut drawn = vec![false; self.lights.len()];
        let mut admitted = Vec::new();
        if let Some(visibility) = visibility {
            'clusters: for visible in &visibility.clusters {
                let Some(indices) = self.by_cluster.get(&visible.cluster) else { continue };
                // The native cluster list prepends each newly linked datum.
                for &index in indices.iter().rev() {
                    if drawn[index] || !self.shown(&self.lights[index]) {
                        continue;
                    }
                    let Some(partition) = &self.partitions[index] else { continue };
                    if visible.sphere_visible(&partition.sphere) {
                        drawn[index] = true;
                        admitted.push(index);
                        if admitted.len() == MAX_WINDOW_LIGHTS {
                            break 'clusters;
                        }
                    }
                }
            }
        } else {
            // A preview without a BSP walk has no cluster partition to query.
            admitted.extend(self.lights.iter().enumerate().filter(|(_, light)| self.shown(light)).map(|(index, _)| index).take(MAX_WINDOW_LIGHTS));
        }
        let order = admitted.iter().copied().filter(|&index| {
            let light = &self.lights[index];
            drawn[index] = light.definition.dynamic && light_is_active(light.color(time), light.radius(time));
            drawn[index]
        }).collect();
        CeLightSelection { admission: self, admitted, order, drawn }
    }

    /// Whether `light` is in the world now, and its object in the view.
    fn shown(&self, light: &CeDynamicLight) -> bool {
        light.present() && !self.hidden.hides_index(light.object)
    }
}

pub(crate) struct CeLightSelection<'a> {
    admission: &'a CeLightAdmission,
    admitted: Vec<usize>,
    order: Vec<usize>,
    drawn: Vec<bool>,
}

impl CeLightSelection<'_> {
    pub(crate) fn indices(&self) -> &[usize] {
        &self.order
    }

    pub(crate) fn datum_indices(&self) -> &[usize] {
        &self.admitted
    }

    /// The current pass's sphere and the original light links. The gather
    /// applies the view's visibility bits per surface, including surfaces
    /// shared by a linked cluster and other clusters.
    pub(crate) fn receivers(&self, index: usize, time: f32, specular: bool) -> Option<(ReceiverVolume, Option<&[ClusterReference]>)> {
        if !self.drawn.get(index).copied()? {
            return None;
        }
        let light = &self.admission.lights[index];
        if specular && light.definition.no_specular {
            return None;
        }
        let scale = if specular { HALO1_SPECULAR_RADIUS_SCALE } else { 1.0 };
        let place = light.place();
        let (center, radius) = halo1_light_bounding_sphere(place.position, place.forward, light.radius(time) * scale, &light.definition);
        if radius <= 0.0 || !radius.is_finite() || !center.into_iter().all(f32::is_finite) {
            return None;
        }
        let clusters = self.admission.partitions[index].as_ref().map(|partition| partition.clusters.as_slice());
        Some((ReceiverVolume::sphere(BoundingSphere { center, radius }), clusters))
    }
}

/// The object `light` hangs on, an effect's light included; none for an
/// ownerless one. `spheres` has each level object's bounding sphere.
fn light_owner(level: &Level, spheres: &[([f32; 3], f32)], light: &CeDynamicLight) -> Option<LightOwner> {
    let &(center, radius) = spheres.get(light.object)?;
    let placement = level.scenario.placements.get(level.objects.get(light.object)?.placement as usize)?;
    Some(LightOwner { sphere: BoundingSphere { center, radius }, position: placement.position.to_array() })
}

/// The `lens flare only radius` of each of `lights`' tags, each tag read
/// once; none for one that does not load.
pub(crate) fn flare_only_radii(reader: &TagLoader, lights: &[Arc<CeDynamicLight>]) -> Vec<Option<f32>> {
    let mut known: HashMap<&str, Option<f32>> = HashMap::new();
    lights
        .iter()
        .map(|light| {
            let path = light.definition.tag.path.as_str();
            *known.entry(path).or_insert_with(|| {
                let tag = reader.load(path, "light", *b"ligh").ok()?;
                Some(tag.root().read_real("lens flare only radius").unwrap_or(0.0))
            })
        })
        .collect()
}

/// The lights listed in each cluster, in the lights' order.
fn by_cluster(partitions: &[Option<LightPartition>]) -> HashMap<ClusterReference, Vec<usize>> {
    let mut out: HashMap<ClusterReference, Vec<usize>> = HashMap::new();
    for (index, partition) in partitions.iter().enumerate() {
        for &cluster in partition.iter().flat_map(|partition| &partition.clusters) {
            out.entry(cluster).or_default().push(index);
        }
    }
    out
}

/// Where `light` is looked for, and its bounding sphere; none where the
/// sphere is not finite.
fn light_search(light: &CeDynamicLight, flare_radius: f32, owner: Option<LightOwner>) -> Option<LightSearch> {
    let mut reach = light.reach();
    if !light.definition.no_specular {
        reach *= HALO1_SPECULAR_RADIUS_SCALE;
    }
    let place = light.place();
    let (center, radius) = if flare_radius > reach {
        (place.position, flare_radius)
    } else {
        halo1_light_bounding_sphere(place.position, place.forward, reach, &light.definition)
    };
    if !radius.is_finite() || !center.into_iter().all(f32::is_finite) {
        return None;
    }
    Some(LightSearch { point: place.position, bounds: BoundingSphere { center, radius }, falls_back: true, owner, end: None })
}

fn partition(level: &Level, search: &LightSearch) -> Option<LightPartition> {
    let seed = level_light_location(level, search)?;
    level.portals.bsp(seed.bsp)?.clusters.get(usize::from(seed.cluster))?;
    let sphere = search.bounds;
    let clusters = structure_clusters_in_sphere(&level.portals, seed, engine_point(sphere.center), sphere.radius, MAX_LIGHT_CLUSTERS);
    Some(LightPartition { sphere, clusters })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::objects::lights_halo1::dynamic_light::CeLightLook;
    use blam_sim::objects::object_functions::object_functions_halo1::{BoundsMode, CeFunction, CeObjectFunctionState, CeObjectFunctions, Source};
    use blam_sim::scenario::scenario_level_assembly_halo1::Halo1LightDefinition;
    use blam_sim::tag_files::tag_options_halo1::{PeriodicFunction, TransitionFunction};
    use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
    use blam_tags::math::{RealPoint3d, RealVector3d};

    fn light(color: [f32; 4], radius: f32) -> Arc<CeDynamicLight> {
        Arc::new(CeDynamicLight {
            object: 0,
            definition: Halo1LightDefinition {
                dynamic: true,
                radius,
                radius_modifier: (0.0, 1.0),
                color_lower: color,
                color_upper: color,
                ..Default::default()
            },
            look: Arc::new(CeLightLook::default()),
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            primary: None,
            change_color: None,
            change_colors: [[1.0; 3]; 4],
            functions: None,
            fixed: Some(1.0),
            live: None,
            held: Default::default(),
            edit: Default::default(),
        })
    }

    /// The lights of objects 0 and 1: as datums, and on object 2 in their
    /// reach.
    pub(crate) fn hiding_probes(hidden: &HiddenObjects) -> Vec<HidingProbe> {
        use blam_sim::objects::lights_halo1::dynamic_light::ce_object_point_lights;
        // Object 0's is 1 along +x, object 1's 2.
        let lamp = |object: usize| Arc::new(CeDynamicLight { object, position: [object as f32 + 1.0, 0.0, 0.0], ..(*light([1.0; 4], 10.0)).clone() });
        let lights = vec![lamp(0), lamp(1)];
        let reaching = ce_object_point_lights(&lights, 2, [0.0; 3], 0.5, 0.0, hidden);
        let admission = CeLightAdmission { lights, hidden: hidden.clone(), ..Default::default() };
        vec![
            HidingProbe::new("dynamic lights", move |_| admission.select(None, 0.0).datum_indices().iter().map(|&index| index as u32).collect()),
            HidingProbe::new("lights on other objects", move |_| reaching.rows().chunks(3).map(|light| light[0]).filter(|row| row[3] > 0.0).map(|row| row[0] as u32 - 1).collect()),
        ]
    }

    /// A light on an object is listed from where the object is, an effect's
    /// light too, though the light itself is outside the world (a lamp whose
    /// marker is in the wall it hangs on); an ownerless light from its
    /// bounds' centre, and not at all when that is outside.
    #[test]
    fn a_light_is_listed_from_where_its_object_is() {
        use blam_sim::objects::light_locations::LightLocationRule;
        use blam_sim::structures::cluster_partitions::{ObjectLocationRetry, object_stored_location};
        use blam_tags::game::GameId;
        // The world is x > 0; the light at the origin is outside it.
        let locate = |p: [f32; 3]| (p[0] > 0.0).then(|| ClusterReference { bsp: 0, cluster: p[0] as u16 });
        let at_owner = |owner: &LightOwner| object_stored_location(ObjectLocationRetry::for_game(GameId::HaloCe), None, &locate, &owner.sphere, owner.position);
        let found = |light: &CeDynamicLight, owner| {
            let search = light_search(light, 0.0, owner).unwrap();
            LightLocationRule::for_game(GameId::HaloCe).locate(&search, &locate, &at_owner, &|_, _| panic!("no contact in Halo CE")).map(|found| found.cluster)
        };
        let owner = |centre: f32, position: f32| LightOwner { sphere: BoundingSphere { center: [centre, 0.0, 0.0], radius: 1.0 }, position: [position, 0.0, 0.0] };
        let mut effect = (*light([1.0; 4], 2.0)).clone();
        // No cone: the bounds' centre is the light's position.
        effect.definition.cutoff_angle = std::f32::consts::PI;
        let mut attached = effect.clone();
        attached.fixed = None;
        for light in [&attached, &effect] {
            assert_eq!(found(light, Some(owner(5.5, 7.5))), Some(5), "the object's centre");
            assert_eq!(found(light, Some(owner(-1.0, 7.5))), Some(7), "then its position");
            assert_eq!(found(light, Some(owner(-1.0, -1.0))), None, "and nowhere else");
        }
        assert_eq!(found(&effect, None), None, "ownerless and outside");
        let mut inside = effect;
        inside.position = [3.5, 0.0, 0.0];
        assert_eq!(found(&inside, None), Some(3));
        assert_eq!(found(&inside, Some(owner(5.5, 7.5))), Some(5), "the object's place comes before the light's own");
    }

    /// An edit lists its object's lights where they went, a gone object's
    /// nowhere and a rebuilt one's after them; the others stay as listed,
    /// and so does the loaded table.
    #[test]
    fn an_edited_objects_lights_are_listed_where_they_went() {
        use blam_sim::objects::object_edits::{ObjectEdits, ObjectMove};
        let cluster = |cluster| ClusterReference { bsp: 0, cluster };
        // One cluster a unit along +x.
        let list = |light: &CeDynamicLight, _: f32| {
            let center = light.place().position;
            Some(LightPartition { sphere: BoundingSphere { center, radius: 1.0 }, clusters: vec![cluster(center[0] as u16)] })
        };
        let lamp = |object: usize| Arc::new(CeDynamicLight { object, ..(*light([1.0; 4], 1.0)).clone() });
        let mut lights = vec![lamp(0), lamp(1), lamp(2)];
        let loaded = CeLightAdmission::default();
        let at_rest: Vec<(usize, &CeDynamicLight)> = lights.iter().map(|light| &**light).enumerate().collect();
        let loaded = loaded.relisted(&lights, vec![Some(0.0); 3], &at_rest, &list);
        assert_eq!(loaded.by_cluster, HashMap::from([(cluster(0), vec![0, 1, 2])]));

        let mut edits = ObjectEdits::default();
        edits.insert(0, ObjectEdit::Moved(ObjectMove(blam_tags::math::matrix_math::translation([4.0, 0.0, 0.0]))));
        edits.insert(1, ObjectEdit::Gone);
        lights.push(lamp(1));
        let now: Vec<_> = lights.iter().enumerate().map(|(index, light)| light.after(edits.of((index < 3).then_some(light.object as u32)))).collect();
        let changed = [(0, &*now[0]), (1, &*now[1]), (3, &*now[3])];
        let edited = loaded.relisted(&lights, vec![Some(0.0)], &changed, &list);
        assert_eq!(edited.by_cluster, HashMap::from([(cluster(4), vec![0]), (cluster(0), vec![2, 3])]));
        assert_eq!(loaded.by_cluster, HashMap::from([(cluster(0), vec![0, 1, 2])]));
    }

    #[test]
    fn window_admits_sources_but_keeps_original_cluster_links_for_gather() {
        let near = ClusterReference { bsp: 0, cluster: 0 };
        let separate = ClusterReference { bsp: 0, cluster: 1 };
        let hidden = ClusterReference { bsp: 0, cluster: 2 };
        let partition = |y| Some(LightPartition { sphere: BoundingSphere { center: [4.0, y, 0.0], radius: 1.0 }, clusters: vec![near, hidden] });
        let admission = CeLightAdmission {
            lights: vec![light([1.0; 4], 1.0), light([1.0; 4], 1.0), light([0.0; 4], 1.0), light([1.0; 4], 0.0)],
            partitions: vec![partition(0.0), partition(10.0), partition(0.0), partition(0.0)],
            by_cluster: HashMap::from([(near, vec![0, 1, 2, 3]), (hidden, vec![0, 1, 2, 3])]),
            ..Default::default()
        };
        let region = VisibilityRegion {
            clusters: vec![
                VisibleCluster { cluster: near, first_volume: 0, volume_count: 0 },
                VisibleCluster { cluster: separate, first_volume: 0, volume_count: 0 },
            ],
            ..Default::default()
        };
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0; 2],
            z_near: 1.0,
            z_far: None,
        };
        let visibility = CeVisibility::from_region(&region, &projection, 20.0);

        let main = admission.select(Some(&visibility), 0.0);
        assert_eq!(main.datum_indices(), [3, 2, 0], "black and zero-radius lights still occupy slots");
        assert_eq!(main.indices(), [0], "portal frustum, black light, and zero radius gates");
        let (_, clusters) = main.receivers(0, 0.0, false).unwrap();
        assert_eq!(clusters.unwrap(), [near, hidden], "only the individual surface IDs are intersected with view visibility");

        let mirror = admission.select(None, 0.0);
        assert_eq!(mirror.indices(), [0, 1], "a view without its own walk does not inherit another view's walk");
    }

    #[test]
    fn flare_only_datums_share_the_per_window_light_cap() {
        let cluster = ClusterReference { bsp: 0, cluster: 0 };
        let other = ClusterReference { bsp: 0, cluster: 1 };
        let sphere = BoundingSphere { center: [4.0, 0.0, 0.0], radius: 1.0 };
        let mut flare_only = light([1.0; 4], 1.0);
        let definition = &mut Arc::get_mut(&mut flare_only).unwrap().definition;
        definition.dynamic = false;
        definition.lens_flare = Some(blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "test".into() });
        assert!(flare_only.point_rows(0.0).is_none());
        let on_object = |light: &CeDynamicLight, object| Arc::new(CeDynamicLight { object, ..light.clone() });
        let admission = CeLightAdmission {
            lights: std::iter::once(light([1.0; 4], 1.0)).chain((0..128).map(|index| on_object(&flare_only, if index == 0 { 5 } else { 0 }))).collect(),
            partitions: (0..129).map(|index| Some(LightPartition { sphere, clusters: if index == 0 { vec![cluster, other] } else { vec![cluster] } })).collect(),
            by_cluster: HashMap::from([(cluster, (0..129).collect()), (other, vec![0])]),
            ..Default::default()
        };
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0; 2],
            z_near: 1.0,
            z_far: None,
        };
        let visibility = |cluster| {
            let region = VisibilityRegion { clusters: vec![VisibleCluster { cluster, first_volume: 0, volume_count: 0 }], ..Default::default() };
            CeVisibility::from_region(&region, &projection, 20.0)
        };
        let crowded = visibility(cluster);
        let main = admission.select(Some(&crowded), 0.0);
        assert_eq!(main.datum_indices().len(), 128);
        assert_eq!(main.datum_indices()[0], 128, "cluster links are walked newest first");
        assert!(main.indices().is_empty(), "the dynamic light lost its slot to flare-only datums");
        assert!(main.receivers(128, 0.0, false).is_none());
        let separate = visibility(other);
        let mirror = admission.select(Some(&separate), 0.0);
        assert_eq!(mirror.datum_indices(), [0]);
        assert_eq!(mirror.indices(), [0], "the other view has its own cap");

        // A hidden object's datum gives up its slot, in every view.
        admission.hidden.set(std::collections::HashSet::from([5]));
        let main = admission.select(Some(&crowded), 0.0);
        assert_eq!(main.indices(), [0], "the dynamic light has a slot again");
        assert!(!main.datum_indices().contains(&1));
        admission.hidden.set(std::collections::HashSet::from([0]));
        assert_eq!(admission.select(None, 0.0).datum_indices(), [1], "with no walk too");
        admission.hidden.set(std::collections::HashSet::new());
        assert!(admission.select(Some(&crowded), 0.0).indices().is_empty(), "shown again");
    }

    #[test]
    fn receiver_sphere_uses_the_views_current_animated_radius() {
        let function = CeFunction {
            invert: false,
            additive: false,
            rate: 1.0,
            scale_period_by: Source::None,
            function: PeriodicFunction::Slide,
            scale_function_by: Source::None,
            wobble_function: PeriodicFunction::One,
            wobble_rate: 0.0,
            wobble_magnitude: 0.0,
            square_threshold: 0.0,
            steps: 0,
            sawtooth: 0,
            add: Source::None,
            scale_result_by: Source::None,
            map_to: TransitionFunction::Linear,
            bounds_mode: BoundsMode::Clip,
            bounds: [0.0, 1.0],
            scale_by: 0.0,
            usage: String::new(),
            always_active: false,
            turn_off_with: None,
        };
        let mut animated = light([1.0; 4], 1.0);
        let source = Arc::get_mut(&mut animated).unwrap();
        source.fixed = None;
        source.primary = Some(0);
        source.functions = Some(Arc::new(CeObjectFunctionState {
            functions: CeObjectFunctions { functions: vec![function], ..Default::default() },
            inputs: [0.0; 4],
            clock_offset: 0.0,
        }));
        assert!(!light_is_active(animated.color(0.0), animated.radius(0.0)));
        assert!(light_is_active(animated.color(0.5), animated.radius(0.5)));
        // CE samples Slide through a baked periodic table. Half a second
        // need not correspond to half of the light's maximum reach.
        let current = animated.radius(0.5);
        assert!(current > 0.0 && current < animated.reach());
        let admission = CeLightAdmission { lights: vec![animated], partitions: vec![None], ..Default::default() };
        assert!(admission.select(None, 0.0).receivers(0, 0.0, false).is_none());
        let selection = admission.select(None, 0.5);
        let (diffuse, _) = selection.receivers(0, 0.5, false).unwrap();
        let (specular, _) = selection.receivers(0, 0.5, true).unwrap();
        assert_eq!(diffuse.sphere.radius, current);
        assert_eq!(specular.sphere.radius, 2.0 * current);
    }
}
