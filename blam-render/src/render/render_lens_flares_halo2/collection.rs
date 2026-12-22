//! Which of a level's flares a view submits (MCC Sapien addresses).
//!
//! `light_submit_lens_flares` runs for each light in the camera's collection
//! (`0x9F9790` → `0x8131E0` → `0x9F7E00`), and
//! `render_submit_object_attachments` for each object in it (`0x819EE0` →
//! `0x813240` → `0x8208A0`). Both are collected through the clusters their
//! own bounds reach, whatever model they draw. A light must also be bright
//! enough and not faded out by its distance (`0x673F70` asks `0x9F7580`). An
//! effect's `lens_flare` part asks for no view (`0x81FF80` → `0x6FCDD0`).

use std::collections::HashMap;

use blam_sim::objects::light_locations::{LightOwner, LightPartition, level_light_location, level_light_reach, level_object_location};
use blam_sim::objects::object_attachments_halo2::Halo2FlareLight;
use blam_sim::objects::object_edits::{ObjectEdit, ObjectEdits};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::real_math::BoundingSphere;

use crate::render::render_visibility::{VisibilityRegionView, collect_lights};

/// What a view must have collected for a flare to be submitted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum H2FlareCollector {
    Light(Halo2FlareLight),
    Object(LightOwner),
    /// Nothing: an effect's own flare.
    Always,
    /// The flare of an object an edit took away.
    Never,
}

impl H2FlareCollector {
    /// Where the map has it, and its sphere; none for one it does not hold.
    fn located(&self, level: &Level) -> Option<(ClusterReference, BoundingSphere)> {
        match self {
            Self::Light(light) => Some((level_light_location(level, &light.search)?, light.search.bounds)),
            Self::Object(object) => Some((level_object_location(level, object)?, object.sphere)),
            Self::Always | Self::Never => None,
        }
    }

    fn edited(&self, edit: ObjectEdit) -> Self {
        match (self, edit) {
            (_, ObjectEdit::Gone) => Self::Never,
            (Self::Light(light), ObjectEdit::Moved(by)) => Self::Light(light.moved(&by)),
            (Self::Object(object), ObjectEdit::Moved(by)) => Self::Object(object.moved(&by)),
            (Self::Always | Self::Never, ObjectEdit::Moved(_)) => *self,
        }
    }
}

/// One flare of a level.
#[derive(Debug, Clone, Copy)]
pub struct H2CollectedFlare {
    pub collector: H2FlareCollector,
    /// The object it goes with, in the level's list; a scenario light's
    /// goes with none.
    pub object: Option<u32>,
}

/// A level's light and object flares, and the clusters each is collected
/// through.
#[derive(Default)]
pub struct H2FlareCollection {
    flares: Vec<H2CollectedFlare>,
    /// Per flare, the clusters listing its light or its object.
    listed: LightPartition,
    /// The flare each reflection's instance draws.
    instances: HashMap<u32, usize>,
}

impl H2FlareCollection {
    pub fn of_level(level: &Level, flares: Vec<H2CollectedFlare>, instances: HashMap<u32, usize>) -> Self {
        let located = flares.iter().map(|flare| flare.collector.located(level)).collect();
        let listed = LightPartition::new(located, &|start, bounds| level_light_reach(level, start, bounds));
        Self { flares, listed, instances }
    }

    /// This collection after `edits`: a moved object's flares are collected
    /// where it went, and none of one that is gone.
    #[must_use]
    pub fn edited(&self, level: &Level, edits: &ObjectEdits) -> Self {
        let (flares, changed) = self.edited_flares(edits);
        let relisted = changed.into_iter().map(|index| (index, flares[index as usize].collector.located(level))).collect();
        let listed = self.listed.relisted(relisted, &|start, bounds| level_light_reach(level, start, bounds));
        Self { flares, listed, instances: self.instances.clone() }
    }

    /// This collection with `flares` after its own, and the flare of those
    /// each of `instances` draws: what a rebuilt object brings.
    #[must_use]
    pub fn with(self, level: &Level, flares: Vec<H2CollectedFlare>, instances: impl IntoIterator<Item = (u32, usize)>) -> Self {
        let located = flares.iter().map(|flare| flare.collector.located(level)).collect();
        self.with_located(flares, located, instances, &|start, bounds| level_light_reach(level, start, bounds))
    }

    /// [`Self::with`], each of `flares` where `located` says.
    fn with_located(
        mut self,
        flares: Vec<H2CollectedFlare>,
        located: Vec<Option<(ClusterReference, BoundingSphere)>>,
        instances: impl IntoIterator<Item = (u32, usize)>,
        reach: &dyn Fn(ClusterReference, &BoundingSphere) -> Vec<ClusterReference>,
    ) -> Self {
        let first = self.flares.len();
        self.instances.extend(instances.into_iter().map(|(instance, flare)| (instance, first + flare)));
        self.flares.extend(flares);
        // A level whose lists have no flare yet has no lists to add to.
        self.listed = if first == 0 { LightPartition::new(located, reach) } else { self.listed.relisted((first as u32..).zip(located).collect(), reach) };
        self
    }

    /// The flares after `edits`, and which of them those changed.
    fn edited_flares(&self, edits: &ObjectEdits) -> (Vec<H2CollectedFlare>, Vec<u32>) {
        let mut flares = self.flares.clone();
        let mut changed = Vec::new();
        for (index, flare) in flares.iter_mut().enumerate() {
            if let Some(edit) = edits.of(flare.object) {
                flare.collector = flare.collector.edited(edit);
                changed.push(index as u32);
            }
        }
        (flares, changed)
    }

    /// Collect from the clusters a walk reached; `None` with every cluster
    /// shown or no walk, when the whole view stands for them.
    pub fn collect(&self, region: Option<&VisibilityRegionView>) {
        collect_lights(&self.listed, region);
    }

    /// Which flare instances `view` submits. An instance of no flare here
    /// (a sky's) passes.
    pub fn submits(&self, view: &View) -> impl Fn(u32) -> bool {
        let collected = self.listed.considered(view);
        let eye = view.position;
        move |instance| {
            let Some(&index) = self.instances.get(&instance) else { return true };
            self.flares.get(index).is_some_and(|flare| match &flare.collector {
                H2FlareCollector::Light(light) => collected(index) && light.reaches(eye),
                H2FlareCollector::Object(_) => collected(index),
                H2FlareCollector::Always => true,
                H2FlareCollector::Never => false,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_sim::objects::object_attachments_halo2::Halo2LightDefinition;
    use blam_sim::objects::object_edits::ObjectMove;
    use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
    use blam_tags::math::matrix_math::translation;

    use crate::render::render_visibility::RegionCluster;

    /// Looking down +x from the origin.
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

    /// A light at `x` that reaches 1 and begins to fade 5 past that.
    fn light(x: f32) -> H2FlareCollector {
        let definition = Halo2LightDefinition { size: [1.0; 2], radius: 1.0, fade_begins: 5.0, ..Halo2LightDefinition::default() };
        H2FlareCollector::Light(definition.flare_light([x, 0.0, 0.0], [1.0, 0.0, 0.0], None, None).expect("a light"))
    }

    fn object(x: f32) -> H2FlareCollector {
        let position = [x, 0.0, 0.0];
        H2FlareCollector::Object(LightOwner { sphere: BoundingSphere { center: position, radius: 1.0 }, position })
    }

    /// Cluster 0 is up to x = 6 and cluster 1 past it.
    fn in_cluster(collector: &H2FlareCollector) -> Option<(ClusterReference, BoundingSphere)> {
        let sphere = match collector {
            H2FlareCollector::Light(light) => light.search.bounds,
            H2FlareCollector::Object(object) => object.sphere,
            H2FlareCollector::Always | H2FlareCollector::Never => return None,
        };
        Some((ClusterReference { bsp: 0, cluster: u16::from(sphere.center[0] >= 6.0) }, sphere))
    }

    /// The flares as instances 10, 11, …, each of an object of its own.
    fn collection(collectors: &[H2FlareCollector]) -> H2FlareCollection {
        H2FlareCollection {
            flares: collectors.iter().enumerate().map(|(index, &collector)| H2CollectedFlare { collector, object: Some(index as u32) }).collect(),
            listed: LightPartition::new(collectors.iter().map(in_cluster).collect(), &|start, _| vec![start]),
            instances: (0..collectors.len()).map(|index| (10 + index as u32, index)).collect(),
        }
    }

    fn region(clusters: &[u16]) -> VisibilityRegionView {
        VisibilityRegionView { clusters: clusters.iter().map(|&cluster| RegionCluster { cluster: (0, cluster), ..RegionCluster::default() }).collect() }
    }

    /// The instances of `made` a view submits, a sky's (99) asked for too.
    fn submitted(made: &H2FlareCollection) -> Vec<u32> {
        let view = view();
        let submits = made.submits(&view);
        (10..10 + made.flares.len() as u32).chain([99]).filter(|&instance| submits(instance)).collect()
    }

    /// A light's flare follows the clusters its light is in, an object's
    /// those its object is in, and an effect's none. With no walk the view's
    /// own frustum stands for them.
    #[test]
    fn a_flare_is_submitted_with_the_light_or_object_it_hangs_on() {
        let made = collection(&[light(3.0), light(9.0), object(3.0), object(9.0), H2FlareCollector::Always, object(-9.0)]);
        made.collect(Some(&region(&[0])));
        assert_eq!(submitted(&made), [10, 12, 14, 15, 99], "the object behind the eye is in cluster 0 too");
        made.collect(Some(&region(&[1])));
        assert_eq!(submitted(&made), [11, 13, 14, 99]);
        made.collect(Some(&region(&[])));
        assert_eq!(submitted(&made), [14, 99]);
        made.collect(None);
        assert_eq!(submitted(&made), [10, 11, 12, 13, 14, 99], "every cluster shown: what the view meets");
    }

    /// A light 1 wide that begins to fade 5 past that is gone 16 away, and
    /// its flare with it, though the walk still reaches its cluster. An
    /// object that far keeps its own.
    #[test]
    fn a_light_faded_out_by_its_distance_submits_no_flare() {
        let made = collection(&[light(15.9), light(16.1), object(16.1)]);
        made.collect(Some(&region(&[1])));
        assert_eq!(submitted(&made), [10, 12, 99]);
    }

    /// An object's edit takes its flares along: moved out of cluster 0 they
    /// are collected through cluster 1, and an object that is gone submits
    /// none, its effects' neither. The control: an object left alone.
    #[test]
    fn an_edited_objects_flares_are_collected_where_it_went() {
        let made = collection(&[light(3.0), object(3.0), object(3.0), H2FlareCollector::Always]);
        let mut edits = ObjectEdits::default();
        for moved in [0, 1] {
            edits.insert(moved, ObjectEdit::Moved(ObjectMove(translation([5.0, 0.0, 0.0]))));
        }
        edits.insert(3, ObjectEdit::Gone);
        let (flares, changed) = made.edited_flares(&edits);
        assert_eq!(changed, [0, 1, 3]);
        let collectors: Vec<H2FlareCollector> = flares.iter().map(|flare| flare.collector).collect();
        assert_eq!(collectors, [light(8.0), object(8.0), object(3.0), H2FlareCollector::Never]);
        let edited = collection(&collectors);
        edited.collect(Some(&region(&[1])));
        assert_eq!(submitted(&edited), [10, 11, 99]);
    }

    /// The flares of an object built again join those the level has, in the
    /// clusters they are in, and in a level that had none.
    #[test]
    fn a_rebuilt_objects_flares_join_the_levels() {
        for loaded in [vec![], vec![light(3.0), light(9.0)]] {
            let first = 10 + loaded.len() as u32;
            let added = [object(9.0), object(3.0), H2FlareCollector::Always];
            let flares = added.iter().map(|&collector| H2CollectedFlare { collector, object: Some(7) }).collect();
            let located = added.iter().map(in_cluster).collect();
            let made = collection(&loaded).with_located(flares, located, (0..3).map(|flare| (first + flare as u32, flare)), &|start, _| vec![start]);
            made.collect(Some(&region(&[1])));
            let loaded_here = if loaded.is_empty() { None } else { Some(11) };
            assert_eq!(submitted(&made), loaded_here.into_iter().chain([first, first + 2, 99]).collect::<Vec<_>>());
        }
    }
}
