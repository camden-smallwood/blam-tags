//! What hangs from a Halo 4 (or H2AMP) level's objects beyond their own
//! instances, and its copy after an edit of them: the objects' own screen
//! lights, their shadows, and the level's spots that reach them. The lens
//! flares are not here: they read their object's place from the scene each
//! frame (`render_lens_flares_halo4::level`).

use std::collections::BTreeSet;
use std::sync::Arc;

use blam_sim::objects::light_locations::{LightPartition, LightSearch};
use blam_sim::objects::object_edits::ObjectEdits;
use blam_sim::objects::object_placement::LevelObjects;
use blam_sim::scenario::scenario_zone_state::Level;

use super::Halo4Part;
use crate::render::render_lightmap_shadows_halo4::H4ObjectShadows;
use crate::render::render_lights_halo4::H4LightListing;
use crate::render::render_lights_halo4::forward::H4ForwardLights;
use crate::render::render_lights_halo4::screen::H4ScreenLight;
use crate::render::render_lights_halo4::shadows::H4LightShadows;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

/// The objects' own lights, by the material each draws with.
type ObjectLights = Vec<(MaterialId, Arc<H4ScreenLight>)>;

/// The tables of one state of the level's objects: as loaded, or as an edit
/// left them.
#[derive(Clone)]
pub struct H4Followers {
    objects: LevelObjects,
    lights: ObjectLights,
    /// The clusters that list each light of [`Self::lights`] an edit moved
    /// (the rest stay in the loaded level's lists).
    pub(crate) moved_lists: LightPartition,
    moved: BTreeSet<usize>,
    pub(super) object_shadows: Option<H4ObjectShadows>,
    pub(super) light_shadows: Option<H4LightShadows>,
    pub(super) forward: Option<H4ForwardLights>,
}

impl H4Followers {
    /// `part`'s, as loaded.
    pub fn loaded(part: &Halo4Part) -> Self {
        Self {
            objects: part.objects.list.clone(),
            lights: part.object_lights.clone(),
            moved_lists: LightPartition::default(),
            moved: BTreeSet::new(),
            object_shadows: part.object_shadows.clone(),
            light_shadows: part.light_shadows.clone(),
            forward: part.forward.clone(),
        }
    }

    /// These after `edits`, whose objects already stand in `scene` where
    /// the edit put them. A moved light is listed in the clusters it reaches
    /// from there.
    #[must_use]
    pub fn edited(&self, level: &Level, scene: &mut Scene, edits: &ObjectEdits) -> Self {
        let mut objects = self.objects.clone();
        objects.follow(edits);
        let (lights, moved, moved_lists) = lights_edited(&self.lights, &self.moved, edits, &|searches| LightPartition::of_level(level, searches));
        for (material, light) in &lights {
            if let Some(entry) = scene.materials.get_mut(material.0 as usize) {
                *entry = MaterialEntry { passes: light.clone() };
            }
        }
        Self {
            lights,
            moved_lists,
            moved,
            object_shadows: self.object_shadows.as_ref().map(|shadows| shadows.edited(scene, edits, &objects)),
            light_shadows: self.light_shadows.as_ref().map(|shadows| shadows.edited(scene, edits)),
            forward: self.forward.as_ref().map(|forward| forward.edited(scene, edits)),
            objects,
        }
    }
}

/// `lights` after `edits`, which of them any edit so far moved (`moved`
/// before this one), and those lights' own lists, which `list` makes. A
/// light no cluster lists moves without joining them.
fn lights_edited(
    lights: &[(MaterialId, Arc<H4ScreenLight>)],
    moved: &BTreeSet<usize>,
    edits: &ObjectEdits,
    list: &dyn Fn(Vec<Option<LightSearch>>) -> LightPartition,
) -> (ObjectLights, BTreeSet<usize>, LightPartition) {
    let mut lights = lights.to_vec();
    let mut moved = moved.clone();
    for (index, (_, light)) in lights.iter_mut().enumerate() {
        let Some(edit) = edits.of(light.owner()) else { continue };
        *light = Arc::new(light.edited(edit));
        if light.search().is_some() {
            moved.insert(index);
        } else {
            moved.remove(&index);
        }
    }
    let lists = list(moved.iter().map(|&index| lights[index].1.search()).collect());
    for (place, &index) in moved.iter().enumerate() {
        let light = &mut lights[index].1;
        *light = Arc::new(H4ScreenLight::clone(light).listed(light.search(), H4LightListing::new(&lists, place)));
    }
    (lights, moved, lists)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::objects::object_edits::{ObjectEdit, ObjectMove};
    use blam_sim::objects::object_lights_halo4::H4LitLight;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::visibility::hidden_objects::HiddenObjects;
    use blam_tags::math::real_math::BoundingSphere;

    /// Objects 0 to 2 each have a light in cluster 0, object 3 a cheap one.
    /// Object 1's goes to cluster 1, and stays there through an edit of
    /// object 2, which then is gone. The loaded lists keep object 0's.
    #[test]
    fn a_moved_light_is_collected_where_it_went() {
        let cluster_of = |x: f32| ClusterReference { bsp: 0, cluster: (x / 10.0) as u16 };
        let list = |searches: Vec<Option<LightSearch>>| {
            LightPartition::new(searches.into_iter().map(|search| search.map(|search| (cluster_of(search.point[0]), search.bounds))).collect(), &|start, _| vec![start])
        };
        let search = LightSearch { point: [1.0, 0.0, 0.0], bounds: BoundingSphere { center: [1.0, 0.0, 0.0], radius: 2.0 }, falls_back: true, owner: None, end: None };
        let loaded_lists = list(vec![Some(search); 3]);
        let lit = H4LitLight { physical: false, spot: false, specular: 0.0, diffuse: 1.0, position: [1.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], color: [1.0; 3], start: 1.0, end: 2.0, outer: 6.3, inner: 6.3 };
        let loaded: ObjectLights = (0..4)
            .map(|object| {
                let light = H4ScreenLight::for_tests(lit.clone()).with_owner(Some(object), &HiddenObjects::default());
                let light = if object < 3 { light.listed(Some(search), H4LightListing::new(&loaded_lists, object as usize)) } else { light };
                (MaterialId(object), Arc::new(light))
            })
            .collect();
        let one = |object, edit| {
            let mut edits = ObjectEdits::default();
            edits.insert(object, edit);
            edits
        };
        let by = ObjectEdit::Moved(ObjectMove([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0]));
        let shining = |lights: &ObjectLights, lists: &LightPartition, cluster| {
            for lists in [&loaded_lists, lists] {
                lists.collect(Some(&[(0, cluster)]), &|_, _| true);
            }
            lights.iter().map(|(_, light)| light.light_for([0.0; 3], 0.0).color == [1.0; 3]).collect::<Vec<_>>()
        };
        let (once, moved, lists) = lights_edited(&loaded, &BTreeSet::new(), &one(1, by), &list);
        assert_eq!(shining(&once, &lists, 0), [true, false, true, true]);
        assert_eq!(shining(&once, &lists, 1), [false, true, false, true]);
        let (twice, moved, lists) = lights_edited(&once, &moved, &one(2, by), &list);
        assert_eq!(moved, BTreeSet::from([1, 2]));
        assert_eq!(shining(&twice, &lists, 1), [false, true, true, true]);
        let (gone, moved, lists) = lights_edited(&twice, &moved, &one(2, ObjectEdit::Gone), &list);
        assert_eq!(moved, BTreeSet::from([1]));
        assert_eq!(shining(&gone, &lists, 1), [false, true, false, true]);
        assert_eq!(shining(&loaded, &lists, 0), [true; 4], "control: the loaded lights");
    }
}
