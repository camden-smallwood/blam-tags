//! What hangs from Halo CE's level objects after an edit
//! (`render_scene_followers`): their light datums, with the lens flares,
//! the clusters and the structure passes of those, the light they throw on
//! other objects, and their shadows.
//!
//! A light's materials read where it is each time they draw
//! ([`CeDynamicLight::place`]), so a light and its flares follow an edit
//! with nothing placed again: `CePart::show_followers` tells each light
//! what became of its object. What is worked out ahead of the draw is
//! worked out here again, for the objects the edit reaches.

use std::borrow::Cow;

use blam_sim::objects::light_locations::LightOwner;
use blam_sim::objects::lights_halo1::dynamic_light::{CeDynamicLight, ce_object_point_lights};
use blam_sim::objects::object_edits::{ObjectEdit, ObjectEdits};
use blam_tags::math::real_math::{BoundingSphere, length, minus};

use super::*;
use crate::main::main_game::LoadedLevel;
use crate::render::render_lens_flares_halo1::ce_place_light_flares;
use crate::render::render_lights_halo1::flare_only_radii;
use crate::render::render_objects_halo1::CeObjectBuild;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit_halo1::CePassMaterial;
use crate::render_methods::render_method_submit_halo1::materials::CeObjectValues;

/// The objects an edit built again.
#[derive(Default)]
pub struct CeRebuild {
    pub objects: Vec<CeRebuilt>,
}

/// One of them.
pub struct CeRebuilt {
    /// Its build, a caster's mirror mesh by its index in the edited scene.
    pub build: CeObjectBuild,
    /// The materials only it draws.
    pub materials: Vec<Arc<CePassMaterial>>,
    /// Where the document places it.
    pub position: [f32; 3],
}

/// One state of the level's lights, flares and shadows.
#[derive(Clone)]
pub struct CeFollowers {
    /// What became of the loaded objects.
    edits: ObjectEdits,
    /// What became of the rebuilt objects since they were built.
    since: ObjectEdits,
    /// Per level object, what its draws read; its sphere.
    values: Arc<Vec<Arc<CeObjectValues>>>,
    spheres: Vec<([f32; 3], f32)>,
    /// The edited objects' stored positions.
    positions: HashMap<usize, [f32; 3]>,
    /// The rebuilt objects' materials.
    materials: Vec<Arc<CePassMaterial>>,
    /// The loaded lights, then the rebuilt objects'; and how many the first
    /// are.
    lights: Vec<Arc<CeDynamicLight>>,
    loaded: usize,
    admission: CeLightAdmission,
    receivers: Arc<CeLightReceivers>,
    specular: Arc<CeSpecularReceivers>,
    shadows: CeShadows,
    /// The rebuilt objects' lens flares.
    flares: Option<Arc<CeFlares>>,
}

/// The tables one frame reads: the loaded ones, or an edit's.
#[derive(Clone, Copy)]
pub(super) struct CeTables<'a> {
    pub(super) admission: &'a CeLightAdmission,
    pub(super) lights: &'a CeLightReceivers,
    pub(super) specular: &'a CeSpecularReceivers,
    pub(super) shadows: &'a CeShadows,
    /// The flares past the loaded table's.
    pub(super) added_flares: Option<&'a CeFlares>,
}

impl CePart {
    /// The tables `edited` holds, else the loaded ones.
    pub(super) fn tables<'a>(&'a self, edited: Option<&'a CeFollowers>) -> CeTables<'a> {
        match edited {
            Some(edited) => CeTables {
                admission: &edited.admission,
                lights: &edited.receivers,
                specular: &edited.specular,
                shadows: &edited.shadows,
                added_flares: edited.flares.as_deref(),
            },
            None => CeTables { admission: &self.light_admission, lights: &self.lights, specular: &self.specular, shadows: &self.shadows, added_flares: None },
        }
    }

    /// Draw with `edited`'s lights, flares and shadows from now on, or with
    /// the loaded ones again.
    pub(crate) fn show_followers(&self, edited: Option<Arc<CeFollowers>>) {
        let shown = self.edited.get();
        if shown.as_ref().map(Arc::as_ptr) == edited.as_ref().map(Arc::as_ptr) {
            return;
        }
        let none = ObjectEdits::default();
        let edits = edited.as_ref().map_or(&none, |edited| &edited.edits);
        for light in &self.objects.lights {
            light.edit.set(edits.of(owner_index(light)));
        }
        for light in edited.iter().flat_map(|edited| &edited.lights[edited.loaded..]) {
            light.edit.set(edited.as_ref().and_then(|edited| edited.since.of(owner_index(light))));
        }
        let values = edited.as_ref().map_or(&self.objects.values, |edited| &edited.values);
        for material in self.objects.materials.iter().chain(edited.iter().flat_map(|edited| &edited.materials)) {
            material.set_objects(Arc::clone(values));
        }
        self.edited.set(edited);
    }
}

/// The level object `light` hangs on.
fn owner_index(light: &CeDynamicLight) -> Option<u32> {
    u32::try_from(light.object).ok()
}

impl CeFollowers {
    pub(crate) fn loaded(ce: &CePart) -> Self {
        Self {
            edits: ObjectEdits::default(),
            since: ObjectEdits::default(),
            values: Arc::clone(&ce.objects.values),
            spheres: ce.objects.spheres.clone(),
            positions: HashMap::new(),
            materials: Vec::new(),
            lights: ce.objects.lights.clone(),
            loaded: ce.objects.lights.len(),
            admission: ce.light_admission.clone(),
            receivers: Arc::new(ce.lights.clone()),
            specular: Arc::new(ce.specular.clone()),
            shadows: ce.shadows.clone(),
            flares: None,
        }
    }

    /// These after `edits`, `rebuilt` in place of the objects built again
    /// (gone, in `edits`); `scene` is the edited scene.
    pub(crate) fn edited(&self, level: &LoadedLevel, scene: &mut Scene, edits: &ObjectEdits, rebuilt: Option<CeRebuild>) -> Self {
        let mut out = self.clone();
        let Some(ce) = level.scene.ce.as_ref() else { return out };
        out.edits = self.edits.then(edits);
        out.since = if rebuilt.is_some() { ObjectEdits::default() } else { self.since.then(edits) };
        out.move_objects(&level.level, edits);
        out.shadows = self.shadows.edited(scene, edits);
        let mut values: Vec<Arc<CeObjectValues>> = self.values.iter().cloned().collect();
        let (mut casters, mut flares) = (Vec::new(), Vec::new());
        for CeRebuilt { build, materials, position } in rebuilt.into_iter().flat_map(|rebuilt| rebuilt.objects) {
            if let (Some(value), Some(sphere)) = (values.get_mut(build.index), out.spheres.get_mut(build.index)) {
                (*value, *sphere) = (Arc::new(build.value), build.sphere);
            }
            out.positions.insert(build.index, position);
            out.materials.extend(materials);
            out.lights.extend(build.lights);
            flares.extend(build.light_flares);
            casters.extend(build.caster);
        }
        if out.lights.len() > self.lights.len() || !casters.is_empty() {
            out.place_added(level, ce, scene, self.lights.len(), casters, flares);
        }
        // Each light as the edit leaves it: the view may be showing another.
        let now: Vec<Cow<'_, CeDynamicLight>> = out.lights.iter().enumerate().map(|(index, light)| light.after(out.edit_of(index, light))).collect();
        let changed: Vec<(usize, &CeDynamicLight)> =
            now.iter().enumerate().filter(|(index, light)| *index >= self.lights.len() || edits.of(owner_index(light)).is_some()).map(|(index, light)| (index, &**light)).collect();
        let added_radii = if out.lights.len() > self.lights.len() { flare_only_radii(&level.source.reader(), &out.lights[self.lights.len()..]) } else { Vec::new() };
        let admission = self.admission.edited(&level.level, &out.lights, added_radii, &changed, &|light| out.owner(&level.level, light.object));
        relight_objects(&mut values, &out.spheres, &now, &changed, edits, &ce.objects.hidden);
        drop(now);
        out.admission = admission;
        out.values = Arc::new(values);
        // The view gives them their table when it shows them, a render of
        // the edited scene without one has it from here.
        for material in &out.materials {
            material.set_objects(Arc::clone(&out.values));
        }
        out
    }

    /// What became of the object of light `index` since it was placed.
    fn edit_of(&self, index: usize, light: &CeDynamicLight) -> Option<ObjectEdit> {
        let edits = if index < self.loaded { &self.edits } else { &self.since };
        edits.of(owner_index(light))
    }

    /// Where the moved objects' spheres and positions are now.
    fn move_objects(&mut self, level: &Level, edits: &ObjectEdits) {
        for object in edits.objects() {
            let Some(by) = edits.moved(Some(object)) else { continue };
            let object = object as usize;
            let Some(owner) = self.owner(level, object).map(|owner| owner.moved(&by)) else { continue };
            self.spheres[object] = (owner.sphere.center, owner.sphere.radius);
            self.positions.insert(object, owner.position);
        }
    }

    /// Level object `object` as a light on it is located by it.
    fn owner(&self, level: &Level, object: usize) -> Option<LightOwner> {
        let &(center, radius) = self.spheres.get(object)?;
        let placed = || Some(level.scenario.placements.get(level.objects.get(object)?.placement as usize)?.position.to_array());
        let position = self.positions.get(&object).copied().or_else(placed)?;
        Some(LightOwner { sphere: BoundingSphere { center, radius }, position })
    }

    /// The passes of the lights from `first` on, their `flares` and
    /// `casters`, placed at the end of `scene` as the level places its own.
    fn place_added(
        &mut self,
        level: &LoadedLevel,
        ce: &CePart,
        scene: &mut Scene,
        first: usize,
        casters: Vec<crate::render::render_lightmap_shadows_halo1::CasterInput>,
        flares: Vec<blam_sim::objects::lights_halo1::level_flare::CeLightFlare>,
    ) {
        if !flares.is_empty() {
            self.flares = Some(Arc::new(ce_place_light_flares(&level.source.reader(), flares, &self.lights, scene)));
        }
        // The level drew these passes, so its source has a kit.
        let Some(builder) = CeStructureBuilder::with_reader(level.source.reader()) else { return };
        let mut builder = builder.with_fog(Arc::clone(&ce.view));
        let surfaces = ce.surfaces.as_deref();
        let placed = ce_place_shadows(&mut builder, scene, surfaces, casters);
        self.shadows.append(placed);
        let lights = &self.lights[first..];
        let placed = ce_place_light_receivers(&mut builder, scene, &ce.structure_ids, &ce.structure_materials, surfaces, lights);
        Arc::make_mut(&mut self.receivers).append(first, placed);
        let placed = ce_place_specular_receivers(&mut builder, scene, &ce.structure_ids, &ce.structure_materials, surfaces, lights);
        Arc::make_mut(&mut self.specular).append(first, placed);
    }
}

/// The dynamic lights reaching each object again, where the edit can have
/// changed them: on an edited object, and on one that a light of `changed`
/// reaches or an edited object's light did.
fn relight_objects(
    values: &mut [Arc<CeObjectValues>],
    spheres: &[([f32; 3], f32)],
    now: &[Cow<'_, CeDynamicLight>],
    changed: &[(usize, &CeDynamicLight)],
    edits: &ObjectEdits,
    hidden: &blam_sim::visibility::hidden_objects::HiddenObjects,
) {
    let edited = edits.objects();
    for (index, value) in values.iter_mut().enumerate() {
        let (center, reach) = spheres.get(index).copied().unwrap_or(([0.0; 3], 0.0));
        let reached = |light: &CeDynamicLight| length(minus(light.place().position, center)) < light.reach() + reach;
        let was_lit = |object: &u32| value.level_points.as_ref().is_some_and(|points| points.lit_by(*object as usize));
        let touched = edited.binary_search(&(index as u32)).is_ok() || changed.iter().any(|(_, light)| reached(light)) || edited.iter().any(was_lit);
        if !touched {
            continue;
        }
        let points = ce_object_point_lights(now, index, center, reach, 0.0, hidden);
        if value.level_points.as_ref().is_none_or(|kept| !kept.same_lights(&points)) {
            *value = Arc::new(CeObjectValues { level_points: Some(points), ..(**value).clone() });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::objects::object_edits::ObjectMove;
    use blam_sim::scenario::scenario_level_assembly_halo1::Halo1LightDefinition;
    use blam_tags::math::matrix_math::translation;

    /// A lamp on object 0 lights the object it is brought to and no longer
    /// the one it was taken from; an object out of its way keeps its very
    /// table entry.
    #[test]
    fn a_moved_lamp_lights_what_it_was_brought_to() {
        let lamp = CeDynamicLight {
            object: 0,
            definition: Halo1LightDefinition {
                dynamic: true,
                radius: 3.0,
                radius_modifier: (1.0, 1.0),
                cos_falloff: -1.0,
                cos_cutoff: -1.0,
                color_lower: [1.0; 4],
                color_upper: [1.0; 4],
                ..Halo1LightDefinition::default()
            },
            look: Arc::default(),
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            primary: None,
            change_color: None,
            change_colors: [[1.0; 3]; 4],
            functions: None,
            fixed: None,
            live: None,
            held: Default::default(),
            edit: Default::default(),
        };
        // Objects 0 (the lamp's), 1 beside it, 2 at x = 20, 3 at x = 50.
        let mut spheres = vec![([0.0; 3], 1.0), ([2.0, 0.0, 0.0], 1.0), ([20.0, 0.0, 0.0], 1.0), ([50.0, 0.0, 0.0], 1.0)];
        let hidden = Default::default();
        let at_rest = [Cow::Borrowed(&lamp)];
        let mut values: Vec<_> = spheres
            .iter()
            .enumerate()
            .map(|(index, &(center, reach))| {
                let points = ce_object_point_lights(&at_rest, index, center, reach, 0.0, &hidden);
                Arc::new(CeObjectValues { level_points: Some(points), ..CeObjectValues::default() })
            })
            .collect();
        let lit = |values: &[Arc<CeObjectValues>]| values.iter().map(|value| value.level_points.as_ref().is_some_and(|points| points.lit_by(0))).collect::<Vec<_>>();
        assert_eq!(lit(&values), [true, true, false, false]);

        let by = ObjectMove(translation([18.0, 0.0, 0.0]));
        let mut edits = ObjectEdits::default();
        edits.insert(0, ObjectEdit::Moved(by));
        spheres[0].0 = [18.0, 0.0, 0.0];
        let now = [lamp.after(edits.of(Some(0)))];
        let far = Arc::clone(&values[3]);
        relight_objects(&mut values, &spheres, &now, &[(0, &*now[0])], &edits, &hidden);
        assert_eq!(lit(&values), [true, false, true, false]);
        assert!(Arc::ptr_eq(&far, &values[3]));

        // Gone, it lights nothing.
        let mut edits = ObjectEdits::default();
        edits.insert(0, ObjectEdit::Gone);
        let now = [lamp.after(edits.of(Some(0)))];
        relight_objects(&mut values, &spheres, &now, &[(0, &*now[0])], &edits, &hidden);
        assert_eq!(lit(&values), [false; 4]);
    }
}
