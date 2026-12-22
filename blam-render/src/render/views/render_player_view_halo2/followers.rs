//! What hangs from Halo 2's level objects after an edit
//! (`render_scene_followers`): their dynamic lights, their lens flares, their
//! lightmap shadows, and what the level's lights and shadows draw again of
//! them.
//!
//! A flare's materials read where its light or object is each time they
//! draw, so `Halo2Part::show_followers` only tells each what became of its
//! object. A light's receivers and a shadow's are copies placed ahead of the
//! draw, so the edit places again those of the lights and casters it moved,
//! and the copies every other one has of an edited object (`copies`).

use blam_sim::objects::light_locations::{LightOwner, LightSearch, level_light_location};
use blam_sim::objects::object_attachments_halo2::halo2_definition_attachments;
use blam_sim::objects::object_edits::{ObjectEdit, ObjectEdits};
use blam_sim::render::render_lightmap_shadows_halo2::{Halo2ShadowCaster, halo2_shadow_casting_read};
use blam_tags::math::RealPoint3d;

use super::*;
use crate::main::main_game::LoadedLevel;
use crate::render::render_lightmap_shadows_halo2::{H2ShadowCaster, H2ShadowCasters};

/// The objects an edit built again.
#[derive(Default)]
pub struct H2Rebuild {
    pub objects: Vec<H2Rebuilt>,
}

/// One of them.
pub struct H2Rebuilt {
    /// What it draws, by its instance and mesh in the edited scene.
    pub record: H2ObjectRecord,
    pub data: H2InstanceData,
    /// Where the document places it.
    pub placement: Placement,
}

/// One state of the level's lights, flares and shadows.
#[derive(Clone)]
pub struct H2Followers {
    /// What became of the loaded objects.
    edits: ObjectEdits,
    /// What became of the rebuilt objects since they were built.
    since: ObjectEdits,
    /// What lights and shadows reach, none of it an object that is gone, and
    /// the copies' meshes made so far.
    surfaces: Vec<H2Surface>,
    meshes: CopyMeshes,
    /// The loaded lights, then the rebuilt objects'; and how many the first
    /// are. A light keeps its index when its object is gone.
    lights: Vec<H2DynamicLight>,
    loaded: usize,
    suppression: Arc<H2LightSuppression>,
    receivers: Vec<H2LightReceiver>,
    /// Every object's own shadow, and those that fall on something.
    casters: Vec<Halo2ShadowCaster>,
    shadows: Arc<H2ShadowCasters>,
    /// The rebuilt objects' lens flares, and what collects every flare.
    flares: Arc<H2ObjectFlares>,
    collection: Arc<H2FlareCollection>,
    /// The instance table the materials read.
    instances: Arc<HashMap<u32, H2InstanceData>>,
}

/// The tables one frame reads: the loaded ones, or an edit's.
#[derive(Clone, Copy)]
pub(crate) struct H2Tables<'a> {
    pub(crate) lights: &'a [H2DynamicLight],
    pub(crate) suppression: &'a H2LightSuppression,
    pub(crate) receivers: &'a [H2LightReceiver],
    pub(crate) collection: &'a H2FlareCollection,
    /// The flares past the loaded table's.
    pub(super) added: Option<&'a H2ObjectFlares>,
}

impl H2Tables<'_> {
    /// The instances of the flares past the loaded table's.
    pub(crate) fn added_flares(&self) -> impl Iterator<Item = u32> {
        self.added.into_iter().flat_map(|added| added.reflections.iter().map(|&(_, instance)| instance))
    }
}

impl Halo2Part {
    /// The lights, flares and shadows a live edit shows now.
    pub(crate) fn shown_followers(&self) -> Option<Arc<H2Followers>> {
        self.edited.get()
    }

    /// The tables `edited` holds, else the loaded ones.
    pub(crate) fn tables<'a>(&'a self, edited: Option<&'a H2Followers>) -> H2Tables<'a> {
        match edited {
            Some(edited) => H2Tables {
                lights: &edited.lights,
                suppression: &edited.suppression,
                receivers: &edited.receivers,
                collection: &edited.collection,
                added: Some(&*edited.flares),
            },
            None => H2Tables { lights: &self.lights, suppression: &self.light_suppression, receivers: &self.receivers, collection: &self.flare_collection, added: None },
        }
    }

    /// Draw with `edited`'s lights, flares and shadows from now on, or with
    /// the loaded ones again.
    pub(crate) fn show_followers(&self, edited: Option<Arc<H2Followers>>) {
        let shown = self.edited.get();
        if shown.as_ref().map(Arc::as_ptr) == edited.as_ref().map(Arc::as_ptr) {
            return;
        }
        let none = ObjectEdits::default();
        let edits = edited.as_ref().map_or(&none, |edited| &edited.edits);
        for (submission, flare) in self.flare_submissions.iter().zip(&self.object_flare_sources) {
            submission.set_edit(edits.of(u32::try_from(flare.object).ok()));
        }
        if let Some(edited) = &edited {
            for (submission, flare) in edited.flares.submissions.iter().zip(&edited.flares.sources) {
                submission.set_edit(edited.since.of(u32::try_from(flare.object).ok()));
            }
        }
        self.shadows.edited.set(edited.as_ref().map(|edited| Arc::clone(&edited.shadows)));
        let instances = edited.as_ref().map_or(&self.placed_instances, |edited| &edited.instances);
        *self.instances.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::clone(instances);
        self.edited.set(edited);
    }
}

/// The level object `light` hangs on.
fn owner_index(light: &H2DynamicLight) -> Option<u32> {
    light.source.owner_object().and_then(|object| u32::try_from(object).ok())
}

/// Whether `instance` draws an edited object, itself or a copy of it.
fn draws_edited(scene: &Scene, edits: &ObjectEdits, instance: u32) -> bool {
    let picked = scene.instances.get(instance as usize).map(|instance| instance.pick.decode());
    matches!(picked, Some(Picked::Object(object)) if edits.of(Some(object)).is_some())
}

/// The surfaces of the objects of `edits`, their new builds' among them.
fn edited_surfaces<'a>(surfaces: &'a [H2Surface], edits: &ObjectEdits) -> Vec<&'a H2Surface> {
    surfaces.iter().filter(|surface| edits.of(surface.owner()).is_some()).collect()
}

impl H2Followers {
    pub(crate) fn loaded(halo2: &Halo2Part) -> Self {
        Self {
            edits: ObjectEdits::default(),
            since: ObjectEdits::default(),
            surfaces: halo2.surfaces.clone(),
            meshes: halo2.copy_meshes.clone(),
            lights: halo2.lights.clone(),
            loaded: halo2.lights.len(),
            suppression: Arc::clone(&halo2.light_suppression),
            receivers: halo2.receivers.clone(),
            casters: halo2.casters.clone(),
            shadows: halo2.shadows.placed(),
            flares: Arc::default(),
            collection: Arc::clone(&halo2.flare_collection),
            instances: Arc::clone(&halo2.placed_instances),
        }
    }

    /// These after `edits`, `rebuilt` in place of the objects built again
    /// (gone, in `edits`); `scene` is the edited scene.
    pub(crate) fn edited(&self, level: &LoadedLevel, scene: &mut Scene, edits: &ObjectEdits, rebuilt: Option<H2Rebuild>) -> Self {
        let mut out = self.clone();
        let Some(part) = level.scene.halo2.as_ref().filter(|_| !edits.is_empty() || rebuilt.is_some()) else { return out };
        let mut changed = out.follow(edits, &|search| level_light_location(&level.level, search).map(|cluster| (cluster.bsp, cluster.cluster)));
        let mut collection = self.collection.edited(&level.level, edits);
        if let Some(H2Rebuild { objects }) = rebuilt {
            out.since = ObjectEdits::default();
            collection = out.add_rebuilt(level, scene, objects, collection);
            changed.extend((self.lights.len()..out.lights.len()).map(|index| (index, true)));
        }
        out.collection = Arc::new(collection);
        out.suppression = Arc::new(self.suppression.edited(&level.level, &out.lights, &changed));
        let mut meshes = std::mem::take(&mut out.meshes);
        let mut materials = part.copy_materials.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut notes = Vec::new();
        {
            let builder = CopyBuilder::Edit { level, part, made: None };
            let mut placer = CopyPlacer { scene, meshes: &mut meshes, materials: &mut materials, builder, notes: &mut notes };
            out.place_receivers(&mut placer, edits, &changed);
            out.place_shadows(&mut placer, edits);
        }
        out.meshes = meshes;
        out
    }

    /// The lights and shadows of the edited objects where the edit put them,
    /// and nothing of one that is gone. Returns the lights that changed, each
    /// with whether it is still there. `locate`: the cluster holding a light.
    fn follow(&mut self, edits: &ObjectEdits, locate: &dyn Fn(&LightSearch) -> Option<(BspIndex, u16)>) -> Vec<(usize, bool)> {
        let mut changed = Vec::new();
        for index in 0..self.lights.len() {
            let Some(edit) = edits.of(owner_index(&self.lights[index])) else { continue };
            // The loaded lights of an object built again stay gone.
            if self.is_gone(index) {
                continue;
            }
            if let ObjectEdit::Moved(by) = edit {
                let mut moved = self.lights[index].moved(&by);
                moved.cluster = locate(&moved.collected.search).unwrap_or(moved.cluster);
                self.lights[index] = moved;
            }
            changed.push((index, edit != ObjectEdit::Gone));
        }
        self.surfaces.retain(|surface| !edits.gone(surface.owner()));
        self.casters.retain_mut(|caster| match edits.of(u32::try_from(caster.object).ok()) {
            Some(ObjectEdit::Moved(by)) => {
                *caster = caster.moved(&by);
                true
            }
            Some(ObjectEdit::Gone) => false,
            None => true,
        });
        self.edits = self.edits.then(edits);
        self.since = self.since.then(edits);
        changed
    }

    /// Whether light `index`'s object is gone.
    fn is_gone(&self, index: usize) -> bool {
        let edits = if index < self.loaded { &self.edits } else { &self.since };
        edits.gone(owner_index(&self.lights[index]))
    }

    /// What hangs from `rebuilt`, as the level build places it; `collection`
    /// with their flares.
    fn add_rebuilt(&mut self, level: &LoadedLevel, scene: &mut Scene, rebuilt: Vec<H2Rebuilt>, collection: H2FlareCollection) -> H2FlareCollection {
        let provider = level.source.tags();
        let tag_source = level.source.tag_source();
        let library = level.source.kit_root().map(|root| blam_shade::dxbc::scan::cached(&root));
        let mut flares = FlarePlacer::new(&tag_source, level.source.tags(), library.as_deref());
        let mut lights = LightPlacer::new(&level.level, &level.source);
        let mut placed_flares = H2ObjectFlares::default();
        let mut warnings = Vec::new();
        for H2Rebuilt { record, data, mut placement } in rebuilt {
            let Some(definition) = placement.definition.clone() else { continue };
            let casting = halo2_shadow_casting_read(&provider, &definition, &mut warnings);
            // The document knows only the loaded definitions' bounds.
            if let Some(casting) = casting.as_ref().filter(|_| placement.bounds.is_none()) {
                let [x, y, z] = casting.bounding_offset;
                placement.bounds = Some((RealPoint3d { x, y, z }, casting.bounding_radius));
            }
            let attachments = halo2_definition_attachments(&provider, &definition, &mut warnings);
            self.lights.extend(lights.attached(&record, &placement, &attachments));
            self.lights.extend(lights.effects(&record, &placement));
            flares.object(scene, &record, LightOwner::of_placement(&placement), &mut placed_flares);
            self.surfaces.extend(H2Surface::of_object(&record));
            if let Some((instance, _)) = record.drawn {
                if let (Some(casting), Some(lighting)) = (&casting, &data.lighting) {
                    self.casters.extend(Halo2ShadowCaster::at_rest(record.object, instance, &placement, casting, lighting));
                }
                Arc::make_mut(&mut self.instances).insert(instance, data);
            }
        }
        let collected = std::mem::take(&mut placed_flares.collected);
        let collection = collection.with(&level.level, collected, placed_flares.reflections.iter().map(|&(source, instance)| (instance, source)));
        self.flares = Arc::new(placed_flares);
        collection
    }

    /// The lights' receivers after the edit: those of a light of `changed`
    /// anew, and every other light's copies of the edited objects.
    fn place_receivers(&mut self, placer: &mut CopyPlacer<'_>, edits: &ObjectEdits, changed: &[(usize, bool)]) {
        let is_changed = |light: usize| changed.iter().any(|&(index, _)| index == light);
        let mut receivers: Vec<H2LightReceiver> =
            self.receivers.iter().filter(|receiver| !is_changed(receiver.light) && !draws_edited(placer.scene, edits, receiver.source)).copied().collect();
        let mut data = Vec::new();
        let edited = edited_surfaces(&self.surfaces, edits);
        for (index, light) in self.lights.iter().enumerate().filter(|(_, light)| light.is_drawn()) {
            if self.is_gone(index) {
                continue;
            }
            let placed = if is_changed(index) {
                placer.light_receivers(index, light, &self.surfaces)
            } else {
                placer.light_receivers(index, light, edited.iter().copied())
            };
            if placed.is_empty() {
                continue;
            }
            let read = receiver_data(light, self.suppression.level(index));
            data.extend(placed.iter().map(|receiver| (receiver.instance, read.clone())));
            receivers.extend(placed);
        }
        // Each light's together, as the level build lists them.
        receivers.sort_by_key(|receiver| receiver.light);
        self.receivers = receivers;
        if !data.is_empty() {
            Arc::make_mut(&mut self.instances).extend(data);
        }
    }

    /// The shadows after the edit: an edited object's own anew, and every
    /// other one's copies of the edited objects.
    fn place_shadows(&mut self, placer: &mut CopyPlacer<'_>, edits: &ObjectEdits) {
        let edited = edited_surfaces(&self.surfaces, edits);
        let mut drawn = Vec::new();
        for caster in &self.casters {
            let Some(own) = self.surfaces.iter().find(|surface| surface.instance == caster.instance) else { continue };
            if edits.of(own.owner()).is_some() {
                drawn.extend(placer.shadow(caster.clone(), own, &self.surfaces));
                continue;
            }
            // One that fell on nothing can only fall on what the edit moved.
            let Some(known) = self.shadows.iter().find(|known| known.caster.object == caster.object) else {
                drawn.extend(placer.shadow(caster.clone(), own, edited.iter().copied()));
                continue;
            };
            let mut receivers: Vec<u32> = known.receivers.iter().copied().filter(|&receiver| !draws_edited(placer.scene, edits, receiver)).collect();
            receivers.extend(placer.shadow_receivers(caster, edited.iter().copied()));
            if !receivers.is_empty() {
                drawn.push(H2ShadowCaster { caster: caster.clone(), mirror: known.mirror, receivers });
            }
        }
        self.shadows = Arc::new(H2ShadowCasters::new(drawn));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::copies::test_support;
    use blam_sim::objects::object_attachments_halo2::{Halo2LightDefinition, Halo2LightSource};
    use blam_sim::objects::object_edits::ObjectMove;
    use blam_sim::render::render_lightmap_shadows_halo2::{Halo2LightmapShadow, Halo2ShadowCasting};
    use blam_tags::math::matrix_math::translation;

    /// A light 1 wide on object `object` at `x`.
    fn light(object: usize, x: f32) -> H2DynamicLight {
        let definition = Halo2LightDefinition { size: [1.0; 2], radius: 1.0, fade_begins: 5.0, diffuse: [[1.0; 3]; 2], ..Halo2LightDefinition::default() };
        let (position, forward) = ([x, 0.0, 0.0], [1.0, 0.0, 0.0]);
        H2DynamicLight {
            source: Halo2LightSource::Object { object, attachment: 0 },
            position,
            forward,
            value: 1.0,
            shine: definition.shine(1.0).expect("it shines"),
            cluster: (0, 0),
            collected: definition.flare_light(position, forward, None, None).expect("a view collects it"),
            definition: Arc::new(definition),
            effect: None,
        }
    }

    /// The shadow object `object`, drawn as `instance` at `x`, casts straight
    /// down: a box 1 wide.
    fn caster(object: usize, instance: u32, x: f32) -> Halo2ShadowCaster {
        let light = Halo2LightmapShadow::new([x, 0.0, 0.0], 1.0, 1.0, [0.0, 0.0, -1.0]).expect("a shadow");
        Halo2ShadowCaster { object, instance, radius: light.radius, light, casting: Halo2ShadowCasting::default(), opacity: 1.0 }
    }

    struct Placed {
        scene: Scene,
        materials: CopyMaterials,
        followers: H2Followers,
    }

    impl Placed {
        /// Objects 0 at the origin, 1 beside it, 2 at x = 20 and 3 at x = 50,
        /// object 0 with a light and a shadow.
        fn new() -> Self {
            let (scene, surfaces) = test_support::surfaces(&[([0.0; 3], Some(0)), ([1.0, 0.0, 0.0], Some(1)), ([20.0, 0.0, 0.0], Some(2)), ([50.0, 0.0, 0.0], Some(3))]);
            let followers = H2Followers {
                edits: ObjectEdits::default(),
                since: ObjectEdits::default(),
                surfaces,
                meshes: CopyMeshes::new(),
                lights: vec![light(0, 0.0)],
                loaded: 1,
                suppression: Arc::default(),
                receivers: Vec::new(),
                casters: vec![caster(0, 0, 0.0)],
                shadows: Arc::default(),
                flares: Arc::default(),
                collection: Arc::default(),
                instances: Arc::default(),
            };
            let mut out = Self { scene, materials: test_support::materials(), followers };
            // As the level build places them: every light and caster anew.
            out.place(&ObjectEdits::default(), &[(0, true)]);
            out
        }

        fn place(&mut self, edits: &ObjectEdits, changed: &[(usize, bool)]) {
            let (mut meshes, mut notes) = (std::mem::take(&mut self.followers.meshes), Vec::new());
            {
                let mut placer = CopyPlacer { scene: &mut self.scene, meshes: &mut meshes, materials: &mut self.materials, builder: CopyBuilder::Built, notes: &mut notes };
                self.followers.place_receivers(&mut placer, edits, changed);
                if self.followers.shadows.is_empty() && edits.is_empty() {
                    let surfaces = &self.followers.surfaces;
                    let drawn = self.followers.casters.iter().filter_map(|caster| placer.shadow(caster.clone(), &surfaces[caster.object], surfaces)).collect();
                    self.followers.shadows = Arc::new(H2ShadowCasters::new(drawn));
                } else {
                    self.followers.place_shadows(&mut placer, edits);
                }
            }
            self.followers.meshes = meshes;
        }

        /// The edit as a live patch makes it: the object's instances and
        /// their copies first, then what hangs from it.
        fn edit(&mut self, object: u32, edit: ObjectEdit) {
            let mut edits = ObjectEdits::default();
            edits.insert(object, edit);
            for instance in self.scene.instances.iter_mut().filter(|instance| instance.pick == PickId::object(object)) {
                match edit {
                    ObjectEdit::Moved(by) => instance.transform = by.transform(&instance.transform),
                    ObjectEdit::Gone => instance.tags = DrawableTags(0),
                }
            }
            let changed = self.followers.follow(&edits, &|search| Some((0, u16::from(search.point[0] > 10.0))));
            self.place(&edits, &changed);
        }

        fn object_of(&self, instance: u32) -> u32 {
            match self.scene.instances[instance as usize].pick.decode() {
                Picked::Object(object) => object,
                other => panic!("a copy of {other:?}"),
            }
        }

        /// The objects the light reaches, and those the shadow falls on.
        fn reached(&self) -> (Vec<u32>, Vec<u32>) {
            let lit = self.followers.receivers.iter().map(|receiver| self.object_of(receiver.instance)).collect();
            let shaded = self.followers.shadows.iter().flat_map(|caster| &caster.receivers).map(|&receiver| self.object_of(receiver)).collect();
            (lit, shaded)
        }
    }

    fn moved(x: f32) -> ObjectEdit {
        ObjectEdit::Moved(ObjectMove(translation([x, 0.0, 0.0])))
    }

    /// An object takes its light and shadow along: they reach what stands
    /// where it went and let go of what it left. Every receiver has its
    /// light in the table its material reads.
    #[test]
    fn a_moved_object_lights_and_shades_what_it_was_brought_to() {
        let mut level = Placed::new();
        assert_eq!(level.reached(), (vec![0, 1], vec![1]), "at rest");
        level.edit(0, moved(19.0));
        assert_eq!(level.reached(), (vec![0, 2], vec![2]));
        let followers = &level.followers;
        assert_eq!((followers.lights[0].position, followers.lights[0].cluster), ([19.0, 0.0, 0.0], (0, 1)));
        assert_eq!(followers.shadows[0].caster.light.center, [19.0, 0.0, 0.0]);
        assert!(followers.receivers.iter().all(|receiver| followers.instances.get(&receiver.instance).is_some_and(|data| data.light.is_some())));
        // A second edit starts from the first.
        level.edit(0, moved(30.0));
        assert_eq!(level.reached(), (vec![0, 3], vec![3]));
        assert_eq!(level.followers.edits.moved(Some(0)), Some(ObjectMove(translation([49.0, 0.0, 0.0]))));
    }

    /// An object moved into a light and a shadow of another takes both, and
    /// one moved away from them loses both; the light and the caster
    /// themselves are not placed again.
    #[test]
    fn a_light_and_a_shadow_reach_what_is_moved_into_them() {
        let mut level = Placed::new();
        let mirror = level.followers.shadows[0].mirror;
        level.edit(2, moved(-19.0));
        assert_eq!(level.reached(), (vec![0, 1, 2], vec![1, 2]));
        level.edit(1, moved(9.0));
        assert_eq!(level.reached(), (vec![0, 2], vec![2]));
        assert_eq!(level.followers.shadows[0].mirror, mirror);
        // With nothing left to fall on, the shadow is not drawn, and comes
        // back with the next object under it.
        level.edit(2, moved(9.0));
        assert_eq!(level.reached(), (vec![0], vec![]));
        level.edit(3, moved(-50.0));
        assert_eq!(level.reached(), (vec![0, 3], vec![3]));
    }

    /// An object that is gone leaves no light and no shadow, whatever is
    /// edited after it.
    #[test]
    fn an_object_that_is_gone_takes_its_light_and_shadow() {
        let mut level = Placed::new();
        level.edit(0, ObjectEdit::Gone);
        assert_eq!(level.reached(), (vec![], vec![]));
        level.edit(1, moved(-1.0));
        level.edit(0, moved(1.0));
        assert_eq!(level.reached(), (vec![], vec![]));
        assert_eq!(level.followers.lights[0].position, [0.0; 3]);
    }
}
