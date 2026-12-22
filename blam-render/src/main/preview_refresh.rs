//! What a change of tags does to a preview that is on show
//! ([`PreviewLoad::refresh`]).
//!
//! A load writes down every tag and file it read, with the version it saw
//! ([`LoadedPreview::reads`]). A change of anything else is none of its
//! business; for the rest the least is made again that gives the picture a new
//! load would give:
//!
//! 1. **Materials** are put in place of others. No model and no object that
//!    draws with them is touched.
//! 2. **The scenario**: `LoadedLevel::edited` works out what a change of it, of
//!    its layers or of a decorator set does to the level.
//! 3. **Object definitions, models, and what these or their effects name**: the
//!    placed objects that have them are made again, each at its index. Who has
//!    them is asked of the runtime forms: each knows all it was made from.
//! 4. **All else** (structure, light, skies, globals) means a new load, and so
//!    does an object opened alone, which loads fast.
//!
//! The preview on show is only read. What comes out are edits that the app
//! applies in one frame, or the reason to load again; when neither comes out,
//! the old picture stays. So does whatever was made from a tag that cannot be
//! read any more: Sapien too goes on with the tag it holds when reading it again
//! fails (Halo 3 `0x1405E10C0`).
//!
//! While a value is still being dragged ([`TagChange::settled`] is false) only
//! what is cheap is done. The rest waits, and the version in question is not
//! noted, so the settled change finds the work undone.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::effects::effects::definition::RunnableDefinitions;
use blam_sim::effects::effects::started::StartedEffects;
use blam_sim::models::models::LoadedObject;
use blam_sim::objects::object_attachments::CarriedThings;
use blam_sim::objects::object_definitions::{ObjectDefinition, ObjectModel};
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, ObjectInputs, ObjectType, ObjectsLevel, single_object};
use blam_sim::objects::object_states::{ObjectStates, PreparedObjectRows};
use blam_sim::scenario::level_edit::{LevelUpdate, PlacedChange, PlacedKind, ScenarioChange};
use blam_sim::scenario::scenario::ScenarioParts;
use blam_sim::scenario::scenario_constants::PlacementSlot;
use blam_sim::scenario::scenario_zone_state::{LevelError, LoadedLevel};
use blam_sim::tag_files::TagKit;
use blam_sim::tag_files::runtime_tag::RuntimeTag;
use blam_sim::visibility::visibility_doors_level::level_doors;
use blam_sim::visibility::visibility_portal_activation::PortalActivity;
use blam_tags::{ChangedParts, TagChange, TagKey, TagLoadError, TagReadList};
use blam_tags_definitions::runtime::TagReference;

use crate::main::load_pool::Cancel;
use crate::main::preview_load::{Job, LoadError, LoadedPreview, PreviewLoad, level_surroundings};
use crate::render::render_instance::InstanceTable;
use crate::render::render_layer_filter::{AvailableLayers, Layer};
use crate::render::render_scene_patch::{EditRefused, EditView, ReplacedObjects, WorldEdit, WorldEditor};
use crate::render::render_world::LevelAssets;
use crate::render_methods::gen3_material::MaterialChange;
use crate::render_methods::material_refresh::refresh_materials;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

/// The parts of a shown preview a worker may read while it is drawn: `Arc`s
/// only. Drop it when done, else the next step copies.
pub struct RefreshBase {
    pub(super) assets: Arc<LevelAssets>,
    instances: Arc<InstanceTable>,
    objects: Arc<ObjectStates>,
    level: Option<Arc<LoadedLevel>>,
    pub(super) object: Option<Arc<LoadedObject>>,
    /// `None`: nothing in this world can be edited in place.
    editor: Option<Arc<dyn WorldEditor>>,
    reads: TagReadList,
    /// Every effect the world has materials for.
    looks: Arc<RunnableDefinitions>,
    /// Loaded with Game Shaders: effects run.
    game_look: bool,
}

impl LoadedPreview {
    pub fn refresh_base(&self) -> RefreshBase {
        let world = &self.world;
        RefreshBase {
            assets: Arc::clone(&world.assets),
            instances: Arc::clone(&world.instances),
            objects: Arc::clone(&world.objects),
            level: self.level.clone(),
            object: self.object.clone(),
            editor: world.game.editor(),
            reads: self.reads.clone(),
            looks: Arc::clone(world.sim.effects.runnable()),
            game_look: is_game_look(world.game.layers()),
        }
    }
}

/// Whether a world offers a layer that the plain look never has.
fn is_game_look(layers: AvailableLayers) -> bool {
    [Layer::Shadows, Layer::Post, Layer::Fog, Layer::Particles, Layer::Lights, Layer::Flares].into_iter().any(|layer| layers.has(layer))
}

impl RefreshBase {
    /// What `job` edits and builds materials with: those of the world, but read
    /// through the job's kit and asked for through its queue.
    fn assets_for(&self, job: &Job) -> LevelAssets {
        let mut assets = LevelAssets::clone(&self.assets);
        assets.stores = assets.stores.map(|stores| job.stores(stores.passes, stores.anisotropy_level));
        assets
    }

    fn view(&self, assets: LevelAssets) -> EditView {
        EditView {
            assets: Arc::new(assets),
            instances: Arc::clone(&self.instances),
            objects: Arc::clone(&self.objects),
            level: self.level.clone(),
        }
    }
}

pub enum Refresh {
    /// The picture is right as it is. `reads` takes the place of
    /// [`LoadedPreview::reads`], here and below.
    Nothing { reads: TagReadList },
    /// All in one app frame, in this order. `level` takes the place of
    /// [`LoadedPreview::level`].
    Edits { edits: Vec<WorldEdit>, level: Option<Arc<LoadedLevel>>, reads: TagReadList, notes: Vec<Arc<str>> },
    /// Load again, with the level on show as `LevelRequest::previous`.
    Reload { why: String },
}

impl PreviewLoad {
    /// What `changes` do to the preview `base` was taken from; the new tags are
    /// in `LoadServices::kit`. Without `changes`: what the first load left out,
    /// in an edit that does not change the picture. An error changes nothing:
    /// the preview goes on as it is.
    pub fn refresh(self, base: &RefreshBase, changes: &[TagChange]) -> Result<Refresh, LoadError> {
        Job::run(self.services, |job| {
            let refreshed = if changes.is_empty() { complete(job, base) } else { Refreshing::new(job, base, changes).run() };
            match refreshed {
                Ok(refresh) => Ok(refresh),
                Err(Ends::Reload(why)) => Ok(Refresh::Reload { why }),
                Err(Ends::Failed(error)) => Err(error),
            }
        })
    }
}

/// Why a refresh ends without edits.
enum Ends {
    Reload(String),
    Failed(LoadError),
}

impl From<LoadError> for Ends {
    fn from(error: LoadError) -> Self {
        Ends::Failed(error)
    }
}

impl From<EditRefused> for Ends {
    fn from(refused: EditRefused) -> Self {
        match refused {
            EditRefused::Reload(why) => Ends::Reload(why),
            EditRefused::Cancelled => Ends::Failed(LoadError::Cancelled),
        }
    }
}

fn complete(job: &Job, base: &RefreshBase) -> Result<Refresh, Ends> {
    job.progress.starts("parts not shown yet");
    let mut edits = Vec::new();
    if let Some(editor) = &base.editor {
        edits.extend(editor.complete(&base.view(base.assets_for(job)), &job.tags)?);
    }
    let mut reads = base.reads.clone();
    reads.merge(&job.tags.finish());
    if edits.is_empty() {
        return Ok(Refresh::Nothing { reads });
    }
    let notes = all_notes(job, BTreeSet::new(), &mut edits);
    Ok(Refresh::Edits { edits, level: None, reads, notes })
}

/// Everything anybody had to say, each once, sorted.
fn all_notes(job: &Job, mut notes: BTreeSet<Arc<str>>, edits: &mut [WorldEdit]) -> Vec<Arc<str>> {
    notes.extend(job.tags.report().notes());
    notes.extend(edits.iter_mut().flat_map(|edit| edit.notes.drain(..)).map(Arc::<str>::from));
    notes.into_iter().collect()
}

/// An object definition of the level and what it is now. The same one twice:
/// only something is new that it names, as an effect.
struct Remade {
    old: Arc<ObjectDefinition>,
    now: Arc<ObjectDefinition>,
}

/// One refresh with changes. Lists of changes are lists of places in
/// `changes`, ascending.
struct Refreshing<'a> {
    job: &'a Job,
    base: &'a RefreshBase,
    changes: &'a [TagChange],
    /// The world's, with every replaced material in its place at once: the next
    /// change and the edits after it start from there.
    assets: LevelAssets,
    edits: Vec<WorldEdit>,
    /// Beside `changes`: something of it waits for the settled change.
    waits: Vec<bool>,
    notes: BTreeSet<Arc<str>>,
    /// What forms that are new, or that fail now, were made from.
    read: TagReadList,
}

impl<'a> Refreshing<'a> {
    fn new(job: &'a Job, base: &'a RefreshBase, changes: &'a [TagChange]) -> Self {
        Self {
            job,
            base,
            changes,
            assets: base.assets_for(job),
            edits: Vec::new(),
            waits: vec![false; changes.len()],
            notes: BTreeSet::new(),
            read: TagReadList::default(),
        }
    }

    fn run(mut self) -> Result<Refresh, Ends> {
        let (base, changes) = (self.base, self.changes);
        let news = |change: &TagChange| !matches!(change.parts, ChangedParts::Nothing) && base.reads.affected_by(change);
        let open: Vec<usize> = (0..changes.len()).filter(|&at| news(&changes[at])).collect();
        self.job.progress.starts("materials");
        let open = self.materials(open)?;
        self.job.progress.starts("objects");
        let level = match &base.level {
            Some(level) => self.level(level, open)?,
            None => {
                self.object(open)?;
                None
            }
        };

        let mut read = std::mem::take(&mut self.read);
        read.merge(&self.job.tags.finish());
        let reads = reads_after(&base.reads, &read, changes, &self.waits);
        let notes = all_notes(self.job, self.notes, &mut self.edits);
        if self.edits.is_empty() && level.is_none() && notes.is_empty() {
            return Ok(Refresh::Nothing { reads });
        }
        Ok(Refresh::Edits { edits: self.edits, level, reads, notes })
    }

    /// Puts new materials in place of old ones, in one edit. Gives the changes
    /// that are more than that.
    fn materials(&mut self, open: Vec<usize>) -> Result<Vec<usize>, Ends> {
        let (Some(game), Some(stores)) = (self.assets.game, self.assets.stores.clone()) else { return Ok(open) };
        let (job, changes) = (self.job, self.changes);
        let session = stores.session(&job.tags);
        let cx = stores.build(game, &job.tags, &session);
        let mut replaced: BTreeMap<u32, MaterialEntry> = BTreeMap::new();
        let mut more = Vec::new();
        for at in open {
            job.cancel.check()?;
            let change = &changes[at];
            let made = refresh_materials(&cx, &self.assets, &self.base.reads, change);
            self.notes.extend(made.notes);
            for (MaterialId(id), entry) in made.replaced {
                if let Some(held) = self.assets.materials.get_mut(id as usize) {
                    *held = entry.clone();
                }
                replaced.insert(id, entry);
            }
            // Which pass a part belongs to is written in its mesh.
            if made.beyond || made.change == MaterialChange::Sorting {
                more.push(at);
            } else if !change.settled && made.change >= MaterialChange::Passes {
                self.waits[at] = true;
            }
        }
        job.cancel.check()?;
        if !replaced.is_empty() {
            let materials = replaced.into_iter().map(|(id, entry)| (MaterialId(id), entry)).collect();
            self.edits.push(WorldEdit { materials, ..WorldEdit::default() });
        }
        Ok(more)
    }

    /// Those of `open` that are settled and whose tag can be read. The others
    /// wait, or leave everything as it is.
    fn ready(&mut self, open: Vec<usize>) -> Result<Vec<usize>, Ends> {
        let changes = self.changes;
        let mut ready = Vec::new();
        for at in open {
            let change = &changes[at];
            if !change.settled {
                self.waits[at] = true;
                continue;
            }
            if change.tag.group != TagKey::KIT_FILE
                && let Err(error) = self.job.tags.tag(&change.tag)
            {
                self.job.cancel.check()?;
                self.notes.insert(error.to_string().into());
                continue;
            }
            ready.push(at);
        }
        Ok(ready)
    }

    /// An object opened alone.
    fn object(&mut self, open: Vec<usize>) -> Result<(), Ends> {
        match self.ready(open)?.first() {
            Some(&at) => Err(Ends::Reload(changed(&self.changes[at]))),
            None => Ok(()),
        }
    }

    /// The level after the changes in `open`; `None`: the one on show.
    fn level(&mut self, before: &Arc<LoadedLevel>, open: Vec<usize>) -> Result<Option<Arc<LoadedLevel>>, Ends> {
        let changes = self.changes;
        let of_scenario = |tag: &TagKey| before.level.scenario.tags().any(|own| own == tag);
        let (mut told, others): (Vec<usize>, Vec<usize>) = open.into_iter().partition(|&at| of_scenario(&changes[at].tag));
        let others = self.ready(others)?;
        if let Some(&at) = others.iter().find(|&&at| self.is_of_level(before, &changes[at].tag)) {
            return Err(Ends::Reload(changed(&changes[at])));
        }

        let mut remade = Vec::new();
        if !others.is_empty() {
            let mut owned = vec![false; others.len()];
            let sets = self.decorator_changes(before, &others, &mut owned)?;
            told.extend(sets);
            told.sort_unstable();
            remade = self.remade_definitions(&before.objects, &others, &mut owned)?;
            if let Some((&at, _)) = others.iter().zip(&owned).find(|(_, owned)| !**owned) {
                return Err(Ends::Reload(changed(&changes[at])));
            }
        }

        let mut change = self.edited(before, &told)?;
        if before.scenario.settings.interpolators != change.level.scenario.settings.interpolators {
            if told.iter().any(|&at| self.changes[at].settled) {
                return Err(Ends::Reload("scenario material interpolators changed".to_owned()));
            }
            for at in told {
                self.waits[at] = true;
            }
            return Ok(None);
        }
        if !remade.is_empty() {
            self.rebuild(&mut change, &remade)?;
        }
        match &change.update {
            // Identical contents need no world edit. Publish the new stamps
            // so a deferred editor list can still read the matching version.
            LevelUpdate::Nothing if before.scenario.layers.iter().zip(change.level.scenario.layers.iter())
                .all(|(old, new)| old.version.same(&new.version)) => return Ok(None),
            LevelUpdate::Nothing | LevelUpdate::Data => {}
            LevelUpdate::Edit => self.world_edit(before, &change)?,
            LevelUpdate::Reload(why) => return Err(Ends::Reload(why.clone())),
        }
        Ok(Some(change.level))
    }

    /// Whether `tag` is the whole level's, though objects may read it too: the
    /// game's globals, what the scenario hangs on its cutscene flags, and the
    /// decals that effects leave, whose materials go by their tag.
    fn is_of_level(&self, level: &LoadedLevel, tag: &TagKey) -> bool {
        let attached = level.assembly.attached.iter().map(|thing| &thing.tag);
        let global_screen = level.scenario.settings.area_screen_effect.iter();
        tag.group == u32::from_be_bytes(*b"matg")
            || attached.chain(&self.base.looks.decals).chain(global_screen).any(|named| self.is_tag(named, tag))
    }

    /// Those of `others` that a decorator set of the level is made from.
    fn decorator_changes(&mut self, level: &LoadedLevel, others: &[usize], owned: &mut [bool]) -> Result<Vec<usize>, Ends> {
        let (job, changes) = (self.job, self.changes);
        let (kit, cancel) = (job.tags.kit(), &job.cancel);
        let sets: Vec<&TagReference> = level.assembly.decorators.sets.iter().filter_map(|set| set.tag.as_ref()).collect();
        let asked = job.pool.try_map(cancel, &sets, |set| ask::<DecoratorSetDefinition>(kit, cancel, set))?;
        let mut found = BTreeSet::new();
        for (k, &at) in others.iter().enumerate() {
            if asked.iter().any(|set| set.read.get(&changes[at].tag).is_some()) {
                owned[k] = true;
                found.insert(at);
            }
        }
        Ok(found.into_iter().collect())
    }

    /// The definitions that are others now, and those of which only an effect
    /// or a collision or physics model is. Marks in `owned` which of `others`
    /// any of these is made from.
    fn remade_definitions(&mut self, objects: &LevelObjects, others: &[usize], owned: &mut [bool]) -> Result<Vec<Remade>, Ends> {
        let (job, changes) = (self.job, self.changes);
        let (kit, cancel) = (job.tags.kit(), &job.cancel);
        let mut remade: BTreeMap<usize, Arc<ObjectDefinition>> = BTreeMap::new();
        // Its form only names these: what rays, effects and doors meet of its
        // objects.
        for (index, definition) in objects.definitions.iter().enumerate() {
            let solids = [definition.collision.as_ref(), definition.physics.as_ref()];
            for (&at, owned) in others.iter().zip(owned.iter_mut()) {
                if solids.into_iter().flatten().any(|solid| self.is_tag(solid, &changes[at].tag)) {
                    *owned = true;
                    remade.insert(index, Arc::clone(definition));
                }
            }
        }
        let mut mark = |read: &TagReadList| {
            let mut any = false;
            for (&at, owned) in others.iter().zip(owned.iter_mut()) {
                if read.get(&changes[at].tag).is_some() {
                    *owned = true;
                    any = true;
                }
            }
            any
        };

        let asked = job.pool.try_map(cancel, &objects.definitions, |old| ask::<ObjectDefinition>(kit, cancel, &old.tag))?;
        for ((index, old), Asked { now, read }) in objects.definitions.iter().enumerate().zip(asked) {
            if !mark(&read) {
                continue;
            }
            self.read.merge(&read);
            match now {
                Ok(now) => {
                    // The form holds no vertex, so a model may be equal and yet
                    // draw something else, and only another form has its meshes
                    // made again.
                    if let Some(&at) = others.iter().find(|&&at| self.keeps_model(old, &now, &changes[at].tag)) {
                        return Err(Ends::Reload(changed(&changes[at])));
                    }
                    if !Arc::ptr_eq(&now, old) {
                        remade.insert(index, now);
                    }
                }
                Err(error) => {
                    self.notes.insert(error.to_string().into());
                }
            }
        }

        if self.base.game_look {
            // One object of each definition: all that have it name the same
            // tags.
            let mut wearers: BTreeMap<usize, ObjectIndex> = BTreeMap::new();
            for (object, row) in objects.iter() {
                if let Some(definition) = row.definition {
                    wearers.entry(definition as usize).or_insert(object);
                }
            }
            let wearers: Vec<(usize, ObjectIndex)> = wearers.into_iter().collect();
            let asked = job.pool.try_map(cancel, &wearers, |&(_, object)| effect_tags(kit, cancel, objects, object))?;
            for (&(definition, _), read) in wearers.iter().zip(asked) {
                if mark(&read) {
                    self.read.merge(&read);
                    if let Some(held) = objects.definitions.get(definition) {
                        remade.entry(definition).or_insert_with(|| Arc::clone(held));
                    }
                }
            }
        }
        Ok(remade.into_iter().map(|(index, now)| Remade { old: Arc::clone(&objects.definitions[index]), now }).collect())
    }

    /// Whether `now` draws the model `tag` by the same form as `old`.
    fn keeps_model(&self, old: &ObjectDefinition, now: &ObjectDefinition, tag: &TagKey) -> bool {
        models_of(old).into_iter().zip(models_of(now)).any(|models| match models {
            (Some(was), Some(is)) => Arc::ptr_eq(was, is) && self.is_tag(&was.render_model, tag),
            (None, _) | (_, None) => false,
        })
    }

    fn is_tag(&self, reference: &TagReference, tag: &TagKey) -> bool {
        self.job.tags.key(reference).is_ok_and(|key| key == *tag)
    }

    /// What the changes `told`, of the scenario and of decorator sets, do to
    /// `before`.
    fn edited(&mut self, before: &Arc<LoadedLevel>, told: &[usize]) -> Result<ScenarioChange, Ends> {
        let untouched = || ScenarioChange {
            level: Arc::clone(before),
            placements: Vec::new(),
            parts: ScenarioParts::default(),
            decorator_sets: Vec::new(),
            update: LevelUpdate::Nothing,
        };
        if told.is_empty() {
            return Ok(untouched());
        }
        let changes: Vec<TagChange> = told.iter().map(|&at| self.changes[at].clone()).collect();
        match before.edited(&self.job.tags, &changes, self.job.pool.threads()) {
            Ok(change) => match change.update {
                LevelUpdate::Reload(_) if changes.iter().all(|change| !change.settled) => {
                    for &at in told {
                        self.waits[at] = true;
                    }
                    Ok(untouched())
                }
                LevelUpdate::Reload(why) => Err(Ends::Reload(why)),
                LevelUpdate::Nothing | LevelUpdate::Data | LevelUpdate::Edit => Ok(change),
            },
            Err(LevelError::Cancelled) => Err(Ends::Failed(LoadError::Cancelled)),
            Err(error) => {
                self.job.cancel.check()?;
                self.notes.insert(error.to_string().into());
                Ok(untouched())
            }
        }
    }

    /// Makes the placed objects of `remade` definitions again, with what hangs
    /// on them, and adds them to `change`.
    fn rebuild(&mut self, change: &mut ScenarioChange, remade: &[Remade]) -> Result<(), Ends> {
        let job = self.job;
        let level = Arc::clone(&change.level);
        // The new forms stand where the old ones stood, so the table does not
        // grow with every edit.
        let mut table = LevelObjects::clone(&level.objects);
        let mut concerned: BTreeSet<u32> = BTreeSet::new();
        for Remade { old, now } in remade {
            for (index, held) in (0u32..).zip(&mut table.definitions) {
                if Arc::ptr_eq(held, old) {
                    *held = Arc::clone(now);
                    concerned.insert(index);
                }
            }
            for (was, is) in models_of(old).into_iter().zip(models_of(now)) {
                // Another model altogether: the old one may still be somebody's.
                let (Some(was), Some(is)) = (was, is.filter(|is| was.is_some_and(|was| was.render_model == is.render_model))) else { continue };
                for held in table.models.iter_mut().filter(|held| Arc::ptr_eq(held, was)) {
                    *held = Arc::clone(is);
                }
            }
        }

        let mut slots: BTreeSet<PlacementSlot> = BTreeSet::new();
        for (object, row) in level.objects.iter() {
            if !row.definition.is_some_and(|definition| concerned.contains(&definition)) {
                continue;
            }
            // A child goes with whoever made it.
            let created = level.objects.created_with(object).and_then(|created| level.level.objects.get(created as usize));
            match created {
                Some(created) if created.gone => {}
                Some(created) => {
                    slots.insert(PlacementSlot(created.placement));
                }
                None => return Err(Ends::Reload("an object that no placement makes changed".to_owned())),
            }
        }

        let cubemaps = level.assembly.cluster_cubemaps();
        let inputs = ObjectInputs { cubemaps: &cubemaps, held_weapons: true };
        let mut done: BTreeSet<ObjectIndex> = BTreeSet::new();
        let mut machines = false;
        for slot in &slots {
            job.cancel.check()?;
            // Made with the family of another one already.
            if table.of_placement(slot.0).is_some_and(|object| done.contains(&object)) {
                continue;
            }
            let made = single_object(ObjectsLevel::of(&level.level), &inputs, slot.0, &table, &job.tags).map_err(|why| Ends::Reload(why.to_string()))?;
            if made.object.is_none() {
                return Err(Ends::Reload("an object is not made any more".to_owned()));
            }
            let is_machine = |&object: &ObjectIndex| made.objects.get(object).is_some_and(|row| row.kind == ObjectType::Machine);
            machines |= made.family.iter().any(is_machine);
            table.splice(&made.objects, &made.family);
            done.extend(made.family);
        }

        let mut kinds: BTreeMap<PlacementSlot, PlacedKind> = change.placements.iter().map(|placed| (placed.slot, placed.kind)).collect();
        for &slot in &slots {
            let kind = kinds.entry(slot).or_insert(PlacedKind::Data);
            match kind {
                PlacedKind::Moved | PlacedKind::Scaled | PlacedKind::Data => *kind = PlacedKind::Rebuilt("its definition"),
                PlacedKind::Rebuilt(_) | PlacedKind::Added | PlacedKind::Gone => {}
            }
        }
        change.placements = kinds.into_iter().map(|(slot, kind)| PlacedChange { slot, kind }).collect();

        let mut after = LoadedLevel::clone(&level);
        after.objects = Arc::new(table);
        if machines {
            let doors = level_doors(&after.level, &job.tags);
            for warning in &doors.warnings {
                job.tags.note(warning.as_str());
            }
            after.doors = (doors.owned > 0).then(|| Arc::new(doors));
        }
        change.level = Arc::new(after);
        change.update = match (&change.update, slots.is_empty()) {
            (LevelUpdate::Nothing | LevelUpdate::Data, true) => LevelUpdate::Data,
            (LevelUpdate::Nothing | LevelUpdate::Data | LevelUpdate::Edit, _) => LevelUpdate::Edit,
            (LevelUpdate::Reload(why), _) => LevelUpdate::Reload(why.clone()),
        };
        Ok(())
    }

    /// The edit of the picture that takes it from `before` to `change.level`.
    fn world_edit(&mut self, before: &LoadedLevel, change: &ScenarioChange) -> Result<(), Ends> {
        if !same_portals(before, &change.level) {
            return Err(Ends::Reload("the level is seen through other portals".to_owned()));
        }
        let Some(editor) = &self.base.editor else {
            return Err(Ends::Reload("nothing in this preview can be edited in place".to_owned()));
        };
        let mut edit = editor.prepare(&self.base.view(self.assets.clone()), change, &self.job.tags)?;
        self.job.cancel.check()?;
        if edit.objects.is_some() || !Arc::ptr_eq(&change.level.objects, &before.objects) {
            edit.objects = Some(self.replaced_objects(before, change, &edit)?);
        }
        self.edits.push(edit);
        Ok(())
    }

    /// The new table of objects and what their effects need, all read here: the
    /// UI thread, which starts those effects, finds every form in the store.
    fn replaced_objects(&self, before: &LoadedLevel, change: &ScenarioChange, edit: &WorldEdit) -> Result<ReplacedObjects, Ends> {
        let tags = &self.job.tags;
        let objects = &change.level.objects;
        let (family, prepared) = if let Some(placed) = &edit.objects {
            (placed.family.clone(), placed.prepared.clone())
        } else {
            let made = change.placements.iter().filter(|placed| match placed.kind {
                PlacedKind::Added | PlacedKind::Rebuilt(_) => true,
                PlacedKind::Moved | PlacedKind::Scaled | PlacedKind::Gone | PlacedKind::Data => false,
            });
            let family: BTreeSet<ObjectIndex> = made.filter_map(|placed| objects.of_placement(placed.slot.0)).flat_map(|object| objects.family(object)).collect();
            let family: Vec<ObjectIndex> = family.into_iter().collect();
            let mut prepared = PreparedObjectRows::new(objects, &family, &ObjectClips::new(tags));
            let ground = level_surroundings(&change.level, &self.base.objects, tags);
            prepared.settle(objects, ground.as_ref());
            (family, prepared)
        };
        let mut states = ObjectStates::clone(&self.base.objects);
        states.replace_prepared(Arc::clone(objects), &family, prepared.clone());
        for (object, state) in &edit.states {
            states.apply(*object, state.clone());
        }
        let around = level_surroundings(&change.level, &states, tags);

        if self.base.game_look {
            self.job.cancel.check()?;

            // Materials and sheets are made at the load, each for one
            // definition: what an effect of the new objects lacks there would
            // not be drawn.
            let carried = CarriedThings::of(objects, &family, tags);
            let sheets = carried.cloths.iter().all(|sheet| is_worn(&before.objects, |old| &old.cloths, &sheet.definition));
            let widgets = carried.widgets.iter().all(|widget| is_worn(&before.objects, |old| &old.widgets, &widget.definition));
            let effects = EffectWorld::new(objects, carried, &[], Arc::clone(&around), tags);
            if !sheets || !widgets || !has_looks(&self.base.looks, effects.runnable()) {
                return Err(Ends::Reload("an effect that this level has no material for".to_owned()));
            }
        }
        self.job.cancel.check()?;
        Ok(ReplacedObjects { objects: Arc::clone(objects), family, around, tags: tags.clone(), prepared })
    }
}

/// For the log: which change means a new load.
fn changed(change: &TagChange) -> String {
    format!("{} changed", change.tag.name)
}

/// A form as the kit has it now, and every tag it was made from.
struct Asked<T> {
    now: Result<Arc<T>, TagLoadError>,
    read: TagReadList,
}

/// The form `T` of `tag`, asked by a job of its own, whose list then names what
/// this one form is made from. A form that still holds comes out of the store.
fn ask<T: RuntimeTag<Params = ()>>(kit: &TagKit, cancel: &Cancel, tag: &TagReference) -> Result<Asked<T>, LoadError> {
    let tags = kit.tags();
    let _watching = cancel.watch_while(tags.view());
    let now = tags.runtime::<T>(tag, &());
    cancel.check()?;
    Ok(Asked { now, read: tags.finish() })
}

/// Every tag that what `object` carries is made from, its effects with all that
/// is nested in them.
fn effect_tags(kit: &TagKit, cancel: &Cancel, objects: &LevelObjects, object: ObjectIndex) -> Result<TagReadList, LoadError> {
    let tags = kit.tags();
    let _watching = cancel.watch_while(tags.view());
    let carried = CarriedThings::of(objects, &[object], &tags);
    drop(StartedEffects::new(objects, &carried, &[], &tags));
    cancel.check()?;
    Ok(tags.finish())
}

/// What a definition is drawn with: near, and far away.
fn models_of(definition: &ObjectDefinition) -> [Option<&Arc<ObjectModel>>; 2] {
    [definition.model.as_ref(), definition.far_model.as_ref().map(|far| &far.model)]
}

/// Whether an object of `objects` can wear the very same `thing`.
fn is_worn<T>(objects: &LevelObjects, worn: fn(&ObjectDefinition) -> &[Arc<T>], thing: &Arc<T>) -> bool {
    objects.definitions.iter().any(|definition| worn(definition).iter().any(|own| Arc::ptr_eq(own, thing)))
}

/// Whether a camera sees the same clusters of both. The world keeps its portals
/// and the state of its doors from the load; no edit brings others.
fn same_portals(before: &LoadedLevel, after: &LoadedLevel) -> bool {
    /// `None`: every door stands open.
    fn closed(level: &LoadedLevel) -> Option<&PortalActivity> {
        level.doors.as_deref().filter(|doors| doors.closed > 0).map(|doors| &doors.activity)
    }
    Arc::ptr_eq(&before.level.portals, &after.level.portals) && closed(before) == closed(after)
}

/// Whether `held` has every definition of `needed`, the very same one.
fn has_looks(held: &RunnableDefinitions, needed: &RunnableDefinitions) -> bool {
    fn all<T>(held: &[Arc<T>], needed: &[Arc<T>]) -> bool {
        needed.iter().all(|need| held.iter().any(|have| Arc::ptr_eq(have, need)))
    }
    let RunnableDefinitions {
        particles,
        trails,
        volumes,
        tracers,
        liquids,
        leaves,
        cheap_emitters,
        cheap_library,
        antennas,
        flares,
        lights,
        cheap_lights,
        screens,
        shields,
        ripples,
        ce_looks,
        decals,
    } = needed;
    all(&held.particles, particles)
        && all(&held.trails, trails)
        && all(&held.volumes, volumes)
        && all(&held.tracers, tracers)
        && all(&held.liquids, liquids)
        && all(&held.leaves, leaves)
        && all(&held.cheap_emitters, cheap_emitters)
        && all(held.cheap_library.as_slice(), cheap_library.as_slice())
        && all(&held.antennas, antennas)
        && all(&held.flares, flares)
        && all(&held.lights, lights)
        && all(&held.cheap_lights, cheap_lights)
        && all(&held.screens, screens)
        && all(&held.shields, shields)
        && all(&held.ripples, ripples)
        && all(&held.ce_looks, ce_looks)
        && decals.iter().all(|decal| held.decals.contains(decal))
}

/// The list of a preview after `changes`: what it was made from, then `read` of
/// this refresh. A change that was dealt with counts at its new version, whether
/// or not its tag could be read; one that waits at the version on show, so that
/// the settled change is not taken for old news.
fn reads_after(before: &TagReadList, read: &TagReadList, changes: &[TagChange], waits: &[bool]) -> TagReadList {
    let mut reads = before.clone();
    reads.merge(read);
    for (change, waits) in changes.iter().zip(waits) {
        let Some(shown) = before.get(&change.tag) else { continue };
        reads.set(&change.tag, if *waits { shown.clone() } else { change.to.clone() });
    }
    reads
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use blam_tags::{ChangeCause, StoreId, TagName, TagVersion};

    use super::*;

    fn tag(name: &str) -> TagKey {
        TagKey { store: StoreId::of(Path::new("a kit for a test"), None, None), group: u32::from_be_bytes(*b"weap"), name: TagName::new(name) }
    }

    fn version(revision: u64) -> TagVersion {
        TagVersion::Document { id: 1, revision }
    }

    fn change(name: &str, to: u64, settled: bool) -> TagChange {
        TagChange { tag: tag(name), from: version(1), to: version(to), parts: ChangedParts::Whole, cause: ChangeCause::Edit, settled }
    }

    /// The settled end of a drag has the version of the drag's last step. If
    /// that version were noted while its costly part waits, nobody would do that
    /// part.
    #[test]
    fn a_change_that_waits_is_news_again_when_it_settles() {
        let mut before = TagReadList::default();
        before.set(&tag("rifle"), version(1));
        before.set(&tag("pistol"), version(1));
        // The job itself has read the new versions.
        let mut read = TagReadList::default();
        read.set(&tag("rifle"), version(2));
        read.set(&tag("pistol"), version(2));
        let changes = [change("rifle", 2, false), change("pistol", 2, false), change("stranger", 2, true)];
        let after = reads_after(&before, &read, &changes, &[true, false, false]);
        assert!(after.affected_by(&change("rifle", 2, true)));
        assert!(!after.affected_by(&change("pistol", 2, true)));
        assert!(after.get(&tag("stranger")).is_none(), "the preview never read it");
    }

    /// Materials of effects are found by the definition's address, so an equal
    /// definition is not enough.
    #[test]
    fn a_look_is_known_by_its_definition() {
        let decal = |path: &str| TagReference { group: Some(u32::from_be_bytes(*b"decs")), path: path.to_owned() };
        let held = RunnableDefinitions { decals: vec![decal("scorch"), decal("hole")], ..RunnableDefinitions::default() };
        let needs = |path: &str| RunnableDefinitions { decals: vec![decal(path)], ..RunnableDefinitions::default() };
        assert!(has_looks(&held, &RunnableDefinitions::default()));
        assert!(has_looks(&held, &needs("hole")));
        assert!(!has_looks(&held, &needs("crack")));
    }
}
