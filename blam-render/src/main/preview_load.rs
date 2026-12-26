//! From the tags of a level or of one object to a world that can be drawn
//! ([`PreviewLoad`]), the same way for every game.
//!
//! 1. The simulation's own load: `LoadedLevel::load`, or `load_object`.
//! 2. What every part of the picture reads: the objects at rest and lit, what
//!    they carry, and every effect that can run.
//! 3. The layers of the game's [`GameLoad`]: structure, objects, water, decals
//!    and so on, side by side on the load's threads. A finished layer's meshes,
//!    pictures and shader stages go to the GPU at once ([`RequestSink`]).
//! 4. The layers put together in the order the game lists them, whichever was
//!    ready first: the order of the rows decides ties in every sort.
//! 5. `GameLoad::finish`, which makes the game's frame.
//!
//! A load runs on its caller's thread and on those of its [`LoadPool`], asks
//! its [`Cancel`] between all steps, and needs no device.

use std::any::Any;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::Scope;
use std::time::{Duration, Instant};

use blam_shade::shader_library::{LibraryStats, ShaderLibrary, ShaderLibraryConfig};
use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::decorators::decorator_placement_reach::Layout;
use blam_sim::decorators::decorator_set_patch::{
    DECORATOR_SET_GROUP, DETAIL_OBJECT_COLLECTION_GROUP, HALO_2_DECORATOR_SET_GROUP, decorator_set_object, detail_object_collection_object,
    halo_2_decorator_set_object,
};
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::effects::effects::started::PlacedEffect;
use blam_sim::effects::screen_effect::ScreenEffectDefinition;
use blam_sim::effects::surroundings::{GridSurroundings, LevelSurroundings, StructureGround, Surroundings, WindSurroundings};
use blam_sim::models::models::{LoadedObject, LoadedRenderModel};
use blam_sim::objects::object_attachments::{CarriedThings, carried};
use blam_sim::objects::object_definitions::ObjectModel;
use blam_sim::objects::object_placement::{CreationOptions, LevelObjects, ObjectOrigin};
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::physics::collision_models::ObjectCollision;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{LevelError, LevelInputs, LoadedLevel};
use blam_sim::scenario::structure_meta_halo4::flag_transform;
use blam_sim::sky_atm::atmosphere::AttachmentKind;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::object_load::{ObjectLoadSettings, load_held, load_object, with_foreign_model};
use blam_sim::tag_files::{LoadedTag, TagKit, Tags};
use blam_sim::visibility::visibility_doors_level::always_active_roots;
use blam_tags::game::GameId;
use blam_tags::math::real_math::Aabb;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::{TagKey, TagLoadError, TagReadList};
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_table::TextureTable;
use crate::effects::decals::{DecalLayer, Halo3DecalRules, ReachDecalRules};
use crate::effects::decals_halo4::H4DecalRules;
pub use crate::main::load_pool::{Cancel, RequestSink};
use crate::main::load_pool::{LoadPool, Watching, guarded, lock};
use crate::objects::cloth::SheetSwitches;
pub use crate::main::preview_refresh::{Refresh, RefreshBase};
use crate::render::render_game_frame::GameFrame;
use crate::render::render_instance::{Instance, InstanceTable};
use crate::render::render_layer_filter::Layer;
use crate::render::render_picking_placements::PlacementIndex;
use crate::render::render_scene::Scene;
use crate::cubemaps::cubemap::LevelCubes;
use crate::render::render_structure::{InstanceOrigin, MeshOrigin, SceneOrigins, StructureLayer, structure_piece_lights};
use crate::render::render_visibility::LevelVisibility;
use crate::render::render_world::{ClusterLists, LevelAssets, MaterialStores, RenderWorld, WorldKind, WorldRef};
use crate::render::views::render_view_present::Count;
use crate::render::views::{Look, game_load};
use crate::render_methods::material_build::{MaterialBuild, PassStore};

// ---------------------------------------------------------------------------
// What a load is asked for and what it gives

/// One load of a level or an object, on the caller's worker thread. Everything
/// it needs is in here.
pub struct PreviewLoad {
    pub(super) services: LoadServices,
}

pub struct LoadServices {
    /// The kit with its unsaved documents.
    pub kit: TagKit,
    /// The process's one library of translated shaders; a test makes its own.
    pub shaders: ShaderLibrary,
    /// Textures, meshes and shader stages go to the GPU while the load runs.
    /// `None` in tests without a device.
    pub sink: Option<RequestSink>,
    pub cancel: Cancel,
    pub progress: Arc<LoadProgress>,
    /// Worker threads for this load: [`LoadPool::for_app`] leaves one core to
    /// the UI and one to the pipeline workers.
    pub pool: LoadPool,
}

/// Why there is no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// Somebody set the job's [`Cancel`]. Nothing to tell the user.
    Cancelled,
    Failed(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Cancelled => formatter.write_str("cancelled"),
            LoadError::Failed(why) => formatter.write_str(why),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<TagLoadError> for LoadError {
    fn from(error: TagLoadError) -> Self {
        match error {
            TagLoadError::Cancelled => LoadError::Cancelled,
            error => LoadError::Failed(error.to_string()),
        }
    }
}

impl From<LevelError> for LoadError {
    fn from(error: LevelError) -> Self {
        match error {
            LevelError::Cancelled => LoadError::Cancelled,
            error => LoadError::Failed(error.to_string()),
        }
    }
}

/// The same for a level and an object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// Off: materials bind from their parameters, nothing is translated, and no
    /// effect runs.
    pub game_shaders: bool,
    pub video: VideoSettings,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { game_shaders: true, video: VideoSettings::default() }
    }
}

/// Sapien's settings where the retail game has a menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoSettings {
    pub high_shadow_quality: bool,
    pub antialiasing: bool,
}

impl Default for VideoSettings {
    fn default() -> Self {
        Self { high_shadow_quality: false, antialiasing: true }
    }
}

pub struct LevelRequest {
    /// `\`-separated, without extension.
    pub scenario: Arc<str>,
    /// `None`: Sapien's initial choice.
    pub selection: Option<BspSelection>,
    pub creation: CreationOptions,
    /// The level shown now, for a zone switch or a reload: what is equal is
    /// taken over.
    pub previous: Option<Arc<LoadedLevel>>,
    pub options: LoadOptions,
}

pub struct ObjectRequest {
    pub tag: TagKey,
    /// `game_shaders` in it is set from `options`.
    pub settings: ObjectLoadSettings,
    /// How a decorator set's patch of ground is filled.
    pub decorators: Layout,
    pub options: LoadOptions,
    /// Campaign Evolved's Unreal meshes, read by the app.
    pub foreign: Option<Arc<dyn ForeignModel>>,
}

/// Models whose geometry is in no tag.
pub trait ForeignModel: Send + Sync {
    /// The geometry of the `.model` tag `model`; `None`: it has none of this
    /// kind, and the tags' own is drawn.
    fn load(&self, tags: &Tags, model: &LoadedTag) -> Result<Option<LoadedRenderModel>, String>;
}

pub struct LoadedPreview {
    pub world: RenderWorld,
    /// The simulation's side, for cards, picking and edits: exactly one of the
    /// two is `Some`, none after [`PreviewLoad::mesh`].
    pub level: Option<Arc<LoadedLevel>>,
    pub object: Option<Arc<LoadedObject>>,
    /// Of a level: made here so that the first pick costs the UI thread
    /// nothing.
    pub index: Option<Arc<PlacementIndex>>,
    /// `false`: parts that are not shown yet may have been left out (an
    /// object's other variants and permutations). `refresh(&base, &[])` makes
    /// them.
    pub complete: bool,
    /// Every tag and file read, for the disk watch.
    pub reads: TagReadList,
    /// How long each step took. Layers run side by side, so their times add up
    /// to more than the load took.
    pub steps: Vec<(&'static str, Duration)>,
    /// What the user should know, each said once, sorted.
    pub notes: Vec<Arc<str>>,
}

impl PreviewLoad {
    pub fn new(services: LoadServices) -> Self {
        Self { services }
    }

    pub fn level(self, request: LevelRequest) -> Result<LoadedPreview, LoadError> {
        Job::run(self.services, |job| job.level(request))
    }

    pub fn object(self, request: ObjectRequest) -> Result<LoadedPreview, LoadError> {
        Job::run(self.services, |job| job.object(request, None, PassStore::default()))
    }

    /// Other picks (variant, weapon, equipment) or another decorator patch of an
    /// object that is loaded: takes over the definitions and materials it has
    /// and builds what is missing, parts the first load left out too.
    pub fn object_again(self, request: ObjectRequest, loaded: &RefreshBase) -> Result<LoadedPreview, LoadError> {
        let passes = loaded.assets.stores.as_ref().map(|stores| stores.passes.clone()).unwrap_or_default();
        Job::run(self.services, |job| job.object(request, loaded.object.as_deref(), passes))
    }

    /// A mesh without a tag: the plain look over one instance. No kit, no
    /// device, no worker; `level`, `object`, `LevelAssets::stores` and
    /// `LevelAssets::game` are `None`. `key` names it for the caches, in a
    /// group of its own.
    pub fn mesh(key: &TagKey, model: Arc<LoadedRenderModel>, cancel: &Cancel) -> Result<LoadedPreview, LoadError> {
        let services = LoadServices {
            // Nothing is read from it.
            kit: TagKit::of_source(&TagSource::SingleFile { path: PathBuf::new() }, Path::new("")),
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            sink: None,
            cancel: cancel.clone(),
            progress: Arc::default(),
            pool: LoadPool::single(),
        };
        Job::run(services, |job| {
            let object = LoadedObject::of_mesh(key, Arc::unwrap_or_clone(model));
            let options = LoadOptions { game_shaders: false, ..LoadOptions::default() };
            let world = job.world(Subject::Object(&object), None, options, &Layout::default(), None)?;
            Ok(job.preview(world, None, None, None, true))
        })
    }
}

// ---------------------------------------------------------------------------
// Progress and times

/// What the loading card shows. Written by the driver, read by the app each
/// frame.
#[derive(Default)]
pub struct LoadProgress {
    layers_done: AtomicU32,
    layers: AtomicU32,
    now: Mutex<&'static str>,
    shaders: Mutex<ShadersAsked>,
}

#[derive(Default)]
enum ShadersAsked {
    #[default]
    None,
    Running { library: ShaderLibrary, before: LibraryStats },
    Ended(Count),
}

impl LoadProgress {
    pub fn layers(&self) -> Count {
        // The total was written before the first layer was done.
        let done = self.layers_done.load(Ordering::Acquire);
        Count { done, total: self.layers.load(Ordering::Acquire) }
    }

    /// Found or translated, of those asked for. The library is the process's:
    /// what another load asks at the same time is counted too.
    pub fn shaders(&self) -> Count {
        match &*lock(&self.shaders) {
            ShadersAsked::None => Count::default(),
            ShadersAsked::Running { library, before } => asked_since(before, &library.stats()),
            ShadersAsked::Ended(count) => *count,
        }
    }

    /// The step or layer that was started last.
    pub fn now(&self) -> &'static str {
        *lock(&self.now)
    }

    pub(super) fn starts(&self, step: &'static str) {
        *lock(&self.now) = step;
    }

    fn watch(&self, library: &ShaderLibrary) {
        *lock(&self.shaders) = ShadersAsked::Running { library: library.clone(), before: library.stats() };
    }

    fn end(&self) {
        let count = self.shaders();
        *lock(&self.shaders) = ShadersAsked::Ended(count);
    }
}

fn asked_since(before: &LibraryStats, now: &LibraryStats) -> Count {
    let given = |stats: &LibraryStats| stats.from_memory + stats.from_disk + stats.translated;
    let since = |now: u64, before: u64| u32::try_from(now.saturating_sub(before)).unwrap_or(u32::MAX);
    let total = since(now.asked, before.asked);
    Count { done: since(given(now), given(before)).min(total), total }
}

/// [`LoadedPreview::steps`] while they are measured.
struct Steps {
    since: Instant,
    done: Vec<(&'static str, Duration)>,
}

impl Steps {
    fn end(&mut self, step: &'static str) {
        let now = Instant::now();
        self.done.push((step, now - self.since));
        self.since = now;
    }

    /// Steps somebody else measured, up to now.
    fn extend(&mut self, steps: impl IntoIterator<Item = (&'static str, Duration)>) {
        self.done.extend(steps);
        self.since = Instant::now();
    }
}

// ---------------------------------------------------------------------------
// The job

/// One load, object pick or refresh while it runs.
pub(super) struct Job {
    pub(super) tags: Tags,
    pub(super) shaders: ShaderLibrary,
    pub(super) sink: RequestSink,
    pub(super) cancel: Cancel,
    pub(super) pool: LoadPool,
    pub(super) progress: Arc<LoadProgress>,
    steps: Steps,
    _watching: Watching,
}

/// What is being loaded, from the simulation's side.
#[derive(Clone, Copy)]
enum Subject<'a> {
    Level(&'a LoadedLevel),
    Object(&'a LoadedObject),
}

impl<'a> Subject<'a> {
    fn kind(self) -> WorldKind {
        match self {
            Subject::Level(_) => WorldKind::Level,
            Subject::Object(_) => WorldKind::Object,
        }
    }

    fn level(self) -> Option<&'a LoadedLevel> {
        match self {
            Subject::Level(level) => Some(level),
            Subject::Object(_) => None,
        }
    }

    fn object(self) -> Option<&'a LoadedObject> {
        match self {
            Subject::Level(_) => None,
            Subject::Object(object) => Some(object),
        }
    }
}

/// What every layer reads and none makes.
struct Things {
    states: ObjectStates,
    carried: Arc<CarriedThings>,
    effects: EffectWorld,
}

impl Job {
    /// `work` as one job of `services`. A panic in it is an error, and what a
    /// cancelled job made or found missing is not looked at.
    pub(super) fn run<T>(services: LoadServices, work: impl FnOnce(&mut Self) -> Result<T, LoadError>) -> Result<T, LoadError> {
        let LoadServices { kit, shaders, sink, cancel, progress, pool } = services;
        cancel.check()?;
        let residency = cfg!(feature = "test-support") && std::env::var_os("BABOON_RESIDENCY").is_some();
        let tags = if residency { kit.tags_with_load_stats() } else { kit.tags() };
        let watching = cancel.watch_while(tags.view());
        progress.watch(&shaders);
        let mut job = Self {
            tags,
            shaders,
            sink: sink.unwrap_or_else(RequestSink::none),
            cancel,
            pool,
            progress,
            steps: Steps { since: Instant::now(), done: Vec::new() },
            _watching: watching,
        };
        #[cfg(feature = "test-support")]
        if residency {
            job.sink.track_hints();
        }
        let result = guarded(|| work(&mut job));
        #[cfg(feature = "test-support")]
        if let Some(stats) = job.tags.load_stats() {
            eprintln!("load_activity success={} {stats:?}", result.is_ok());
            if let Some((grants, peak)) = job.pool.worker_stats() {
                let threads = job.pool.threads();
                eprintln!(r#"load_workers {{"threads":{threads},"grants":{grants},"peak":{peak}}}"#);
            }
            if let Some(hints) = job.sink.hint_stats() {
                eprintln!("load_hints {}", serde_json::json!(hints));
            }
        }
        job.progress.end();
        job.cancel.check()?;
        result
    }

    /// What this job builds materials with.
    pub(super) fn stores(&self, passes: PassStore, anisotropy_level: f32) -> MaterialStores {
        MaterialStores {
            shaders: self.shaders.clone(),
            passes,
            textures: TextureTable::new(self.tags.kit().clone()),
            anisotropy_level,
            sink: self.sink.clone(),
        }
    }

    fn level(&mut self, request: LevelRequest) -> Result<LoadedPreview, LoadError> {
        let LevelRequest { scenario, selection, creation, previous, options } = request;
        self.progress.starts("reading the level");
        let threads = self.pool.threads();
        let inputs = LevelInputs { scenario: &scenario, selection, creation, previous: previous.as_deref(), threads };
        let level = LoadedLevel::load(&self.tags, &inputs)?;
        self.steps.extend(level.steps.iter().map(|&(step, milliseconds)| (step, milliseconds_long(milliseconds))));

        let stores = self.stores(PassStore::default(), level.throttles.anisotropy_level());
        let world = self.world(Subject::Level(&level), self.tags.game(), options, &Layout::default(), Some(stores))?;
        self.progress.starts("placements");
        let index = PlacementIndex::build(&level, WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects });
        self.steps.end("placements");
        Ok(self.preview(world, Some(Arc::new(level)), None, Some(Arc::new(index)), true))
    }

    fn object(&mut self, request: ObjectRequest, held: Option<&LoadedObject>, passes: PassStore) -> Result<LoadedPreview, LoadError> {
        self.progress.starts("reading the object");
        let (options, decorators) = (request.options, request.decorators);
        let object = self.open(request, held)?;
        self.steps.end("object");
        self.cancel.check()?;

        let stores = self.stores(passes, 1.0);
        let world = self.world(Subject::Object(&object), self.tags.game(), options, &decorators, Some(stores))?;
        // Only the game's editor knows whether its layers left something out.
        let complete = world.game.editor().is_none();
        Ok(self.preview(world, None, Some(Arc::new(object)), None, complete))
    }

    fn open(&self, request: ObjectRequest, held: Option<&LoadedObject>) -> Result<LoadedObject, LoadError> {
        let tags = &self.tags;
        let reference = TagReference { group: Some(request.tag.group), path: request.tag.name.as_str().to_owned() };
        let path = reference.path.as_str();
        let layout = request.decorators;
        // The three kinds of growth, which stand on a patch of ground.
        let patch = match request.tag.group.to_be_bytes() {
            DECORATOR_SET_GROUP => Some(decorator_set_object(&*tags.tag(&reference)?, path, path, tags, layout)),
            HALO_2_DECORATOR_SET_GROUP => Some(halo_2_decorator_set_object(&*tags.tag(&reference)?, path, tags, layout)),
            DETAIL_OBJECT_COLLECTION_GROUP => Some(detail_object_collection_object(&*tags.tag(&reference)?, path, path, tags, layout)),
            _ => None,
        };
        if let Some(patch) = patch {
            return patch.map_err(LoadError::Failed);
        }

        let settings = ObjectLoadSettings { game_shaders: request.options.game_shaders, ..request.settings };
        let mut object = match held {
            Some(held) => load_held(held, &settings, tags)?,
            None => load_object(&reference, &settings, tags)?,
        };
        if let Some(foreign) = &request.foreign
            && let Some(model) = self.model_of(&reference)?
            && let Some(mesh) = foreign.load(tags, &model).map_err(LoadError::Failed)?
        {
            with_foreign_model(&mut object, mesh);
        }
        Ok(object)
    }

    /// The `.model` tag that `opened` is or names.
    fn model_of(&self, opened: &TagReference) -> Result<Option<LoadedTag>, LoadError> {
        let tag = self.tags.tag(opened)?;
        if opened.group.is_some_and(|group| self.tags.group_is_a(group, b"hlmt")) {
            return Ok(Some(tag));
        }
        let Some(model) = tag.root().holder_of("model").and_then(|object| object.reference("model")) else { return Ok(None) };
        Ok(Some(self.tags.tag(model)?))
    }

    /// The objects at rest, what they carry and everything that can run.
    fn things(&self, subject: Subject<'_>, effects: bool) -> Result<Things, LoadError> {
        let tags = &self.tags;
        match subject {
            Subject::Level(level) => {
                let objects = &level.objects;
                let lit = || {
                    let mut states = ObjectStates::new(Arc::clone(objects), &ObjectClips::new(tags));
                    if let Some(ce) = level.assembly.halo1() {
                        for (object, row) in objects.iter() {
                            if let ObjectOrigin::Sky { index } = row.origin
                                && let Some(Some(sky)) = ce.skies.get(usize::from(index))
                            {
                                states.prepare_ce_sky(object, sky, tags);
                            }
                        }
                    }
                    let ground = StructureGround::of_level(&level.level, tags.game());
                    states.prepare_suspension(&ground, None);
                    level.lighter.light_all(&mut states);
                    states
                };
                if !effects {
                    // The sheets alone, which are drawn either way, in the
                    // wind of the level they blow in: the one thing of it they
                    // read, so no collider is built for them.
                    let carried = CarriedThings::cloths_of(objects);
                    if carried.cloths.is_empty() {
                        return Ok(Things { states: lit(), carried: Arc::default(), effects: EffectWorld::default() });
                    }
                    let states = lit();
                    self.cancel.check()?;
                    let effects = EffectWorld::cloth_only(carried.clone(), Arc::new(WindSurroundings::new(&level.level)));
                    return Ok(Things { states, carried: Arc::new(carried), effects });
                }
                let around = || {
                    let states = lit();
                    let around = level_surroundings(level, &states, tags);
                    (states, around)
                };
                let ((states, around), carried) = self.pool.both(around, || carried(objects, tags));
                self.cancel.check()?;
                let mut effects = EffectWorld::new(objects, carried.clone(), &placed_effects(level), around, tags);
                let global = level.scenario.settings.area_screen_effect.as_ref()
                    .and_then(|effect| tags.noted(tags.runtime::<ScreenEffectDefinition>(effect, &())));
                effects.set_global_screen(global);
                effects.set_throttles(&level.throttles);
                effects.started.set_always_active(always_active_roots(&level.level, level.doors.as_deref(), objects));
                effects.started.set_portals(Arc::clone(&level.level.portals));
                Ok(Things { states, carried: Arc::new(carried), effects })
            }
            Subject::Object(object) => {
                let objects = &object.objects;
                let states = ObjectStates::new(Arc::clone(objects), &object.clips);
                // What an object draws besides its models: a mesh no tag
                // holds, or a tag that is one.
                let mesh = object.mesh.as_ref().map_or(f32::INFINITY, |mesh| mesh.bounds_min[2]);
                let around = || Arc::new(GridSurroundings { floor: lowest_point(objects).min(mesh).min(0.0) });
                if !effects {
                    // The sheets alone, which are drawn either way.
                    let carried = CarriedThings::cloths_of(objects);
                    if carried.cloths.is_empty() {
                        return Ok(Things { states, carried: Arc::default(), effects: EffectWorld::default() });
                    }
                    let effects = EffectWorld::cloth_only(carried.clone(), around());
                    return Ok(Things { states, carried: Arc::new(carried), effects });
                }
                let around = around();
                let effects = EffectWorld::new(objects, CarriedThings::clone(&object.carried), &[], around, tags);
                Ok(Things { states, carried: Arc::clone(&object.carried), effects })
            }
        }
    }

    /// Steps 2 to 5 of the module's list. Without `game_shaders` the plain
    /// look, for which only the sheets objects wear run.
    fn world(
        &mut self,
        subject: Subject<'_>,
        game: Option<GameId>,
        options: LoadOptions,
        decorators: &Layout,
        stores: Option<MaterialStores>,
    ) -> Result<RenderWorld, LoadError> {
        self.progress.starts("objects, light and effects");
        let Things { states, carried, effects } = self.things(subject, options.game_shaders)?;
        self.steps.end("objects, light and effects");
        self.cancel.check()?;

        let standalone_bsp = subject.object().and_then(|object| object.mesh.as_ref()).is_some_and(|mesh| !mesh.instanced_meshes.is_empty());
        let load = game_load(game, if options.game_shaders && !standalone_bsp { Look::Game } else { Look::Plain });
        let session = stores.as_ref().map(|stores| stores.session(&self.tags));
        let materials = match (game, &stores, &session) {
            (Some(game), Some(stores), Some(session)) => Some(stores.build(game, &self.tags, session).with_load_pool(&self.pool)),
            _ => None,
        };
        let cx = LoadCx {
            game,
            kind: subject.kind(),
            tags: &self.tags,
            options: &options,
            level: subject.level(),
            object: subject.object(),
            decorators,
            states: &states,
            carried: &carried,
            effects: &effects,
            pool: &self.pool,
            cancel: &self.cancel,
            sink: &self.sink,
            materials: materials.as_ref(),
            layers: &[],
            needs: &[],
        };
        let layers = build_layers(&cx, load.layers(subject.kind()), &self.progress)?;
        self.steps.extend(layers.iter().map(|made| (made.name, made.took)));

        self.progress.starts("the game's frame");
        let Merged { mut scene, outputs, mut origins, clusters, sheets } = merge(layers);
        scene.bounds = world_bounds(&scene, &origins, subject.kind());
        self.steps.end("merge");
        let merged = scene.meshes.len();
        let frame = load.finish(&cx, &mut scene, outputs)?;
        for mesh in scene.meshes.get(merged..).unwrap_or_default() {
            self.sink.mesh(&mesh.desc);
        }
        name_origins(&mut origins, &scene, "frame");

        let piece_lights = Arc::new(structure_piece_lights(&cx, &scene, &origins));
        let cubes = match (&materials, subject.level()) {
            (Some(materials), Some(level)) => Arc::new(LevelCubes::build(materials, level)),
            _ => Arc::default(),
        };
        let assets = LevelAssets {
            game,
            kind: subject.kind(),
            meshes: Arc::new(scene.meshes),
            materials: scene.materials,
            bounds: scene.bounds,
            clusters: Arc::new(clusters),
            visibility: subject.level().map(|level| Arc::new(LevelVisibility::new(&level.level, level.doors.as_deref().cloned()))),
            piece_lights,
            cubes,
            interpolators: subject.level().map_or_else(Arc::default, |level| level.scenario.settings.interpolators.as_slice().into()),
            origins: Arc::new(origins),
            sheets,
            stores,
        };
        let world = RenderWorld::new(assets, InstanceTable::from_rows(scene.instances), states, effects, frame);
        self.steps.end("the game's frame");
        self.cancel.check()?;
        Ok(world)
    }

    fn preview(
        &mut self,
        world: RenderWorld,
        level: Option<Arc<LoadedLevel>>,
        object: Option<Arc<LoadedObject>>,
        index: Option<Arc<PlacementIndex>>,
        complete: bool,
    ) -> LoadedPreview {
        LoadedPreview {
            world,
            level,
            object,
            index,
            complete,
            reads: self.tags.finish(),
            steps: std::mem::take(&mut self.steps.done),
            notes: self.tags.one_note_a_file(self.tags.report().notes()),
        }
    }
}

fn milliseconds_long(milliseconds: f64) -> Duration {
    Duration::try_from_secs_f64(milliseconds / 1000.0).unwrap_or_default()
}

/// What the effects of `level` meet, with the objects as `states` has them.
pub(crate) fn level_surroundings(level: &LoadedLevel, states: &ObjectStates, tags: &Tags) -> Arc<dyn Surroundings> {
    let objects = Arc::new(ObjectCollision::new(states.objects(), states, tags));
    let (collision, water) = (Arc::clone(&level.level.collision), Arc::clone(&level.water));
    Arc::new(LevelSurroundings::new(&level.level, collision, water, objects, level.lighter.points(), tags))
}

/// The effects a scenario hangs on its cutscene flags (Halo 4 and Halo 2
/// Anniversary), in list order.
fn placed_effects(level: &LoadedLevel) -> Vec<PlacedEffect> {
    let effects = level.assembly.attached.iter().filter(|thing| thing.kind == AttachmentKind::Effect);
    effects
        .zip(0u32..)
        .map(|(thing, placement)| PlacedEffect {
            effect: thing.tag.clone(),
            frame: flag_transform(thing.position, thing.facing),
            cluster: level.level.cluster_at(thing.position),
            placement,
        })
        .collect()
}

/// The lowest point of any of `objects`' models at rest; infinity without one.
fn lowest_point(objects: &LevelObjects) -> f32 {
    let lowest = |model: &ObjectModel, transform: &[f32; 12]| match model.compression_bounds {
        Some(bounds) => bounds.transformed(transform).min[2],
        // Halo CE's models store no box; their lowest bone is near enough for
        // the floor that sparks fall on.
        None => {
            let bones = model.nodes.iter().map(|node| bone_position(&node.inverse_bind));
            Aabb::from_points(bones).transformed(transform).min[2]
        }
    };
    objects
        .iter()
        .filter_map(|(index, object)| Some(lowest(objects.model_of(index)?, &object.transform)))
        .filter(|lowest| lowest.is_finite())
        .fold(f32::INFINITY, f32::min)
}

/// Where a bone stands, from the inverse of its turn and place.
fn bone_position(inverse: &[[f32; 4]; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| -(0..3).map(|row| inverse[row][axis] * inverse[row][3]).sum::<f32>())
}

// ---------------------------------------------------------------------------
// Layers

/// One game's way to build a world: five implementers and the plain one,
/// chosen by [`game_load`].
pub trait GameLoad: Send + Sync {
    /// The layers in merge order. The order is part of the picture: instance
    /// slots decide ties in every sort.
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec];
    /// Everything merged: make the frame. Runs on the load's thread.
    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError>;
}

/// One part of a scene that can be built beside the others.
pub struct LayerSpec {
    pub name: &'static str,
    /// Layers whose output this one reads ([`LoadCx::output`]). They are built
    /// before it.
    pub needs: &'static [&'static str],
    pub build: fn(&LoadCx<'_>) -> Result<ScenePart, LoadError>,
}

/// What a layer made, with ids counted from 0; the driver merges the parts in
/// the order of [`GameLoad::layers`] and rebases them.
pub struct ScenePart {
    pub scene: Scene,
    pub output: Option<Box<dyn LayerOutput>>,
}

/// Whatever a layer keeps that names meshes, materials or instances.
pub trait LayerOutput: Any + Send + Sync {
    fn rebase(&mut self, at: SceneBase);

    /// Which of the layer's instances are the sheets objects wear, rebased;
    /// the merge gathers them into [`LevelAssets::sheets`].
    fn sheets(&self) -> Option<SheetSwitches> {
        None
    }

    /// Skip whole-mesh speculation for layers whose warm pass uploads
    /// only a subset of the scene's CPU buffers.
    fn preload_meshes(&self) -> bool {
        true
    }
}

/// The outputs of all layers, rebased, for [`GameLoad::finish`].
pub struct LayerOutputs(Vec<(&'static str, Box<dyn LayerOutput>)>);

impl LayerOutputs {
    /// The output of `layer`, once.
    pub fn take<T: LayerOutput>(&mut self, layer: &str) -> Option<T> {
        let at = self.0.iter().position(|(name, output)| *name == layer && as_any(&**output).is::<T>())?;
        let output: Box<dyn Any> = self.0.remove(at).1;
        output.downcast::<T>().ok().map(|output| *output)
    }
}

fn as_any(output: &dyn LayerOutput) -> &dyn Any {
    output
}

/// How many meshes, materials and instances stand before a part's own.
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneBase {
    pub mesh: u32,
    pub material: u32,
    pub instance: u32,
}

/// What a layer is built with. Only the driver makes one.
pub struct LoadCx<'a> {
    pub game: Option<GameId>,
    pub kind: WorldKind,
    pub tags: &'a Tags,
    pub options: &'a LoadOptions,
    pub level: Option<&'a LoadedLevel>,
    pub object: Option<&'a LoadedObject>,
    /// How the patch of a decorator set opened alone is filled.
    pub decorators: &'a Layout,
    /// The world's own three, made before the first layer starts: rows at rest
    /// and lit; what all objects carry; everything that can run
    /// (`effects.runnable()`, for the materials of the first frame). A layer
    /// reads them, it never makes its own.
    pub states: &'a ObjectStates,
    pub carried: &'a CarriedThings,
    pub effects: &'a EffectWorld,
    pub pool: &'a LoadPool,
    pub cancel: &'a Cancel,
    pub sink: &'a RequestSink,
    materials: Option<&'a MaterialBuild<'a>>,
    layers: &'a [LayerSlot],
    needs: &'static [&'static str],
}

impl LoadCx<'_> {
    /// The output of a layer named in [`LayerSpec::needs`]; ids are still the
    /// layer's own.
    pub fn output<T: LayerOutput>(&self, layer: &str) -> Option<&T> {
        // An answer for any other layer would depend on which was ready first.
        if !self.needs.contains(&layer) {
            return None;
        }
        let slot = self.layers.iter().find(|slot| slot.spec.name == layer)?;
        as_any(slot.made.get()?.part.output.as_deref()?).downcast_ref()
    }

    /// Something the user should know, once however often it is said.
    pub fn note(&self, text: impl Into<String>) {
        self.tags.note(text.into());
    }

    /// `game`, for the five games with a frame of their own; `Err` can't happen
    /// in their loaders, because `game_load` gave the plain one.
    pub fn known_game(&self) -> Result<GameId, LoadError> {
        self.game.ok_or_else(|| LoadError::Failed("the game of this tag is not known".to_owned()))
    }

    /// What every builder of a material takes, one per load. `Err` only without
    /// a known game, or for a mesh without a tag: the plain loader does not ask.
    pub fn materials(&self) -> Result<&MaterialBuild<'_>, LoadError> {
        self.materials.ok_or_else(|| LoadError::Failed("no game to build materials for".to_owned()))
    }

    /// `f` over `items` on the load's threads; results in the order of `items`.
    /// The load's cancel is asked before each.
    pub fn map<I: Sync, R: Send>(&self, items: &[I], f: impl Fn(&I) -> Result<R, LoadError> + Sync) -> Result<Vec<R>, LoadError> {
        self.pool.try_map(self.cancel, items, f)
    }
}

/// A layer and, once it is built, what it made.
struct LayerSlot {
    spec: &'static LayerSpec,
    made: OnceLock<MadeLayer>,
}

struct MadeLayer {
    name: &'static str,
    part: ScenePart,
    took: Duration,
}

/// Builds every layer of `specs`, each after those it needs and otherwise side
/// by side, and gives them in the order of `specs`. `cx` is what all of them
/// get.
fn build_layers(cx: &LoadCx<'_>, specs: &'static [LayerSpec], progress: &LoadProgress) -> Result<Vec<MadeLayer>, LoadError> {
    progress.layers.store(specs.len() as u32, Ordering::Release);
    progress.layers_done.store(0, Ordering::Release);
    let layers: Vec<LayerSlot> = specs.iter().map(|spec| LayerSlot { spec, made: OnceLock::new() }).collect();
    let board = Board { waiting: (0..specs.len()).collect(), running: 0, failed: None };
    let schedule = Schedule { cx, layers: &layers, progress, board: Mutex::new(board), changed: Condvar::new() };
    std::thread::scope(|scope| schedule.run(scope));

    cx.cancel.check()?;
    let Board { waiting, failed, .. } = schedule.board.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, error)) = failed {
        return Err(error);
    }
    if let Some(&stuck) = waiting.first() {
        return Err(LoadError::Failed(format!("{}: it needs a layer that nothing builds", specs[stuck].name)));
    }
    Ok(layers.into_iter().filter_map(|slot| slot.made.into_inner()).collect())
}

/// The layers of one load being built.
struct Schedule<'a> {
    cx: &'a LoadCx<'a>,
    layers: &'a [LayerSlot],
    progress: &'a LoadProgress,
    board: Mutex<Board>,
    /// A layer ended.
    changed: Condvar,
}

struct Board {
    /// Not begun, in list order.
    waiting: Vec<usize>,
    running: usize,
    /// The first in list order of those that failed.
    failed: Option<(usize, LoadError)>,
}

impl Schedule<'_> {
    /// The caller's own thread: works while there is something to build, and
    /// lends its place to the others while there is not.
    fn run<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) {
        loop {
            let mut board = lock(&self.board);
            if let Some(layer) = self.next(&mut board) {
                drop(board);
                self.work(scope, layer);
            } else if board.running == 0 {
                return;
            } else {
                let _away = self.cx.pool.away();
                drop(self.changed.wait(board));
            }
        }
    }

    /// The first waiting layer whose needs are all built, now running.
    fn next(&self, board: &mut Board) -> Option<usize> {
        if board.failed.is_some() {
            return None;
        }
        let is_built = |need: &&str| self.layers.iter().any(|slot| slot.spec.name == *need && slot.made.get().is_some());
        let at = board.waiting.iter().position(|&layer| self.layers[layer].spec.needs.iter().all(is_built))?;
        board.running += 1;
        Some(board.waiting.remove(at))
    }

    /// Builds `layer`, then whatever is ready after it. Before each, further
    /// layers that are ready go to threads of their own, as far as there are
    /// places.
    fn work<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>, layer: usize) {
        let mut next = Some(layer);
        while let Some(layer) = next {
            self.share(scope);
            let result = self.build(layer);
            let mut board = lock(&self.board);
            board.running -= 1;
            if let Err(error) = result
                && board.failed.as_ref().is_none_or(|(first, _)| layer < *first)
            {
                board.failed = Some((layer, error));
            }
            next = self.next(&mut board);
            drop(board);
            self.changed.notify_all();
        }
    }

    fn share<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) {
        while let Some(place) = self.cx.pool.place() {
            let Some(layer) = self.next(&mut lock(&self.board)) else { return };
            let begun = std::thread::Builder::new().name("load".to_owned()).spawn_scoped(scope, move || {
                let _place = place;
                self.work(scope, layer);
            });
            if begun.is_err() {
                // The system has no thread to give: the layer waits for one of
                // those that run.
                let mut board = lock(&self.board);
                board.running -= 1;
                let at = board.waiting.partition_point(|waiting| *waiting < layer);
                board.waiting.insert(at, layer);
                return;
            }
        }
    }

    fn build(&self, layer: usize) -> Result<(), LoadError> {
        let LayerSlot { spec, made } = &self.layers[layer];
        self.cx.cancel.check()?;
        self.progress.starts(spec.name);
        let since = Instant::now();
        let cx = LoadCx { layers: self.layers, needs: spec.needs, ..*self.cx };
        let part = guarded(|| (spec.build)(&cx)).map_err(|error| match error {
            LoadError::Cancelled => LoadError::Cancelled,
            LoadError::Failed(why) => LoadError::Failed(format!("{}: {why}", spec.name)),
        })?;
        if part.output.as_deref().is_none_or(LayerOutput::preload_meshes) {
            for mesh in &part.scene.meshes {
                self.cx.sink.mesh(&mesh.desc);
            }
        }
        // Empty until now: a layer is taken from the waiting ones once.
        let _ = made.set(MadeLayer { name: spec.name, part, took: since.elapsed() });
        self.progress.layers_done.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

/// All layers as one scene.
struct Merged {
    scene: Scene,
    outputs: LayerOutputs,
    origins: SceneOrigins,
    clusters: ClusterLists,
    sheets: SheetSwitches,
}

/// Puts the layers one after another in the order given and moves every number
/// in them.
fn merge(layers: Vec<MadeLayer>) -> Merged {
    let mut scene = Scene::default();
    let mut outputs = Vec::new();
    let mut origins = SceneOrigins::default();
    let mut by_cluster = BTreeMap::new();
    let mut sheets = SheetSwitches::default();
    for MadeLayer { name, part, .. } in layers {
        let base = SceneBase {
            mesh: scene.meshes.len() as u32,
            material: scene.materials.len() as u32,
            instance: scene.instances.len() as u32,
        };
        let ScenePart { scene: mut own, mut output } = part;
        for part in own.meshes.iter_mut().flat_map(|mesh| &mut mesh.desc.parts) {
            part.material.0 += base.material;
        }
        for row in &mut own.instances {
            row.mesh.0 += base.mesh;
        }
        scene.meshes.append(&mut own.meshes);
        scene.materials.append(&mut own.materials);
        scene.instances.append(&mut own.instances);
        if let Some(output) = &mut output {
            output.rebase(base);
            if let Some(own) = output.sheets() {
                sheets.extend(&own);
            }
        }
        if let Some(output) = output.as_deref().map(as_any) {
            if let Some(structure) = output.downcast_ref::<StructureLayer>() {
                for listed in &structure.clusters {
                    cluster_slots(&mut by_cluster, listed.cluster).extend(listed.parts.iter().chain(&listed.instances));
                }
                origins.instances.extend_from_slice(&structure.origins.instances);
                origins.meshes.extend_from_slice(&structure.origins.meshes);
                origins.materials.extend_from_slice(&structure.origins.materials);
                origins.cluster_counts.extend_from_slice(&structure.origins.cluster_counts);
                origins.parts = Arc::clone(&structure.origins.parts);
            }
            let decals = output.downcast_ref::<DecalLayer<Halo3DecalRules>>().map(DecalLayer::clusters)
                .or_else(|| output.downcast_ref::<DecalLayer<ReachDecalRules>>().map(DecalLayer::clusters))
                .or_else(|| output.downcast_ref::<DecalLayer<H4DecalRules>>().map(DecalLayer::clusters));
            for (cluster, slots) in decals.into_iter().flatten() {
                cluster_slots(&mut by_cluster, *cluster).extend(slots);
            }
        }
        name_origins(&mut origins, &scene, name);
        if let Some(output) = output {
            outputs.push((name, output));
        }
    }
    Merged { scene, outputs: LayerOutputs(outputs), origins, clusters: cluster_lists(by_cluster), sheets }
}

/// Everything of `scene` that `origins` does not know yet is the layer `name`'s.
fn name_origins(origins: &mut SceneOrigins, scene: &Scene, name: &'static str) {
    let known = (origins.instances.len(), origins.meshes.len(), origins.materials.len());
    if known == (scene.instances.len(), scene.meshes.len(), scene.materials.len()) {
        return;
    }
    let layer = origins.layers.len() as u16;
    origins.layers.push(name);
    let rows = scene.instances.iter().skip(known.0);
    origins.instances.extend(rows.map(|row| InstanceOrigin::Layer { layer, pick: row.pick }));
    let meshes = 0..scene.meshes.len().saturating_sub(known.1);
    origins.meshes.extend(meshes.map(|mesh| MeshOrigin { bsp: 0, mesh: u16::try_from(mesh).unwrap_or(u16::MAX), layer: Some(layer) }));
    origins.materials.resize(scene.materials.len().max(origins.materials.len()), None);
}

type ClusterSlots = BTreeMap<(u8, u16), (ClusterReference, Vec<u32>)>;

fn cluster_slots(by_cluster: &mut ClusterSlots, cluster: ClusterReference) -> &mut Vec<u32> {
    &mut by_cluster.entry((cluster.bsp, cluster.cluster)).or_insert_with(|| (cluster, Vec::new())).1
}

/// The final slots of each cluster: its parts, placed instances, and decals.
fn cluster_lists(by_cluster: ClusterSlots) -> ClusterLists {
    let mut lists = ClusterLists::default();
    for (cluster, mut slots) in by_cluster.into_values() {
        slots.sort_unstable();
        slots.dedup();
        lists.starts.push((cluster, lists.slots.len() as u32));
        lists.slots.append(&mut slots);
    }
    lists
}

/// The box the camera starts from: of a level its structure, else everything
/// but the skies; of an object its models, else everything there is.
fn world_bounds(scene: &Scene, origins: &SceneOrigins, kind: WorldKind) -> Aabb {
    let of = |counts: &dyn Fn(usize, &Instance) -> bool| {
        scene
            .instances
            .iter()
            .enumerate()
            .filter(|(slot, row)| counts(*slot, row))
            .filter_map(|(_, row)| Some(scene.meshes.get(row.mesh.0 as usize)?.desc.bounds.transformed(&row.transform)))
            .fold(Aabb::EMPTY, Aabb::union)
    };
    let is_structure = |slot: usize| match origins.instances.get(slot) {
        Some(InstanceOrigin::Cluster { .. } | InstanceOrigin::Instance { .. }) => true,
        Some(InstanceOrigin::Layer { .. }) | None => false,
    };
    let (first, second) = match kind {
        WorldKind::Level => (of(&|slot, _| is_structure(slot)), of(&|_, row| row.layer != Layer::Sky)),
        WorldKind::Object => (of(&|_, row| row.layer == Layer::Objects), of(&|_, _| true)),
    };
    [first, second].into_iter().find(|bounds| !bounds.is_empty()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_shade::interface::TextureKind;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
    use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
    use crate::render::render_instance::{DrawableTags, InstanceLighting, PartChoice, PickId};
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart};
    use crate::render_methods::render_method_submit::{
        DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, PassRef, Sharing, VertexKind, ViewVariant,
    };

    /// Draws nothing.
    struct Nothing;

    impl MaterialPasses for Nothing {
        fn revision(&self) -> u64 {
            0
        }

        fn pass(&self, _entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
            None
        }

        fn facts(&self, _entry: EntryName) -> EntryFacts {
            EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
        }

        fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

        fn images(&self, _visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {}

        fn passes(&self, _visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {}
    }

    /// What a layer remembers: its first mesh, material and instance.
    #[derive(Debug, PartialEq)]
    struct First(u32, u32, u32);

    impl LayerOutput for First {
        fn rebase(&mut self, at: SceneBase) {
            *self = First(self.0 + at.mesh, self.1 + at.material, self.2 + at.instance);
        }
    }

    /// `count` meshes with a material and a row each.
    fn part(count: u32, layer: Layer) -> ScenePart {
        let mut scene = Scene::default();
        for id in 0..count {
            let parts = vec![MeshPart::new(0, 3, MaterialId(id))];
            let bounds = Aabb { min: [0.0; 3], max: [f32::from(count as u16); 3] };
            scene.meshes.push(MeshEntry { desc: MeshDesc::new(position_layout(), vec![0u8; 36], vec![0u32, 1, 2], parts, bounds) });
            scene.materials.push(MaterialEntry { passes: Arc::new(Nothing), origin: None, wants_scope_camera: false });
            scene.instances.push(Instance {
                mesh: MeshId(id),
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: DrawableTags::OBJECT,
                pick: PickId::object(id),
                object: None,
                parts: PartChoice::All,
                layer,
            });
        }
        ScenePart { scene, output: Some(Box::new(First(0, 0, 0))) }
    }

    fn made(name: &'static str, count: u32, layer: Layer) -> MadeLayer {
        MadeLayer { name, part: part(count, layer), took: Duration::ZERO }
    }

    #[test]
    fn numbers_move_behind_the_layers_before() {
        let layers = vec![made("objects", 2, Layer::Objects), made("water", 3, Layer::Water), made("skies", 1, Layer::Sky)];
        let Merged { scene, mut outputs, mut origins, .. } = merge(layers);
        let rows: Vec<u32> = scene.instances.iter().map(|row| row.mesh.0).collect();
        let materials: Vec<u32> = scene.meshes.iter().map(|mesh| mesh.desc.parts[0].material.0).collect();
        assert_eq!((rows, materials), ((0..6).collect(), (0..6).collect()));
        assert_eq!(outputs.take::<First>("skies"), Some(First(5, 5, 5)));
        assert_eq!(outputs.take::<First>("water"), Some(First(2, 2, 2)));
        assert_eq!(outputs.take::<First>("water"), None, "an output is given once");

        // Two rows and a mesh of the frame's own.
        let mut scene = scene;
        let own = part(1, Layer::Post).scene;
        scene.meshes.extend(own.meshes);
        scene.instances.extend(own.instances);
        name_origins(&mut origins, &scene, "frame");
        assert_eq!(origins.layers, ["objects", "water", "skies", "frame"]);
        assert_eq!(origins.instances[3], InstanceOrigin::Layer { layer: 1, pick: PickId::object(1) });
        assert_eq!(origins.meshes[4], MeshOrigin { bsp: 0, mesh: 2, layer: Some(1) });
        assert_eq!((origins.instances.len(), origins.meshes.len(), origins.materials.len()), (7, 7, 6));
    }

    #[test]
    fn the_box_is_of_what_the_camera_looks_at() {
        let sized = |bounds: Aabb| bounds.max[0];
        let Merged { scene, origins, .. } = merge(vec![made("skies", 9, Layer::Sky), made("objects", 2, Layer::Objects), made("lights", 5, Layer::Lights)]);
        assert_eq!(sized(world_bounds(&scene, &origins, WorldKind::Object)), 2.0);
        assert_eq!(sized(world_bounds(&scene, &origins, WorldKind::Level)), 5.0, "a level without structure, and not its sky");
        assert_eq!(world_bounds(&Scene::default(), &SceneOrigins::default(), WorldKind::Level), Aabb::default());
    }

    /// Late layers are listed first, so list order and time differ.
    static LAYERS: &[LayerSpec] = &[
        LayerSpec { name: "last", needs: &["middle", "first"], build: |cx| after(cx, "middle", 1) },
        LayerSpec { name: "middle", needs: &["first"], build: |cx| after(cx, "first", 2) },
        LayerSpec { name: "alone", needs: &[], build: |cx| after(cx, "first", 0) },
        LayerSpec { name: "first", needs: &[], build: |_| Ok(part(3, Layer::Objects)) },
    ];

    /// As many rows as the layer `needed` gave, and `more`.
    fn after(cx: &LoadCx<'_>, needed: &str, more: u32) -> Result<ScenePart, LoadError> {
        let found = u32::from(cx.output::<First>(needed).is_some());
        Ok(part(found * 10 + more, Layer::Objects))
    }

    static FAILING: &[LayerSpec] = &[
        LayerSpec { name: "good", needs: &[], build: |_| Ok(part(1, Layer::Objects)) },
        LayerSpec { name: "bad", needs: &["good"], build: |_| panic!("no water") },
        LayerSpec { name: "never", needs: &["bad"], build: |_| Ok(part(1, Layer::Objects)) },
    ];

    static STUCK: &[LayerSpec] = &[LayerSpec { name: "decals", needs: &["structure"], build: |_| Ok(part(1, Layer::Decals)) }];

    /// `specs` over an empty world and a kit without tags.
    fn build(specs: &'static [LayerSpec], threads: usize, cancel: &Cancel) -> (Result<Vec<MadeLayer>, LoadError>, Count) {
        let kit = TagKit::of_source(&TagSource::SingleFile { path: PathBuf::new() }, Path::new(""));
        let tags = kit.tags();
        let pool = LoadPool::with_threads(threads);
        let (carried, effects) = (CarriedThings::default(), EffectWorld::default());
        let states = ObjectStates::new(Arc::default(), &ObjectClips::new(&tags));
        let progress = LoadProgress::default();
        let cx = LoadCx {
            game: None,
            kind: WorldKind::Object,
            tags: &tags,
            options: &LoadOptions::default(),
            level: None,
            object: None,
            decorators: &Layout::default(),
            states: &states,
            carried: &carried,
            effects: &effects,
            pool: &pool,
            cancel,
            sink: &RequestSink::none(),
            materials: None,
            layers: &[],
            needs: &[],
        };
        (build_layers(&cx, specs, &progress), progress.layers())
    }

    #[test]
    fn layers_come_in_list_order_whatever_the_number_of_threads() {
        for threads in [1, 2, 8] {
            let (layers, count) = build(LAYERS, threads, &Cancel::default());
            let layers: Vec<(&str, usize)> = layers.expect("they build").iter().map(|made| (made.name, made.part.scene.instances.len())).collect();
            // "alone" does not say that it needs "first" and never sees it.
            assert_eq!(layers, [("last", 11), ("middle", 12), ("alone", 0), ("first", 3)], "{threads} threads");
            assert_eq!(count, Count { done: 4, total: 4 });
        }
    }

    #[test]
    fn a_failing_layer_ends_the_load_with_its_name() {
        for threads in [1, 8] {
            let (failed, count) = build(FAILING, threads, &Cancel::default());
            assert_eq!(failed.err(), Some(LoadError::Failed("bad: no water".to_owned())));
            assert_eq!(count, Count { done: 1, total: 3 });
            assert!(matches!(build(STUCK, threads, &Cancel::default()).0, Err(LoadError::Failed(_))));
        }
    }

    #[test]
    fn a_cancelled_load_builds_nothing() {
        let cancel = Cancel::default();
        cancel.set();
        let (stopped, count) = build(LAYERS, 2, &cancel);
        assert_eq!(stopped.err(), Some(LoadError::Cancelled));
        assert_eq!(count.done, 0);
    }
}
