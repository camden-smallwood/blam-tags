//! One thing that is drawn: a level, or one object with its helpers
//! ([`RenderWorld`]).
//!
//! Three kinds of data stand apart by how often they change. What a load made
//! ([`LevelAssets`]) no frame touches. The instance table and the objects'
//! rows are changed by the clock and by edits, a row at a time. What one view
//! needs is in no part of the world: it is in `ViewState`, which lasts, and in
//! `ViewFrame`, which is one frame's.
//!
//! The parts are behind `Arc`s, so what goes to the paint callback holds the
//! state it was made from while the next step already changes a copy.

use std::any::Any;
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::{ShaderLibrary, ShaderSession};
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::effects::effects::started::StartedEffects;
use blam_sim::effects::particles::collision_heap::ParticleHeap;
use blam_sim::game::game_rules::GameRules;
use blam_sim::game::world_clock::{Step, WorldClock};
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::{ObjectMoment, ObjectState, ObjectStateEdit, ObjectStates};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::structures::effect_decals_reach::EffectDecals;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::visibility_collection::{CameraClusterState, VisibilityRegion};
use blam_tags::game::GameId;
use blam_tags::math::real_math::{Aabb, BoundingSphere, distance_squared};

use crate::cache::texture_table::TextureTable;
use crate::main::load_pool::{RequestSink, panic_detail};
use crate::main::preview_load::SceneBase;
use crate::objects::cloth::SheetSwitches;
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_game_frame::{FrameContext, GameFrame, StepContext, ViewContext};
use crate::render::render_instance::{Instance, InstanceLighting, InstanceTable, PartChoice};
use crate::render::render_layer_filter::LevelLayers;
use crate::render::render_mesh::{MeshEntry, MeshId};
use crate::render::render_rules::RenderRules;
use crate::render::render_scene_patch::{EditReport, RowEdit, WorldEdit};
use crate::render::render_stages::FrameDesc;
use crate::render::render_structure::SceneOrigins;
use crate::render::render_studio::{StudioExposure, studio_light_direction};
use crate::render::render_visibility::{LevelVisibility, VisibleLevel, VisibleSet};
use crate::render::views::render_view_frame::{
    ExposureMoment, FramePacket, KeptWarmFrame, ViewFrame, ViewInput, ViewProblem, ViewState, WarmFrame,
};
use crate::render_methods::material_build::{MaterialBuild, PassStore};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId, MaterialTexture};

/// Per-thread measurement for the editor harness. Each slot records elapsed
/// nanoseconds, caller-thread allocation calls and invocations, summed across
/// all ticks and views in the measured application frame.
#[cfg(feature = "test-support")]
pub mod frame_profile {
    use std::cell::Cell;
    use std::time::Instant;

    // Slot 6 is a subset of stage construction: imposter run cache misses.
    type Samples = [[u64; 3]; 7];
    thread_local! {
        static COUNT: Cell<Option<fn() -> usize>> = const { Cell::new(None) };
        static SAMPLES: Cell<Samples> = const { Cell::new([[0; 3]; 7]) };
    }

    pub fn begin(count: fn() -> usize) {
        SAMPLES.set([[0; 3]; 7]);
        COUNT.set(Some(count));
    }

    pub fn end() -> Samples {
        COUNT.set(None);
        SAMPLES.take()
    }

    pub(crate) fn timer() -> impl FnMut(usize) {
        let mut sample = COUNT.get().map(|count| (count, count(), Instant::now()));
        move |slot| {
            if let Some((count, before, start)) = &mut sample {
                let mut samples = SAMPLES.get();
                let after = count();
                let [ns, allocations, calls] = &mut samples[slot];
                *ns += start.elapsed().as_nanos() as u64;
                *allocations += after.saturating_sub(*before) as u64;
                *calls += 1;
                SAMPLES.set(samples);
                *before = after;
                *start = Instant::now();
            }
        }
    }
}

/// Unique in the process and never reused: what caches, gates and feedback are
/// keyed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorldId(u64);

impl WorldId {
    pub fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// For keys of other crates (the lineage of a sound plan).
    pub fn get(self) -> u64 {
        self.0
    }
}

/// What a load made. No frame and no view changes it. An edit that brings a
/// mesh or puts a material in another's place makes a new one, and
/// [`RenderWorld::assets`] points to that; a clone copies `Arc`s and the
/// material list only.
#[derive(Clone)]
pub struct LevelAssets {
    /// `None`: a tag of no known game, or a mesh without a tag; the plain look
    /// only.
    pub game: Option<GameId>,
    pub kind: WorldKind,
    /// Mesh `i` is `MeshId(i)`, material `i` is `MaterialId(i)`. New ones go to
    /// the end; a number is never given to another thing. Behind an `Arc` so
    /// that an edit of materials alone copies no mesh.
    pub meshes: Arc<Vec<MeshEntry>>,
    pub materials: Vec<MaterialEntry>,
    pub bounds: Aabb,
    /// Structure instances and decals by cluster, as loaded;
    /// [`InstanceTable::set_clusters`] has the later word.
    pub clusters: Arc<ClusterLists>,
    /// Portals, leaves, doors: `None` for an object preview (nothing is culled
    /// by cluster).
    pub visibility: Option<Arc<LevelVisibility>>,
    /// Baked structure and sky lighting indexed by final instance slot.
    pub piece_lights: Arc<crate::render_methods::engine_rows::PieceLights>,
    /// The BSPs' cubemaps, which objects bind by their row
    /// (`LevelObject::cubemap`). Level geometry has its BSP's in its materials.
    pub cubes: Arc<crate::cubemaps::cubemap::LevelCubes>,
    /// Scenario inputs for level material functions.
    pub interpolators: Arc<[(blam_sim::objects::object_functions::names::FunctionName, f32)]>,
    /// Instance, mesh and material origins, cluster counts. Only for picking,
    /// coloring and edits.
    pub origins: Arc<SceneOrigins>,
    /// Which instances are the sheets objects wear: every view and the shadow
    /// pass leave out those the editor hides.
    pub sheets: SheetSwitches,
    /// With what an edit and a refresh build materials. `None`: nothing here
    /// can be edited (a mesh without a tag).
    pub stores: Option<MaterialStores>,
}

/// What a [`MaterialBuild`] needs beside the tags. Kept with the world, so that
/// edits and refreshes find the textures and passes the load made. All fields
/// are handles to shared tables. After a lost device the old `sink` swallows
/// everything; the next frame asks itself.
#[derive(Clone)]
pub struct MaterialStores {
    pub shaders: ShaderLibrary,
    pub passes: PassStore,
    pub textures: TextureTable,
    /// `LevelThrottles::anisotropy_level()`, 1.0 without a level.
    pub anisotropy_level: f32,
    pub sink: RequestSink,
}

impl MaterialStores {
    /// One per load, edit or refresh.
    pub fn session(&self, tags: &Tags) -> ShaderSession {
        self.shaders.session(TagShaderFiles::new(tags))
    }

    pub fn build<'a>(&'a self, game: GameId, tags: &'a Tags, session: &'a ShaderSession) -> MaterialBuild<'a> {
        MaterialBuild {
            game,
            tags,
            shaders: session,
            passes: &self.passes,
            textures: &self.textures,
            sink: &self.sink,
            pool: None,
            anisotropy_level: self.anisotropy_level,
        }
    }
}

/// Slots by cluster, sorted by `(bsp, cluster)`; each list in slot order.
#[derive(Debug, Default)]
pub struct ClusterLists {
    /// Where each cluster's list begins in `slots`; it ends where the next
    /// one's begins.
    pub starts: Vec<(ClusterReference, u32)>,
    pub slots: Vec<u32>,
}

impl ClusterLists {
    pub fn of(&self, cluster: ClusterReference) -> &[u32] {
        let key = |cluster: ClusterReference| (cluster.bsp, cluster.cluster);
        let Ok(at) = self.starts.binary_search_by_key(&key(cluster), |(start, _)| key(*start)) else { return &[] };
        let start = self.starts[at].1 as usize;
        let end = self.starts.get(at + 1).map_or(self.slots.len(), |(_, next)| *next as usize);
        self.slots.get(start..end).unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldKind {
    Level,
    Object,
}

/// The longest step the trackers of one view take at once, seconds. A view that
/// was hidden while another pane drove the world goes on; it does not make up
/// for the time.
const LONGEST_VIEW_STEP: f64 = 0.25;

/// One thing that is drawn: a level, or one object with its helpers.
pub struct RenderWorld {
    pub id: WorldId,
    pub assets: Arc<LevelAssets>,
    pub instances: Arc<InstanceTable>,
    /// One row per object, the same rows for a level and an object preview.
    pub objects: Arc<ObjectStates>,
    pub sim: SimWorld,
    pub game: Box<dyn GameFrame>,
    /// Counts steps that changed something and edits; [`Self::revision`] adds
    /// what the objects count.
    revision: u64,
    /// Edits so far.
    edits: u64,
    /// The moment of the last step that advanced time, and its length.
    clock: f64,
    last_step: f32,
    /// All steps added up: what time passed for a view between two of its
    /// frames, however many steps that were.
    stepped: f64,
    /// The picture changes as time goes on though no object moves.
    animates: bool,
    /// What Halo CE's and Halo 2's effects go by. Several ticks of one app
    /// frame need only one portal walk per eye.
    walk_eyes: WalkEyes,
    /// The same from Halo 3 on, where an eye's cluster alone decides.
    activation: ActivationEyes,
    /// A view shows every cluster ([`ViewInput::all_clusters`]): no object
    /// sleeps for being out of the camera's PVS.
    pub every_cluster: bool,
    /// The text of a panic while the world stepped or was edited. It is not
    /// touched again: nobody knows what state it is in.
    broken: Option<String>,
}

/// The views that a level of Halo CE or Halo 2 was last walked from for its
/// effects.
#[derive(Default)]
struct WalkEyes {
    views: Vec<View>,
    /// The cluster each was last in.
    kept: Vec<CameraClusterState>,
    every_cluster: bool,
}

impl WalkEyes {
    /// Hands the effects what `views` reach now, if that is something else than
    /// the last time. No view at all changes nothing; before the first one, and
    /// with `every_cluster`, the whole level is active and drawn. `frame` knows
    /// whose skies they see.
    fn follow(&mut self, assets: &LevelAssets, frame: &dyn GameFrame, views: &[View], every_cluster: bool, effects: &mut EffectWorld) {
        let game = match assets.game {
            Some(game @ (GameId::HaloCe | GameId::Halo2)) if assets.kind == WorldKind::Level => game,
            _ => return,
        };
        let same = self.views == views && self.every_cluster == every_cluster;
        if !self.views.is_empty() && (views.is_empty() || same) {
            return;
        }
        // The panes come in another order when the focus changes: an eye goes
        // on from the nearest one there was.
        let kept_of = |view: &View| {
            let apart = |eye: &View| distance_squared(eye.position, view.position);
            let near = self.views.iter().zip(&self.kept).min_by(|(a, _), (b, _)| apart(a).total_cmp(&apart(b)));
            near.map(|(_, kept)| *kept).unwrap_or_default()
        };
        let mut kept: Vec<CameraClusterState> = views.iter().map(kept_of).collect();
        // As the picture's walk, an eye outside the map goes on from its last
        // cluster (Halo CE Sapien 0x66E3F0).
        let walked = assets.visibility.as_deref().map(|visibility| {
            let start = |(view, kept): (&View, &mut CameraClusterState)| visibility.activation_start(view.position, kept);
            (visibility, views.iter().zip(&mut kept).map(start).collect::<Vec<_>>())
        });
        let walked = walked.filter(|_| !every_cluster && !views.is_empty()).map(|(visibility, starts)| {
            let region = |(view, start): (&View, Option<ClusterReference>)| start.map(|start| visibility.region_from(view, start));
            let regions = views.iter().zip(starts.iter().copied()).map(|from| region(from).unwrap_or_default());
            (visibility, regions.collect::<Vec<VisibilityRegion>>(), starts)
        });
        if game == GameId::Halo2 {
            // Sapien 0x5E64E0 unites the stored PVS rows of the observers,
            // whose clusters stay the last ones they were in (0x5A7FE0).
            let rows = walked.as_ref().and_then(|(visibility, _, starts)| {
                starts.iter().flatten().map(|start| visibility.activation_row(*start)).collect::<Option<Vec<_>>>()
            });
            effects.started.set_awake_clusters(rows.map(|rows| rows.concat()).as_deref());
            effects.particles.set_walks(walked.map(|(_, regions, _)| regions));
            let cluster_of = |position| assets.visibility.as_deref().and_then(|visibility| visibility.cluster_of(position));
            let eyes: Vec<_> = views.iter().map(|view| (view.position, cluster_of(view.position))).collect();
            effects.started.set_owned_skies(frame.owned_skies(&eyes));
        } else if let Some((visibility, regions, _)) = walked {
            // Sapien 0x4B3EA0 gates new particles by the active cluster, and
            // 0x673AF0 the drawing by the drawn one. No cluster is active
            // around an eye outside the map (0x4CBB10).
            let mut active = Vec::new();
            views.iter().for_each(|view| visibility.extend_active_clusters(view, &mut active));
            active.sort_unstable_by_key(|cluster| (cluster.bsp, cluster.cluster));
            active.dedup();
            let drawn: Vec<ClusterReference> = regions.iter().flat_map(|region| &region.clusters).map(|reached| reached.cluster).collect();
            effects.started.set_awake_clusters(Some(&active));
            effects.classic.set_active_clusters(Some(&active));
            effects.classic.set_drawn_clusters(Some(&drawn));
        } else {
            effects.started.set_awake_clusters(None);
            effects.classic.set_active_clusters(None);
            effects.classic.set_drawn_clusters(None);
        }
        (self.kept, self.every_cluster) = (kept, every_cluster);
        self.views.clear();
        self.views.extend_from_slice(views);
    }
}

/// The eyes that the last mask of active clusters was made for.
#[derive(Default)]
struct ActivationEyes {
    eyes: Vec<ActivationEye>,
    /// Those of the step before; the two change places.
    before: Vec<ActivationEye>,
    every_cluster: bool,
}

#[derive(Clone, Copy)]
struct ActivationEye {
    position: [f32; 3],
    kept: CameraClusterState,
    start: Option<ClusterReference>,
}

fn starts(eyes: &[ActivationEye]) -> impl Iterator<Item = Option<ClusterReference>> + '_ {
    eyes.iter().map(|eye| eye.start)
}

impl ActivationEyes {
    /// Finds the cluster of each of `views`, looked up when the eye has moved.
    /// No view at all changes nothing.
    fn look(&mut self, visibility: &LevelVisibility, views: &[View]) {
        if views.is_empty() {
            return;
        }
        std::mem::swap(&mut self.eyes, &mut self.before);
        self.eyes.clear();
        for view in views {
            // The panes come in another order when the focus changes: an eye
            // goes on from the nearest one there was.
            let apart = |eye: &ActivationEye| distance_squared(eye.position, view.position);
            let near = self.before.iter().min_by(|a, b| apart(a).total_cmp(&apart(b))).copied();
            self.eyes.push(near.filter(|eye| eye.position == view.position).unwrap_or_else(|| {
                let mut kept = near.map(|eye| eye.kept).unwrap_or_default();
                let start = visibility.activation_start(view.position, &mut kept);
                ActivationEye { position: view.position, kept, start }
            }));
        }
    }

    /// The roots of the objects that hang cheap emitters on themselves and that
    /// any of `views` collects, after [`Self::look`]. A view whose eye has never
    /// been in a cluster collects nothing.
    fn seen_carriers(&self, visibility: &LevelVisibility, views: &[View], objects: &ObjectStates, effects: &EffectWorld) -> Vec<ObjectIndex> {
        let roots = effects.cheap.carriers(objects);
        let mut seen = Vec::new();
        if !roots.is_empty() {
            for (view, start) in views.iter().zip(starts(&self.eyes)) {
                if let Some(start) = start {
                    visibility.extend_seen_objects(view, start, objects, &roots, &mut seen);
                }
            }
        }
        seen
    }

    /// Makes the clusters active that any of `views` has in its PVS
    /// ([`Self::look`]). The mask is made when an eye has come into another
    /// cluster. No view at all changes nothing. With `every_cluster`, or an eye
    /// that has never been in one, all are active.
    fn follow(&mut self, visibility: &LevelVisibility, views: &[View], every_cluster: bool, started: &mut StartedEffects) {
        if views.is_empty() {
            return;
        }
        self.look(visibility, views);
        let same = std::mem::replace(&mut self.every_cluster, every_cluster) == every_cluster;
        if same && starts(&self.eyes).eq(starts(&self.before)) {
            return;
        }
        let row = |start: Option<ClusterReference>| visibility.activation_row(start.filter(|_| !every_cluster)?);
        let rows: Option<Vec<_>> = starts(&self.eyes).map(row).collect();
        started.set_active_clusters(rows.map(|rows| rows.concat()).as_deref());
    }
}

impl RenderWorld {
    /// `objects`, `effects` and `game` were built by the same load: `effects`
    /// is what the layers saw and becomes `sim.effects`, never a second one;
    /// `sim.heap` and `sim.dynamic` start empty.
    pub fn new(assets: LevelAssets, mut instances: InstanceTable, objects: ObjectStates, effects: EffectWorld, game: Box<dyn GameFrame>) -> Self {
        instances.measure(&assets.meshes);
        Self {
            id: WorldId::next(),
            animates: animates(assets.kind, &assets.materials),
            assets: Arc::new(assets),
            instances: Arc::new(instances),
            objects: Arc::new(objects),
            sim: SimWorld { effects, ..SimWorld::default() },
            game,
            revision: 1,
            edits: 0,
            clock: 0.0,
            last_step: 0.0,
            stepped: 0.0,
            walk_eyes: WalkEyes::default(),
            activation: ActivationEyes::default(),
            every_cluster: false,
            broken: None,
        }
    }

    fn parts(&self) -> WorldRef<'_> {
        WorldRef { assets: &self.assets, instances: &self.instances, objects: &self.objects }
    }

    /// Advance everything that lives in the world by `moment`. Call once per
    /// app frame per world, before any of its views is built, whatever the
    /// number of panes (more often only when the app cuts a long frame into
    /// pieces, each with its own `dt`); `views` are the views that will be drawn
    /// this app frame (the first is the focused pane) for what the game starts
    /// or culls by camera. After several calls in one app frame the `events()`
    /// of `EffectWorld` are those of the last. `moment.dt == 0` steps nothing,
    /// but notes what the views see of the particles for the next step, and what
    /// Halo CE draws of its effects still follows the views.
    /// Never touches the GPU.
    pub fn step(&mut self, moment: &WorldMoment, views: &[View]) {
        self.step_seen(moment, views, views);
    }

    /// [`Self::step`] of a world that no view gates: what the effects ask of the
    /// eyes counts as seen, and `within` only says which clusters are active,
    /// by the stored PVS alone. What a watched world is held against.
    #[cfg(test)]
    pub(crate) fn step_unwatched(&mut self, moment: &WorldMoment, within: &[View]) {
        self.step_seen(moment, &[], within);
    }

    /// `eyes`: what the objects and effects are seen by; `views`: what the
    /// clusters are active for. The two differ in [`Self::step_unwatched`] alone.
    fn step_seen(&mut self, moment: &WorldMoment, eyes: &[View], views: &[View]) {
        if self.broken.is_some() {
            return;
        }
        let Self { assets, instances, objects, sim, game, walk_eyes, activation, every_cluster, .. } = self;
        let made = sim.dynamic.revision;
        let stepped = catch_unwind(AssertUnwindSafe(|| {
            walk_eyes.follow(assets, &**game, views, *every_cluster, &mut sim.effects);
            #[cfg(test)]
            if eyes.is_empty() && !views.is_empty() {
                sim.effects.particles.set_walks(None);
                sim.effects.classic.set_drawn_clusters(None);
            }
            if moment.dt == 0.0 {
                sim.effects.particles.look_again(eyes);
                return;
            }
            let now = ObjectMoment { time: moment.time, dt: moment.dt, step: moment.step, eyes };
            #[cfg(feature = "test-support")]
            let mut mark = frame_profile::timer();
            let objects = Arc::make_mut(objects);
            objects.step(&now);
            if assets.kind == WorldKind::Level
                && let Some(visibility) = assets.visibility.as_deref()
            {
                objects.reconnect(&|point| visibility.cluster_of(point));
            }
            #[cfg(feature = "test-support")]
            mark(0);
            if assets.kind == WorldKind::Level
                && let Some(visibility) = assets.visibility.as_deref().filter(|visibility| visibility.activates_objects())
            {
                activation.follow(visibility, views, *every_cluster, &mut sim.effects.started);
            }
            if assets.kind == WorldKind::Level
                && let Some(visibility) = assets.visibility.as_deref().filter(|visibility| visibility.submits_by_object())
            {
                if !visibility.activates_objects() {
                    activation.look(visibility, views);
                }
                let seen = (!*every_cluster).then(|| activation.seen_carriers(visibility, views, objects, &sim.effects));
                sim.effects.cheap.set_seen(seen);
            }
            sim.effects.step(objects, &mut sim.heap, &now);
            #[cfg(feature = "test-support")]
            mark(1);
            game.step(&StepContext { world: WorldRef { assets, instances, objects }, moment, views }, sim);
            #[cfg(feature = "test-support")]
            mark(2);
        }));
        match stepped {
            Ok(()) if moment.dt == 0.0 => {}
            Ok(()) => {
                self.clock = moment.time;
                self.last_step = moment.dt;
                self.stepped += f64::from(moment.dt);
                if self.animates || self.objects.moves() || self.sim.effects.moves() || self.sim.dynamic.revision != made {
                    self.revision += 1;
                }
            }
            Err(panic) => self.broken = Some(panic_text(&*panic)),
        }
    }

    /// One view's frame. Reads the world only. Order inside: feedback of
    /// earlier frames, exposure (one value for the whole frame), visibility
    /// walk with level of detail and fades, view values, stages.
    ///
    /// A panic in it is reported as [`ViewProblem::Fatal`] in the view's
    /// feedback and leaves the other views alone; this one gets its last frame
    /// again, or one without stages.
    pub fn view_frame(&self, state: &mut ViewState, input: &ViewInput, caps: &GraphCaps) -> Arc<ViewFrame> {
        if state.world != self.id {
            state.restart(self);
        }
        state.overlay = Arc::clone(&input.overlay);
        state.labels.clone_from(&input.labels);
        if state.broken.is_none() {
            state.broken.clone_from(&self.broken);
        }
        if state.broken.is_none() {
            match catch_unwind(AssertUnwindSafe(|| self.make_frame(state, input, caps))) {
                Ok(frame) => {
                    let frame = Arc::new(frame);
                    state.last = Some(Arc::clone(&frame));
                    return frame;
                }
                Err(panic) => state.broken = Some(panic_text(&*panic)),
            }
        }
        report_broken(state);
        let frame = state.last.take().unwrap_or_else(|| Arc::new(self.frame_without_stages(state, input)));
        state.last = Some(Arc::clone(&frame));
        frame
    }

    fn make_frame(&self, state: &mut ViewState, input: &ViewInput, caps: &GraphCaps) -> ViewFrame {
        let (shown, measured, completed) = state.feedback.write(|report| (report.gate.shown, std::mem::take(&mut report.measured), report.completed));
        let last = state.last.clone();
        let completed = completed.filter(|(world, view)| *world == self.id && view.app_frame != input.app_frame).map(|(_, view)| view);
        let advanced = shown && completed.is_some() && state.previous.map(|view| view.app_frame) != completed.map(|view| view.app_frame);
        if advanced {
            state.previous = completed;
        }
        let studio = match (&input.studio, self.assets.kind) {
            (Some(studio), _) => Some(studio.exposure),
            (None, WorldKind::Object) => Some(StudioExposure::Default),
            (None, WorldKind::Level) => None,
        };
        let effects = last.as_deref().map(|last| &last.game);
        // A paused pane can submit the same picture again to drain GPU
        // readbacks. Its initial exposure has already converged; feeding the
        // quantized meter back into that picture would keep it moving forever.
        let revision = self.revision();
        let changed = last.as_ref().is_none_or(|frame| {
            frame.clock != self.clock || frame.revision != revision || frame.view != input.view
                || frame.layers != input.layers || frame.only != input.only
        });
        let exposure = state.exposure.step(ExposureMoment {
            now: Instant::now(), shown, advanced: advanced && changed, measured, studio, last: effects,
        });
        let dt = match &last {
            Some(_) => (self.stepped - state.stepped).clamp(0.0, LONGEST_VIEW_STEP) as f32,
            None => self.last_step,
        };
        state.stepped = self.stepped;

        let world = self.parts();
        // Consume each completed picture once. A readback redraw of a paused
        // picture must not animate its grain, even when another pane is busy.
        if advanced && changed {
            state.grain_frame = state.grain_frame.wrapping_add(1);
        }
        let cx = ViewContext { world, sim: &self.sim, input, time: self.clock, dt, visible: None, exposure, grain_frame: state.grain_frame };
        #[cfg(feature = "test-support")]
        let mut mark = frame_profile::timer();
        let mut visible = self.game.visible(&cx, &mut state.cluster, &mut state.game);
        visible.set.occluder_filter = input.into();
        #[cfg(feature = "test-support")]
        mark(3);
        let game = self.game.view(&ViewContext { visible: Some(&visible), ..cx }, &visible, &mut state.game, exposure);
        #[cfg(feature = "test-support")]
        mark(4);
        let time = self.shader_time();
        let mut stages = self.game.frame(&FrameContext { world, sim: &self.sim, input, visible: &visible, game: &game, exposure, time, caps });
        if input.studio.as_ref().is_some_and(|studio| studio.switches.back_faces) {
            stages.show_back_faces();
        }
        if input.studio.as_ref().is_some_and(|studio| !studio.switches.prt) {
            stages.leave_out_transfer();
        }
        #[cfg(feature = "test-support")]
        mark(5);
        ViewFrame {
            world: self.id,
            revision,
            app_frame: input.app_frame,
            view: input.view,
            clock: self.clock,
            time,
            dt,
            previous: state.previous,
            exposure,
            visible: Arc::new(visible),
            layers: input.layers,
            game,
            studio_light: input.studio.as_deref().and_then(|studio| studio_light_direction(studio, &input.view)),
            camouflaged: input.camouflaged(),
            only: input.only.clone(),
            hidden: Arc::clone(&input.hidden),
            left_out: Arc::clone(&input.left_out),
            stages,
        }
    }

    fn shader_time(&self) -> f32 {
        GameRules::of(self.assets.game).materials.time.of(self.clock) as f32
    }

    /// What a view of a broken world gets that never had a frame.
    fn frame_without_stages(&self, state: &ViewState, input: &ViewInput) -> ViewFrame {
        ViewFrame {
            world: self.id,
            revision: self.revision(),
            app_frame: input.app_frame,
            view: input.view,
            clock: self.clock,
            time: self.shader_time(),
            dt: 0.0,
            previous: None,
            exposure: state.exposure.value(),
            visible: Arc::new(VisibleLevel {
                set: VisibleSet::default(),
                clusters: Vec::new(),
                start: None,
                outside: false,
                overflowed: false,
                walk: None,
            }),
            layers: input.layers,
            game: state.game.empty_view(),
            studio_light: None,
            camouflaged: false,
            only: input.only.clone(),
            hidden: Arc::clone(&input.hidden),
            left_out: Arc::clone(&input.left_out),
            stages: FrameDesc::default(),
        }
    }

    /// The frame with every cluster, heading and layer, used until the view is
    /// first shown. `None` once shown. The same one is given again until an
    /// edit or another coloring makes it wrong: it only asks for pipelines,
    /// meshes and images, so neither the camera nor the time in it matters.
    pub fn warm_frame(&self, state: &mut ViewState, input: &ViewInput, caps: &GraphCaps) -> Option<Arc<WarmFrame>> {
        if state.feedback.read(|report| report.gate.shown) {
            state.warm = None;
            return None;
        }
        if self.broken.is_some() || state.broken.is_some() || state.world != self.id {
            return None;
        }
        if let Some(kept) = &state.warm
            && kept.edits == self.edits
            && kept.color == input.color
            // No pipeline or image depends on the size.
            && kept.caps == (GraphCaps { size: kept.caps.size, ..caps.clone() })
        {
            return Some(Arc::clone(&kept.frame));
        }
        match catch_unwind(AssertUnwindSafe(|| self.make_warm_frame(state, input, caps))) {
            Ok(frame) => {
                let frame = Arc::new(frame);
                state.warm = Some(KeptWarmFrame { edits: self.edits, color: input.color, caps: caps.clone(), frame: Arc::clone(&frame) });
                Some(frame)
            }
            Err(panic) => {
                state.broken = Some(panic_text(&*panic));
                report_broken(state);
                None
            }
        }
    }

    fn make_warm_frame(&self, state: &ViewState, input: &ViewInput, caps: &GraphCaps) -> WarmFrame {
        // Whatever the view hides: a layer turned on later draws at once.
        let input = ViewInput {
            view: input.view,
            layers: LevelLayers::ALL_ON,
            color: input.color,
            all_clusters: true,
            app_frame: input.app_frame,
            overlay: Arc::clone(&input.overlay),
            labels: None,
            hidden: Arc::default(),
            left_out: Arc::default(),
            only: None,
            studio: input.studio.clone(),
        };
        let input = &input;
        let world = self.parts();
        let exposure = state.exposure.value();
        let time = self.shader_time();
        let visible = everything(world, state.cluster.last);
        // Trackers of its own: the pane's must not follow this frame's camera.
        let mut trackers = self.game.new_view_state();
        let cx = ViewContext { world, sim: &self.sim, input, time: self.clock, dt: 0.0, visible: Some(&visible), exposure, grain_frame: state.grain_frame };
        let game = self.game.view(&cx, &visible, &mut trackers, exposure);

        let mut images = Vec::new();
        let mut known = HashSet::new();
        let mut visit = |texture: MaterialTexture, kind: TextureKind| {
            if texture.frame_target().is_none() && known.insert((texture.key.clone(), kind)) {
                images.push((texture, kind));
            }
        };
        let mut stages = self.game.warm(&FrameContext { world, sim: &self.sim, input, visible: &visible, game: &game, exposure, time, caps }, &mut visit);
        if input.studio.as_ref().is_some_and(|studio| studio.switches.back_faces) {
            stages.show_back_faces();
        }
        if input.studio.as_ref().is_some_and(|studio| !studio.switches.prt) {
            stages.leave_out_transfer();
        }
        // A draw binds one image of an animated slot, and the pictures that
        // come later would be missing for a moment.
        if crate::render_methods::material_build::warm_all_images() {
            for material in &self.assets.materials {
                material.passes.images(&mut |texture, kind| visit(texture.clone(), kind));
            }
        }
        WarmFrame {
            frame: ViewFrame {
                world: self.id,
                revision: self.revision(),
                app_frame: input.app_frame,
                view: input.view,
                clock: self.clock,
                time,
                dt: 0.0,
                previous: None,
                exposure,
                visible: Arc::new(visible),
                layers: input.layers,
                game,
                studio_light: input.studio.as_deref().and_then(|studio| studio_light_direction(studio, &input.view)),
                camouflaged: input.camouflaged(),
                only: None,
                hidden: Arc::default(),
                left_out: Arc::default(),
                stages,
            },
            images,
        }
    }

    /// What `ViewportResources::prepare` takes. Holds `Arc`s of the world's
    /// parts: drop it once painted, or the next edit or step copies the table
    /// it still holds.
    pub fn packet(&self, frame: Arc<ViewFrame>, warm: Option<Arc<WarmFrame>>, state: &ViewState) -> FramePacket {
        let mut dynamic = self.sim.dynamic.clone();
        if let Some((mesh, vertices)) = frame.game.halo3().and_then(|view| view.patchy.quad.as_ref()) {
            dynamic.set_for_view(*mesh, Arc::clone(vertices));
        }
        FramePacket {
            view: state.id,
            owner: state.owner,
            frame,
            warm,
            assets: Arc::clone(&self.assets),
            instances: Arc::clone(&self.instances),
            objects: Arc::clone(&self.objects),
            dynamic: Arc::new(dynamic),
            overlay: Arc::clone(&state.overlay),
            labels: state.labels.clone(),
            feedback: Arc::clone(&state.feedback),
        }
    }

    /// Apply one edit, never a whole rebuild. If the table or the lists have
    /// grown since the edit was prepared, its new numbers are moved first. New
    /// meshes and replaced materials make a new `Arc<LevelAssets>`. `placed`,
    /// `decorators` and `placements` of the edit move into the report. `Err`
    /// leaves the world as it was; the caller then reloads.
    ///
    /// No disk is read here: the worker that made the edit has opened every
    /// form that `ReplacedObjects::tags` is asked for.
    pub fn edit(&mut self, mut edit: WorldEdit) -> Result<EditReport, String> {
        if let Some(why) = &self.broken {
            return Err(why.clone());
        }
        let grown = SceneBase {
            mesh: self.assets.meshes.len() as u32,
            material: self.assets.materials.len() as u32,
            instance: self.instances.len() as u32,
        };
        // An edit without anything new names only what the world had.
        if adds(&edit) {
            let base = edit.added.base;
            if base.mesh > grown.mesh || base.material > grown.material || base.instance > grown.instance {
                return Err("the edit was made for another world".into());
            }
            if base.mesh != grown.mesh || base.material != grown.material || base.instance != grown.instance {
                edit.rebase(grown);
            }
        }
        self.check(&edit)?;
        let before = self.revision();
        match catch_unwind(AssertUnwindSafe(|| self.apply(edit))) {
            Ok(report) => {
                self.edits += 1;
                self.revision = before + 1;
                Ok(report)
            }
            Err(panic) => {
                let why = panic_text(&*panic);
                self.broken = Some(why.clone());
                Err(why)
            }
        }
    }

    /// Whether every number in `edit` names something.
    fn check(&self, edit: &WorldEdit) -> Result<(), String> {
        let meshes = self.assets.meshes.len() + edit.added.scene.meshes.len();
        let materials = self.assets.materials.len() + edit.added.scene.materials.len();
        let objects = edit.objects.as_ref().map_or(self.objects.len(), |replaced| replaced.objects.objects.len());
        let good_row = |row: &Instance| (row.mesh.0 as usize) < meshes && row.object.is_none_or(|object| object.at() < objects);
        let mut slots = self.instances.len();
        for row in &edit.rows {
            let good = match row {
                RowEdit::Move { slot, .. } | RowEdit::Parts { slot, .. } | RowEdit::Retire { slot } => (*slot as usize) < slots,
                RowEdit::Replace { slot, row, .. } => (*slot as usize) < slots && good_row(row),
                RowEdit::Push { row, .. } => {
                    slots += 1;
                    good_row(row)
                }
            };
            if !good {
                return Err("the edit names an instance, mesh or object the world does not have".into());
            }
        }
        let mut drawn = edit.added.scene.meshes.iter().flat_map(|mesh| &mesh.desc.parts).map(|part| part.material);
        if drawn.any(|material| material.0 as usize >= materials) || edit.materials.iter().any(|(material, _)| material.0 as usize >= materials) {
            return Err("the edit names a material the world does not have".into());
        }
        if edit.states.iter().any(|(object, _)| object.at() >= objects) {
            return Err("the edit names an object the world does not have".into());
        }
        Ok(())
    }

    fn apply(&mut self, edit: WorldEdit) -> EditReport {
        let mut report = EditReport { moved_only: only_moves(&edit), ..EditReport::default() };
        // Instances in `added` are the builder's working list; the edit names
        // them as `RowEdit::Push`, with their clusters.
        let WorldEdit { added, rows, materials, states, placed, decorators, placements, objects, notes: _ } = edit;
        let added = added.scene;
        let new_meshes = !added.meshes.is_empty();

        if new_meshes || !added.materials.is_empty() || !materials.is_empty() {
            let mut assets = LevelAssets::clone(&self.assets);
            if new_meshes {
                Arc::make_mut(&mut assets.meshes).extend(added.meshes);
            }
            self.animates |= animates(assets.kind, &added.materials);
            assets.materials.extend(added.materials);
            for (material, entry) in materials {
                self.animates |= animates(assets.kind, std::slice::from_ref(&entry));
                assets.materials[material.0 as usize] = entry;
                report.materials.push(material);
            }
            self.assets = Arc::new(assets);
        }

        // A table is only asked for when it changes: a packet may still hold it,
        // and then asking copies it.
        if let Some(replaced) = objects {
            Arc::make_mut(&mut self.objects).replace_prepared(Arc::clone(&replaced.objects), &replaced.family, replaced.prepared);
            self.sim.effects.set_surroundings(replaced.around);
            self.sim.effects.replace_objects(&replaced.objects, &replaced.family, &replaced.tags);
            report.objects = replaced.family;
        }
        if !states.is_empty() {
            let table = Arc::make_mut(&mut self.objects);
            for (object, state) in states {
                table.apply(object, state);
                report.objects.push(object);
            }
        }
        report.objects.sort_unstable_by_key(|object| object.0);
        report.objects.dedup();

        let first_new = self.instances.len() as u32;
        if new_meshes || !rows.is_empty() {
            let table = Arc::make_mut(&mut self.instances);
            table.measure(&self.assets.meshes);
            for row in rows {
                match row {
                    RowEdit::Move { slot, transform } => {
                        table.set_transform(slot, transform);
                        report.rows.push(slot);
                    }
                    RowEdit::Parts { slot, parts } => {
                        table.set_parts(slot, parts);
                        report.rows.push(slot);
                    }
                    RowEdit::Replace { slot, row, clusters } => {
                        table.replace(slot, *row);
                        table.set_clusters(slot, clusters);
                        report.rows.push(slot);
                    }
                    RowEdit::Push { row, clusters } => {
                        table.push(*row, &clusters);
                    }
                    RowEdit::Retire { slot } => {
                        table.retire(slot);
                        report.retired.push(slot);
                    }
                }
            }
        }
        report.added = first_new..self.instances.len() as u32;
        report.rows.sort_unstable();
        report.rows.dedup();
        report.placed = placed;
        report.decorators = decorators;
        report.placements = placements;

        // A moment in which no time passes: features only follow the table.
        let mut clock = self.assets.game.map_or_else(WorldClock::default, WorldClock::for_game);
        let moment = WorldMoment { time: self.clock, dt: 0.0, step: clock.accept(0.0, 0.0) };
        let world = WorldRef { assets: &self.assets, instances: &self.instances, objects: &self.objects };
        self.game.edited(&StepContext { world, moment: &moment, views: &[] }, &report);
        report
    }

    /// Goes up with every step that changed something, every edit, and every
    /// change the app made to an object's row. Equal revision, input and
    /// feedback mean the last picture may be shown again without drawing.
    pub fn revision(&self) -> u64 {
        let objects = (0..self.objects.len() as u32).map(|object| self.objects.revision(ObjectIndex(object)));
        objects.fold(self.revision, u64::wrapping_add)
    }

    /// A world of `scene` without a kit, for tests that draw a frame
    /// description of their own: its game frame walks the instances and gives
    /// no stages.
    #[cfg(any(test, feature = "test-support"))]
    pub fn of_scene(game: impl Into<Option<GameId>>, scene: crate::render::render_scene::Scene) -> Self {
        let game = game.into();
        Self::with_frame(game, scene, |_| FrameDesc::default())
    }

    #[cfg(any(test, feature = "test-support"))]
    fn with_frame(game: Option<GameId>, scene: crate::render::render_scene::Scene, stages: fn(&FrameContext<'_>) -> FrameDesc) -> Self {
        use blam_sim::animations::clip_poses::ObjectClips;
        use blam_sim::objects::object_placement::LevelObjects;

        let known = game.unwrap_or(GameId::Halo3);
        let tags = blam_sim::tag_files::test_kits::documents(known, Vec::new()).tags();
        let objects = LevelObjects { game: known, ..LevelObjects::default() };
        let assets = LevelAssets {
            game,
            kind: WorldKind::Level,
            meshes: Arc::new(scene.meshes),
            materials: scene.materials,
            bounds: scene.bounds,
            clusters: Arc::default(),
            visibility: None,
            piece_lights: Arc::default(),
            cubes: Arc::default(),
            interpolators: Arc::default(),
            origins: Arc::default(),
            sheets: SheetSwitches::default(),
            stores: None,
        };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags));
        let frame = Box::new(test_frame::BareFrame { game, stages });
        Self::new(assets, InstanceTable::from_rows(scene.instances), states, EffectWorld::default(), frame)
    }
}

fn panic_text(panic: &(dyn Any + Send)) -> String {
    panic_detail(panic).to_string()
}

fn report_broken(state: &ViewState) {
    if let Some(why) = &state.broken {
        state.feedback.write(|report| report.problem = Some(ViewProblem::Fatal(why.clone())));
    }
}

/// Whether time alone changes what `materials` draw. A level whose materials
/// come from shader tags is drawn by its game, and there wind, fog and weather
/// go with the clock beside the materials; the plain look stands still.
fn animates(kind: WorldKind, materials: &[MaterialEntry]) -> bool {
    materials.iter().any(|material| {
        let mut animates = kind == WorldKind::Level && material.origin.is_some();
        if !animates {
            material.passes.passes(&mut |entry, _, _| animates |= material.passes.facts(entry).animates);
        }
        animates
    })
}

/// Whether `edit` brings numbers that [`SceneBase`] counts.
fn adds(edit: &WorldEdit) -> bool {
    let added = &edit.added.scene;
    !added.meshes.is_empty() || !added.materials.is_empty() || edit.rows.iter().any(|row| matches!(row, RowEdit::Push { .. }))
}

/// Whether `edit` only puts things elsewhere.
fn only_moves(edit: &WorldEdit) -> bool {
    let moves = |state: &ObjectStateEdit| {
        let ObjectStateEdit { transform: _, light: _, cluster: _, cubemaps: _, permutations, change_colors, placed, device, shown, object } = state;
        permutations.is_none() && change_colors.is_none() && placed.is_none() && device.is_none() && shown.is_none() && object.is_none()
    };
    !adds(edit)
        && edit.materials.is_empty()
        && edit.placed.is_empty()
        && edit.decorators.is_empty()
        && edit.objects.is_none()
        && edit.rows.iter().all(|row| matches!(row, RowEdit::Move { .. }))
        && edit.states.iter().all(|(_, state)| moves(state))
}

/// One live instance for each mesh by everything an instance adds to what the
/// mesh's materials bind (light map, cubemap), with all parts of the mesh: all
/// levels of detail and permutations.
fn everything(world: WorldRef<'_>, start: Option<ClusterReference>) -> VisibleLevel {
    let light = |row: &Instance| match row.lighting {
        InstanceLighting::None => (0, 0, 0),
        InstanceLighting::PerPixel { bsp, page } => (1, bsp, page),
        InstanceLighting::PerVertex { bsp, .. } => (2, bsp, 0),
        InstanceLighting::Probe(_) => (3, 0, 0),
        InstanceLighting::Prt => (4, 0, 0),
    };
    let mut seen = HashSet::new();
    let mut set = VisibleSet::default();
    for (slot, row) in world.instances.iter() {
        let of_object = world.object_of(slot).and_then(|object| object.cubemaps.current).map(|cubemap| (cubemap.bsp, cubemap.bitmap_index));
        // An instance's own cubemap is a number in its BSP's bitmap.
        let own = row.cubemap.map(|cubemap| (row.cluster.map(|(bsp, _)| bsp), cubemap));
        if !seen.insert((row.mesh, row.tags, light(row), own, of_object)) {
            continue;
        }
        set.instances.push((slot, 1.0));
        if row.parts != PartChoice::All
            && let Some(mesh) = world.assets.meshes.get(row.mesh.0 as usize)
        {
            set.parts.push((slot, (0..mesh.desc.parts.len() as u16).collect()));
        }
    }
    let clusters: Vec<ClusterReference> = world.assets.clusters.starts.iter().map(|(cluster, _)| *cluster).collect();
    VisibleLevel { set, start: start.or_else(|| clusters.first().copied()), clusters, outside: false, overflowed: false, walk: None }
}

/// Read access for everything that runs while a frame is made or drawn.
#[derive(Clone, Copy)]
pub struct WorldRef<'a> {
    pub assets: &'a LevelAssets,
    pub instances: &'a InstanceTable,
    pub objects: &'a ObjectStates,
}

impl<'a> WorldRef<'a> {
    pub fn mesh(self, id: MeshId) -> &'a MeshEntry {
        &self.assets.meshes[id.0 as usize]
    }

    pub fn material(self, id: MaterialId) -> &'a MaterialEntry {
        &self.assets.materials[id.0 as usize]
    }

    pub fn instance(self, slot: u32) -> &'a Instance {
        self.instances.get(slot)
    }

    /// The row of the object an instance belongs to.
    pub fn object_of(self, slot: u32) -> Option<&'a ObjectState> {
        let object = self.instance(slot).object?;
        (object.at() < self.objects.len()).then(|| self.objects.row(object))
    }

    /// The sphere an instance is culled with, world space; every cull asks this
    /// and nothing else.
    ///
    /// An object's instance has the sphere of its object's row, which goes with
    /// the pose: never the mesh's box, and a part that swings out of it goes
    /// too. Halo CE and Halo 2 take the object's own row. From Halo 3 on it is
    /// the root's, widened over the children: a child has no test of its own
    /// ([`RenderRules::family_sphere`]). Anything else has its mesh's box under
    /// its transform.
    pub fn sphere(self, slot: u32) -> BoundingSphere {
        let Some(object) = self.instance(slot).object.filter(|object| object.at() < self.objects.len()) else {
            return self.instances.sphere(slot);
        };
        let root = || self.objects.objects().get(object).map_or(object, |row| row.root);
        self.objects.row(culled_with(self.assets.game, object, root)).sphere
    }
}

/// The object whose sphere decides for `object`.
fn culled_with(game: Option<GameId>, object: ObjectIndex, root: impl FnOnce() -> ObjectIndex) -> ObjectIndex {
    if RenderRules::of(game).family_sphere { root() } else { object }
}

/// Runtime that belongs to the world, not to a view.
#[derive(Default)]
pub struct SimWorld {
    /// Meshes whose vertices this step made (cloth, ripples, particles, Halo CE
    /// surfaces).
    pub dynamic: DynamicMeshes,
    /// Effect, particle and trail systems. Made before the layers of a load.
    pub effects: EffectWorld,
    /// Collision particles share it: all effect sets of a level advance
    /// together (Reach, Halo 4, Halo 2 Anniversary).
    pub heap: ParticleHeap,
    /// What Reach's effects left on the level.
    pub decals: EffectDecals,
}

/// Vertices made by the CPU this step. The executor writes them into the view's
/// ring buffer when `revision` changed.
#[derive(Debug, Clone)]
pub struct DynamicMesh {
    pub mesh: MeshId,
    pub vertices: Arc<[u8]>,
    pub indices: Option<Arc<[u32]>>,
    pub revision: u64,
}

/// By mesh. A clone shares the list until the next change.
#[derive(Debug, Clone, Default)]
pub struct DynamicMeshes {
    /// Sorted by mesh.
    meshes: Arc<Vec<DynamicMesh>>,
    /// Counts what was set.
    revision: u64,
}

impl DynamicMeshes {
    /// The mesh's vertices from now on. The same `Arc`s again change nothing.
    pub fn set(&mut self, mesh: MeshId, vertices: Arc<[u8]>, indices: Option<Arc<[u32]>>) {
        let at = self.meshes.binary_search_by_key(&mesh, |held| held.mesh);
        if let Ok(at) = at {
            let held = &self.meshes[at];
            let same_indices = match (&held.indices, &indices) {
                (None, None) => true,
                (Some(held), Some(new)) => Arc::ptr_eq(held, new),
                (Some(_), None) | (None, Some(_)) => false,
            };
            if same_indices && Arc::ptr_eq(&held.vertices, &vertices) {
                return;
            }
        }
        self.revision += 1;
        self.put(DynamicMesh { mesh, vertices, indices, revision: self.revision });
    }

    /// The vertices of a mesh that every view has its own of, in the copy that
    /// goes to one view. The revision is of the bytes: the world's count stands
    /// still while a camera moves.
    fn set_for_view(&mut self, mesh: MeshId, vertices: Arc<[u8]>) {
        let mut hasher = DefaultHasher::new();
        vertices.hash(&mut hasher);
        self.put(DynamicMesh { mesh, vertices, indices: None, revision: hasher.finish() });
    }

    fn put(&mut self, made: DynamicMesh) {
        let at = self.meshes.binary_search_by_key(&made.mesh, |held| held.mesh);
        let meshes = Arc::make_mut(&mut self.meshes);
        match at {
            Ok(at) => meshes[at] = made,
            Err(at) => meshes.insert(at, made),
        }
    }

    pub fn get(&self, mesh: MeshId) -> Option<&DynamicMesh> {
        let at = self.meshes.binary_search_by_key(&mesh, |held| held.mesh).ok()?;
        self.meshes.get(at)
    }
}

/// The app's clock for this frame. `time` is `f64` in the world; shaders get it
/// wrapped (`ViewFrame::time`).
#[derive(Debug, Clone, Copy)]
pub struct WorldMoment {
    pub time: f64,
    pub dt: f32,
    pub step: Step,
}

#[cfg(any(test, feature = "test-support"))]
mod test_frame {
    use super::*;
    use crate::render::render_game_frame::ExposureRule;
    use crate::render::render_layer_filter::AvailableLayers;
    use crate::render::render_scene_patch::WorldEditor;
    use crate::render::render_visibility::cull_all;
    use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
    use blam_sim::visibility::visibility_collection::CameraClusterState;

    /// The frame of [`RenderWorld::of_scene`]: what the camera sees, and stages
    /// a test may give.
    pub(super) struct BareFrame {
        pub game: Option<GameId>,
        pub stages: fn(&FrameContext<'_>) -> FrameDesc,
    }

    impl GameFrame for BareFrame {
        fn step(&mut self, _cx: &StepContext<'_>, _sim: &mut SimWorld) {}

        fn visible(&self, cx: &ViewContext<'_>, _cluster: &mut CameraClusterState, _state: &mut GameViewState) -> VisibleLevel {
            let set = cull_all(cx, &cx.input.view);
            VisibleLevel { set, clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None }
        }

        fn view(&self, _cx: &ViewContext<'_>, _visible: &VisibleLevel, state: &mut GameViewState, _exposure: ExposureValue) -> GameView {
            state.empty_view()
        }

        fn frame(&self, cx: &FrameContext<'_>) -> FrameDesc {
            (self.stages)(cx)
        }

        fn warm(&self, _cx: &FrameContext<'_>, _images: &mut dyn FnMut(MaterialTexture, TextureKind)) -> FrameDesc {
            FrameDesc::default()
        }

        fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> {
            None
        }

        fn new_view_state(&self) -> GameViewState {
            match self.game {
                Some(GameId::HaloCe) => GameViewState::Halo1(Box::default()),
                Some(GameId::Halo2) => GameViewState::Halo2(Box::default()),
                Some(GameId::Halo3 | GameId::Halo3Odst) => GameViewState::Halo3(Box::default()),
                Some(GameId::HaloReach) => GameViewState::Reach(Box::default()),
                Some(GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => GameViewState::Halo4(Box::default()),
            }
        }

        fn editor(&self) -> Option<Arc<dyn WorldEditor>> {
            None
        }

        fn layers(&self) -> AvailableLayers {
            AvailableLayers::default()
        }

        fn edited(&mut self, _cx: &StepContext<'_>, _edit: &EditReport) {}

        fn notes(&self) -> Vec<String> {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
    use crate::render::render_instance::{DrawableTags, PickId};
    use crate::render::render_layer_filter::Layer;
    use crate::render::render_mesh::{MeshDesc, MeshPart};
    use crate::render::render_scene::Scene;
    use crate::render::render_scene_sink::SceneSink;
    use crate::render::views::render_view_frame::{OwnerId, ViewId};
    use crate::render_methods::render_method_submit::{
        DrawContext, EntryFacts, EntryName, MaterialPasses, PassRef, Sharing, VertexKind, ViewVariant, next_revision,
    };
    use blam_sim::render::render_view::MAT4_IDENTITY;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, scale_translation};

    /// A material that draws nothing.
    struct Nothing(u64);

    impl MaterialPasses for Nothing {
        fn revision(&self) -> u64 {
            self.0
        }

        fn pass(&self, _entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
            None
        }

        fn facts(&self, _entry: EntryName) -> EntryFacts {
            EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant(0), copies_frame: None, instanced: false }
        }

        fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

        fn images(&self, _visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {}

        fn passes(&self, _visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {}
    }

    fn material() -> MaterialEntry {
        MaterialEntry { passes: Arc::new(Nothing(next_revision())), origin: None, wants_scope_camera: false }
    }

    fn mesh(material: u32) -> MeshDesc {
        let bounds = Aabb { min: [-1.0, 0.0, 0.0], max: [1.0, 0.0, 0.0] };
        MeshDesc::new(Default::default(), Vec::<u8>::new(), Vec::<u32>::new(), vec![MeshPart::new(0, 0, MaterialId(material))], bounds)
    }

    fn instance(mesh: u32) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::STRUCTURE,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Instances,
        }
    }

    fn scene() -> Scene {
        Scene { meshes: vec![MeshEntry { desc: mesh(0) }], instances: vec![instance(0)], materials: vec![material()], bounds: Aabb::default() }
    }

    fn world() -> RenderWorld {
        RenderWorld::of_scene(GameId::Halo3, scene())
    }

    fn input(app_frame: u64) -> ViewInput {
        ViewInput {
            view: View { view: MAT4_IDENTITY, projection: MAT4_IDENTITY, size: [64, 64], forward: [1.0, 0.0, 0.0], ..View::default() },
            layers: LevelLayers::ALL_ON,
            color: None,
            all_clusters: false,
            app_frame,
            overlay: Arc::default(),
            labels: None,
            hidden: Arc::default(),
            left_out: Arc::default(),
            only: None,
            studio: None,
        }
    }

    fn caps() -> GraphCaps {
        GraphCaps {
            backend: wgpu::Backend::Noop,
            hdr: wgpu::TextureFormat::Rgba16Float,
            depth: wgpu::TextureFormat::Depth32FloatStencil8,
            size: [64, 64],
            unorm16: false,
            packed_hdr: false,
            transient: false,
            view_formats: false,
            uniform_limit: 1 << 16,
            max_volume: 2048,
        }
    }

    /// An edit that adds a mesh, its material and one instance of it, made
    /// while the world was as `base` says.
    fn addition(base: SceneBase) -> WorldEdit {
        let mut added = SceneSink::new(base);
        let material = added.material(material());
        let mesh = added.mesh(mesh(material.0));
        let row = Box::new(instance(mesh.0));
        WorldEdit { added, rows: vec![RowEdit::Push { row, clusters: Vec::new() }], ..WorldEdit::default() }
    }

    #[test]
    fn grain_follows_presented_pictures_in_one_pane() {
        use crate::render::views::render_view_frame::PreviousView;
        let world = world();
        let [mut one, mut other] = [1, 2].map(|pane| ViewState::new(ViewId(pane), OwnerId(0), &world));
        let present = |state: &ViewState| {
            let frame = state.last.as_ref().unwrap();
            state.feedback.write(|report| {
                report.gate.shown = true;
                report.completed = Some((frame.world, PreviousView::of(frame)));
            });
        };
        world.view_frame(&mut one, &input(1), &caps());
        present(&one);
        world.view_frame(&mut one, &input(100), &caps());
        assert_eq!(one.grain_frame, 0, "paused redraw");
        present(&one);
        let mut moved = input(400);
        moved.view.position[0] = 1.0;
        world.view_frame(&mut one, &moved, &caps());
        assert_eq!(one.grain_frame, 1);
        moved.app_frame += 1;
        moved.view.position[0] = 2.0;
        world.view_frame(&mut one, &moved, &caps());
        world.view_frame(&mut other, &moved, &caps());
        assert_eq!((one.grain_frame, other.grain_frame), (1, 0), "no new presentation");
    }

    #[test]
    fn a_cluster_finds_its_slots() {
        let cluster = |bsp, cluster| ClusterReference { bsp, cluster };
        let lists = ClusterLists { starts: vec![(cluster(0, 3), 0), (cluster(0, 9), 2), (cluster(1, 0), 2)], slots: vec![4, 6, 5] };
        assert_eq!(lists.of(cluster(0, 3)), [4, 6]);
        assert_eq!(lists.of(cluster(0, 9)), [0u32; 0]);
        assert_eq!(lists.of(cluster(1, 0)), [5]);
        assert_eq!(lists.of(cluster(1, 3)), [0u32; 0]);
    }

    /// A child has a test of its own in Halo CE and Halo 2 (`0x5E6D50`,
    /// `0x9C7870`); from Halo 3 on its root's decides (`0x140946F90`).
    #[test]
    fn a_child_is_culled_with_its_root_from_halo_3_on() {
        let decides = |game| culled_with(Some(game), ObjectIndex(5), || ObjectIndex(2)).0;
        assert_eq!([GameId::HaloCe, GameId::Halo2].map(decides), [5, 5]);
        let later = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
        assert_eq!(later.map(decides), [2; 5]);
    }

    #[test]
    fn a_new_material_leaves_the_meshes_alone() {
        let mut world = world();
        let (assets, revision) = (Arc::clone(&world.assets), world.revision());
        let edit = WorldEdit { materials: vec![(MaterialId(0), material())], ..WorldEdit::default() };
        let report = world.edit(edit).unwrap();
        assert_eq!((report.materials.as_slice(), report.moved_only), (&[MaterialId(0)][..], false));
        assert!(Arc::ptr_eq(&world.assets.meshes, &assets.meshes));
        assert!(!Arc::ptr_eq(&world.assets, &assets), "caches see that something is new");
        assert_ne!(world.assets.materials[0].passes.revision(), assets.materials[0].passes.revision());
        assert!(world.revision() > revision);
    }

    /// Two edits were made side by side from one state of the world.
    #[test]
    fn an_edit_made_against_an_older_table_is_moved() {
        let mut world = world();
        let base = SceneBase { mesh: 1, material: 1, instance: 1 };
        let (first, second) = (addition(base), addition(base));
        assert_eq!(world.edit(first).unwrap().added, 1..2);
        assert_eq!(world.edit(second).unwrap().added, 2..3);
        assert_eq!((world.assets.meshes.len(), world.assets.materials.len()), (3, 3));
        assert_eq!(world.instances.get(2).mesh, MeshId(2));
        assert_eq!(world.assets.meshes[2].desc.parts[0].material, MaterialId(2));
        assert_eq!(world.parts().sphere(2).radius, 1.0, "the new mesh was measured");
    }

    #[test]
    fn an_edit_that_names_nothing_changes_nothing() {
        let mut world = world();
        let revision = world.revision();
        let edit = |rows| WorldEdit { rows, ..WorldEdit::default() };
        let transform = scale_translation(1.0, [3.0, 0.0, 0.0]);
        let (good, bad) = (RowEdit::Move { slot: 0, transform }, RowEdit::Move { slot: 1, transform });
        assert!(world.edit(edit(vec![good, bad])).is_err());
        assert_eq!((world.instances.get(0).transform, world.revision()), (IDENTITY_TRANSFORM, revision));
        let report = world.edit(edit(vec![RowEdit::Move { slot: 0, transform }])).unwrap();
        assert!(report.moved_only && report.rows == [0]);
        assert_eq!(world.parts().sphere(0).center, [3.0, 0.0, 0.0]);
    }

    /// A panic in one view's frame is that view's problem; the other goes on.
    #[test]
    fn a_panic_stays_in_its_view() {
        let world = RenderWorld::with_frame(Some(GameId::Halo3), scene(), |cx| {
            assert_ne!(cx.input.app_frame, 2, "a feature gave up");
            FrameDesc::default()
        });
        let [mut one, mut other] = [1, 2].map(|pane| ViewState::new(ViewId(pane), OwnerId(0), &world));
        let first = world.view_frame(&mut one, &input(1), &caps());
        let held = world.view_frame(&mut one, &input(2), &caps());
        assert!(Arc::ptr_eq(&first, &held), "its last picture stays");
        let problem = |state: &ViewState| state.feedback.read(|report| report.problem.clone());
        assert!(matches!(problem(&one), Some(ViewProblem::Fatal(why)) if why.contains("a feature gave up")));
        assert_eq!(world.view_frame(&mut other, &input(3), &caps()).app_frame, 3);
        assert_eq!(problem(&other), None);
        one.restart(&world);
        assert_eq!(world.view_frame(&mut one, &input(4), &caps()).app_frame, 4, "a new start tries again");
    }

    /// A long frame is stepped in pieces, a pause in none; a view gets what
    /// passed since its own last frame.
    #[test]
    fn a_view_takes_the_time_since_its_last_frame() {
        let mut world = world();
        let mut state = ViewState::new(ViewId(0), OwnerId(0), &world);
        let mut clock = WorldClock::for_game(GameId::Halo3);
        let mut time = 0.0;
        let mut step = |world: &mut RenderWorld, dt: f32| {
            time += f64::from(dt);
            world.step(&WorldMoment { time, dt, step: clock.accept(f64::from(dt), 1.0) }, &[]);
        };
        world.view_frame(&mut state, &input(1), &caps());
        step(&mut world, 0.02);
        step(&mut world, 0.02);
        let frame = world.view_frame(&mut state, &input(2), &caps());
        assert!((frame.dt - 0.04).abs() < 1e-6 && (frame.clock - 0.04).abs() < 1e-6);
        step(&mut world, 0.0);
        assert_eq!(world.view_frame(&mut state, &input(3), &caps()).dt, 0.0);
    }

    #[test]
    fn a_warm_frame_is_kept_until_the_world_is_edited_or_shown() {
        let mut world = world();
        let mut state = ViewState::new(ViewId(0), OwnerId(0), &world);
        let first = world.warm_frame(&mut state, &input(1), &caps()).unwrap();
        assert_eq!(first.frame.visible.set.instances, [(0, 1.0)]);
        let resized = GraphCaps { size: [128, 64], ..caps() };
        assert!(Arc::ptr_eq(&first, &world.warm_frame(&mut state, &input(2), &resized).unwrap()));
        world.edit(addition(SceneBase { mesh: 1, material: 1, instance: 1 })).unwrap();
        let second = world.warm_frame(&mut state, &input(3), &caps()).unwrap();
        assert_eq!(second.frame.visible.set.instances, [(0, 1.0), (1, 1.0)]);
        state.feedback.write(|report| report.gate.shown = true);
        assert!(world.warm_frame(&mut state, &input(4), &caps()).is_none());
    }

    #[test]
    fn the_same_vertices_again_are_no_change() {
        let mut meshes = DynamicMeshes::default();
        let vertices: Arc<[u8]> = Arc::from([1u8, 2]);
        meshes.set(MeshId(4), Arc::clone(&vertices), None);
        meshes.set(MeshId(2), Arc::clone(&vertices), None);
        let held = meshes.clone();
        let revision = |meshes: &DynamicMeshes, mesh| meshes.get(MeshId(mesh)).map(|mesh| mesh.revision);
        meshes.set(MeshId(4), Arc::clone(&vertices), None);
        assert_eq!(revision(&meshes, 4), Some(1));
        meshes.set(MeshId(4), vertices, Some(Arc::from([0u32])));
        assert_eq!([4, 2, 3].map(|mesh| revision(&meshes, mesh)), [Some(3), Some(2), None]);
        assert_eq!(revision(&held, 4), Some(1), "a packet keeps what it had");
        let view = |bytes: [u8; 2]| {
            let mut own = meshes.clone();
            own.set_for_view(MeshId(4), Arc::from(bytes));
            own.get(MeshId(4)).map(|mesh| (mesh.revision, mesh.vertices.to_vec()))
        };
        assert_eq!(view([1, 2]), view([1, 2]));
        assert_ne!(view([1, 2]), view([3, 4]));
        assert_eq!(revision(&meshes, 4), Some(3), "only in the view's copy");
    }

    static PANICKING_RECORDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static STEADY_RECORDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// A stage that counts its draws, and panics in them when asked.
    #[derive(Debug)]
    struct CountedHook {
        panics: bool,
    }

    impl crate::render::render_stages::FrameHook for CountedHook {
        fn record(&self, _cx: &mut crate::render::render_stages::HookContext<'_>) -> Result<(), String> {
            if self.panics {
                PANICKING_RECORDS.fetch_add(1, Ordering::Relaxed);
                panic!("a test draw's frame panicked");
            }
            STEADY_RECORDS.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    /// The picture cleared, then the hook: a frame must leave its picture
    /// written, or the graph refuses it before any stage records. The hook
    /// has an id of no stage the recorder runs itself (it records the
    /// occlusion tests and polls in place of any hook of theirs).
    fn hooked(panics: bool) -> FrameDesc {
        use crate::render::render_frame_ids::StageId;
        use crate::render::render_stages::{ClearValues, StageDesc, TargetRef, TargetSet};
        let picture = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some([0.0; 4]), ..ClearValues::default() }),
            ..StageDesc::clear(StageId::Clear)
        };
        FrameDesc { stages: vec![picture, StageDesc::hook(StageId::Overlay, Arc::new(CountedHook { panics }))], ..FrameDesc::default() }
    }

    /// A draw that panics while the host records it is reported as the view's
    /// fatal problem, with the panic's words, and is not drawn again over a
    /// second app frame; the painter's encoder still submits without a
    /// validation error. Control: the same draw not panicking reports nothing
    /// and is drawn each frame.
    #[test]
    fn a_draw_that_panics_is_reported_and_not_drawn_again() {
        use crate::rasterizer::rasterizer_errors::with_error_scope;
        use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
        use crate::render::views::render_view::{ViewUse, ViewportResources};
        let Some(gpu) = crate::harness::device::gpu_for("a_draw_that_panics_is_reported_and_not_drawn_again") else { return };
        for panics in [true, false] {
            let world = if panics {
                RenderWorld::with_frame(Some(GameId::Halo3), scene(), |_| hooked(true))
            } else {
                RenderWorld::with_frame(Some(GameId::Halo3), scene(), |_| hooked(false))
            };
            let mut host = ViewportResources::new(gpu, LDR_FORMAT);
            let mut state = ViewState::new(ViewId(1), OwnerId(1), &world);
            let caps = GraphCaps::of(gpu, wgpu::TextureFormat::Rgba16Float, [64, 64]);
            for app_frame in 1..=2 {
                host.begin_app_frame(app_frame, &[(ViewId(1), ViewUse::Visible)]);
                let frame = world.view_frame(&mut state, &input(app_frame), &caps);
                let packet = world.packet(frame, None, &state);
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("the painter's, in the test") });
                host.prepare(&packet, &mut encoder);
                let submitted = with_error_scope(gpu, || gpu.queue.submit([encoder.finish()]));
                assert!(submitted.is_ok(), "the painter's encoder submits after the draw (panics: {panics}): {submitted:?}");
            }
            let problem = state.feedback.read(|report| report.problem.clone());
            if panics {
                assert!(
                    matches!(&problem, Some(ViewProblem::Fatal(why)) if why.contains("crashed") && why.contains("a test draw's frame panicked")),
                    "the panic is reported: {problem:?}"
                );
                assert_eq!(PANICKING_RECORDS.load(Ordering::Relaxed), 1, "a draw that panicked is not drawn again");
            } else {
                assert_eq!(problem, None, "the control reports nothing");
                assert_eq!(STEADY_RECORDS.load(Ordering::Relaxed), 2, "the control draws each frame");
            }
        }
    }
}
