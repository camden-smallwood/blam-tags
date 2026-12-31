//! One pane's view of a world: what the app asks for ([`ViewInput`]), what the
//! pane keeps from frame to frame ([`ViewState`]), the finished description of
//! one frame ([`ViewFrame`]), and what comes back from the GPU
//! ([`ViewFeedback`]).
//!
//! Nothing here is shared between panes and nothing of a view is in the world,
//! so two panes of one level never see each other's fog, exposure or fades.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use blam_shade::interface::TextureKind;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::objects::object_states::{ObjectState, ObjectStates};
use blam_sim::render::camera_fx_settings::Measured;
use blam_sim::render::render_view::{Mat4, View};
use blam_sim::visibility::visibility_collection::CameraClusterState;

use crate::rasterizer::rasterizer_occlusion_queries::FlareWatch;
use crate::render::render::FrameStats;
use crate::render::render_debug::OverlayInput;
use crate::render::render_debug_label_occlusion::{LabelVisibility, ProbeRequest};
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::StageId;
use crate::render::render_game_frame::ExposureRule;
use crate::render::render_instance::InstanceTable;
use crate::render::render_layer_filter::LevelLayers;
use crate::render::render_stages::FrameDesc;
use crate::render::render_studio::{StudioExposure, StudioInput};
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_world::{DynamicMeshes, LevelAssets, RenderWorld, WorldId, WorldRef};
use crate::render::views::game_views::{
    Halo1View, Halo1ViewState, Halo2View, Halo2ViewState, Halo3View, Halo3ViewState, Halo4View, Halo4ViewState, ReachView, ReachViewState,
};
use crate::render::views::render_view_present::GateReport;
use crate::render_methods::render_method_submit::MaterialTexture;

/// One per pane, the app's choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewId(pub u64);

/// The tab a view belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OwnerId(pub u64);

/// What the app says about one pane for one frame.
pub struct ViewInput {
    /// Already at the pane's pixel size. `FlyingCamera::view`, `View::of_orbit`.
    pub view: View,
    pub layers: LevelLayers,
    pub color: Option<DebugColor>,
    pub all_clusters: bool,
    /// The app frame number: ages of caches and pools count these.
    pub app_frame: u64,
    /// Lines, boxes, labels, helper meshes the editor draws over or under the
    /// picture.
    pub overlay: Arc<OverlayInput>,
    pub labels: Option<Arc<ProbeRequest>>,
    /// Types of placed objects that are left out, with everything that hangs
    /// on them.
    pub hidden: Arc<[ObjectType]>,
    /// Placed objects that are left out by themselves, whatever their type
    /// (an app's hidden folders), ascending, with everything that hangs on
    /// them: as `hidden` leaves out a type, and like it, `only` wins.
    pub left_out: Arc<[ObjectIndex]>,
    /// "Only draw selected items": instance slots of the selected objects,
    /// ascending; `None`: all. An instance that belongs to an object
    /// (`Instance::object` is `Some`) and is not in it is out of the whole
    /// frame: the walk leaves it out, the draw plan drops it from every stage
    /// with a view of its own (shadow maps, mirrors), and the list counts in
    /// `StageDesc::keep`, so no feature has to ask. Structure, sky, decals,
    /// decorators and the lights an object carries stay.
    ///
    /// It wins over `hidden`: a selected object shows though its type is hidden
    /// (`0x14013AD80` in Halo 4's Sapien, the same in the others).
    pub only: Option<Arc<[u32]>>,
    /// `Some` for an object preview: backdrop, light, switches. A change never
    /// rebuilds a mesh or a material.
    pub studio: Option<Arc<StudioInput>>,
}

impl ViewInput {
    /// Whether the page's switch camouflages every object.
    pub fn camouflaged(&self) -> bool {
        self.studio.as_deref().is_some_and(|studio| studio.switches.camo)
    }

    /// How camouflaged `object` is, 0 to 1. [`ViewFrame::camouflage`] says the
    /// same to the materials.
    pub fn camouflage(&self, object: &ObjectState) -> f32 {
        camouflage_shown(self.camouflaged(), object)
    }

    /// The one test of `hidden` and `only`, for everything that gathers
    /// instances.
    pub fn shows(&self, world: WorldRef<'_>, slot: u32) -> bool {
        if self.only.is_none() && self.hidden.is_empty() && self.left_out.is_empty() {
            return true;
        }
        let Some(object) = world.instance(slot).object else { return true };
        self.shows_object(world.objects.objects(), object, slot)
    }

    fn shows_object(&self, objects: &LevelObjects, object: ObjectIndex, slot: u32) -> bool {
        let Some(mut row) = objects.get(object) else { return true };
        let mut placement = object;
        // What a variant or a unit brought along goes with it: the type that
        // counts is the placement's.
        while let ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } = row.origin
            && let Some(at) = row.parent
            && let Some(parent) = objects.get(at)
        {
            (row, placement) = (parent, at);
        }
        let out = Out { hidden: &self.hidden, left_out: &self.left_out };
        shows_row(row.origin, out.leaves_out(row.kind, placement), slot, self.only.as_deref())
    }
}

/// What a view leaves out of its placed objects: [`ViewInput::hidden`]'s
/// types and [`ViewInput::left_out`]'s objects.
#[derive(Clone, Copy)]
pub(crate) struct Out<'a> {
    pub hidden: &'a [ObjectType],
    pub left_out: &'a [ObjectIndex],
}

impl Out<'_> {
    pub(crate) fn of(input: &ViewInput) -> Out<'_> {
        Out { hidden: &input.hidden, left_out: &input.left_out }
    }

    pub(crate) fn of_frame(frame: &ViewFrame) -> Out<'_> {
        Out { hidden: &frame.hidden, left_out: &frame.left_out }
    }

    /// Whether it leaves nothing out.
    pub(crate) fn is_empty(self) -> bool {
        self.hidden.is_empty() && self.left_out.is_empty()
    }

    /// Whether the placement `object`, of type `kind`, is left out.
    pub(crate) fn leaves_out(self, kind: ObjectType, object: ObjectIndex) -> bool {
        self.hidden.contains(&kind) || self.left_out.binary_search(&object).is_ok()
    }
}

/// Whether an object that came about by `origin` shows with its instance
/// `slot`.
/// `left_out`: whether the placement is left out by its type or by itself.
fn shows_row(origin: ObjectOrigin, left_out: bool, slot: u32, only: Option<&[u32]>) -> bool {
    match (origin, only) {
        (ObjectOrigin::Sky { .. }, _) => true,
        (_, Some(only)) => only.binary_search(&slot).is_ok(),
        (ObjectOrigin::Placed { .. }, None) => !left_out,
        (ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } | ObjectOrigin::Made | ObjectOrigin::Opened, None) => true,
    }
}

/// What one pane keeps from frame to frame. The app makes one per pane and
/// drops it with the pane; it holds no GPU object, so it survives a lost
/// device.
pub struct ViewState {
    pub id: ViewId,
    pub owner: OwnerId,
    /// The last cluster the camera was in (Halo CE and Halo 2 draw nothing
    /// until there is one).
    pub cluster: CameraClusterState,
    pub exposure: ViewExposure,
    /// Trackers that follow a camera, by game: Halo 2's shadow and light fades,
    /// Reach's weather box, Halo 4's light fades.
    pub game: GameViewState,
    /// The camera of the last frame that was shown, for motion blur.
    pub previous: Option<PreviousView>,
    pub feedback: Arc<ViewFeedback>,
    /// The world this belongs to.
    pub(crate) world: WorldId,
    /// The last frame made: its camera is the next one's `previous`, its camera
    /// effects lead the exposure.
    pub(crate) last: Option<Arc<ViewFrame>>,
    /// `RenderWorld`'s sum of steps at the last frame.
    pub(crate) stepped: f64,
    pub(crate) grain_frame: u32,
    pub(crate) warm: Option<KeptWarmFrame>,
    /// The text of a panic while a frame of this world was made: it is not
    /// tried again.
    pub(crate) broken: Option<String>,
    /// Of the last input, for the packet.
    pub(crate) overlay: Arc<OverlayInput>,
    pub(crate) labels: Option<Arc<ProbeRequest>>,
}

impl ViewState {
    pub fn new(id: ViewId, owner: OwnerId, world: &RenderWorld) -> Self {
        Self {
            id,
            owner,
            cluster: CameraClusterState::default(),
            exposure: ViewExposure::new(world.game.exposure_rule()),
            game: world.game.new_view_state(),
            previous: None,
            feedback: Arc::default(),
            world: world.id,
            last: None,
            stepped: 0.0,
            grain_frame: 0,
            warm: None,
            broken: None,
            overlay: Arc::default(),
            labels: None,
        }
    }

    /// Another world in the same pane, a zone switch, a reload: starts meter,
    /// gate, queries and trackers again. Answers still on their way from the
    /// GPU go to the feedback of before, which nobody reads any more.
    pub fn restart(&mut self, world: &RenderWorld) {
        *self = Self::new(self.id, self.owner, world);
    }

    /// Take over what `pane` knows of the flares of its suns, for a picture of
    /// one frame: it has none before it that could have counted them.
    pub(crate) fn hold_suns_of(&mut self, pane: &Self) {
        if let (Some(own), Some(known)) = (self.game.halo2_mut(), pane.game.halo2()) {
            own.suns = known.suns.held();
        }
    }

    /// Let an idle or hidden pane release its all-clusters frame without
    /// building another view just to advance the warm-frame cache.
    pub fn retire_finished_warm_frame(&mut self) -> bool {
        let shown = self.warm.is_some() && self.feedback.read(|report| report.gate.shown);
        if shown {
            self.warm = None;
        }
        shown
    }
}

/// A frame's camera as the next frame sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviousView {
    pub view_projection: Mat4,
    pub position: [f32; 3],
    pub app_frame: u64,
}

impl PreviousView {
    pub(crate) fn of(frame: &ViewFrame) -> Self {
        Self { view_projection: frame.view.view_projection(), position: frame.view.position, app_frame: frame.app_frame }
    }
}

/// One frame of one view. Never changed after `RenderWorld::view_frame`
/// returned it.
pub struct ViewFrame {
    pub world: WorldId,
    pub revision: u64,
    pub app_frame: u64,
    pub view: View,
    /// Seconds since the world started; never wraps. What repeats is worked out
    /// from it in `f64`: Halo CE's functions, the fraction of a second that
    /// light volumes, strips and tracers read.
    pub clock: f64,
    /// Seconds, for shaders: `MaterialRules::time` of `clock`. The one place
    /// that wraps (Reach, Halo 4 and Halo 2 Anniversary: signed, 7,200 s).
    pub time: f32,
    pub dt: f32,
    pub previous: Option<PreviousView>,
    pub exposure: ExposureValue,
    pub visible: Arc<VisibleLevel>,
    pub layers: LevelLayers,
    /// The game's own view values (fog, lights, camera effects).
    pub game: GameView,
    /// Object preview only: the light that follows the camera
    /// (`studio_light_direction`). When it changed, all `Object` rows are out
    /// of date.
    pub studio_light: Option<[f32; 3]>,
    /// Object preview only: its switch camouflages every object in full. When
    /// it changed, all `Object` rows are out of date.
    pub camouflaged: bool,
    /// [`ViewInput::only`], for the draw plan.
    pub only: Option<Arc<[u32]>>,
    /// [`ViewInput::hidden`], for what a material draws by object itself
    /// (Halo 2's live decals).
    pub hidden: Arc<[ObjectType]>,
    /// [`ViewInput::left_out`], for the same.
    pub left_out: Arc<[ObjectIndex]>,
    pub stages: FrameDesc,
}

impl ViewFrame {
    /// The flares whose counts the frame asks back. None where no stage counts,
    /// as with the flares switched off.
    pub(crate) fn flare_watches(&self) -> &[FlareWatch] {
        match &self.game {
            GameView::Halo2(view) if self.stages.stages.iter().any(|stage| stage.id == StageId::FlareCount) => &view.flares.flares.watches,
            GameView::Halo1(_) | GameView::Halo2(_) | GameView::Halo3(_) | GameView::Reach(_) | GameView::Halo4(_) => &[],
        }
    }

    /// Whether it was made before a count it goes by had come back.
    pub(crate) fn waits_for_flares(&self) -> bool {
        self.flare_watches().iter().any(|watch| !watch.known)
    }

    /// How camouflaged `object` is, 0 to 1.
    pub fn camouflage(&self, object: &ObjectState) -> f32 {
        camouflage_shown(self.camouflaged, object)
    }
}

/// How camouflaged an object is, 0 to 1: in full while the page's switch is on,
/// else as its functions say.
fn camouflage_shown(switched_on: bool, object: &ObjectState) -> f32 {
    if switched_on { 1.0 } else { object.camo }
}

/// No sixth arm: the plain look returns its game's with default fields, for
/// Halo 5 and Campaign Evolved Halo 4's. The states alike.
pub enum GameView {
    Halo1(Box<Halo1View>),
    Halo2(Box<Halo2View>),
    Halo3(Box<Halo3View>),
    Reach(Box<ReachView>),
    Halo4(Box<Halo4View>),
}

impl GameView {
    pub fn halo1(&self) -> Option<&Halo1View> {
        match self {
            Self::Halo1(view) => Some(view),
            Self::Halo2(_) | Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo2(&self) -> Option<&Halo2View> {
        match self {
            Self::Halo2(view) => Some(view),
            Self::Halo1(_) | Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo3(&self) -> Option<&Halo3View> {
        match self {
            Self::Halo3(view) => Some(view),
            Self::Halo1(_) | Self::Halo2(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn reach(&self) -> Option<&ReachView> {
        match self {
            Self::Reach(view) => Some(view),
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo4(&self) -> Option<&Halo4View> {
        match self {
            Self::Halo4(view) => Some(view),
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Reach(_) => None,
        }
    }
}

/// What each game keeps per view, the same five arms.
pub enum GameViewState {
    Halo1(Box<Halo1ViewState>),
    Halo2(Box<Halo2ViewState>),
    Halo3(Box<Halo3ViewState>),
    Reach(Box<ReachViewState>),
    Halo4(Box<Halo4ViewState>),
}

impl GameViewState {
    pub fn halo1(&self) -> Option<&Halo1ViewState> {
        match self {
            Self::Halo1(state) => Some(state),
            Self::Halo2(_) | Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo2(&self) -> Option<&Halo2ViewState> {
        match self {
            Self::Halo2(state) => Some(state),
            Self::Halo1(_) | Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo3(&self) -> Option<&Halo3ViewState> {
        match self {
            Self::Halo3(state) => Some(state),
            Self::Halo1(_) | Self::Halo2(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn reach(&self) -> Option<&ReachViewState> {
        match self {
            Self::Reach(state) => Some(state),
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo4(&self) -> Option<&Halo4ViewState> {
        match self {
            Self::Halo4(state) => Some(state),
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Reach(_) => None,
        }
    }

    pub fn halo1_mut(&mut self) -> Option<&mut Halo1ViewState> {
        match self {
            Self::Halo1(state) => Some(state),
            Self::Halo2(_) | Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo2_mut(&mut self) -> Option<&mut Halo2ViewState> {
        match self {
            Self::Halo2(state) => Some(state),
            Self::Halo1(_) | Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo3_mut(&mut self) -> Option<&mut Halo3ViewState> {
        match self {
            Self::Halo3(state) => Some(state),
            Self::Halo1(_) | Self::Halo2(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    pub fn reach_mut(&mut self) -> Option<&mut ReachViewState> {
        match self {
            Self::Reach(state) => Some(state),
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Halo4(_) => None,
        }
    }

    pub fn halo4_mut(&mut self) -> Option<&mut Halo4ViewState> {
        match self {
            Self::Halo4(state) => Some(state),
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Reach(_) => None,
        }
    }

    /// View values of the same game with nothing in them, for a frame that
    /// could not be made.
    pub(crate) fn empty_view(&self) -> GameView {
        match self {
            Self::Halo1(_) => GameView::Halo1(Box::default()),
            Self::Halo2(_) => GameView::Halo2(Box::default()),
            Self::Halo3(_) => GameView::Halo3(Box::default()),
            Self::Reach(_) => GameView::Reach(Box::default()),
            Self::Halo4(_) => GameView::Halo4(Box::default()),
        }
    }
}

/// `value` is what shaders multiply by; `settled` false while the first
/// measurements still move it (the gate waits).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureValue {
    pub value: f32,
    pub stops: f32,
    pub settled: bool,
}

impl ExposureValue {
    /// A game without exposure (Halo CE, Halo 2).
    const NONE: Self = Self { value: 1.0, stops: 0.0, settled: true };
}

/// The least real time between two steps of the exposure. Every game from Halo
/// 3 on takes one step of a fixed size per rendered frame, also while paused,
/// and Sapien holds a frame for 1/60 s (Halo 3 `0x1403BF0E0`); on a faster
/// screen the eye would adapt faster.
const EXPOSURE_STEP: f32 = 1.0 / 60.0;

/// How much too early a frame may come and still step. Without it, a screen of
/// 60 frames a second whose frames come a little early and a little late in turn
/// would lose every second step.
const EXPOSURE_SLACK: f32 = 0.002;

/// The exposure of one view: when it steps. How far is the game's rule. A view
/// that was hidden goes on where it stopped.
pub struct ViewExposure {
    rule: Option<Box<dyn ExposureRule>>,
    value: ExposureValue,
    /// Real time that no step has used.
    waited: f32,
    asked: Option<Instant>,
    /// The picture was shown: from then on the eye adapts step by step. Before
    /// that it jumps to where it will come to rest.
    adapts: bool,
    /// Measurements that no step has used, in drawing order.
    measured: Vec<Measured>,
}

/// What decides the exposure of one frame beside the rule itself.
pub(crate) struct ExposureMoment<'a> {
    pub now: Instant,
    /// The view's gate is open.
    pub shown: bool,
    /// A different picture was recorded since the previous update.
    pub advanced: bool,
    /// What arrived since the last frame, in drawing order.
    pub measured: Vec<Measured>,
    pub studio: Option<StudioExposure>,
    /// The view values of the last frame; `None` for the first.
    pub last: Option<&'a GameView>,
}

impl ViewExposure {
    fn new(rule: Option<Box<dyn ExposureRule>>) -> Self {
        let value = ExposureValue { settled: rule.is_none(), ..ExposureValue::NONE };
        Self { rule, value, waited: 0.0, asked: None, adapts: false, measured: Vec::new() }
    }

    /// The last frame's.
    pub(crate) fn value(&self) -> ExposureValue {
        self.value
    }

    /// The exposure as it is, standing still: for a snapshot of this view.
    pub(crate) fn held(&self) -> Self {
        Self { value: ExposureValue { settled: true, ..self.value }, ..Self::new(None) }
    }

    /// The one value of this frame.
    pub(crate) fn step(&mut self, moment: ExposureMoment<'_>) -> ExposureValue {
        if let Some(asked) = self.asked.replace(moment.now) {
            self.waited += moment.now.saturating_duration_since(asked).as_secs_f32();
        }
        if let Some(StudioExposure::Stops(stops)) = moment.studio {
            return ExposureValue { value: stops.exp2(), stops, settled: true };
        }
        let Some(rule) = &mut self.rule else { return self.value };
        if !self.adapts && !moment.shown {
            // The initial search needs the reading at the current stop.
            self.measured.extend(moment.measured);
        } else if let Some(last) = moment.measured.into_iter().rev().find(|reading| reading.intensity.is_finite() && reading.at.is_finite()) {
            // Only the newest sample participates in an adaptation tick.
            self.measured.clear();
            self.measured.push(last);
        }
        // The rule needs the camera effects, which the first frame brings.
        let Some(last) = moment.last else { return self.value };
        if moment.studio.is_some() {
            // Nothing meters a lone object.
            self.value = ExposureValue { settled: true, ..rule.snap(&[], last) };
            return self.value;
        }
        self.adapts |= moment.shown;
        if !self.adapts {
            self.value = rule.snap(&self.measured, last);
            self.measured.clear();
            self.waited = 0.0;
        } else if moment.advanced && self.waited >= EXPOSURE_STEP - EXPOSURE_SLACK {
            self.value = rule.update(&self.measured, self.waited, last);
            self.measured.clear();
            // What is over, or was too early, counts for the next step, so that
            // a fast screen makes 60 a second; whole steps that were missed are
            // not made up for.
            self.waited = (self.waited - EXPOSURE_STEP) % EXPOSURE_STEP;
        }
        self.value
    }
}

/// The frame that asks for everything a world can draw, and the images no draw
/// of it binds.
pub struct WarmFrame {
    pub frame: ViewFrame,
    pub images: Vec<(MaterialTexture, TextureKind)>,
}

/// A warm frame as long as what it was made from stands.
pub(crate) struct KeptWarmFrame {
    /// `RenderWorld`'s count of edits.
    pub edits: u64,
    pub color: Option<DebugColor>,
    pub caps: GraphCaps,
    pub frame: Arc<WarmFrame>,
}

/// Everything `prepare` needs, detached from the world's owner. `Send + Sync`:
/// it sits in a paint callback.
pub struct FramePacket {
    pub view: ViewId,
    pub owner: OwnerId,
    pub frame: Arc<ViewFrame>,
    pub warm: Option<Arc<WarmFrame>>,
    pub assets: Arc<LevelAssets>,
    pub instances: Arc<InstanceTable>,
    pub objects: Arc<ObjectStates>,
    pub dynamic: Arc<DynamicMeshes>,
    pub overlay: Arc<OverlayInput>,
    pub labels: Option<Arc<ProbeRequest>>,
    pub feedback: Arc<ViewFeedback>,
}

/// GPU to CPU, one per view: written by `ViewportResources::prepare`, taken by
/// the next `view_frame` and by the app's cards.
#[derive(Default)]
pub struct ViewFeedback(Mutex<ViewReport>);

impl ViewFeedback {
    pub fn read<R>(&self, f: impl FnOnce(&ViewReport) -> R) -> R {
        f(&self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn write<R>(&self, f: impl FnOnce(&mut ViewReport) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[derive(Default)]
pub struct ViewReport {
    pub world: Option<WorldId>,
    pub gate: GateReport,
    pub problem: Option<ViewProblem>,
    pub stats: FrameStats,
    /// The app must draw another frame though nothing moved (loading, settling
    /// exposure, queries pending).
    pub wants_frame: bool,
    pub labels: Vec<LabelVisibility>,
    /// Brightness of drawn pictures, oldest first. The next `view_frame` takes
    /// them out.
    pub(crate) measured: Vec<Measured>,
    pub(crate) completed: Option<(WorldId, PreviousView)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewProblem {
    /// Drawn without something. The picture is shown.
    Partial(String),
    /// Nothing of this world can be drawn in this view; another world or size
    /// may work.
    Fatal(String),
    /// The device has no memory after everything unused was freed and two
    /// tries. Cleared by a resize, a closed tab or a changed budget; then tried
    /// again.
    OutOfMemory(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Counts its steps, one stop each.
    #[derive(Default)]
    struct Steps(f32);

    impl ExposureRule for Steps {
        fn update(&mut self, _measured: &[Measured], _dt: f32, _camera_effects: &GameView) -> ExposureValue {
            self.0 += 1.0;
            ExposureValue { value: self.0.exp2(), stops: self.0, settled: true }
        }

        fn snap(&mut self, measured: &[Measured], _camera_effects: &GameView) -> ExposureValue {
            ExposureValue { value: 1.0, stops: 0.0, settled: !measured.is_empty() }
        }
    }

    struct Clock {
        start: Instant,
        view: GameView,
    }

    impl Clock {
        fn new() -> Self {
            Self { start: Instant::now(), view: GameView::Halo3(Box::default()) }
        }

        fn at(&self, seconds: f64, shown: bool) -> ExposureMoment<'_> {
            ExposureMoment { now: self.start + Duration::from_secs_f64(seconds), shown, advanced: true, measured: Vec::new(), studio: None, last: Some(&self.view) }
        }
    }

    /// A screen of any speed: one step a frame at 60, none more on a faster one,
    /// and a slow frame does not catch up.
    #[test]
    fn exposure_takes_at_most_one_step_a_frame_and_a_sixtieth() {
        let clock = Clock::new();
        let steps = |frames: usize, rate: f64| {
            let mut exposure = ViewExposure::new(Some(Box::new(Steps::default())));
            (0..=frames).for_each(|frame| {
                exposure.step(clock.at(frame as f64 / rate + 1e-3 * (frame % 2) as f64, true));
            });
            exposure.value.stops
        };
        assert!((59.0..=60.0).contains(&steps(60, 60.0)), "a second at 60 frames");
        assert!((59.0..=60.0).contains(&steps(240, 240.0)), "a second at 240 frames");
        assert_eq!(steps(10, 10.0), 10.0, "a second at 10 frames");
    }

    #[test]
    fn exposure_does_not_advance_while_a_picture_is_held() {
        let clock = Clock::new();
        let mut exposure = ViewExposure::new(Some(Box::new(Steps::default())));
        exposure.step(clock.at(0.0, true));
        assert_eq!(exposure.step(ExposureMoment { advanced: false, ..clock.at(0.1, true) }).stops, 0.0);
        assert_eq!(exposure.step(clock.at(0.2, true)).stops, 1.0);
    }

    #[test]
    fn exposure_jumps_until_the_view_is_shown() {
        let clock = Clock::new();
        let mut exposure = ViewExposure::new(Some(Box::new(Steps::default())));
        assert!(!exposure.step(ExposureMoment { last: None, ..clock.at(0.0, false) }).settled, "no camera effects yet");
        assert!(!exposure.step(clock.at(0.1, false)).settled, "nothing measured yet");
        let measured = vec![Measured { intensity: 0.5, at: 0.0 }];
        assert!(exposure.step(ExposureMoment { measured, ..clock.at(0.2, false) }).settled);
        assert_eq!(exposure.step(clock.at(0.3, true)).stops, 1.0, "shown: a step");
        assert_eq!(exposure.step(clock.at(0.4, false)).stops, 2.0, "a new device does not start the eye again");
    }

    #[test]
    fn a_game_without_a_rule_and_a_held_exposure_are_settled() {
        let clock = Clock::new();
        let mut exposure = ViewExposure::new(None);
        assert_eq!(exposure.step(clock.at(0.0, false)), ExposureValue::NONE);
        let by_hand = ExposureMoment { studio: Some(StudioExposure::Stops(1.0)), ..clock.at(0.0, false) };
        assert_eq!(exposure.step(by_hand), ExposureValue { value: 2.0, stops: 1.0, settled: true });
        let mut metered = ViewExposure::new(Some(Box::new(Steps::default())));
        metered.step(clock.at(0.0, true));
        let last = metered.step(clock.at(1.0, true));
        assert_eq!(metered.held().step(clock.at(2.0, true)), last, "a snapshot keeps the pane's");
    }

    /// Sapien's order of the two filters: a selected object shows though its
    /// type is hidden.
    #[test]
    fn only_selected_wins_over_hidden_types() {
        let placed = ObjectOrigin::Placed { created: 0, placement: 0 };
        let hidden = Out { hidden: &[ObjectType::Vehicle], left_out: &[] };
        let shows = |origin, only| shows_row(origin, hidden.leaves_out(ObjectType::Vehicle, ObjectIndex(2)), 7, only);
        assert!(!shows(placed, None));
        assert!(shows(placed, Some(&[3, 7])));
        assert!(!shows(placed, Some(&[3])));
        assert!(shows(ObjectOrigin::Sky { index: 0 }, Some(&[])), "the sky is no item");
        assert!(shows(ObjectOrigin::Made, None), "a flock member has no placement whose type counts");
        assert!(!shows(ObjectOrigin::Made, Some(&[3])));
    }

    /// An object left out by itself goes as a hidden type does, its type
    /// and the others' aside, and a selected one still shows.
    #[test]
    fn an_object_left_out_goes_by_itself() {
        let placed = ObjectOrigin::Placed { created: 0, placement: 0 };
        let out = Out { hidden: &[], left_out: &[ObjectIndex(2), ObjectIndex(5)] };
        assert!(out.leaves_out(ObjectType::Scenery, ObjectIndex(5)));
        assert!(!out.leaves_out(ObjectType::Scenery, ObjectIndex(3)), "another of its type stays");
        assert!(!shows_row(placed, out.leaves_out(ObjectType::Scenery, ObjectIndex(2)), 7, None));
        assert!(shows_row(placed, out.leaves_out(ObjectType::Scenery, ObjectIndex(2)), 7, Some(&[7])), "only wins");
        assert!(shows_row(ObjectOrigin::Made, true, 7, None), "a flock member isn't a placement");
    }

    #[test]
    fn a_whole_picture_releases_the_warm_cache_without_another_frame() {
        use crate::render::render_scene::Scene;

        let world = RenderWorld::of_scene(None, Scene::default());
        let mut state = ViewState::new(ViewId(1), OwnerId(1), &world);
        let caps = GraphCaps {
            backend: wgpu::Backend::Metal,
            hdr: wgpu::TextureFormat::Rgba16Float,
            depth: wgpu::TextureFormat::Depth32Float,
            size: [64, 64],
            unorm16: false,
            packed_hdr: false,
            transient: false,
            view_formats: false,
            uniform_limit: 65536,
            max_volume: 2048,
        };
        let input = ViewInput {
            view: View::default(),
            layers: LevelLayers::ALL_ON,
            color: None,
            all_clusters: false,
            app_frame: 1,
            overlay: Arc::default(),
            labels: None,
            hidden: Arc::default(),
            left_out: Arc::default(),
            only: None,
            studio: None,
        };
        let warm = world.warm_frame(&mut state, &input, &caps).expect("a warm frame");
        let weak = Arc::downgrade(&warm);
        drop(warm);
        assert!(!state.retire_finished_warm_frame());
        assert!(weak.upgrade().is_some(), "an unfinished view can still reuse its warm frame");

        state.feedback.write(|report| report.gate.shown = true);
        assert!(state.retire_finished_warm_frame());
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn a_packet_goes_to_the_thread_that_paints() {
        fn is_send_and_sync<T: Send + Sync>() {}
        is_send_and_sync::<FramePacket>();
        fn is_send<T: Send>() {}
        is_send::<ViewState>();
    }
}
