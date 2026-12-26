//! How one game makes a frame: what a game's frame answers ([`GameFrame`]) and
//! what a feature of it adds ([`FrameFeature`]).
//!
//! The renderer never asks which game it draws. A world holds its game's frame
//! in a box; the frame holds a list of features (shadows, water, fog, bloom),
//! and each feature gives stages with a slot. The slots of a game are its
//! recipe: they alone decide the order of the stages.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::render::camera_fx_settings::Measured;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_fog_halo2::OwnedSkies;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::CameraClusterState;

use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::StageId;
use crate::render::render_layer_filter::AvailableLayers;
use crate::render::render_scene_patch::{EditReport, WorldEditor};
use crate::render::render_stages::{DrawOrder, FrameDesc, FullScreenShader, FullScreenStage, StageDesc, StageKind, StageView, TargetDesc};
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_world::{SimWorld, WorldMoment, WorldRef};
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState, ViewInput};
use crate::render_methods::render_method_submit::MaterialTexture;

/// What differs in type between the five game frames.
pub trait FrameGame: Send + Sync + 'static {
    /// The recipe: the places a stage can take, in order
    /// ([`render_frame_slots`](crate::render::render_frame_slots)).
    type Slot: Copy + Ord + std::fmt::Debug + Send + Sync;
    /// View values every feature of the game writes and every material reads.
    type View: Default + Send + Sync;
    /// What the game keeps per view.
    type ViewState: Default + Send;
}

/// One game's frame: Halo CE; Halo 2; Halo 3 with ODST; Reach; Halo 4 with Halo
/// 2 Anniversary; and the plain look. Every method takes the world by
/// reference, never the whole `RenderWorld`.
pub trait GameFrame: Send + Sync {
    /// Advance the game's features. The objects and the effects of `sim` were
    /// stepped before.
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld);
    /// Halo 2: the clusters that own a sky one of `eyes` sees. `eyes`: where each
    /// view stands and in which cluster, `None` outside the map.
    fn owned_skies(&self, _eyes: &[([f32; 3], Option<ClusterReference>)]) -> OwnedSkies {
        OwnedSkies::default()
    }
    /// What the camera sees: the walk through the level, then what is the
    /// game's own. `state`: the level of detail of objects is chosen here and
    /// remembers the last frame's.
    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, state: &mut GameViewState) -> VisibleLevel;
    /// The view's values. Features run in list order.
    fn view(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, state: &mut GameViewState, exposure: ExposureValue) -> GameView;
    /// Targets, and stages in recipe order.
    fn frame(&self, cx: &FrameContext<'_>) -> FrameDesc;
    /// As [`Self::frame`], with everything the world can ever draw, and the
    /// images no draw of it binds.
    fn warm(&self, cx: &FrameContext<'_>, images: &mut dyn FnMut(MaterialTexture, TextureKind)) -> FrameDesc;
    /// The rule that turns measurements into exposure; `None`: the game has
    /// none (Halo CE, Halo 2).
    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>>;
    fn new_view_state(&self) -> GameViewState;
    /// Turns changes of the scenario or of a tag into edits on a worker.
    /// `None`: nothing can be edited in place.
    fn editor(&self) -> Option<Arc<dyn WorldEditor>>;
    /// What the layer menu may list for this world.
    fn layers(&self) -> AvailableLayers;
    /// After the table changed: features drop or rebuild what they hold of the
    /// touched rows.
    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport);
    fn notes(&self) -> Vec<String>;
}

/// One feature of one game's frame (shadows, water, fog, bloom, flares). A
/// feature that serves several games implements it once per game type. Default
/// bodies do nothing.
pub trait FrameFeature<G: FrameGame>: Send + Sync {
    fn step(&mut self, _cx: &StepContext<'_>, _sim: &mut SimWorld) {}
    fn view(&self, _cx: &ViewContext<'_>, _state: &mut G::ViewState, _out: &mut G::View) {}
    fn targets(&self, _cx: &FrameContext<'_>, _out: &mut Vec<TargetDesc>) {}
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<G>);
    /// Override when a view's choice hides draws (chosen lights, casters,
    /// imposters).
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<G>) {
        self.stages(cx, out)
    }
    fn images(&self, _cx: &FrameContext<'_>, _visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {}
    fn edited(&mut self, _cx: &StepContext<'_>, _edit: &EditReport) {}
}

/// Stages with their places.
pub struct StageList<G: FrameGame>(Vec<(G::Slot, StageDesc)>);

impl<G: FrameGame> Default for StageList<G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G: FrameGame> StageList<G> {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn push(&mut self, slot: G::Slot, stage: StageDesc) {
        self.0.push((slot, stage));
    }

    pub(crate) fn find_mut(&mut self, wanted: impl Fn(&StageDesc) -> bool) -> Option<&mut StageDesc> {
        self.0.iter_mut().map(|(_, stage)| stage).find(|stage| wanted(stage))
    }

    pub(crate) fn has_stage(&self, id: StageId) -> bool {
        self.0.iter().any(|(_, stage)| stage.id == id)
    }

    /// The stages by slot, in push order inside a slot. A full-screen stage that
    /// repeats the one before it goes: it would write the same picture again
    /// (the variants a loading frame asks for are often alike).
    pub fn finish(self) -> Vec<StageDesc> {
        let mut placed = self.0;
        placed.sort_by_key(|(slot, _)| *slot);
        let mut folded = vec![false; placed.len()];
        for from in 0..placed.len() {
            let (slot, stage) = &placed[from];
            let StageKind::Draw(draw) = &stage.kind else { continue };
            if stage.id != StageId::Transparents || stage.clear.is_some() || draw.state_override.is_some()
                || draw.overrides.is_some() || draw.select.tags != Default::default() || draw.effects.is_empty()
            {
                continue;
            }
            let into = placed.iter().rposition(|(candidate_slot, candidate)| {
                candidate_slot == slot && candidate.id == stage.id && candidate.targets == stage.targets
                    && candidate.depth_read_only == stage.depth_read_only
                    && candidate.content == stage.content
                    && candidate.scissor == stage.scissor && same_view(candidate.view.as_ref(), stage.view.as_ref())
                    && matches!(&candidate.kind, StageKind::Draw(draw) if draw.select.tags != Default::default()
                        && draw.state_override.is_none()
                        && matches!(draw.order, DrawOrder::BackToFront | DrawOrder::Halo2Transparents))
            });
            let Some(into) = into else { continue };
            let StageKind::Draw(source) = &mut placed[from].1.kind else { continue };
            let effects = std::mem::take(&mut source.effects);
            let copies = std::mem::take(&mut source.copy_before);
            let reads = std::mem::take(&mut placed[from].1.reads);
            let target = &mut placed[into].1;
            let StageKind::Draw(draw) = &mut target.kind else { continue };
            draw.effects.extend(effects);
            for copy in copies {
                if !draw.copy_before.contains(&copy) {
                    draw.copy_before.push(copy);
                }
            }
            for read in reads {
                if !target.reads.contains(&read) {
                    target.reads.push(read);
                }
            }
            folded[from] = true;
        }
        let mut stages: Vec<StageDesc> = Vec::with_capacity(placed.len());
        for ((_, stage), folded) in placed.into_iter().zip(folded) {
            if !folded && !stages.last().is_some_and(|before| repeats(before, &stage)) {
                stages.push(stage);
            }
        }
        stages
    }
}

/// Whether `stage` writes again exactly what `before` wrote. One that blends
/// adds to it, so it never does.
fn repeats(before: &StageDesc, stage: &StageDesc) -> bool {
    let (StageKind::FullScreen(first), StageKind::FullScreen(second)) = (&before.kind, &stage.kind) else { return false };
    before.state.is_none()
        && stage.state.is_none()
        && same_shader(first, second)
        && first.constants.as_deref() == second.constants.as_deref()
        && before.targets == stage.targets
        && before.color_mip == stage.color_mip
        && before.reads == stage.reads
        && before.clear == stage.clear
        && before.scissor == stage.scissor
        && before.depth_read_only == stage.depth_read_only
        && same_view(before.view.as_ref(), stage.view.as_ref())
}

fn same_shader(first: &FullScreenStage, second: &FullScreenStage) -> bool {
    match (&first.shader, &second.shader) {
        (FullScreenShader::Pass(a), FullScreenShader::Pass(b)) => a.id() == b.id(),
        (FullScreenShader::Pass(a), FullScreenShader::One(b)) | (FullScreenShader::One(b), FullScreenShader::Pass(a)) => a.id() == *b,
        (FullScreenShader::One(first), FullScreenShader::One(second)) => first == second,
        (FullScreenShader::ByHdr { rgba, packed, .. }, FullScreenShader::ByHdr { rgba: other_rgba, packed: other_packed, .. }) => {
            rgba == other_rgba && packed == other_packed
        }
        (FullScreenShader::One(_) | FullScreenShader::Pass(_), FullScreenShader::ByHdr { .. })
        | (FullScreenShader::ByHdr { .. }, FullScreenShader::One(_) | FullScreenShader::Pass(_)) => false,
    }
}

fn same_view(first: Option<&Arc<StageView>>, second: Option<&Arc<StageView>>) -> bool {
    match (first, second) {
        (None, None) => true,
        (Some(first), Some(second)) => Arc::ptr_eq(first, second),
        (Some(_), None) | (None, Some(_)) => false,
    }
}

/// While the world advances.
pub struct StepContext<'a> {
    pub world: WorldRef<'a>,
    pub moment: &'a WorldMoment,
    /// Every view that will be drawn this app frame, the focused one first.
    pub views: &'a [View],
}

/// While the values of one view are worked out.
pub struct ViewContext<'a> {
    /// Film grain follows pictures shown by this pane, independent of UI ticks.
    pub grain_frame: u32,
    pub world: WorldRef<'a>,
    pub sim: &'a SimWorld,
    pub input: &'a ViewInput,
    pub time: f64,
    pub dt: f32,
    /// What [`GameFrame::visible`] returned for this frame; `None` only inside
    /// it.
    pub visible: Option<&'a VisibleLevel>,
    pub exposure: ExposureValue,
}

/// While the stages of one view are listed.
pub struct FrameContext<'a> {
    pub world: WorldRef<'a>,
    pub sim: &'a SimWorld,
    pub input: &'a ViewInput,
    pub visible: &'a VisibleLevel,
    pub game: &'a GameView,
    pub exposure: ExposureValue,
    /// As shaders read it, `ViewFrame::time`.
    pub time: f32,
    pub caps: &'a GraphCaps,
}

/// How a game turns the measured brightness of its pictures into exposure.
pub trait ExposureRule: Send {
    /// One step, of the same size in every game. Called at most once per drawn
    /// frame and once per 1/60 s of real time, never several times to catch up,
    /// also while the clock is paused. `measured` in drawing order, empty when
    /// none arrived. `dt`: time since the last step, for tests and logs; no rule
    /// multiplies by it.
    fn update(&mut self, measured: &[Measured], dt: f32, camera_effects: &GameView) -> ExposureValue;
    /// Before the view is shown: jump to the converged value and say whether it
    /// is reached ([`ExposureValue::settled`]).
    fn snap(&mut self, measured: &[Measured], camera_effects: &GameView) -> ExposureValue;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::PassState;
    use crate::render::render_frame_ids::{StageId, TargetId};
    use crate::render::render_stages::{TargetRef, TargetSet};
    use blam_shade::stage::ShaderId;

    struct Game;

    impl FrameGame for Game {
        type Slot = u8;
        type View = ();
        type ViewState = ();
    }

    fn screen(from: TargetId, to: TargetRef, exposure: f32) -> StageDesc {
        let stage = FullScreenStage { shader: FullScreenShader::One(ShaderId(1)), constants: Some(Arc::from([[exposure; 4]])) };
        StageDesc {
            targets: TargetSet { color: vec![to], depth: None, inputs: vec![TargetRef::Frame(from)] },
            ..StageDesc::full_screen(StageId::BloomBlurAcross, stage)
        }
    }

    #[test]
    fn slots_order_and_pushes_keep_theirs() {
        let mut list = StageList::<Game>::new();
        list.push(3, StageDesc::clear(StageId::Gamma));
        list.push(1, StageDesc::clear(StageId::Sky));
        list.push(3, StageDesc::clear(StageId::Fxaa));
        list.push(1, StageDesc::clear(StageId::Albedo));
        let ids: Vec<StageId> = list.finish().iter().map(|stage| stage.id).collect();
        assert_eq!(ids, [StageId::Sky, StageId::Albedo, StageId::Gamma, StageId::Fxaa]);
    }

    /// Only a stage that repeats its neighbor goes: a second turn of a blur
    /// between two targets, other constants and a stage that blends stay.
    #[test]
    fn a_repeated_full_screen_stage_goes() {
        let there = || screen(TargetId::BloomSmall, TargetRef::Frame(TargetId::BloomSmallScratch), 1.0);
        let back = || screen(TargetId::BloomSmallScratch, TargetRef::Frame(TargetId::BloomSmall), 1.0);
        let blended = || StageDesc { state: Some(PassState::default()), ..there() };
        let count = |stages: Vec<StageDesc>| {
            let mut list = StageList::<Game>::new();
            stages.into_iter().for_each(|stage| list.push(0, stage));
            list.finish().len()
        };
        assert_eq!(count(vec![there(), there()]), 1);
        assert_eq!(count(vec![there(), back(), there(), back()]), 4);
        assert_eq!(count(vec![there(), screen(TargetId::BloomSmall, TargetRef::Frame(TargetId::BloomSmallScratch), 2.0)]), 2);
        assert_eq!(count(vec![blended(), blended()]), 2);
    }

    /// The warm frame of kit levels: what the loading pass asks for.
    mod kit {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_tags::game::GameId;

        use crate::harness::world_shot::{WorldShot, graph_caps, new_view};
        use crate::render::render_frame_ids::StageId;

        const SIZE: [u32; 2] = [640, 360];

        fn ids(stages: &[crate::render::render_stages::StageDesc]) -> Vec<StageId> {
            stages.iter().map(|stage| stage.id).collect()
        }

        /// The stage ids of the warm frame, and of the frames from the opening
        /// place turned to eight headings.
        fn warm_and_turned(game: GameId, scenario: &str) -> Option<(Vec<StageId>, Vec<Vec<StageId>>)> {
            let mut shot = WorldShot::level(game, scenario, None)?;
            let rules = GameRules::of(shot.preview.world.assets.game).camera;
            let opening = shot.opening_camera();
            let warm = {
                let world = &shot.preview.world;
                let input = shot.input(opening.view(rules, SIZE));
                let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, SIZE)).expect("a warm frame");
                ids(&warm.frame.stages.stages)
            };
            let turned = (0..8).map(|step| {
                let camera = FlyingCamera { yaw: opening.yaw + step as f32 * std::f32::consts::FRAC_PI_4, ..opening };
                let input = shot.input(camera.view(rules, SIZE));
                ids(&shot.frame(&input).stages.stages)
            }).collect();
            Some((warm, turned))
        }

        /// A camera draws the sky, detail objects, weather and fog screen of
        /// where it stands. The loading pass asks for every one that any
        /// heading draws, so turning around compiles nothing.
        #[test]
        fn ce_preload_lists_what_the_camera_chooses_from() {
            let chosen = [StageId::Sky, StageId::DetailObjects, StageId::Weather, StageId::FogScreen];
            let Some((warm, turned)) = warm_and_turned(GameId::HaloCe, r"levels\a30\a30") else { return };
            assert!(turned.iter().any(|frame| frame.contains(&StageId::Sky)), "a30: no heading draws the sky");
            for id in chosen {
                if turned.iter().any(|frame| frame.contains(&id)) {
                    assert!(warm.contains(&id), "a30: a camera draws {id:?}, and the warm frame does not ask for it");
                }
            }
        }

        /// Midship places no weather (its scenario names no weather system),
        /// so its warm frame asks for no weather stage. The control: Lockout's
        /// weather system makes the warm frame ask for its weather.
        #[test]
        fn h2_preload_leaves_out_what_the_level_lacks() {
            let weather = [StageId::Weather, StageId::WeatherPlates];
            if let Some((warm, _)) = warm_and_turned(GameId::Halo2, r"scenarios\multi\midship\midship") {
                assert!(!warm.iter().any(|id| weather.contains(id)), "midship: the warm frame asks for weather it lacks: {warm:?}");
            }
            if let Some((warm, _)) = warm_and_turned(GameId::Halo2, r"scenarios\multi\lockout\lockout") {
                assert!(warm.iter().any(|id| weather.contains(id)), "lockout: the warm frame asks for no weather: {warm:?}");
            }
        }
    }
}
