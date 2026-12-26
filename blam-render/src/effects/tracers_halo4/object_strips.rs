//! Native trail submission for levels and object previews. Both read the
//! world's live volumes and tracers, including attachments restarted by an
//! effect function. The kit shader expands their packed profile rows.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::effects::effect_world::RunningPart;
use blam_sim::effects::light_volumes::{LightVolumeDefinition, VolumeFrame};
use blam_sim::effects::particles::shader::SpriteShader;
use blam_sim::effects::tracer_properties_halo4::{RANDOM_U_OFFSET, RANDOM_V_OFFSET};
use blam_sim::effects::tracers_halo4::{TracerElement, TracerElementFrame, percentile_step};
use blam_sim::game::game_rules::GameRules;
use blam_sim::render::render_cameras::FirstPersonProjection;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{Plane, SphereTest, minus, sphere_test, unit_or_unchanged};

use crate::effects::effect_feed::{DefinitionId, EffectStage, carried_shown, kept_by_stored_pvs, stage_with_effects};
use crate::gpu_particle::light_volume_gpu_halo4::pack_profile_state;
use crate::gpu_particle::particle_emitter_gpu_halo4::{
    EffectBatch, EffectRoute, NativeConstants, NativeEffect, billboard_indices, model_indices,
    native_instance, owner_shown, part_seen, sort_key, storage_of,
};
use crate::gpu_particle::tracer_gpu_halo4::pack_profile;
use crate::gpu_particle::trail_material::{PROFILES, ProfileArena, ROWS, TrailSource, scalar, strip_rows, xyz};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{StageDesc, StageView, TargetRef, TargetSet};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::views::game_views::Halo4Game;
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::material_build::SurfaceInputs;
use crate::render_methods::render_method_submit::StorageData;

const STRIP_HEADER: usize = ROWS;

#[derive(Clone)]
pub struct H4Trails {
    looks: HashMap<(DefinitionId, TrailSource), TrailDraw>,
}

#[derive(Clone, Copy)]
struct TrailDraw {
    instance: u32,
    route: EffectRoute,
}

/// The passes of a frame that draw strips.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StripPass {
    Transparents,
    Distortion,
    FirstPerson,
}

impl StripPass {
    /// Whether it draws an element that is or is not a distortion, of a system
    /// that asks for the first-person pass or not (Halo 4 Sapien `0x1409BF380`
    /// and `0x1409BF100`, Halo 2 Anniversary `0x1409BD920`). A distortion of a
    /// system that asks is drawn by none.
    fn draws(self, first_person: bool, distortion: bool) -> bool {
        first_person == (self == Self::FirstPerson) && distortion == (self == Self::Distortion)
    }
}

/// The transparents once more after the distortion, sorted among themselves,
/// against the depth of the scene and through `own`'s projection. An object
/// page looks through no game camera (`own` is `None`) and keeps its view's.
fn first_person_stage(own: Option<View>, batch: Arc<EffectStage>) -> StageDesc {
    let hdr = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let mut stage = transparents_stage(StageId::FirstPersonEffects, hdr, TRANSPARENT_ENTRY);
    stage.view = own.map(|view| Arc::new(StageView { view, visible: None, viewport: None }));
    stage_with_effects(stage, batch)
}

/// The view of the first-person pass over a level.
fn first_person_view(cx: &FrameContext<'_>) -> Option<View> {
    if cx.input.studio.is_some() {
        return None;
    }
    let game = cx.world.assets.game?;
    Some(FirstPersonProjection::of(game)?.view(GameRules::of(Some(game)).camera, &cx.input.view))
}

/// Whether the view's stored PVS keeps a tracer. Every tracer belongs to an
/// effect (one without is dead, Halo 4 Sapien 0x14064CE43) and stops with it: a
/// connected one is no longer drawn (0x1409BEB7A) and a trailing one leaves no
/// more profiles (0x1409BEBD0). The PVS row stops a looping effect too
/// ([`in_stored_pvs`](crate::effects::effect_feed::in_stored_pvs) says how), so
/// a tracer goes by the row as the light volumes do. A view without a row
/// leaves it to the frustum.
fn tracer_in_pvs<D>(game: &GameView, part: &RunningPart<'_, D>) -> bool {
    kept_by_stored_pvs(game, part.pvs_location()).unwrap_or(true)
}

impl H4Trails {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if !matches!(cx.known_game()?, GameId::Halo4 | GameId::Halo2Amp) {
            return Ok(None);
        }
        let runnable = cx.effects.runnable();
        let mut looks = HashMap::new();
        let mut attempted = HashSet::new();
        let mut add = |shader: &Arc<SpriteShader>, source: TrailSource| {
            let key = (DefinitionId::of(shader), source);
            if !attempted.insert(key.clone()) {
                return;
            }
            let (kind, constants) = match source {
                TrailSource::Volume => (NativeEffect::Volume, volume_constants()),
                TrailSource::PointToPoint | TrailSource::Trail => (NativeEffect::Tracer, tracer_constants()),
            };
            let route = route(shader);
            match native_instance(cx, sink, shader, kind, route, constants, SurfaceInputs::default()) {
                Ok(slot) => {
                    looks.insert(key, TrailDraw { instance: slot, route });
                }
                Err(error) => cx.note(format!("Halo 4 {source:?} material: {error}")),
            }
        };
        for definition in &runnable.volumes {
            for definition in LightVolumeDefinition::elements(definition) {
                if let LightVolumeDefinition::Later(volume) = &**definition {
                    add(&volume.shader, TrailSource::Volume);
                }
            }
        }
        for definition in &runnable.tracers {
            let source = tracer_source(definition.point_to_point);
            for element in &definition.tracers {
                if element.most_profiles > 0 && element.strips() > 0 {
                    add(&element.shader, source);
                }
            }
        }
        Ok((!looks.is_empty()).then_some(Self { looks }))
    }

    fn instance(&self, shader: &Arc<SpriteShader>, source: TrailSource) -> Option<u32> {
        self.looks.get(&(DefinitionId::of(shader), source)).map(|draw| draw.instance)
    }

    fn gather(&self, cx: &FrameContext<'_>, pass: StripPass) -> (EffectBatch, StorageData) {
        let view = &cx.input.view;
        let frustum = view.frustum();
        let effects = &cx.sim.effects;
        let mut arena = ProfileArena::default();
        let mut batch = EffectBatch::default();
        for part in effects.volumes.parts() {
            let LightVolumeDefinition::Later(definition) = &**part.definition else { continue };
            let Some(instance) = self.instance(&definition.shader, TrailSource::Volume) else { continue };
            if !pass.draws(false, definition.shader.distortion.is_some()) || !owner_shown(cx, part.now.object) || sphere_test(&frustum, &part.bounds) == SphereTest::Outside || !part_seen(cx, &part) {
                continue;
            }
            let Some(frame) = effects.volumes.frame(part.key, view) else { continue };
            let profiles = frame.states.len().min(PROFILES);
            if profiles == 0 {
                continue;
            }
            #[cfg(test)]
            crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Volume, part.key);
            let base_row = arena.append(frame.states.iter().take(profiles).map(pack_profile_state));
            let rows = volume_rows(base_row, &frame);
            let sort = sort_key(view, definition.shader.sort_layer, definition.sort.offset(), frame.origin);
            batch.add(instance, sort, part.now.object, rows, billboard_indices(profiles as u32));
        }
        for part in effects.tracers.parts() {
            let source = tracer_source(part.definition.point_to_point);
            if !owner_shown(cx, part.now.object) || !carried_shown(cx.input, cx.world.objects, part.now.object) || !tracer_in_pvs(cx.game, &part) {
                continue;
            }
            let Some(frame) = effects.tracers.frame(part.key, view) else { continue };
            for element in &frame.elements {
                let Some(definition) = part.definition.tracers.get(usize::from(element.element)) else { continue };
                let Some(instance) = self.instance(&definition.shader, source) else { continue };
                if !pass.draws(part.definition.first_person_pass, definition.shader.distortion.is_some()) {
                    continue;
                }
                let capacity = definition.most_profiles.clamp(0, PROFILES as i32) as usize;
                if !tracer_seen(&frustum, element) {
                    continue;
                }
                let (profiles, padding) = tracer_profiles(element, capacity, source);
                let count = profiles.len().saturating_sub(usize::from(padding));
                if count < 2 || definition.strips() == 0 {
                    continue;
                }
                #[cfg(test)]
                crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Tracer, part.key);
                let first = profile_place(&profiles[0]);
                let last = profile_place(&profiles[count - 1]);
                let origin = [part.now.frame[9], part.now.frame[10], part.now.frame[11]];
                let direction = unit_or_unchanged(minus(last, first));
                let base_row = arena.append(profiles.iter().copied());
                let rows = tracer_rows(base_row, profiles.len(), definition, element, origin, direction);
                let sort = sort_key(view, definition.shader.sort_layer, definition.sort.offset(), origin);
                batch.add(instance, sort, part.now.object, rows, tracer_indices(definition.strips(), count as u32, padding));
            }
        }
        (batch, storage_of(&arena.words))
    }

    /// Appended to the one distortion map before its copy and apply.
    pub(crate) fn distortion(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        let (batch, storage) = self.gather(cx, StripPass::Distortion);
        batch.stage(cx, storage)
    }

    fn warm_route(&self, cx: &FrameContext<'_>, route: EffectRoute) -> Option<Arc<EffectStage>> {
        EffectBatch::warm_stage(cx, self.looks.values().filter(|draw| draw.route == route).map(|draw| draw.instance))
    }

    pub(crate) fn warm_distortion(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        self.warm_route(cx, EffectRoute::Distortion)
    }

    pub(crate) fn has_distortion(&self) -> bool {
        self.looks.values().any(|draw| draw.route == EffectRoute::Distortion)
    }
}

fn tracer_source(point_to_point: bool) -> TrailSource {
    if point_to_point { TrailSource::PointToPoint } else { TrailSource::Trail }
}

fn route(shader: &SpriteShader) -> EffectRoute {
    if shader.distortion.is_some() { EffectRoute::Distortion } else { EffectRoute::Sorted }
}

impl LayerOutput for H4Trails {
    fn rebase(&mut self, at: SceneBase) {
        for draw in self.looks.values_mut() {
            draw.instance += at.instance;
        }
    }
}

impl FrameFeature<Halo4Game> for H4Trails {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let (batch, storage) = self.gather(cx, StripPass::Transparents);
        batch.push(cx, out, EffectRoute::Sorted, storage);
        let (batch, storage) = self.gather(cx, StripPass::FirstPerson);
        if let Some(batch) = batch.stage(cx, storage) {
            out.push(Halo4Slot::FirstPersonEffects, first_person_stage(first_person_view(cx), batch));
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(batch) = self.warm_route(cx, EffectRoute::Sorted) {
            EffectRoute::Sorted.push(out, batch);
        }
    }
}

fn constants_for(strip: &str, overall: &str, members: &[&str], inputs: usize) -> NativeConstants {
    let mut constants = NativeConstants::empty();
    constants.draw.push((format!("{strip}.row"), 0..ROWS));
    for row in 0..ROWS {
        constants.row(format!("{strip}.row[{row}]"), row);
    }
    for (index, &member) in members.iter().enumerate() {
        constants.row(format!("{overall}.{member}"), STRIP_HEADER + index);
    }
    for index in 0..inputs {
        constants.row(format!("{overall}.inputs[{index}].value"), STRIP_HEADER + members.len() + index);
    }
    constants
}

fn volume_constants() -> NativeConstants {
    constants_for("vs_lightVolumeStrip", "vs_lightVolumeOverallState", &[
        "appearanceFlags", "brightnessRatio", "offset", "numProfiles", "profileDistance", "profileLength", "origin", "direction",
    ], 10)
}

fn volume_rows(base: u32, frame: &VolumeFrame) -> Vec<[f32; 4]> {
    let mut rows: Vec<_> = strip_rows(base).collect();
    rows.extend([
        scalar(frame.appearance), scalar(frame.brightness_ratio), scalar(frame.offset), scalar(frame.profiles), scalar(frame.distance),
        scalar(frame.side_length), xyz(frame.origin), xyz(frame.direction),
    ]);
    // `frame.inputs[1]` already comes from the fractional game-time row of
    // S 0x140A5C890; the renderer never re-evaluates it at time zero.
    rows.extend(frame.inputs.map(scalar));
    rows
}

fn tracer_constants() -> NativeConstants {
    constants_for("vs_tracerStrip", "vs_tracerOverallState", &[
        "profileShape", "ngonSides", "appearanceFlags", "numProfiles", "percentileStep", "cappedLength", "offset",
        "localSpaceOffset_gameTime", "uvTilingRate", "uvScrollRate", "uvOffset", "origin", "direction",
        "fade._originRange_originCutoff_edgeRange_edgeCutoff",
    ], 18)
}

fn tracer_rows(base: u32, profiles: usize, tracer: &TracerElement, frame: &TracerElementFrame, origin: [f32; 3], direction: [f32; 3]) -> Vec<[f32; 4]> {
    let [u, v] = tracer.uv_tiling;
    let [scroll_u, scroll_v] = tracer.uv_scroll;
    let [seed_u, seed_v] = frame.state.tracer_seeds;
    let random = |flag, seed| if tracer.appearance & flag != 0 { seed } else { 0.0 };
    let mut rows: Vec<_> = strip_rows(base).collect();
    rows.extend([
        scalar(tracer.shape.shader_index()), scalar(tracer.ngon_sides as f32), scalar(tracer.appearance as f32), scalar(profiles as f32),
        scalar(percentile_step(frame.state.length, tracer.density.scalar(&frame.state))), scalar(frame.state.length), scalar(tracer.offset.scalar(&frame.state)),
        [0.0, 0.0, 0.0, frame.since.max(0.0)], [u, v, 0.0, 0.0], [scroll_u, scroll_v, 0.0, 0.0],
        [random(RANDOM_U_OFFSET, seed_u), random(RANDOM_V_OFFSET, seed_v), 0.0, 0.0], xyz(origin), xyz(direction), tracer.fade,
    ]);
    // State 8 is the fractional game clock (S 0x140A5CD60); the separate
    // gameTime lane above is the strip age used for UV scrolling.
    rows.extend((0..18).map(|index| scalar(if index == 1 { 0.0 } else { frame.state.of(index) })));
    rows
}

fn profile_place(state: &[u32; 16]) -> [f32; 3] {
    [state[0], state[1], state[2]].map(f32::from_bits)
}

/// The six planes against the tracer's own sphere, and no more (Halo 4 Sapien
/// 0x1409BF100, Halo 2 Anniversary 0x1409BD6A0).
fn tracer_seen(planes: &[Plane], frame: &TracerElementFrame) -> bool {
    sphere_test(planes, &frame.bounds) != SphereTest::Outside
}

fn tracer_profiles(frame: &TracerElementFrame, capacity: usize, source: TrailSource) -> (Vec<[u32; 16]>, bool) {
    let mut profiles: Vec<_> = frame.rows.iter().flatten().take(capacity).map(pack_profile).collect();
    let mut padding = false;
    if source == TrailSource::Trail && profiles.len() < capacity
        && let [.., before, last] = profiles.as_slice()
    {
        // Preserve the terminal tangent without submitting a triangle into a
        // dead profile. ProfileDirection looks one profile ahead of the end.
        let (before, last) = (profile_place(before), profile_place(last));
        let past = std::array::from_fn::<_, 3, _>(|axis| last[axis] + (last[axis] - before[axis]));
        let mut dead = [0u32; 16];
        dead[..3].copy_from_slice(&past.map(f32::to_bits));
        dead[3] = 1.0f32.to_bits();
        profiles.push(dead);
        padding = true;
    }
    (profiles, padding)
}

fn tracer_indices(strips: u32, profiles: u32, padding: bool) -> impl Iterator<Item = u32> {
    let visible_vertices = 2 * profiles;
    let shader_stride = visible_vertices + 2 * u32::from(padding);
    (0..strips).flat_map(move |strip| model_indices(1, visible_vertices).map(move |index| strip * shader_stride + index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::tracers_halo4::ProfileState;
    use blam_tags::math::real_math::BoundingSphere;
    use blam_tags::render_method::AlphaBlendMode;

    /// A system flagged for the first-person pass leaves the transparents for
    /// that pass, and its distortions are drawn nowhere (Halo 4 Sapien
    /// `0x1409BF380`, `0x1409BF100`).
    #[test]
    fn a_first_person_tracer_is_drawn_after_the_distortion_alone() {
        use crate::effects::effect_feed::EffectViewTerms;
        use crate::gpu_particle::particle_emitter_gpu_halo4::storage_of;
        use crate::render::render_stages::{DrawOrder, StageKind};
        use StripPass::{Distortion, FirstPerson, Transparents};
        let drawn = |first_person, distortion| {
            [Transparents, Distortion, FirstPerson].map(|pass| pass.draws(first_person, distortion))
        };
        assert_eq!(drawn(false, false), [true, false, false]);
        assert_eq!(drawn(false, true), [false, true, false]);
        assert_eq!(drawn(true, false), [false, false, true]);
        assert_eq!(drawn(true, true), [false; 3]);

        let batch = || Arc::new(EffectStage::new(Vec::new(), Vec::new(), storage_of(&[0u32; 4]), Arc::new(EffectViewTerms::default())));
        let own = View { fov_scale: 0.5, ..View::default() };
        let stage = first_person_stage(Some(own), batch());
        assert_eq!((stage.id, stage.targets.depth, stage.depth_read_only), (StageId::FirstPersonEffects, Some(TargetRef::Depth), true));
        assert_eq!(stage.targets.color, [TargetRef::Hdr]);
        assert_eq!(stage.view.as_ref().map(|view| view.view), Some(own));
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
        assert_eq!((draw.order, draw.effects.len()), (DrawOrder::BackToFront, 1));
        assert!(first_person_stage(None, batch()).view.is_none(), "an object page keeps its view");
    }

    /// A tracer goes with its hidden effect, looping or not, as the light
    /// volumes do (Halo 4 Sapien 0x14065309F, 0x1409BEB7A; Halo 2 Anniversary
    /// 0x140650F7F). One of an effect seen through walls stays, and a view with
    /// no stored row hides none.
    #[test]
    fn a_tracer_goes_by_the_stored_pvs_row_of_its_effect() {
        use blam_sim::effects::effect_world::{CarriedNow, PartKey, PartLocation};
        use blam_sim::objects::object_functions::{FunctionValue, FunctionsAt};
        use blam_sim::structures::structure_bsp_constants::ClusterReference;
        use crate::render::views::game_views::Halo4View;
        let cluster = |cluster| ClusterReference { bsp: 0, cluster };
        let definition = Arc::new(());
        let part = |location, through_walls| RunningPart {
            key: PartKey { run: 0, slot: 0 },
            definition: &definition,
            now: CarriedNow {
                object: None,
                frame: [0.0; 12],
                functions: FunctionsAt::fixed(&[]),
                change_color: None,
                scales: [FunctionValue::ON; 2],
                time: 0.0,
                age: 0.0,
                made_by_effect: true,
            },
            location,
            bounds: BoundingSphere::default(),
            through_walls,
        };
        let row: Arc<[ClusterReference]> = Arc::from(vec![cluster(1)]);
        let view = GameView::Halo4(Box::new(Halo4View { effect_pvs: Some(row), ..Halo4View::default() }));
        assert!(tracer_in_pvs(&view, &part(PartLocation::Cluster(cluster(1)), false)));
        assert!(!tracer_in_pvs(&view, &part(PartLocation::Cluster(cluster(2)), false)), "hidden by the row");
        assert!(!tracer_in_pvs(&view, &part(PartLocation::Outside, false)), "outside every BSP");
        assert!(tracer_in_pvs(&view, &part(PartLocation::Cluster(cluster(2)), true)), "seen through walls");
        let bare = GameView::Halo4(Box::default());
        assert!(tracer_in_pvs(&bare, &part(PartLocation::Cluster(cluster(2)), false)), "no stored row");
    }

    /// A tracer is seen by the sphere round its location, wherever its profiles
    /// stand: one whose profiles have all left the view still draws, and one that
    /// its offset carries into the view does not.
    #[test]
    fn a_tracer_is_seen_by_the_sphere_round_its_location() {
        let planes = [[1.0, 0.0, 0.0, 0.0]]; // outside where x > 0
        let frame = |x, radius, at| TracerElementFrame {
            element: 0, state: Default::default(), since: 0.0, live: true,
            bounds: BoundingSphere { center: [x, 0.0, 0.0], radius },
            rows: vec![vec![ProfileState { position: [at, 0.0, 0.0], ..ProfileState::default() }; 2]],
        };
        assert!(tracer_seen(&planes, &frame(3.0, 4.0, 3.0)), "the sphere reaches in");
        assert!(!tracer_seen(&planes, &frame(3.0, 2.0, -1.0)), "the sphere stays out");
    }

    #[test]
    fn volume_constants_forward_the_fractional_property_clock() {
        let mut frame = VolumeFrame {
            appearance: 0.0, brightness_ratio: 1.0, offset: 0.0, profiles: 1.0,
            distance: 1.0, side_length: 1.0, origin: [0.0; 3], direction: [1.0, 0.0, 0.0],
            inputs: [0.0; 10], states: Vec::new(),
        };
        frame.inputs[1] = 0.75;
        let rows = volume_rows(81, &frame);
        assert_eq!(rows[0][0], 81.0);
        assert_eq!(rows[ROWS - 1][0], 88.0);
        assert_eq!(rows[STRIP_HEADER + 8 + 1][0], 0.75);
    }

    #[test]
    fn the_last_live_vertex_reads_a_terminal_tangent_without_drawing_the_dead_profile() {
        let state = |x| ProfileState { position: [x, 0.0, 0.0], color: [1.0; 4], initial_alpha: 1.0, ..ProfileState::default() };
        let frame = TracerElementFrame { element: 0, state: Default::default(), since: 0.0, live: true, bounds: BoundingSphere::default(), rows: vec![vec![state(2.0), state(5.0)]] };
        let (profiles, padding) = tracer_profiles(&frame, PROFILES, TrailSource::Trail);
        assert!(padding);
        assert_eq!(profile_place(&profiles[2]), [8.0, 0.0, 0.0]);
        assert_eq!(profiles[2][3], 1.0f32.to_bits());
        assert_eq!(profiles[1][13] >> 24, 255);
        let indices: Vec<_> = tracer_indices(2, 2, padding).collect();
        assert_eq!(indices, [0, 1, 2, 1, 2, 3, 6, 7, 8, 7, 8, 9]);
        assert!(!tracer_profiles(&frame, PROFILES, TrailSource::PointToPoint).1);
    }

    fn fixed_tracer_property(value: f32) -> blam_sim::effects::tracer_properties_halo4::TracerProperty {
        use blam_sim::effects::tracer_properties_halo4::{INVALID, TracerInput, TracerProperty};
        use blam_tags::TagFunction;
        use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
        let mut function = H2Function::new(FunctionType::Constant);
        function.set_clamp_range(value, value).unwrap();
        TracerProperty {
            input: TracerInput(INVALID),
            range: TracerInput(INVALID),
            adds: None,
            modifier: TracerInput(INVALID),
            function: Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).unwrap()),
            ends: [[0.0; 3]; 2],
            scale: 1.0,
        }
    }

    /// Each value of the tracer's overall state lands on the row its member
    /// name is given (`vs_tracerOverallState`), and `numProfiles` holds the
    /// profiles laid out, not a fixed mesh size (the control: two counts
    /// differ on that row and nowhere else).
    #[test]
    fn the_overall_state_names_the_meshs_profiles() {
        use blam_sim::effects::sort_bias::SortBias;
        use blam_sim::effects::tracer_properties_halo4::TracerState;
        use blam_sim::effects::tracers_halo4::TracerShape;
        let tracer = TracerElement {
            shape: TracerShape::NGon,
            ngon_sides: 6,
            appearance: 64,
            fade: [1.0, 2.0, 3.0, 4.0],
            origin_fade: None,
            lifespan: fixed_tracer_property(1.0),
            acceleration: fixed_tracer_property(0.0),
            length: fixed_tracer_property(4.0),
            offset: fixed_tracer_property(0.5),
            density: fixed_tracer_property(2.0),
            size: fixed_tracer_property(1.0),
            profile_offset: fixed_tracer_property(0.0),
            rotation: fixed_tracer_property(0.0),
            color: fixed_tracer_property(1.0),
            alpha: fixed_tracer_property(1.0),
            alpha2: fixed_tracer_property(1.0),
            black_point: fixed_tracer_property(0.0),
            palette: fixed_tracer_property(0.0),
            intensity: fixed_tracer_property(1.0),
            uv_tiling: [2.0, 3.0],
            uv_scroll: [0.25, 0.5],
            sort: SortBias::default(),
            most_profiles: PROFILES as i32,
            lod: None,
            shader: Arc::new(SpriteShader::plain(AlphaBlendMode::AlphaBlend)),
        };
        let state = TracerState { length: 4.0, speed: 7.0, system_age: 1.5, effect_a: 0.25, ..TracerState::default() };
        let frame = TracerElementFrame { element: 0, state, since: 0.75, live: true, bounds: BoundingSphere::default(), rows: Vec::new() };
        let constants = tracer_constants();
        let row_of = |name: &str| {
            let (_, rows) = constants.draw.iter().find(|(known, _)| known == name).unwrap_or_else(|| panic!("{name}"));
            rows.start
        };
        let (origin, direction) = ([1.0, 2.0, 3.0], [0.0, 0.0, 1.0]);
        let wide = tracer_rows(0, PROFILES, &tracer, &frame, origin, direction);
        let exact = tracer_rows(0, 5, &tracer, &frame, origin, direction);
        let overall = |name: &str| format!("vs_tracerOverallState.{name}");
        assert_eq!(wide.len(), row_of(&overall("inputs[17].value")) + 1, "every row is named");
        assert!(!constants.draw.iter().any(|(name, _)| name == &overall("inputs[18].value")));
        assert_eq!(wide[row_of(&overall("numProfiles"))][0], PROFILES as f32);
        assert_eq!(exact[row_of(&overall("numProfiles"))][0], 5.0);
        assert_eq!(wide.iter().zip(&exact).filter(|(a, b)| a != b).count(), 1);
        assert_eq!(wide[row_of(&overall("profileShape"))][0], TracerShape::NGon.shader_index());
        assert_eq!(wide[row_of(&overall("ngonSides"))][0], 6.0);
        assert_eq!(wide[row_of(&overall("appearanceFlags"))][0], 64.0);
        assert_eq!(wide[row_of(&overall("percentileStep"))][0], percentile_step(4.0, 2.0));
        assert_eq!(wide[row_of(&overall("cappedLength"))][0], 4.0);
        assert_eq!(wide[row_of(&overall("offset"))][0], 0.5);
        assert_eq!(wide[row_of(&overall("localSpaceOffset_gameTime"))], [0.0, 0.0, 0.0, 0.75]);
        assert_eq!(wide[row_of(&overall("uvTilingRate"))], [2.0, 3.0, 0.0, 0.0]);
        assert_eq!(wide[row_of(&overall("uvScrollRate"))], [0.25, 0.5, 0.0, 0.0]);
        assert_eq!(wide[row_of(&overall("origin"))], [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(wide[row_of(&overall("direction"))], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(wide[row_of(&overall("fade._originRange_originCutoff_edgeRange_edgeCutoff"))], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(wide[row_of(&overall("inputs[12].value"))][0], 7.0, "speed");
        assert_eq!(wide[row_of(&overall("inputs[13].value"))][0], 4.0, "length");
        assert_eq!(wide[row_of(&overall("inputs[14].value"))][0], 1.5, "system age");
        assert_eq!(wide[row_of(&overall("inputs[16].value"))][0], 0.25, "effect a");
    }
}
