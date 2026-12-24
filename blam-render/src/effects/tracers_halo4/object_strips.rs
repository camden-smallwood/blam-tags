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
use blam_tags::game::GameId;
use blam_tags::math::real_math::{Aabb, Plane, SphereTest, length, minus, sphere_test, unit_or_unchanged};
use blam_tags::render_method::AlphaBlendMode;

use crate::effects::effect_feed::{DefinitionId, EffectStage, carried_shown, kept_by_stored_pvs};
use crate::gpu_particle::light_volume_gpu_halo4::pack_profile_state;
use crate::gpu_particle::particle_emitter_gpu_halo4::{
    EffectBatch, EffectRoute, NativeConstants, NativeEffect, billboard_indices, model_indices,
    native_instance, owner_fade, part_seen, sort_key, storage_of,
};
use crate::gpu_particle::tracer_gpu_halo4::pack_profile;
use crate::gpu_particle::trail_material::TrailSource;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::views::game_views::Halo4Game;
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::material_build::SurfaceInputs;
use crate::render_methods::render_method_submit::StorageData;

const PROFILES_PER_ROW: usize = 16;
const ROWS: usize = 8;
const PROFILES: usize = PROFILES_PER_ROW * ROWS;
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

    fn gather(&self, cx: &FrameContext<'_>, distorting: bool) -> (EffectBatch, StorageData) {
        let view = &cx.input.view;
        let frustum = view.frustum();
        let effects = &cx.sim.effects;
        let mut arena = ProfileArena::default();
        let mut batch = EffectBatch::default();
        for part in effects.volumes.parts() {
            let LightVolumeDefinition::Later(definition) = &**part.definition else { continue };
            let Some(instance) = self.instance(&definition.shader, TrailSource::Volume) else { continue };
            let fade = owner_fade(cx, part.now.object);
            if definition.shader.distortion.is_some() != distorting || fade == 0.0 || sphere_test(&frustum, &part.bounds) == SphereTest::Outside || !part_seen(cx, &part) {
                continue;
            }
            let Some(mut frame) = effects.volumes.frame(part.key, view) else { continue };
            let profiles = frame.states.len().min(PROFILES);
            if profiles == 0 {
                continue;
            }
            let base_row = arena.append(frame.states.iter_mut().take(profiles).map(|state| {
                fade_profile(definition.shader.blend, fade, &mut state.color);
                pack_profile_state(state)
            }));
            let rows = volume_rows(base_row, &frame);
            let sort = sort_key(view, definition.shader.sort_layer, definition.sort.offset(), frame.origin);
            batch.add(instance, sort, part.now.object, rows, billboard_indices(profiles as u32));
        }
        for part in effects.tracers.parts() {
            let source = tracer_source(part.definition.point_to_point);
            let fade = owner_fade(cx, part.now.object);
            if fade == 0.0 || !carried_shown(cx.input, cx.world.objects, part.now.object) || !tracer_in_pvs(cx.game, &part) {
                continue;
            }
            // The running part's marker is not a bound on a connected beam or
            // on profiles already left behind it. Cull from the live span.
            let Some(frame) = effects.tracers.frame(part.key, view) else { continue };
            for element in &frame.elements {
                let Some(definition) = part.definition.tracers.get(usize::from(element.element)) else { continue };
                let Some(instance) = self.instance(&definition.shader, source) else { continue };
                if definition.shader.distortion.is_some() != distorting {
                    continue;
                }
                let capacity = definition.most_profiles.clamp(0, PROFILES as i32) as usize;
                if !tracer_seen(&frustum, element, capacity) {
                    continue;
                }
                let (profiles, padding) = tracer_profiles(element, capacity, fade, source, definition.shader.blend);
                let count = profiles.len().saturating_sub(usize::from(padding));
                if count < 2 || definition.strips() == 0 {
                    continue;
                }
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
        let (batch, storage) = self.gather(cx, true);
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
        let (batch, storage) = self.gather(cx, false);
        batch.push(cx, out, EffectRoute::Sorted, storage);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(batch) = self.warm_route(cx, EffectRoute::Sorted) {
            EffectRoute::Sorted.push(out, batch);
        }
    }
}

#[derive(Default)]
struct ProfileArena {
    words: Vec<u32>,
}

impl ProfileArena {
    /// The kit's `ProfileIndexToBufferIndex` uses rows of sixteen profiles.
    /// Both native profile strides may index the same storage binding.
    fn append<const WORDS: usize>(&mut self, records: impl IntoIterator<Item = [u32; WORDS]>) -> u32 {
        let row_words = PROFILES_PER_ROW * WORDS;
        let row = self.words.len().div_ceil(row_words);
        self.words.resize(row * row_words, 0);
        self.words.extend(records.into_iter().flatten());
        row as u32
    }
}

fn scalar(value: f32) -> [f32; 4] { [value, 0.0, 0.0, 0.0] }
fn xyz([x, y, z]: [f32; 3]) -> [f32; 4] { [x, y, z, 0.0] }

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

fn rows_at(base: u32) -> Vec<[f32; 4]> {
    (0..ROWS).map(|row| scalar((base + row as u32) as f32)).collect()
}

fn volume_constants() -> NativeConstants {
    constants_for("vs_lightVolumeStrip", "vs_lightVolumeOverallState", &[
        "appearanceFlags", "brightnessRatio", "offset", "numProfiles", "profileDistance", "profileLength", "origin", "direction",
    ], 10)
}

fn volume_rows(base: u32, frame: &VolumeFrame) -> Vec<[f32; 4]> {
    let mut rows = rows_at(base);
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
    let mut rows = rows_at(base);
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

fn tracer_seen(planes: &[Plane], frame: &TracerElementFrame, capacity: usize) -> bool {
    let mut live = frame.rows.iter().flatten().take(capacity)
        .filter(|state| state.age < 1.0 && state.position.iter().all(|axis| axis.is_finite()));
    let Some(first) = live.next() else { return false };
    let mut bounds = Aabb { min: first.position, max: first.position };
    let extent = |state: &blam_sim::effects::tracers_halo4::ProfileState| {
        state.size.abs() * std::f32::consts::FRAC_1_SQRT_2 + length([state.offset[0], state.offset[1], 0.0])
    };
    let mut margin = extent(first);
    for state in live {
        margin = margin.max(extent(state));
        for axis in 0..3 {
            bounds.min[axis] = bounds.min[axis].min(state.position[axis]);
            bounds.max[axis] = bounds.max[axis].max(state.position[axis]);
        }
    }
    let mut sphere = bounds.sphere();
    sphere.radius += margin;
    sphere_test(planes, &sphere) != SphereTest::Outside
}

fn tracer_profiles(frame: &TracerElementFrame, capacity: usize, fade: f32, source: TrailSource, blend: AlphaBlendMode) -> (Vec<[u32; 16]>, bool) {
    let mut profiles: Vec<_> = frame.rows.iter().flatten().take(capacity).map(|state| {
        let mut state = *state;
        fade_profile(blend, fade, &mut state.color);
        pack_profile(&state)
    }).collect();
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

fn fade_profile(blend: AlphaBlendMode, fade: f32, color: &mut [f32; 4]) {
    // fx_functions.fxh leaves additive RGB unpremultiplied; that blend
    // equation does not use the profile's alpha.
    color[3] *= fade;
    if matches!(blend, AlphaBlendMode::Additive | AlphaBlendMode::AlphaBlendAdditiveTransparent) {
        for channel in &mut color[..3] {
            *channel *= fade;
        }
    }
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

    /// A tracer goes with its hidden effect, looping or not, as the light
    /// volumes do (Halo 4 Sapien 0x14065309F, 0x1409BEB7A; Halo 2 Anniversary
    /// 0x140650F7F). One of an effect seen through walls stays, and a view with
    /// no stored row hides none.
    #[test]
    fn a_tracer_goes_by_the_stored_pvs_row_of_its_effect() {
        use blam_sim::effects::effect_world::{CarriedNow, PartKey, PartLocation};
        use blam_sim::objects::object_functions::{FunctionValue, FunctionsAt};
        use blam_sim::structures::structure_bsp_constants::ClusterReference;
        use blam_tags::math::real_math::BoundingSphere;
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

    #[test]
    fn mixed_width_profiles_keep_their_own_shader_row_address() {
        let mut arena = ProfileArena::default();
        assert_eq!(arena.append([[17u32; 8]]), 0);
        assert_eq!(arena.append([[29u32; 16]]), 1);
        assert_eq!(arena.append([[41u32; 8]]), 3);
        assert_eq!(arena.words[16 * 16], 29);
        assert_eq!(arena.words[3 * 16 * 8], 41);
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
        let frame = TracerElementFrame { element: 0, state: Default::default(), since: 0.0, live: true, rows: vec![vec![state(2.0), state(5.0)]] };
        let (profiles, padding) = tracer_profiles(&frame, PROFILES, 0.5, TrailSource::Trail, AlphaBlendMode::AlphaBlend);
        assert!(padding);
        assert_eq!(profile_place(&profiles[2]), [8.0, 0.0, 0.0]);
        assert_eq!(profiles[2][3], 1.0f32.to_bits());
        assert_eq!(profiles[1][13] >> 24, 127);
        let indices: Vec<_> = tracer_indices(2, 2, padding).collect();
        assert_eq!(indices, [0, 1, 2, 1, 2, 3, 6, 7, 8, 7, 8, 9]);
        assert!(!tracer_profiles(&frame, PROFILES, 1.0, TrailSource::PointToPoint, AlphaBlendMode::AlphaBlend).1);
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
        let frame = TracerElementFrame { element: 0, state, since: 0.75, live: true, rows: Vec::new() };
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
