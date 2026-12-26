//! [`ReachShadows`]: Halo: Reach's shadow mask (`c_lightmap_shadows_view::
//! render`). Bipeds and vehicles, and what else asks for it, lay their shadows
//! into it, `ReachSsao` its ambient occlusion, and the lit passes read it
//! (`shadow_mask.fx`: red darkens the second lobe of the light, alpha the first
//! and the light that shines on the object by itself). What the single pass drew
//! takes it in one pass over the picture.
//!
//! X is the 360 build `haloreach_tag_debug.xex`, M reach_tag_test, S Sapien.
//!
//! The choice of the casters, their boxes, cameras and maps are the shared ones
//! ([`choose_shadows`], [`shadow_stages`]) under Reach's rules
//! ([`ShadowRules::REACH`]):
//!
//! - **Who.** Objects that hang on nothing, by `ShadowCasterRules::reach`. One
//!   out of the picture counts while a ball of three radii round it meets the
//!   view through a cluster that lists it (`Walk::casters`) and its box does,
//!   too (S `0x140A53F80`, `0x140BA6520`).
//! - **How many.** The throttle's `max shadow casting objects`: while more cast,
//!   the distance at which shadows end shrinks, a step a frame (X `0x82734530`).
//! - **Side.** Not rounded to a step, twice as large at the game's best setting
//!   (S `0x140BA9591`).
//! - **Way.** Away from the light the object is lit by
//!   (`calculate_shadow_direction`, S `0x140B793A0`); on a page, the studio's.
//! - **Bias.** Each `model`'s own (X `0x831E9CF8`).
//!
//! The box goes into the mask by three draws of the kit's own shaders (S
//! `0x140BA8230`): explicit 52 (`shadows\shadow_geometry`) marks in the stencil
//! what lies inside it, its far faces by mode 2, then its near ones by mode 3;
//! `shadows\shadow_apply*` darkens what is marked (mode 6), by the minimum, in
//! red and alpha (blend 17). As a stage cannot read the depth whose stencil it
//! writes, the last one reads a copy.
//!
//! The kit's shader compares as the game's maps are: 0 toward the light. So
//! the maps here are, too ([`CasterBias::map_camera`]).
//!
//! Not drawn: the darkening round the `occlusion spheres` of an object whose
//! `lightmap shadow mode` is `blur` (X `0x82735790`, `0x82737810`). No object of
//! the kit has that mode, and one that had it would cast no map either.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, REACH_SHADOW_APPLY_BILINEAR, REACH_SHADOW_APPLY_FANCY, REACH_SHADOW_APPLY_HQ, REACH_SHADOW_APPLY_POINT, REACH_SHADOW_GEOMETRY,
    REACH_SHADOW_SINGLE_PASS_APPLY,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::objects::object_definitions::ShadowKind;
use blam_sim::objects::object_distances::ObjectDistances;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::rasterizer_performance_throttles::{DistanceRange, LevelThrottles};
use blam_sim::render::render_lightmap_shadows::{CasterCamo, OCTAGON_QUADS, ObjectShadowRules, ShadowBox, ShadowCandidate, caster_box, choose_shadows, shadow_direction};
use blam_sim::render::render_objects_static_lighting_reach::light_heading;
use blam_sim::render::render_view::{View, mat_vec};
use blam_sim::scenario::scenario_level_assembly::LevelLightKind;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{dot, minus};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::reach_stencil_mode;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_reach::{
    DEPTH_COPY, INSIDE, carrier_shown, depth_copy, lamps_cast, lamps_draw_again, mark_state, push_shadowed_lights, warm_shadowed_lights, world_throttles,
};
use crate::render::render_mesh::{MeshPart, PartKind};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{
    CasterBias, CasterRules, CasterSet, CasterShape, SHADOW_APPLY, SHADOW_GENERATE, ShadowBoxes, ShadowDraw, ShadowFilter, ShadowGenerate, ShadowKeys,
    ShadowMode, ShadowPass, casts_itself, shadow_light, shadow_stages, studio_toward,
};
use crate::render::render_ssao_reach::ssao_definition;
use crate::render::render_stages::{
    ClearValues, Content, DrawOverrides, OverrideValue, Read, StageDesc, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_studio::StudioSwitches;
use crate::render::render_view_features::ReachShadowsView;
use crate::render::render_world::WorldKind;
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, corner_layout, corner_mesh, screen_state};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

const MASK: TargetRef = TargetRef::Frame(TargetId::ShadowMask);
const MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
const ALBEDO: TargetRef = TargetRef::Frame(TargetId::Albedo);
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);

/// What the mask holds before the first shadow (S `0x140B73B90`): red and alpha
/// 1, light everywhere; the other two are not read.
const MASK_CLEAR: [f64; 4] = [1.0, 128.0 / 255.0, 128.0 / 255.0, 1.0];
/// `render_shadow_apply`'s `CHANNEL_TRANSFORM` in a scenario without a `global
/// ssao`: scales of red and alpha, then their offsets.
const DEFAULT_CHANNELS: [f32; 4] = [1.0, 1.0, 0.2, 1.0];
/// A caster this many pixels wide has the best filter of its size, one of a
/// share up to [`POINT_SHARE`] the point one (X `0x82736498`, S `0x140BA9043`).
const FULL_PIXELS: f32 = 512.0;
const POINT_SHARE: f32 = 0.18;
/// The filters by the game's shadow modes: explicit shaders 76
/// `shadow_apply_point`, 79 `shadow_apply_faster`, 77 `shadow_apply_bilinear`,
/// 78 `shadow_apply_fancy`, 170 `shadow apply hq` (table S `0x141B48FE8`).
const MODES: [ShadowFilter; 5] = [ShadowFilter::Point, ShadowFilter::Faster, ShadowFilter::Bilinear, ShadowFilter::Fancy, ShadowFilter::HighQuality];
/// What the mode the size chose becomes (table S `0x141B49308`, `0x140BA8311`),
/// under the two flags `0x1423C3548` and `0x1423C3549`. Both are 1 from the
/// start and nothing in MCC Sapien writes them, so it always applies: faster
/// is never drawn.
const MODE_REMAP: [usize; 4] = [0, 2, 3, 4];
/// The mode before the remap of a capture (S `0x140BA82F4`).
const CAPTURE_MODE: usize = 3;

// ---------------------------------------------------------------------------
// What the mask takes

/// Of two shadows the darker stands (blend 17).
fn darker() -> BlendKey {
    let least = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Min };
    BlendKey::new(Some(wgpu::BlendState { color: least, alpha: least }))
}

/// Color writes 9.
fn mask_channels() -> [u8; 4] {
    [(wgpu::ColorWrites::RED | wgpu::ColorWrites::ALPHA).bits() as u8, 0, 0, 0]
}

/// The state of a pass over the whole picture that darkens the mask.
pub(super) fn darker_state() -> PassState {
    PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        cull: CullKey::NONE,
        write_mask: mask_channels(),
        ..PassState::blended(darker())
    }
}

/// The draws of a box, by the parts of its mesh: the two marks, then a filter
/// each. `shadow_apply_faster` has none ([`MODE_REMAP`]).
const MARK_FAR: u16 = 0;
const MARK_NEAR: u16 = 1;
const APPLIES: [(ShadowFilter, EngineShaderId); 4] = [
    (ShadowFilter::Point, REACH_SHADOW_APPLY_POINT),
    (ShadowFilter::Bilinear, REACH_SHADOW_APPLY_BILINEAR),
    (ShadowFilter::Fancy, REACH_SHADOW_APPLY_FANCY),
    (ShadowFilter::HighQuality, REACH_SHADOW_APPLY_HQ),
];

/// The part that reads a map with `mode`'s filter.
fn apply_way(mode: ShadowMode) -> Option<u16> {
    let ShadowMode::Compare(wanted) = mode else { return None };
    (MARK_NEAR + 1..).zip(APPLIES).find(|(_, (filter, _))| *filter == wanted).map(|(way, _)| way)
}

/// What every draw of a box sets, by the names of the kit's shaders.
const NODES: &str = "Nodes";
const PROJECTION: [&str; 3] = ["p_lighting_constant_0", "p_lighting_constant_1", "p_lighting_constant_2"];
const CHANNEL_TRANSFORM: &str = "p_lighting_constant_5";
const ZBUFFER_XFORM: &str = "p_lighting_constant_6";
const SCREEN_XFORM: &str = "p_lighting_constant_7";
const ZBUFFER: &str = "p_lighting_constant_8";
const TOWARD_LIGHT: &str = "p_lighting_constant_9";
const SHADOW_ALPHA: &str = "k_ps_constant_shadow_alpha";

/// `shader` on the box, whose corners its one node puts in place.
fn on_box(cx: &MaterialBuild<'_>, shader: EngineShaderId) -> Result<ShaderPass, String> {
    Ok(ShaderPass::engine(cx, shader, 0)?
        .entry(SHADOW_APPLY)
        .layout(position_layout().id())
        .value("Position_Compression_Scale", UniformValue::Vec4([1.0; 4]))
        .value("Position_Compression_Offset", UniformValue::Vec4([0.0; 4]))
        .value(NODES, UniformValue::Rows(&[[0.0; 4]; 3])))
}

/// The apply: no depth test, where the marks are, which it takes away.
fn apply_state() -> PassState {
    PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: reach_stencil_mode(6),
        ..ShadowRules::REACH.apply.state(darker(), mask_channels())
    }
}

/// The parts of the box's mesh ([`MARK_FAR`], [`MARK_NEAR`], [`APPLIES`]).
fn box_passes(cx: &MaterialBuild<'_>) -> Result<Vec<Arc<ShaderPass>>, String> {
    let point = SamplerState::point_clamp();
    let mut ways = Vec::with_capacity(2 + APPLIES.len());
    for (cull, mode) in [(CullKey::FRONT, 2), (CullKey::BACK, 3)] {
        ways.push(on_box(cx, REACH_SHADOW_GEOMETRY)?.state(mark_state(cull, mode)).build()?);
    }
    for (_, shader) in APPLIES {
        let mut pass = on_box(cx, shader)?
            .state(apply_state())
            .texture("zbuffer", MaterialTexture::frame(DEPTH_COPY, point))
            .texture("shadow", MaterialTexture::frame(MAP, point))
            .texture("normal_buffer", MaterialTexture::frame(NORMAL, point));
        // Each draw gives them; a name that the shader has not is told here.
        for name in PROJECTION.into_iter().chain([CHANNEL_TRANSFORM, ZBUFFER_XFORM, SCREEN_XFORM, ZBUFFER, TOWARD_LIGHT, SHADOW_ALPHA]) {
            pass = pass.value(name, UniformValue::Vec4([0.0; 4]));
        }
        ways.push(pass.build()?);
    }
    Ok(ways)
}

/// The constants of a box as `render_shadow_apply` makes them (S `0x140BA8230`).
/// `map_side`: texels each way of the whole map, of which the shadow has the
/// first `draw.side`. `None`: the view has no eye.
///
/// The shader takes a pixel to `(x d, y d, d, 1)`, `x` and `y` in clip space
/// and `d` the distance along the view, and its three rows take that to the
/// place in the map. They are worked out from the eye, not from the world's
/// middle, so that they keep their precision far out.
fn box_values(view: &View, draw: &ShadowDraw, map_side: u32, channels: [f32; 4]) -> Option<DrawOverrides> {
    let bounds = &draw.bounds;
    let [near, slope] = view.inverse_distance()?;
    let [width, height] = view.size.map(|side| side.max(1) as f32);
    // From clip space to the world less the eye: of `relative_world`, which
    // takes pixels.
    let from_pixel = view.relative_world();
    let part = |column: usize, scale: f32| -> [f32; 3] { std::array::from_fn(|axis| from_pixel[column][axis] * scale) };
    let (across, upward, deep) = (part(0, width * 0.5), part(1, height * 0.5), part(2, 1.0));
    // Clip z is `(1 - near d) / slope`.
    let ahead: [f32; 3] = std::array::from_fn(|axis| from_pixel[3][axis] + across[axis] + upward[axis] - deep[axis] * near / slope);
    let rest = deep.map(|axis| axis / slope);
    let from_center = minus(view.position, bounds.center);
    // `scale` times the place along an axis of the box, -1 to 1, and `offset`.
    let row = |axis: [f32; 3], half: f32, scale: f32, offset: f32| {
        let scale = scale / half.max(1e-6);
        [dot(across, axis) * scale, dot(upward, axis) * scale, dot(ahead, axis) * scale, (dot(rest, axis) + dot(from_center, axis)) * scale + offset]
    };
    // The map's camera looks along the box's forward, its up upward, so to the
    // right is minus the box's left.
    let used = 0.5 * draw.side as f32 / map_side.max(1) as f32;
    let projection = [
        row(bounds.left, bounds.extents[1], -used, used),
        row(bounds.up, bounds.extents[2], used, used),
        row(bounds.forward, bounds.extents[0], 0.5, 0.5),
    ];
    let node: [[f32; 4]; 3] = std::array::from_fn(|axis| {
        [
            bounds.forward[axis] * bounds.extents[0],
            bounds.left[axis] * bounds.extents[1],
            bounds.up[axis] * bounds.extents[2],
            bounds.center[axis],
        ]
    });
    let [forward_x, forward_y, forward_z] = bounds.forward;
    let mut values: Vec<(Option<u32>, &'static str, OverrideValue)> =
        PROJECTION.into_iter().zip(projection).map(|(name, row)| (None, name, OverrideValue::Vec4(row))).collect();
    values.push((None, NODES, OverrideValue::Rows(Arc::from(node))));
    values.extend(
        [
            (CHANNEL_TRANSFORM, channels),
            (ZBUFFER_XFORM, [1.0 / width, 1.0 / height, 0.5 / width, 0.5 / height]),
            // Row 0 of our targets is the picture's lowest.
            (SCREEN_XFORM, [2.0 / width, 2.0 / height, -1.0, -1.0]),
            // The last two are the bias of variants that the game does not draw.
            (ZBUFFER, [slope, near, std::f32::consts::SQRT_2 / draw.side.max(1) as f32, 0.0]),
            (TOWARD_LIGHT, [-forward_x, -forward_y, -forward_z, 0.0]),
            (SHADOW_ALPHA, [draw.alpha; 4]),
        ]
        .map(|(name, row)| (None, name, OverrideValue::Vec4(row))),
    );
    Some(DrawOverrides { values, ..DrawOverrides::default() })
}

/// A map without casters.
const MAP_CLEAR: f32 = 1.0;

/// Explicit 144 (`shadows\shadow_single_pass_apply.hlsl`; S `0x140B7233F`,
/// `0x140B412D0`): the mask onto what the single pass left in the albedo. It
/// writes every channel, and nothing of what was there counts.
fn single_pass(cx: &MaterialBuild<'_>) -> Result<Arc<ShaderPass>, String> {
    let point = SamplerState::point_clamp();
    ShaderPass::engine(cx, REACH_SHADOW_SINGLE_PASS_APPLY, 0)?
        .entry(SCREEN_QUAD)
        .layout(corner_layout().id())
        .state(screen_state())
        .texture("shadow_sampler", MaterialTexture::frame(MASK, point))
        .texture("image_sampler", MaterialTexture::frame(ALBEDO, point))
        .build()
}

// ---------------------------------------------------------------------------
// The casters

/// An opaque part casts by its own shader (`render_shadows_generate`, M
/// `0x140883CF0`: pass 3, entry 10).
struct ReachCasters;

impl CasterRules for ReachCasters {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        casts_itself(material).then_some(CasterShape::Cutout)
    }
}

/// How the map of a caster is read, by how wide it is on the screen: its share
/// of [`FULL_PIXELS`] (S `0x140BA9043`, `0x140BA9062`), doubled at the best
/// shadow quality (`0x140BA9593`), from 1 on mode 2, over [`POINT_SHARE`] mode
/// 1, else 0 (`0x140BA82DB`); then [`MODE_REMAP`], and the modes' shaders
/// (`0x140BA8565`): fancy, bilinear, point.
fn filter(pixels: f32, quality: f32, high_quality: bool) -> ShadowFilter {
    let share = pixels.trunc() * quality / FULL_PIXELS * if high_quality { 2.0 } else { 1.0 };
    let mode = if share >= 1.0 {
        2
    } else if share > POINT_SHARE {
        1
    } else {
        0
    };
    MODES[MODE_REMAP[mode]]
}

impl ReachShadowsView {
    /// A capture's maps are read by `shadow apply hq`: Sapien takes mode 3
    /// before the sizes count (S `0x140BA82F4`), which the remap makes 4. The
    /// sides of the maps stay.
    pub(crate) fn for_snapshot(&mut self) {
        for draw in &mut self.draws {
            if matches!(draw.mode, ShadowMode::Compare(_)) {
                draw.mode = ShadowMode::Compare(MODES[MODE_REMAP[CAPTURE_MODE]]);
            }
        }
    }
}

/// The bias of `object`'s model.
fn bias_of(objects: &LevelObjects, object: ObjectIndex) -> CasterBias {
    let shared = ShadowRules::REACH.apply.caster;
    match objects.definition_of(object).and_then(|definition| definition.shadow.caster) {
        Some(caster) => CasterBias { constant: caster.bias[0], slope: caster.bias[1], ..shared },
        None => shared,
    }
}

/// Whether `object` has a map of its own.
fn casts(objects: &LevelObjects, object: ObjectIndex, life: Life) -> bool {
    let Some((row, definition)) = objects.get(object).zip(objects.definition_of(object)) else { return false };
    match definition.shadow.kind(row.kind, row.parent.is_some(), life, GameId::HaloReach) {
        ShadowKind::Lightmap => definition.model.is_some(),
        ShadowKind::None | ShadowKind::Volume | ShadowKind::Map | ShadowKind::Blob => false,
    }
}

/// The same posed prism as the box's draws. At an eye-plane crossing, the
/// unclipped projection cannot bound the visible part.
fn shadow_scissor(view: &View, bounds: &ShadowBox) -> Option<[u32; 4]> {
    let clip = view.view_projection();
    let mut low = [f32::INFINITY; 2];
    let mut high = [f32::NEG_INFINITY; 2];
    for corner in OCTAGON_QUADS {
        let [x, y, z] = bounds.world(corner.map(|coordinate| f32::from(coordinate) / 32767.0));
        let [x, y, _, w] = mat_vec(&clip, [x, y, z, 1.0]);
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || w <= 0.0 {
            return None;
        }
        for (axis, at) in [x / w, y / w].into_iter().enumerate() {
            let pixel = (at * 0.5 + 0.5) * view.size[axis] as f32;
            low[axis] = low[axis].min(pixel);
            high[axis] = high[axis].max(pixel);
        }
    }
    let start: [u32; 2] = std::array::from_fn(|axis| (low[axis].floor().max(0.0) as u32).min(view.size[axis]));
    let end: [u32; 2] = std::array::from_fn(|axis| (high[axis].ceil().max(0.0) as u32).min(view.size[axis]));
    Some([start[0], start[1], end[0] - start[0], end[1] - start[1]])
}

/// Every object whose shadow the view may see.
fn candidates(cx: &ViewContext<'_>, rules: &ObjectShadowRules) -> Vec<ShadowCandidate> {
    let states = cx.world.objects;
    let objects = states.objects();
    let planes = cx.input.view.frustum();
    let walk = cx.visible.and_then(|visible| visible.walk.as_deref());
    let toward = studio_toward(cx.input);
    let mut found = Vec::new();
    for (object, row) in objects.iter() {
        if row.parent.is_some() {
            continue;
        }
        let state = states.row(object);
        let in_sight = walk.is_none_or(|walk| walk.casters.binary_search(&object).is_ok());
        if !state.shown
            || !in_sight
            || !casts(objects, object, state.placed.life)
            || !carrier_shown(cx.input, objects, object)
            || !rules.near_view(&planes, &state.sphere)
        {
            continue;
        }
        // On a page the object is lit by the studio's light, and its shadow
        // falls by it (`calculate_shadow_direction`, S `0x140B793A0`, of the
        // sample the object is lit by, `0x140B780A7`).
        let light = match shadow_light(GameId::HaloReach, light_heading(), toward, cx.world.assets.kind, &state.light) {
            Some(light) => light,
            None if toward == Some([0.0; 3]) => continue,
            None => state.light.clone(),
        };
        let end = match objects.definition_of(object).map(|definition| &definition.distances) {
            Some(ObjectDistances::Reach(distances)) => distances.shadow_fade,
            Some(ObjectDistances::None | ObjectDistances::Pixels { .. } | ObjectDistances::Halo2 { .. } | ObjectDistances::Halo3 { .. }) | None => 0.0,
        };
        found.push(ShadowCandidate {
            object,
            kind: row.kind,
            sphere: state.sphere,
            bounds: caster_box(states, object, shadow_direction(&light, rules)),
            fade: DistanceRange { start: 0.0, end },
            contrast: 1.0,
            dead: state.placed.life == Life::PlacedDead,
            blob: false,
            // The object's own camo takes its shadow down, then its effects'
            // camo parts add to the shadow byte (Reach Sapien 0x140AE722F,
            // 0x1405C8BC5; read by the shadow pass at 0x140BA8FAE).
            camo: CasterCamo { own: cx.input.camouflage(state), shadow: cx.sim.effects.camo_bytes(object)[1] },
            seen: [0.0; 2],
        });
    }
    found
}

/// On an object page the Self Shadow switch says whether the object casts; the
/// objects of a level always do.
fn objects_cast(kind: WorldKind, switches: Option<&StudioSwitches>) -> bool {
    kind == WorldKind::Level || switches.is_some_and(|switches| switches.self_shadow)
}

/// The shadows of a world's objects, and all that is in the mask before the
/// ambient occlusion. It holds the casters of the lights' maps, too, and draws
/// the lights that have one.
pub struct ReachShadows {
    throttles: LevelThrottles,
    high_quality: bool,
    shadowed_lights: bool,
    casters: CasterSet,
    /// `None`: the kit has not the shaders, and that was said.
    boxes: Option<ShadowBoxes>,
    /// Scales of the mask's red and alpha, then their offsets.
    channels: [f32; 4],
    single_pass: Option<ScreenQuad>,
}

impl ReachShadows {
    /// Over the merged world. Always there: the picture of the single pass goes
    /// through the mask in every view.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let throttles = world_throttles(cx);
        let shadows_of_lights = !throttles.set.flags.disable_dynamic_light_shadows;
        let shadowed_lights = shadows_of_lights && throttles.screen_lights > 0 && lamps_cast(cx);
        // Only the maps of lights have the level itself in them.
        let structure = cx.level.is_some_and(|level| {
            shadowed_lights || (shadows_of_lights && throttles.rerender_lights > 0
                && (lamps_draw_again(cx) || level.assembly.lights.lights.iter().any(|light| light.kind == LevelLightKind::Rerender)))
        });
        let casters = CasterSet::load(cx, sink, &ReachCasters, structure);
        let materials = cx.materials()?;
        let boxes = match box_passes(materials) {
            Ok(ways) => Some(ShadowBoxes::load(sink, ways)),
            Err(why) => {
                cx.note(format!("objects cast no shadows: {why}"));
                None
            }
        };
        let channels = ssao_definition(cx).map_or(DEFAULT_CHANNELS, |definition| definition.shadow_channels());
        let single_pass = match single_pass(materials) {
            Ok(pass) => Some(ScreenQuad::on(sink, SCREEN_QUAD, pass, corner_mesh)),
            Err(why) => {
                cx.note(format!("what is lit in a single pass is not drawn: {why}"));
                None
            }
        };
        Ok(Some(Self { throttles, high_quality: cx.options.video.high_shadow_quality, shadowed_lights, casters, boxes, channels, single_pass }))
    }

    fn rules(&self) -> Option<ObjectShadowRules> {
        ShadowRules::REACH.object.map(|mut rules| {
            rules.side.high_quality = self.high_quality;
            rules
        })
    }

    /// Texels each way of the target that holds a map.
    fn map_side(&self) -> Option<u32> {
        self.rules().map(|rules| if rules.side.high_quality { 2 * rules.side.most } else { rules.side.most })
    }

    /// The map of `draw`, and its box marked and laid over the mask.
    fn push(&self, cx: &FrameContext<'_>, boxes: ShadowBoxes, draw: &ShadowDraw, bias: CasterBias, out: &mut StageList<ReachGame>) {
        let view = &cx.input.view;
        let Some((way, map_side)) = apply_way(draw.mode).zip(self.map_side()) else { return };
        let Some(values) = box_values(view, draw, map_side, self.channels).map(Arc::new) else { return };
        let seen = boxes.seen_from(view);
        let scissor = shadow_scissor(view, &draw.bounds);
        let clear = ClearValues { color: None, depth: Some(MAP_CLEAR), stencil: None };
        let pass = ShadowPass {
            map: TargetId::ShadowMap,
            format: wgpu::TextureFormat::Depth32Float,
            generate: ShadowGenerate { entry: SHADOW_GENERATE, state: Some(bias.map_state()), clear },
            blur: &|_| {
                [MARK_FAR, MARK_NEAR]
                    .map(|mark| StageDesc { id: StageId::ShadowStencil, ..box_stage(boxes, &seen, mark, &values, scissor) })
                    .into()
            },
            apply: &|_| StageDesc {
                reads: vec![(DEPTH_COPY, Read::Material), (MAP, Read::Material), (NORMAL, Read::Material)],
                ..box_stage(boxes, &seen, way, &values, scissor)
            },
        };
        // The view's keys chose the slot; what the map holds is worked out
        // again and is the same.
        shadow_stages(cx, &pass, std::slice::from_ref(draw), &ShadowKeys::default(), ReachSlot::Shadows, out);
    }

    fn push_always(&self, view: &View, out: &mut StageList<ReachGame>) {
        out.push(
            ReachSlot::ShadowMaskClear,
            StageDesc {
                targets: TargetSet { color: vec![MASK], ..TargetSet::default() },
                clear: Some(ClearValues { color: Some(MASK_CLEAR), depth: None, stencil: None }),
                ..StageDesc::clear(StageId::ShadowMaskClear)
            },
        );
        if let Some(single_pass) = &self.single_pass {
            let targets = TargetSet { color: vec![TargetRef::Hdr], ..TargetSet::default() };
            let laid = single_pass.draw(StageId::SinglePassMask, view, targets, &[MASK, ALBEDO], DrawOverrides::default());
            out.push(ReachSlot::SinglePassMask, StageDesc { content: Content::Overwrite, ..laid });
        }
    }
}

/// One draw of a box over the mask and the scene's stencil.
fn box_stage(boxes: ShadowBoxes, seen: &Arc<StageView>, way: u16, values: &Arc<DrawOverrides>, scissor: Option<[u32; 4]>) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![MASK], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        stencil_reference: INSIDE,
        scissor,
        ..boxes.stage(seen, &[way], values)
    }
}

impl FrameFeature<ReachGame> for ReachShadows {
    /// The budget takes one step for a frame of the view (`choose_shadows`), and
    /// goes where it comes to rest in its first.
    fn view(&self, cx: &ViewContext<'_>, state: &mut ReachViewState, out: &mut ReachView) {
        let Some(rules) = self.rules().filter(|_| self.boxes.is_some()) else { return };
        if !objects_cast(cx.world.assets.kind, cx.input.studio.as_deref().map(|studio| &studio.switches)) {
            return;
        }
        let states = cx.world.objects;
        let view = &cx.input.view;
        let candidates = candidates(cx, &rules);
        let chosen = choose_shadows(view, &candidates, &rules, &self.throttles, &mut state.light.shadow_budget, cx.dt);
        let mut draws = Vec::with_capacity(chosen.len());
        for chosen in chosen {
            let Some(caster) = candidates.get(chosen.candidate as usize) else { continue };
            let mut casters = Vec::new();
            self.casters.of_family(states, caster.object, &mut casters);
            if casters.is_empty() {
                continue;
            }
            draws.push(ShadowDraw {
                object: Some(caster.object),
                slot: 0,
                view: bias_of(states.objects(), caster.object).map_camera(caster.bounds.camera(chosen.side)),
                side: chosen.side,
                bounds: caster.bounds,
                alpha: chosen.alpha,
                mode: ShadowMode::Compare(filter(view.sphere_pixels(&caster.sphere), self.throttles.shadow_quality, self.high_quality)),
                casters,
            });
        }
        state.light.shadows.choose(cx.world, &mut draws);
        // The graph assigns kept versions in submission order. Minimum blend
        // lets a caster that kept its slot go back to that slot after reordering.
        draws.sort_unstable_by_key(|draw| draw.slot);
        out.shadows = ReachShadowsView { draws };
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::ShadowMask, wgpu::TextureFormat::Rgba8Unorm));
        if let Some(side) = self.map_side() {
            out.push(TargetDesc::sized(TargetId::ShadowMap, wgpu::TextureFormat::Depth32Float, [side; 2]));
            out.push(TargetDesc::full(TargetId::ShadowDepth, wgpu::TextureFormat::Depth32Float));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.push_always(&cx.input.view, out);
        let objects = cx.world.objects.objects();
        let draws = cx.game.reach().map_or(&[][..], |view| &view.shadows.draws[..]);
        if let Some(boxes) = self.boxes.filter(|_| !draws.is_empty()) {
            out.push(ReachSlot::Shadows, depth_copy());
            for draw in draws {
                let bias = draw.object.map_or(ShadowRules::REACH.apply.caster, |object| bias_of(objects, object));
                self.push(cx, boxes, draw, bias, out);
            }
        }
        push_shadowed_lights(cx, &self.casters, out);
    }

    /// Another view can have any caster and any filter. A map's pipeline depends
    /// on the bias, so there is a map of all casters for each; the first is read
    /// with every filter.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.push_always(&cx.input.view, out);
        if self.shadowed_lights {
            warm_shadowed_lights(cx, &self.casters, out);
        }
        let Some((rules, boxes)) = self.rules().filter(|_| self.throttles.shadow_casters > 0).zip(self.boxes) else { return };
        let states = cx.world.objects;
        let mut by_slope: BTreeMap<u32, (ObjectIndex, Vec<u32>)> = BTreeMap::new();
        for (object, _) in states.objects().iter() {
            if casts(states.objects(), object, states.row(object).placed.life) {
                let slope = bias_of(states.objects(), object).slope.to_bits();
                self.casters.of_family(states, object, &mut by_slope.entry(slope).or_insert_with(|| (object, Vec::new())).1);
            }
        }
        if !by_slope.is_empty() {
            out.push(ReachSlot::Shadows, depth_copy());
        }
        for (at, (object, mut casters)) in by_slope.into_values().enumerate() {
            casters.sort_unstable();
            casters.dedup();
            let bounds = caster_box(states, object, shadow_direction(&states.row(object).light, &rules));
            let view = View { size: [rules.side.least; 2], ..cx.input.view };
            let mode = ShadowMode::Compare(ShadowFilter::Point);
            let mut draw = ShadowDraw { object: Some(object), slot: 0, view, side: rules.side.least, bounds, alpha: 1.0, mode, casters };
            for (filter, _) in APPLIES.into_iter().take(if at == 0 { APPLIES.len() } else { 1 }) {
                draw.mode = ShadowMode::Compare(filter);
                self.push(cx, boxes, &draw, bias_of(states.objects(), object), out);
            }
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_sim::render::render_lightmap_shadows::shadow_box;
    use blam_sim::render::render_view::{MAT4_IDENTITY, look_along, reversed_projection};

    fn draw_of(bounds: ShadowBox, side: u32) -> ShadowDraw {
        let view = ShadowRules::REACH.apply.caster.map_camera(bounds.camera(side));
        ShadowDraw { object: None, slot: 0, view, side, bounds, alpha: 0.75, mode: ShadowMode::Compare(ShadowFilter::Point), casters: Vec::new() }
    }

    /// What a draw sets `name` to.
    fn rows_of(values: &DrawOverrides, name: &str) -> Vec<[f32; 4]> {
        let found = values.values.iter().find(|(_, own, _)| *own == name).unwrap_or_else(|| panic!("{name}"));
        match &found.2 {
            OverrideValue::Vec4(row) => vec![*row],
            OverrideValue::Rows(rows) => rows.to_vec(),
            other => panic!("{name}: {other:?}"),
        }
    }

    /// The shader finds a pixel's place in the map from the rows; the casters
    /// are drawn with the map's camera. Both must say the same, with a far
    /// plane and with none, and far from the world's middle.
    #[test]
    fn a_pixel_is_in_the_map_where_the_camera_puts_it() {
        const MAP: u32 = 1024;
        for (middle, far) in [([3.0, -2.0, 1.0], None), ([3.0, -2.0, 1.0], Some(400.0)), ([803.0, -602.0, 41.0], None)] {
            let bounds = shadow_box(middle, [0.5, -0.3, -0.7], 1.5, 2.0);
            let still = CasterBias { constant: 0.0, ..ShadowRules::REACH.apply.caster };
            let camera = still.map_camera(bounds.camera(512));
            let eye = [middle[0] - 8.0, middle[1] + 1.0, middle[2] + 2.0];
            let forward = [1.0, 0.0, 0.0];
            let view = View {
                position: eye,
                view: look_along(eye, forward, [0.0, 0.0, 1.0]),
                projection: reversed_projection(1.2, 1.5, 0.05, far),
                size: [600, 400],
                forward,
                ..View::default()
            };
            let values = box_values(&view, &draw_of(bounds, 512), MAP, DEFAULT_CHANNELS).expect("an eye");
            let row = |name: &str| rows_of(&values, name)[0];
            for off in [[1.0, -0.5, -0.7], [-0.5, 1.0, 0.4], [0.2, -1.0, -1.4]] {
                let place: [f32; 3] = std::array::from_fn(|axis| middle[axis] + off[axis]);
                // The scene's draw, then the lines of `shadow_apply.hlsl`.
                let clip = view.clip(place);
                let pixel = [(clip[0] / clip[3] * 0.5 + 0.5) * 600.0, (clip[1] / clip[3] * 0.5 + 0.5) * 400.0];
                let depth = 1.0 / (clip[2] / clip[3] * row(ZBUFFER)[0] + row(ZBUFFER)[1]);
                assert!((depth - view.depth_of(place)).abs() < 1e-2, "{depth} for {}", view.depth_of(place));
                let xform = row(SCREEN_XFORM);
                let at = [(pixel[0] * xform[0] + xform[2]) * depth, (pixel[1] * xform[1] + xform[3]) * depth, depth, 1.0];
                let told = PROJECTION.map(|name| row(name).iter().zip(at).map(|(a, b)| a * b).sum::<f32>());
                let drawn = camera.clip(place);
                let used = 512.0 / MAP as f32;
                let expected = [(drawn[0] * 0.5 + 0.5) * used, (drawn[1] * 0.5 + 0.5) * used, drawn[2]];
                assert!((0..3).all(|k| (told[k] - expected[k]).abs() < 2e-3), "{told:?}, not {expected:?}");
            }
        }
    }

    /// The box's one node puts its corners where the box has them.
    #[test]
    fn the_node_puts_the_prism_in_place() {
        let bounds = shadow_box([3.0, -2.0, 1.0], [0.5, -0.3, -0.7], 1.5, 2.0);
        let view = View {
            view: look_along([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 1.0, 0.05, None),
            size: [64; 2],
            forward: [1.0, 0.0, 0.0],
            ..View::default()
        };
        let node = rows_of(&box_values(&view, &draw_of(bounds, 64), 512, DEFAULT_CHANNELS).expect("an eye"), NODES);
        for corner in [[1.0, -1.0, 0.5], [-1.0, 0.25, 1.0]] {
            let placed: [f32; 3] = std::array::from_fn(|axis| {
                let row = node[axis];
                row[0] * corner[0] + row[1] * corner[1] + row[2] * corner[2] + row[3]
            });
            let expected = bounds.world(corner);
            assert!((0..3).all(|axis| (placed[axis] - expected[axis]).abs() < 1e-5), "{placed:?}, not {expected:?}");
        }
    }

    /// A map is 0 at the light's side and 1 at the far end, the bias moves a
    /// caster away from the light, and the nearest caster stays.
    #[test]
    fn a_maps_depth_grows_away_from_the_light() {
        let bounds = shadow_box([0.0; 3], [0.0, 0.0, -1.0], 1.0, 1.0);
        let depth = |bias: &CasterBias, along: f32| {
            let clip = bias.map_camera(bounds.camera(64)).clip(bounds.world([along, 0.0, 0.0]));
            clip[2] / clip[3]
        };
        let shared = ShadowRules::REACH.apply.caster;
        let still = CasterBias { constant: 0.0, ..shared };
        assert!(depth(&still, -1.0).abs() < 1e-5 && (depth(&still, 1.0) - 1.0).abs() < 1e-5);
        let biased = CasterBias { constant: 0.01, slope: 2.0, ..shared };
        assert!((depth(&biased, 0.0) - 0.51).abs() < 1e-5);
        let state = biased.map_state();
        assert_eq!(state.depth_compare.function(), wgpu::CompareFunction::LessEqual);
        assert!(state.depth_write && state.bias.state().slope_scale == 2.0);
    }

    /// The stencil after the draws of a box (modes 2, 3 and 6) says inside for
    /// a surface between its faces alone, and is left without the bit.
    #[test]
    fn the_marks_find_what_is_inside_the_box() {
        use wgpu::{CompareFunction, StencilOperation};

        /// `behind`: the surface is nearer than the face. `None`: not drawn.
        fn drawn(state: &PassState, stored: u32, behind: bool) -> (bool, u32) {
            let stencil = state.stencil.state();
            let face = stencil.front;
            let kept = match face.compare {
                CompareFunction::Always => true,
                CompareFunction::Equal => INSIDE & stencil.read_mask == stored & stencil.read_mask,
                other => panic!("{other:?}"),
            };
            let operation = if !kept { face.fail_op } else if behind { face.depth_fail_op } else { face.pass_op };
            let value = match operation {
                StencilOperation::Keep => stored,
                StencilOperation::Zero => stored & !stencil.write_mask,
                StencilOperation::Replace => (stored & !stencil.write_mask) | (INSIDE & stencil.write_mask),
                other => panic!("{other:?}"),
            };
            (kept && !behind, value)
        }
        let (far, near) = (mark_state(CullKey::FRONT, 2), mark_state(CullKey::BACK, 3));
        for before in [0x00, 0xA3] {
            // Before the box, in it, past it: behind which faces are hidden.
            for (hides_far, hides_near, inside) in [(true, true, false), (true, false, true), (false, false, false)] {
                let (_, marked) = drawn(&far, before, hides_far);
                let (_, marked) = drawn(&near, marked, hides_near);
                let (lit, after) = drawn(&apply_state(), marked, false);
                assert_eq!(lit, inside);
                assert_eq!(after, before & !INSIDE, "the other bits stay");
            }
        }
        assert!(!apply_state().depth_write && apply_state().depth_compare.function() == CompareFunction::Always);
    }

    /// With a Reach kit: its own shaders draw the box and the single pass, and
    /// have every constant that a draw gives them.
    #[test]
    fn the_kits_shaders_draw_the_mask() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::tag_files::test_kits;

        use crate::cache::texture_table::TextureTable;
        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        let session = stores.session(&tags);
        let cx = stores.build(GameId::HaloReach, &tags, &session);
        let ways = box_passes(&cx).unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(ways.len(), 2 + APPLIES.len());
        single_pass(&cx).unwrap_or_else(|why| panic!("{why}"));
    }

    /// Two shadows leave the darker one, in red and alpha alone.
    #[test]
    fn the_mask_keeps_the_darker_shadow() {
        let blend = darker_state().blend[0].state().expect("it blends");
        assert_eq!((blend.color.operation, blend.alpha.operation), (wgpu::BlendOperation::Min, wgpu::BlendOperation::Min));
        assert_eq!(darker_state().write_mask, [9, 0, 0, 0]);
        assert!(!darker_state().depth_write);
    }

    #[test]
    fn a_wide_caster_has_the_better_filter() {
        // Reach Sapien 0x140BA82DB: from 1 of 512 mode 2, over 0.18 mode 1;
        // the remap 0x141B49308 makes them fancy and bilinear.
        assert_eq!(
            [92.0, 93.0, 511.9, 512.0].map(|pixels| filter(pixels, 1.0, false)),
            [ShadowFilter::Point, ShadowFilter::Bilinear, ShadowFilter::Bilinear, ShadowFilter::Fancy]
        );
        assert_eq!(filter(300.0, 2.0, false), ShadowFilter::Fancy, "the throttle's quality counts");
        assert_eq!(filter(256.0, 1.0, true), ShadowFilter::Fancy, "the best quality doubles the share");
        assert!((0..2048).all(|pixels| filter(pixels as f32, 1.0, false) != ShadowFilter::Faster), "the remap leaves faster out");
        // Every filter that the game can choose has its shader.
        let chosen = MODE_REMAP.map(|mode| apply_way(ShadowMode::Compare(MODES[mode])));
        assert_eq!(chosen, [Some(2), Some(3), Some(4), Some(5)]);
    }

    /// A capture reads every map with `shadow apply hq` (mode 3, remapped to
    /// 4), at the sides the sizes chose.
    #[test]
    fn a_snapshot_reads_the_maps_with_the_high_quality_filter() {
        let bounds = blam_sim::render::render_lightmap_shadows::shadow_box([0.0; 3], [0.0, 0.0, -1.0], 1.0, 1.0);
        let draw = |side, mode| ShadowDraw {
            object: None, slot: 0, view: bounds.camera(side), side, bounds, alpha: 1.0, mode, casters: Vec::new(),
        };
        let mut view = ReachShadowsView { draws: vec![draw(16, ShadowMode::Compare(ShadowFilter::Point)), draw(512, ShadowMode::Compare(ShadowFilter::Fancy))] };
        view.for_snapshot();
        assert_eq!(view.draws.iter().map(|draw| (draw.mode, draw.side)).collect::<Vec<_>>(), [
            (ShadowMode::Compare(ShadowFilter::HighQuality), 16),
            (ShadowMode::Compare(ShadowFilter::HighQuality), 512),
        ]);
    }

    #[test]
    fn the_self_shadow_switch_decides_on_an_object_page() {
        let on = StudioSwitches { self_shadow: true, ..StudioSwitches::default() };
        let off = StudioSwitches { self_shadow: false, ..on };
        assert!(objects_cast(WorldKind::Object, Some(&on)));
        assert!(!objects_cast(WorldKind::Object, Some(&off)));
        assert!(!objects_cast(WorldKind::Object, None));
        assert!(objects_cast(WorldKind::Level, None), "a level's objects cast");
        assert!(objects_cast(WorldKind::Level, Some(&off)));
    }

    #[test]
    fn the_shadow_scissor_follows_the_projected_prism() {
        let view = View { size: [400, 300], view: MAT4_IDENTITY, projection: MAT4_IDENTITY, ..View::default() };
        let box_in_view = ShadowBox {
            center: [0.5, 0.5, 0.5],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            extents: [0.25, 0.25, 0.25],
        };
        assert_eq!(shadow_scissor(&view, &box_in_view), Some([250, 187, 100, 76]));
    }
}
