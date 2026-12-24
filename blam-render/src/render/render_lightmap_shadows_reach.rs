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
//!   view and its box does, too (S `0x140A53F80`, `0x140BA6520`), but it must
//!   stand in a cluster that the view sees (S `0x140BA94F0`).
//! - **How many.** The throttle's `max shadow casting objects`: while more cast,
//!   the distance at which shadows end shrinks, a step a frame (X `0x82734530`).
//! - **Side.** Not rounded to a step, twice as large at the game's best setting
//!   (S `0x140BA9591`).
//! - **Way.** Away from the light the object is lit by
//!   (`calculate_shadow_direction`, S `0x140B793A0`); on a page, the studio's.
//! - **Bias.** Each `model`'s own (X `0x831E9CF8`).
//!
//! The box is drawn into the mask by the minimum, in red and alpha (blend 17,
//! X `0x82736498`; `shadows\shadow_apply*.hlsl`).
//!
//! Not drawn: the darkening round the `occlusion spheres` of an object whose
//! `lightmap shadow mode` is `blur` (X `0x82735790`, `0x82737810`). No object of
//! the kit has that mode, and one that had it would cast no map either.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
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
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_reach::{carrier_shown, lamps_cast, lamps_draw_again, push_shadowed_lights, warm_shadowed_lights, world_throttles};
use crate::render::render_mesh::{MeshPart, PartKind};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{
    BOX_ROWS, CasterBias, CasterRules, CasterSet, CasterShape, SHADOW_APPLY, SHADOW_GENERATE, ShadowBoxes, ShadowDraw, ShadowFilter, ShadowGenerate, ShadowKeys,
    ShadowMode, ShadowPass, box_pass, box_rows, shadow_light, shadow_stages, studio_toward,
};
use crate::render::render_ssao_reach::ssao_definition;
use crate::render::render_stages::{ClearValues, Read, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::render_studio::StudioSwitches;
use crate::render::render_view_features::ReachShadowsView;
use crate::render::render_world::WorldKind;
use crate::render::screen_postprocess::ScreenPass;
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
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

/// Rows of a box: [`box_rows`]; then x the shadow's alpha, y the filter (0
/// `sample_percentage_closer_point`, 1 `_PCF_3x3_block` with bilinear weights,
/// 2 `_PCF_5x5_block_predicated`, 3 `_PCF_2x2_block`, 4
/// `_PCF_9x9_block_predicated`); then the channels.
const APPLY_ROWS: usize = BOX_ROWS + 2;

const APPLY_TEXTURES: &[TextureKind] = &[TextureKind::D2, TextureKind::D2, TextureKind::D2];

/// `ANGLE`: the share that the surface's angle leaves, of `cosine`. The kit's
/// variants for the PC all compare without a bias.
///
/// The map's camera looks along the box's forward with its up upward, so to the
/// right is minus the box's left, and depth falls from 1 to 0 along the way.
const APPLY_WGSL: &str = r"
@group(1) @binding(0) var depth_buffer: texture_2d<f32>;
@group(1) @binding(2) var shadow_map: texture_2d<f32>;
@group(1) @binding(4) var normal_buffer: texture_2d<f32>;

// 1 where nothing in the map is nearer to the light than `depth`.
fn lit(texel: vec2<f32>, depth: f32, side: f32) -> f32 {
    let at = vec2<i32>(clamp(floor(texel), vec2<f32>(0.0), vec2<f32>(side - 1.0)));
    return select(0.0, 1.0, textureLoad(shadow_map, at, 0).r <= depth);
}

fn closer_bilinear(p: vec2<f32>, depth: f32, side: f32) -> f32 {
    let b = fract(p);
    var across = array<f32, 3>(1.0 - b.x, 1.0, b.x);
    var down = array<f32, 3>(1.0 - b.y, 1.0, b.y);
    var sum = 0.0;
    for (var row = 0; row < 3; row++) {
        for (var column = 0; column < 3; column++) {
            sum += across[column] * down[row] * lit(p + vec2<f32>(f32(column - 1), f32(row - 1)), depth, side);
        }
    }
    return sum * 0.25;
}

fn closer_fancy(p: vec2<f32>, depth: f32, side: f32) -> f32 {
    let b = fract(p + vec2<f32>(0.5));
    var across = array<f32, 4>(1.0 - b.x, 1.0, 1.0, b.x);
    var down = array<f32, 4>(1.0 - b.y, 1.0, 1.0, b.y);
    var sum = 0.0;
    for (var row = 0; row < 4; row++) {
        for (var column = 0; column < 4; column++) {
            sum += across[column] * down[row] * lit(p + vec2<f32>(f32(column) - 1.5, f32(row) - 1.5), depth, side);
        }
    }
    return sum / 9.0;
}

// `shadow_apply_hq.hlsl`: 8x8 texels, the outer ones by how far the place is
// into its texel. The sixth column and row are the game's `offset_5`, -1 and a
// half texel, as the fourth: so the kit has it.
fn closer_hq(p: vec2<f32>, depth: f32, side: f32) -> f32 {
    let b = fract(p + vec2<f32>(0.5));
    var offsets = array<f32, 8>(-3.5, -2.5, -1.5, -0.5, 0.5, -0.5, 2.5, 3.5);
    var sum = 0.0;
    for (var row = 0; row < 8; row++) {
        var down = 1.0;
        if (row == 0) { down = 1.0 - b.y; } else if (row == 7) { down = b.y; }
        for (var column = 0; column < 8; column++) {
            var across = 1.0;
            if (column == 0) { across = 1.0 - b.x; } else if (column == 7) { across = b.x; }
            sum += across * down * lit(p + vec2<f32>(offsets[column], offsets[row]), depth, side);
        }
    }
    return sum / 49.0;
}

// `shadow_apply_faster.hlsl`: four texels half a texel off, alike.
fn closer_faster(p: vec2<f32>, depth: f32, side: f32) -> f32 {
    var sum = 0.0;
    for (var row = 0; row < 2; row++) {
        for (var column = 0; column < 2; column++) {
            sum += lit(p + vec2<f32>(f32(column) - 0.5, f32(row) - 0.5), depth, side);
        }
    }
    return sum * 0.25;
}

fn closer(p: vec2<f32>, depth: f32, side: f32, quality: f32) -> f32 {
    if (quality > 3.5) {
        return closer_hq(p, depth, side);
    } else if (quality > 2.5) {
        return closer_faster(p, depth, side);
    } else if (quality > 1.5) {
        return closer_fancy(p, depth, side);
    } else if (quality > 0.5) {
        return closer_bilinear(p, depth, side);
    }
    return lit(p, depth, side);
}

@fragment
fn fs_box(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    let seen = textureLoad(depth_buffer, pixel, 0).r;
    if (seen <= 0.0) {
        discard;
    }
    // Beside the box the map's edge would answer, and past its end nothing.
    let place = in_box(seen_at(frag.xy, seen));
    if (any(abs(place) > vec3<f32>(1.0))) {
        discard;
    }
    let normal = textureLoad(normal_buffer, pixel, 0).xyz * 2.0 - 1.0;
    let cosine = -dot(normal, shadow.box_rows[5].xyz);
    // From the middle of the box on the shadow fades to its end.
    var falloff = clamp(place.x, 0.0, 1.0);
    falloff *= falloff;
    let settings = shadow.box_rows[8];
    let darkness = settings.x * (1.0 - falloff * falloff) * (ANGLE);
    var darken = 1.0;
    if (darkness > 0.001) {
        let side = shadow.box_rows[4].w;
        let texel = (vec2<f32>(-place.y, place.z) * 0.5 + vec2<f32>(0.5)) * side;
        darken = clamp(1.01 - darkness + closer(texel, 0.5 - 0.5 * place.x, side, settings.y) * darkness, 0.0, 1.0);
        darken *= darken;
    }
    let channels = shadow.box_rows[9];
    return vec4<f32>(darken * channels.x + channels.z, 0.0, 0.0, darken * channels.y + channels.w);
}
";

fn apply_text() -> String {
    APPLY_WGSL.replace("ANGLE", ShadowRules::REACH.apply.angle_wgsl())
}

fn apply_pass() -> Result<Arc<ShaderPass>, String> {
    let point = SamplerState::point_clamp();
    box_pass("reach shadow apply", Some(&apply_text()), APPLY_ROWS, APPLY_TEXTURES)
        .entry(SHADOW_APPLY)
        .state(ShadowRules::REACH.apply.state(darker(), mask_channels()))
        .texture("depth_buffer", MaterialTexture::frame(TargetRef::Depth, point))
        .texture("shadow_map", MaterialTexture::frame(MAP, point))
        .texture("normal_buffer", MaterialTexture::frame(NORMAL, point))
        .build()
}

/// Explicit 144 (`shadows\shadow_single_pass_apply.hlsl`; S `0x140B7233F`,
/// `0x140B412D0`): the mask onto what the single pass left in the albedo. The
/// shader multiplies by `g_exposure.w`, which is 1 at any exposure. It writes
/// every channel, and nothing of what was there counts.
fn single_pass() -> ScreenPass {
    ScreenPass::new(
        "reach shadow single pass apply",
        2,
        0,
        r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    let mask = textureLoad(input0, pixel, 0);
    let image = textureLoad(input1, pixel, 0);
    return vec4<f32>(image.rgb * dot(mask.xw, vec2<f32>(0.5)), image.a / 256.0);
}
",
    )
}

// ---------------------------------------------------------------------------
// The casters

/// Solid parts cast, those with holes and those that sway through their own
/// `shadow_generate` (`render_shadows_generate`, M `0x140883CF0`: pass 3, entry
/// 10).
struct ReachCasters;

impl CasterRules for ReachCasters {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        let sways = material.passes.facts(SHADOW_GENERATE).animates;
        let mut own = false;
        material.passes.passes(&mut |entry, _, pass| own |= entry == SHADOW_GENERATE && (sways || pass.fragment.is_some()));
        Some(if own { CasterShape::Cutout } else { CasterShape::Solid })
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

/// The filter as the shader's number.
fn filter_row(mode: ShadowMode) -> f32 {
    match mode {
        ShadowMode::Compare(ShadowFilter::Point) => 0.0,
        ShadowMode::Compare(ShadowFilter::Bilinear) => 1.0,
        ShadowMode::Compare(ShadowFilter::Fancy) => 2.0,
        ShadowMode::Compare(ShadowFilter::Faster) => 3.0,
        ShadowMode::Compare(ShadowFilter::HighQuality) => 4.0,
        // Of other games.
        ShadowMode::Variance { .. } | ShadowMode::Projected => 0.0,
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

/// The same posed prism as the apply shader. At an eye-plane crossing, the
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
        let wide = BoundingSphere { radius: state.sphere.radius * rules.sphere_scale, ..state.sphere };
        let in_sight = match (walk, state.cluster) {
            (Some(walk), Some(cluster)) => walk.region.clusters.iter().any(|reached| reached.cluster == cluster),
            (None, _) | (_, None) => true,
        };
        if !state.shown
            || !in_sight
            || !casts(objects, object, state.placed.life)
            || !carrier_shown(cx.input, objects, object)
            || sphere_test(&planes, &wide) == SphereTest::Outside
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
    boxes: ShadowBoxes,
    /// Scales of the mask's red and alpha, then their offsets.
    channels: [f32; 4],
    single_pass: ScreenPass,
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
        let boxes = ShadowBoxes::load(sink, vec![apply_pass().map_err(LoadError::Failed)?]);
        let channels = ssao_definition(cx).map_or(DEFAULT_CHANNELS, |definition| definition.shadow_channels());
        let single_pass = single_pass();
        cx.sink.stage(single_pass.stage());
        Ok(Some(Self { throttles, high_quality: cx.options.video.high_shadow_quality, shadowed_lights, casters, boxes, channels, single_pass }))
    }

    fn rules(&self) -> Option<ObjectShadowRules> {
        ShadowRules::REACH.object.map(|mut rules| {
            rules.side.high_quality = self.high_quality;
            rules
        })
    }

    /// The map of `draw` and its box over the mask.
    fn push(&self, cx: &FrameContext<'_>, draw: &ShadowDraw, bias: CasterBias, out: &mut StageList<ReachGame>) {
        let view = &cx.input.view;
        let seen = self.boxes.seen_from(view);
        let clear = ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: None };
        let pass = ShadowPass {
            map: TargetId::ShadowMap,
            format: wgpu::TextureFormat::Depth32Float,
            generate: ShadowGenerate { entry: SHADOW_GENERATE, state: Some(bias.state()), clear },
            blur: &|_| Vec::new(),
            apply: &|draw| {
                let mut rows = box_rows(view, &draw.bounds, draw.side);
                rows.extend([[draw.alpha, filter_row(draw.mode), 0.0, 0.0], self.channels]);
                StageDesc {
                    targets: TargetSet { color: vec![MASK], ..TargetSet::default() },
                    reads: vec![(TargetRef::Depth, Read::Material), (MAP, Read::Material), (NORMAL, Read::Material)],
                    scissor: shadow_scissor(view, &draw.bounds),
                    ..self.boxes.stage(&seen, &[0], rows)
                }
            },
        };
        // The view's keys chose the slot; what the map holds is worked out
        // again and is the same.
        shadow_stages(cx, &pass, std::slice::from_ref(draw), &ShadowKeys::default(), ReachSlot::Shadows, out);
    }

    fn push_always(&self, out: &mut StageList<ReachGame>) {
        out.push(
            ReachSlot::ShadowMaskClear,
            StageDesc {
                targets: TargetSet { color: vec![MASK], ..TargetSet::default() },
                clear: Some(ClearValues { color: Some(MASK_CLEAR), depth: None, stencil: None }),
                ..StageDesc::clear(StageId::ShadowMaskClear)
            },
        );
        out.push(ReachSlot::SinglePassMask, self.single_pass.draw(StageId::SinglePassMask, &[MASK, ALBEDO], TargetRef::Hdr, &[]));
    }
}

impl FrameFeature<ReachGame> for ReachShadows {
    /// The budget takes one step for a frame of the view (`choose_shadows`), and
    /// goes where it comes to rest in its first.
    fn view(&self, cx: &ViewContext<'_>, state: &mut ReachViewState, out: &mut ReachView) {
        let Some(rules) = self.rules() else { return };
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
                view: bias_of(states.objects(), caster.object).camera(caster.bounds.camera(chosen.side)),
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
        if let Some(rules) = self.rules() {
            let side = if rules.side.high_quality { 2 * rules.side.most } else { rules.side.most };
            out.push(TargetDesc::sized(TargetId::ShadowMap, wgpu::TextureFormat::Depth32Float, [side; 2]));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.push_always(out);
        let objects = cx.world.objects.objects();
        for draw in cx.game.reach().map_or(&[][..], |view| &view.shadows.draws[..]) {
            let bias = draw.object.map_or(ShadowRules::REACH.apply.caster, |object| bias_of(objects, object));
            self.push(cx, draw, bias, out);
        }
        push_shadowed_lights(cx, &self.casters, out);
    }

    /// Another view can have any caster. Its map's pipeline depends on the bias,
    /// so there is a map of all casters for each.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.push_always(out);
        if self.shadowed_lights {
            warm_shadowed_lights(cx, &self.casters, out);
        }
        let Some(rules) = self.rules().filter(|_| self.throttles.shadow_casters > 0) else { return };
        let states = cx.world.objects;
        let mut by_slope: BTreeMap<u32, (ObjectIndex, Vec<u32>)> = BTreeMap::new();
        for (object, _) in states.objects().iter() {
            if casts(states.objects(), object, states.row(object).placed.life) {
                let slope = bias_of(states.objects(), object).slope.to_bits();
                self.casters.of_family(states, object, &mut by_slope.entry(slope).or_insert_with(|| (object, Vec::new())).1);
            }
        }
        for (object, mut casters) in by_slope.into_values() {
            casters.sort_unstable();
            casters.dedup();
            let bounds = caster_box(states, object, shadow_direction(&states.row(object).light, &rules));
            let mode = ShadowMode::Compare(ShadowFilter::Point);
            let view = View { size: [rules.side.least; 2], ..cx.input.view };
            let draw = ShadowDraw { object: Some(object), slot: 0, view, side: rules.side.least, bounds, alpha: 1.0, mode, casters };
            self.push(cx, &draw, bias_of(states.objects(), object), out);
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
    use blam_sim::render::render_view::MAT4_IDENTITY;
    use blam_tags::math::real_math::{dot, minus};

    use crate::render::render_shadow_pass::tests::assert_valid_box;

    #[test]
    fn the_shaders_are_valid() {
        assert_valid_box(APPLY_ROWS, &apply_text());
        let pass = single_pass();
        let source: &str = pass.stage().source().text();
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        let checked = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module);
        assert!(checked.is_ok(), "{checked:?}");
    }

    /// The shader takes the texel and the depth from the place in the box; the
    /// casters are drawn with the box's camera. Both must say the same.
    #[test]
    fn a_place_in_the_box_is_where_the_camera_puts_it() {
        let bounds = shadow_box([3.0, -2.0, 1.0], [0.5, -0.3, -0.7], 1.5, 2.0);
        let camera = bounds.camera(512);
        for place in [[4.0, -2.5, 0.3], [2.5, -1.0, 1.4], [3.2, -3.0, -0.4]] {
            let from_center = minus(place, bounds.center);
            let axis = |axis: [f32; 3], half: f32| dot(from_center, axis) / half;
            let [along, left, up] = [axis(bounds.forward, bounds.extents[0]), axis(bounds.left, bounds.extents[1]), axis(bounds.up, bounds.extents[2])];
            let clip = camera.clip(place);
            let told = [-left, up, 0.5 - 0.5 * along];
            assert!((0..3).all(|k| (clip[k] / clip[3] - told[k]).abs() < 1e-4), "{clip:?} {told:?}");
        }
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
        assert_eq!(
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [ShadowFilter::Point, ShadowFilter::Bilinear, ShadowFilter::Fancy, ShadowFilter::Faster, ShadowFilter::HighQuality]
                .map(|filter| filter_row(ShadowMode::Compare(filter)))
        );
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
