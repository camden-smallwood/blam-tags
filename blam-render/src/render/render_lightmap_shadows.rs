//! Halo 3 and ODST lightmap shadows, ambient shadows, and studio self shadow.
//!
//! A shadow falls inside a box ([`ShadowBox`]). Its far and its near faces mark
//! what stands in it in the stencil (`shadow_geometry.hlsl`), then the box is
//! drawn once more where the mark is (`shadow_apply.hlsl`): with a map of the
//! casters (Halo 3 `0x140829CB0`, ODST `0x1408B6D30`), or with the occlusion
//! spheres of a model whose shadow is soft (`0x140828760`, ODST `0x1408B57E0`).

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO3_SHADOW_APPLY_ALBEDO, HALO3_SHADOW_APPLY_BILINEAR, HALO3_SHADOW_APPLY_FANCY, HALO3_SHADOW_APPLY_FASTER, HALO3_SHADOW_APPLY_POINT,
    HALO3_SHADOW_GEOMETRY,
};
use blam_sim::objects::object_definitions::{LightmapShadowMode, ShadowKind};
use blam_sim::objects::object_distances::{DistanceScales, ObjectDistances};
use blam_sim::objects::object_markers::{MarkerFallback, MarkerRule};
use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::rasterizer_performance_throttles::{DistanceRange, LevelThrottles};
use blam_sim::render::render_lightmap_shadows::{CasterCamo, ShadowBox, ShadowCandidate, choose_shadows, shadow_direction};
use blam_sim::render::render_objects_static_lighting::probe_heading;
use blam_sim::render::render_view::{View, invert};
use blam_sim::sky_atm::atmosphere::AtmosphereConstants;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{dot, length, minus, normalize3d, plus, plus_scaled, scaled};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::{SHADOW_VOLUME_MARK, ShadowVolumeMode};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_reach::{carrier_shown, world_throttles};
use crate::render::render_mesh::{MeshPart, PartKind};
use crate::render::render_object_layer::{is_gone, object_throttle};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{
    CasterRules, CasterSet, CasterShape, SHADOW_APPLY, ShadowBoxes, ShadowDraw, ShadowFilter, ShadowGenerate, ShadowMode, ShadowPass, casts_itself,
    shadow_light, shadow_stages, studio_toward,
};
use crate::render::render_stages::{
    ClearValues, DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, StageView, TargetDesc, TargetRef,
    TargetSet,
};
use crate::render::render_view_features::Halo3ShadowsView;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::{WorldKind, WorldRef};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::gen3_entries::ALBEDO;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

pub use crate::render::render_shadow_pass::SHADOW_GENERATE;

const SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MAP_SIDE: u32 = 512;
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);
const DARK: TargetRef = TargetRef::Frame(TargetId::Dark);
const CAPSULE_COUNT: usize = 20;
/// The parts of [`ApplyBoxes`]: the two marks, an apply for each filter, and the
/// apply of a soft shadow.
const FAR_MARK: u16 = 0;
const NEAR_MARK: u16 = 1;
const POINT: u16 = 2;
const FASTER: u16 = 3;
const BILINEAR: u16 = 4;
const FANCY: u16 = 5;
const AMBIENT: u16 = 6;

/// The apply of each filter (the choice at `0x140829D34`, ODST `0x1408B6DB4`),
/// in the order of the parts from [`POINT`]. The plain `shadow_apply` is the
/// games' own debug choice.
const FILTERS: [EngineShaderId; 4] = [HALO3_SHADOW_APPLY_POINT, HALO3_SHADOW_APPLY_FASTER, HALO3_SHADOW_APPLY_BILINEAR, HALO3_SHADOW_APPLY_FANCY];

fn filter_way(filter: ShadowFilter) -> u16 {
    match filter {
        ShadowFilter::Point => POINT,
        ShadowFilter::Faster => FASTER,
        ShadowFilter::Bilinear => BILINEAR,
        ShadowFilter::Fancy | ShadowFilter::HighQuality => FANCY,
    }
}

fn darken() -> BlendKey {
    BlendKey::new(Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    }))
}

/// The light's camera. Its depth grows from the light, which is what
/// `shadow_apply.hlsl` compares with.
fn light_camera(bounds: &ShadowBox, side: u32) -> View {
    ShadowRules::HALO3.apply.caster.map_camera(bounds.camera(side))
}

/// The state of a box's faces: they only mark (`shadow_geometry`).
fn mark_state(cull: CullKey, mode: ShadowVolumeMode) -> PassState {
    PassState { cull, stencil: mode.key(), ..PassState::default() }
}

/// The box's far faces, where the marks are. The game's draw takes the mark off
/// as well; ours reads the depth it is attached to, so it writes no stencil.
/// Nothing asks for the mark afterwards, and the next box sets its own.
fn apply_state() -> PassState {
    PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: ShadowVolumeMode::Marked.key(),
        ..ShadowRules::HALO3.apply.state(darken(), [7, 7, 0, 0])
    }
}

fn kit_box(cx: &MaterialBuild<'_>, shader: EngineShaderId, state: PassState) -> Result<ShaderPass, String> {
    Ok(ShaderPass::engine(cx, shader, 0)?.entry(SHADOW_APPLY).layout(position_layout().id()).state(state))
}

/// An apply reads the scene's depth and normals, and `map` if it has one.
fn kit_apply(cx: &MaterialBuild<'_>, shader: EngineShaderId, map: Option<TargetId>) -> Result<Arc<ShaderPass>, String> {
    let point = SamplerState::point_clamp();
    let pass = kit_box(cx, shader, apply_state())?
        .texture("zbuffer", MaterialTexture::frame(TargetRef::Depth, point))
        .texture("normal_buffer", MaterialTexture::frame(NORMAL, point));
    match map {
        Some(map) => pass.texture("shadow", MaterialTexture::frame(TargetRef::Frame(map), point)),
        None => pass,
    }
    .build()
}

/// The boxes of the shadows that lie in `map`, with a part for each way to draw
/// one.
#[derive(Clone, Copy)]
struct ApplyBoxes {
    boxes: ShadowBoxes,
    map: TargetId,
    /// There is a part [`AMBIENT`].
    ambient: bool,
}

impl ApplyBoxes {
    /// `None`, with a note, if the kit's shaders are of no use.
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, map: TargetId) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let mark = |cull, mode| kit_box(materials, HALO3_SHADOW_GEOMETRY, mark_state(cull, mode))?.build();
        let marks = [(CullKey::FRONT, ShadowVolumeMode::FarFaces), (CullKey::BACK, ShadowVolumeMode::NearFaces)].map(|(cull, mode)| mark(cull, mode));
        let applies = FILTERS.map(|shader| kit_apply(materials, shader, Some(map)));
        let mut ways = match marks.into_iter().chain(applies).collect::<Result<Vec<_>, _>>() {
            Ok(ways) => ways,
            Err(why) => {
                cx.note(format!(r"no object shadows (shaders\shadow_geometry_hlsl, shaders\shadow_apply_*_hlsl): {why}"));
                return Ok(None);
            }
        };
        // An object's own page has no soft shadow.
        let ambient = map == TargetId::ShadowMap;
        let soft = ambient.then(|| kit_apply(materials, HALO3_SHADOW_APPLY_ALBEDO, None));
        let ambient = match soft {
            Some(Ok(pass)) => {
                ways.push(pass);
                true
            }
            Some(Err(why)) => {
                cx.note(format!(r"no soft object shadows (shaders\shadow_apply_hlsl): {why}"));
                false
            }
            None => false,
        };
        Ok(Some(Self { boxes: ShadowBoxes::load(sink, ways), map, ambient }))
    }

    /// The box of `values` drawn `ways`.
    fn stage(self, view: &View, ways: &[u16], values: &Arc<DrawOverrides>) -> StageDesc {
        let mut stage = self.boxes.stage(&self.boxes.seen_from(view), ways, values);
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.order = DrawOrder::AsListed;
        }
        stage.stencil_reference = SHADOW_VOLUME_MARK;
        stage.targets.depth = Some(TargetRef::Depth);
        stage
    }

    /// The far faces, then the near ones.
    fn marks(self, view: &View, values: &Arc<DrawOverrides>) -> StageDesc {
        StageDesc { id: StageId::ShadowStencil, ..self.stage(view, &[FAR_MARK, NEAR_MARK], values) }
    }

    /// `reads`: the map, if it has one.
    fn apply(self, view: &View, ways: &[u16], values: &Arc<DrawOverrides>, reads: Option<TargetRef>) -> StageDesc {
        let id = if self.map == TargetId::SelfShadowMap { StageId::SelfShadowApply } else { StageId::ShadowApply };
        StageDesc {
            id,
            targets: TargetSet { color: vec![TargetRef::Hdr, DARK], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            reads: [TargetRef::Depth, NORMAL].into_iter().chain(reads).map(|target| (target, Read::Material)).collect(),
            depth_read_only: true,
            ..self.stage(view, ways, values)
        }
    }

    /// Map, marks and apply of each of `draws`, applied `ways` in turn.
    fn push_ways(self, cx: &FrameContext<'_>, draws: &[ShadowDraw], ways: &dyn Fn(&ShadowDraw) -> Vec<u16>, out: &mut StageList<Halo3Game>) {
        let view = &cx.input.view;
        let pass = ShadowPass {
            map: self.map,
            format: SHADOW_MAP_FORMAT,
            generate: ShadowGenerate {
                entry: SHADOW_GENERATE,
                state: Some(ShadowRules::HALO3.apply.caster.map_state()),
                clear: ClearValues { depth: Some(1.0), ..ClearValues::default() },
            },
            blur: &|draw| vec![self.marks(view, &map_values(cx, draw))],
            apply: &|draw| self.apply(view, &ways(draw), &map_values(cx, draw), Some(TargetRef::Frame(self.map))),
        };
        shadow_stages(cx, &pass, draws, &Default::default(), Halo3Slot::Shadows, out);
    }

    fn push_mapped(self, cx: &FrameContext<'_>, draws: &[ShadowDraw], out: &mut StageList<Halo3Game>) {
        let way = |draw: &ShadowDraw| match draw.mode {
            ShadowMode::Compare(filter) => vec![filter_way(filter)],
            ShadowMode::Projected | ShadowMode::Variance { .. } => Vec::new(),
        };
        self.push_ways(cx, draws, &way, out);
    }

    /// `draw` applied with every filter.
    fn push_warm(self, cx: &FrameContext<'_>, draw: &ShadowDraw, out: &mut StageList<Halo3Game>) {
        self.push_ways(cx, std::slice::from_ref(draw), &|_| vec![POINT, FASTER, BILINEAR, FANCY], out);
    }

    /// The soft shadow of `capsules` (`0x140828760`). Between the marks and the
    /// apply the game draws the object itself with stencil mode 13, which takes
    /// the mark off it: its soft shadow falls on everything but itself.
    fn push_ambient(self, cx: &FrameContext<'_>, draw: &ShadowDraw, capsules: &[[[f32; 4]; 2]], out: &mut StageList<Halo3Game>) {
        if !self.ambient {
            return;
        }
        let view = &cx.input.view;
        let values = ambient_values(cx, draw, capsules);
        out.push(Halo3Slot::Shadows, self.marks(view, &values));
        if let Some(own) = unmarked(cx, draw) {
            out.push(Halo3Slot::Shadows, own);
        }
        out.push(Halo3Slot::Shadows, self.apply(view, &[AMBIENT], &values, None));
    }
}

/// The family of the draw's object as the view shows it, taking the mark off its
/// surfaces: `clear_ambient` (`0x14085E750`). `None`: the view shows none of it.
fn unmarked(cx: &FrameContext<'_>, draw: &ShadowDraw) -> Option<StageDesc> {
    let set = &cx.visible.set;
    let of_family = |slot: u32| {
        let row = cx.world.instance(slot);
        let root = row.object.and_then(|object| cx.world.objects.objects().get(object)).map(|object| object.root);
        row.tags.intersects(DrawableTags::OBJECT) && root.is_some() && root == draw.object
    };
    let slots: Vec<(u32, f32)> = set.instances.iter().copied().filter(|&(slot, _)| of_family(slot)).collect();
    if slots.is_empty() {
        return None;
    }
    let mut parts: Vec<_> = slots.iter().filter_map(|&(slot, _)| Some((slot, set.parts_of(slot)?.clone()))).collect();
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    Some(StageDesc {
        targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
        view: Some(Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(slots, parts)), viewport: None })),
        stencil_reference: SHADOW_VOLUME_MARK,
        ..StageDesc::draw(
            StageId::ShadowStencil,
            DrawStage {
                select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::Opaque },
                entry: ALBEDO,
                state_override: Some(mark_state(CullKey::NONE, ShadowVolumeMode::Marked)),
                ..DrawStage::default()
            },
        )
    })
}

/// Values by the names of `shadow_geometry.hlsl` and `shadow_apply.hlsl`. A pass
/// takes those it has.
type Values = Vec<(Option<u32>, &'static str, OverrideValue)>;

/// The names every apply has: the inscatter's scale and offset (`_3`, `_4`), a
/// pixel's place in the clip space (`_7`), the direction toward the light
/// (`_9`) and the strength.
const APPLY_VALUES: [&str; 5] =
    ["p_lighting_constant_3", "p_lighting_constant_4", "p_lighting_constant_7", "p_lighting_constant_9", "k_ps_constant_shadow_alpha"];
/// And the names of one with a map: from the camera to the map (`_0` to `_2`),
/// and from the stored depth to the distance (`_8`).
const MAP_VALUES: [&str; 4] = ["p_lighting_constant_0", "p_lighting_constant_1", "p_lighting_constant_2", "p_lighting_constant_8"];
const AMBIENT_VALUES: [&str; 3] = ["view_inverse_matrix", "occlusion_spheres", "occlusion_spheres_count"];
/// What puts the box in place, in both files' vertex stages.
const BOX_VALUES: [&str; 2] = ["Position_Compression_Scale", "Nodes"];

/// The unit prism at `bounds`, `grown` times as large.
fn box_values(bounds: &ShadowBox, grown: f32) -> Values {
    let ShadowBox { forward: f, left: l, up: u, center: c, extents } = *bounds;
    let [x, y, z] = scaled(extents, grown);
    let node: Vec<[f32; 4]> = (0..3).map(|axis| [f[axis], l[axis], u[axis], c[axis]]).collect();
    let values = [OverrideValue::Vec4([x, y, z, 1.0]), OverrideValue::Rows(node.into())];
    BOX_VALUES.into_iter().zip(values).map(|(name, value)| (None, name, value)).collect()
}

fn vec4_values(names: &[&'static str], values: &[[f32; 4]]) -> Values {
    names.iter().zip(values).map(|(name, value)| (None, *name, OverrideValue::Vec4(*value))).collect()
}

/// The values of [`APPLY_VALUES`].
fn apply_values(view: &View, draw: &ShadowDraw, scale: [f32; 3], offset: [f32; 3]) -> Values {
    let row = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
    let [width, height] = view.size.map(|side| 2.0 / side.max(1) as f32);
    let toward = scaled(draw.bounds.forward, -1.0);
    vec4_values(&APPLY_VALUES, &[row(scale), row(offset), [width, height, -1.0, -1.0], row(toward), [draw.alpha; 4]])
}

fn inscatter_of(cx: &FrameContext<'_>, draw: &ShadowDraw) -> ([f32; 3], [f32; 3]) {
    cx.game.halo3().map_or(([0.0; 3], [0.0; 3]), |view| apply_inscatter(&view.fog, cx.input.view.position, &draw.bounds))
}

fn map_values(cx: &FrameContext<'_>, draw: &ShadowDraw) -> Arc<DrawOverrides> {
    let view = &cx.input.view;
    let to_map = CameraToMap::new(view, &draw.bounds, draw.side);
    let (scale, offset) = inscatter_of(cx, draw);
    let mut values = box_values(&draw.bounds, 1.0);
    values.extend(vec4_values(&MAP_VALUES, &to_map.rows()));
    values.extend(apply_values(view, draw, scale, plus_scaled(offset, scale, -to_map.eye_ahead)));
    Arc::new(DrawOverrides { values, ..DrawOverrides::default() })
}

/// The game draws a soft shadow's box twice as large, and scales the inscatter
/// by the stored depth, not the distance.
fn ambient_values(cx: &FrameContext<'_>, draw: &ShadowDraw, capsules: &[[[f32; 4]; 2]]) -> Arc<DrawOverrides> {
    let view = &cx.input.view;
    let inverse = invert(&view.view_projection()).unwrap_or_default();
    let (scale, offset) = inscatter_of(cx, draw);
    let spheres = [
        OverrideValue::Matrix(std::array::from_fn(|at| inverse[at / 4][at % 4])),
        OverrideValue::Rows(capsules.iter().flatten().copied().collect()),
        OverrideValue::Int(capsules.len() as i32),
    ];
    let mut values = box_values(&draw.bounds, 2.0);
    values.extend(AMBIENT_VALUES.into_iter().zip(spheres).map(|(name, value)| (None, name, value)));
    values.extend(apply_values(view, draw, scale, offset));
    Arc::new(DrawOverrides { values, ..DrawOverrides::default() })
}

/// How `shadow_apply.hlsl` gets from a pixel and its stored depth to the map.
/// It makes `z = 1 / (depth * scale + bias)`, which is the distance ahead of the
/// eye, negated, and takes `(x z, y z, z, 1)` by three rows.
///
/// An object's page may have no eye, and then the distance is no reciprocal of
/// the depth. Such a view gets an eye straight behind the box, [`FAR_EYE`] times
/// the box's radius away: over the box its rays and its reciprocal are as good as
/// straight, about a fifth of a texel off.
struct CameraToMap {
    axes: [[f32; 4]; 3],
    scale: f32,
    bias: f32,
    /// How far the texture coordinates of a texel's corner are from its middle.
    texel: f32,
    /// How much farther ahead that eye sees a point than the view's own does.
    eye_ahead: f32,
}

const FAR_EYE: f32 = 2048.0;

impl CameraToMap {
    fn new(view: &View, bounds: &ShadowBox, side: u32) -> Self {
        let forward = view.forward;
        let place = view.relative_world();
        let [across, up] = [0, 1].map(|axis| {
            let half = view.size[axis].max(1) as f32 * 0.5;
            scaled([place[axis][0], place[axis][1], place[axis][2]], half)
        });
        let first = [place[3][0], place[3][1], place[3][2]];
        let middle = plus(plus(first, across), up);

        // The eye, and a point at distance `t` of it on the ray of clip `x`, `y`:
        // `eye + t * (x * across + y * up + ahead)`.
        let (eye, [across, up, ahead], scale, bias, eye_ahead) = match view.inverse_distance() {
            Some([constant, slope]) => {
                let unit = 1.0 / dot(middle, forward);
                (view.position, [across, up, middle].map(|ray| scaled(ray, unit)), -slope, -constant, 0.0)
            }
            None => {
                let [numerator, slope, denominator, _] = view.depth_to_distance();
                let [nearest, slope] = [numerator, slope].map(|value| value / denominator);
                let unit = 1.0 / place[3][3];
                let center = dot(forward, minus(bounds.center, view.position));
                let far = FAR_EYE * length(bounds.extents);
                // From the box's middle to the middle of the picture.
                let aside = plus(minus(view.position, bounds.center), scaled(middle, unit));
                let aside = plus_scaled(aside, forward, -dot(aside, forward));
                let rays = [scaled(across, unit / far), scaled(up, unit / far), plus_scaled(forward, aside, 1.0 / far)];
                // `1 / (far + t - center)` near `t = center`.
                let (scale, bias) = (slope / (far * far), -(1.0 + (center - nearest) / far) / far);
                (plus_scaled(bounds.center, forward, -far), rays, scale, bias, far - center)
            }
        };

        let from_center = minus(eye, bounds.center);
        let used = side as f32 / MAP_SIDE as f32;
        let axis = |along: [f32; 3], by: f32, middle: f32| {
            let [x, y, z] = [across, up, ahead].map(|ray| -by * dot(along, ray));
            [x, y, z, by * dot(along, from_center) + middle]
        };
        let [ahead_extent, left_extent, up_extent] = bounds.extents;
        Self {
            axes: [
                axis(bounds.left, -0.5 * used / left_extent, 0.5 * used),
                axis(bounds.up, 0.5 * used / up_extent, 0.5 * used),
                axis(bounds.forward, 0.5 / ahead_extent, 0.5),
            ],
            scale,
            bias,
            texel: std::f32::consts::SQRT_2 / side as f32,
            eye_ahead,
        }
    }

    /// The values of [`MAP_VALUES`].
    fn rows(&self) -> [[f32; 4]; 4] {
        let [x, y, z] = self.axes;
        [x, y, z, [self.scale, self.bias, self.texel, 0.0]]
    }
}

fn shadow_filter(pixels: f32, quality: f32) -> ShadowFilter {
    let resolution = pixels.trunc() * quality / MAP_SIDE as f32;
    if resolution <= 0.18 {
        ShadowFilter::Point
    } else if resolution < 1.0 {
        ShadowFilter::Faster
    } else {
        ShadowFilter::Bilinear
    }
}

/// A model's two marker names and radius (`0x140829492`).
struct Capsule {
    markers: [String; 2],
    radius: f32,
}

fn capsules_of(cx: &LoadCx<'_>, object: &TagReference) -> Vec<Capsule> {
    let Some(object) = cx.tags.noted(cx.tags.tag(object)) else { return Vec::new() };
    let Some(holder) = object.root().holder_of("model") else { return Vec::new() };
    let Some(model) = holder.reference("model").and_then(|model| cx.tags.noted(cx.tags.tag(model))) else { return Vec::new() };
    model.root().elements("occlusion spheres").into_iter().filter_map(|row| {
        let radius = row.real("radius");
        (radius.is_finite() && radius > 0.0).then(|| Capsule {
            markers: ["marker 1 name", "marker 2 name"].map(|name| row.string_id(name).to_owned()),
            radius,
        })
    }).take(CAPSULE_COUNT).collect()
}

fn capsule_rows(states: &ObjectStates, object: ObjectIndex, capsule: &Capsule) -> Option<[[f32; 4]; 2]> {
    let model = states.objects().model_of(object)?;
    let state = states.row(object);
    let rule = MarkerRule { empty: MarkerFallback::None, missing: MarkerFallback::None, most: 1 };
    let marker = |name: &str| {
        let at = model.find(object, name, &state.permutations, &rule).into_iter().next()?;
        Some(transform_point(&states.marker(&at), [0.0; 3]))
    };
    let a = marker(&capsule.markers[0])?;
    let b = marker(&capsule.markers[1])?;
    Some(capsule_between(a, b, capsule.radius))
}

/// The middle and the radius, then the axis at unit length and half its length.
/// `0x14005EFA0` leaves an axis shorter than 0.0001 as it is and calls its
/// length 0.
fn capsule_between(a: [f32; 3], b: [f32; 3], radius: f32) -> [[f32; 4]; 2] {
    let center = scaled(plus(a, b), 0.5);
    let (axis, length) = normalize3d(minus(a, b));
    let length = if length < 0.0001 { 0.0 } else { length };
    [[center[0], center[1], center[2], radius], [axis[0], axis[1], axis[2], 0.5 * length]]
}

/// An opaque part casts by its shader's `shadow_generate`, solid or not (Sapien,
/// Halo 3 `0x14085E700`: entry 11; ODST `0x1408D3A30`: entry 10). One whose
/// template has none casts nothing (ODST `0x1408A6C50`).
pub(crate) struct Halo3Casters;

/// The rules an edit makes stand-ins by, for the objects it makes
/// ([`EditStandIns`](crate::render::render_shadow_pass::EditStandIns)).
/// Halo 3 and ODST make the stand-ins that their load makes
/// ([`Halo3Shadows::load`]), with both faces of a two-sided part. The rows an
/// edit adds to the other games' levels cast themselves
/// ([`CasterSet::edited`]).
pub(crate) fn edit_caster_rules(game: GameId) -> Option<&'static dyn CasterRules> {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => Some(&Halo3Casters),
        _ => None,
    }
}

impl CasterRules for Halo3Casters {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _tags: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        casts_itself(material).then_some(CasterShape::Cutout)
    }
}

/// The level's object lightmap shadows. Loaded over the merged scene so the
/// caster index sees the final slots.
pub struct Halo3Shadows {
    game: GameId,
    casters: Arc<CasterSet>,
    boxes: Option<ApplyBoxes>,
    capsules: HashMap<TagReference, Vec<Capsule>>,
    throttles: LevelThrottles,
    object_throttle: DistanceScales,
}

impl Halo3Shadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let throttles = world_throttles(cx);
        if cx.kind == WorldKind::Object {
            return Ok(None);
        }
        let structure = !throttles.set.flags.disable_dynamic_lights && !throttles.set.flags.disable_dynamic_light_shadows;
        let casters = Arc::new(CasterSet::load(cx, sink, &Halo3Casters, structure));
        let boxes = ApplyBoxes::load(cx, sink, TargetId::ShadowMap)?;
        let mut capsules = HashMap::new();
        for (object, _) in cx.states.objects().iter() {
            let Some(definition) = cx.states.objects().definition_of(object) else { continue };
            if definition.shadow.mode == LightmapShadowMode::Blur {
                capsules.entry(definition.tag.clone()).or_insert_with(|| capsules_of(cx, &definition.tag));
            }
        }
        Ok(Some(Self { game: cx.known_game()?, casters, boxes, capsules, throttles, object_throttle: object_throttle(cx) }))
    }

    pub(crate) fn caster_set(&self) -> Arc<CasterSet> {
        Arc::clone(&self.casters)
    }
}

impl LayerOutput for Halo3Shadows {
    fn rebase(&mut self, at: SceneBase) {
        Arc::make_mut(&mut self.casters).rebase(at.instance);
        if let Some(boxes) = &mut self.boxes {
            boxes.boxes.rebase(at.instance);
        }
    }
}

impl FrameFeature<Halo3Game> for Halo3Shadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        let Some(rules) = ShadowRules::HALO3.object else { return };
        let objects = cx.world.objects.objects();
        let states = cx.world.objects;
        let planes = cx.input.view.frustum();
        let walk = cx.visible.and_then(|visible| visible.walk.as_deref());
        let mut candidates = Vec::new();
        let mut kinds = Vec::new();
        for (object, row) in objects.iter() {
            let state = states.row(object);
            if row.parent.is_some()
                || matches!(row.origin, ObjectOrigin::Sky { .. })
                || !state.shown
                || !carrier_shown(cx.input, objects, object)
                || walk.is_some_and(|walk| walk.casters.binary_search(&object).is_err())
            {
                continue;
            }
            let Some(definition) = objects.definition_of(object).filter(|definition| definition.model.is_some()) else { continue };
            let kind = definition.shadow.kind(row.kind, false, state.placed.life, self.game);
            if !matches!(kind, ShadowKind::Lightmap | ShadowKind::Volume) {
                continue;
            }
            if !rules.near_view(&planes, &state.sphere) || is_gone(states, object, &cx.input.view, self.object_throttle) {
                continue;
            }
            let contrast = match &state.light {
                ObjectLight::Halo3(light) => light.sample.contrast,
                ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => 0.0,
            };
            let start = match &definition.distances {
                ObjectDistances::Halo3 { reduce_to_l1, .. } => *reduce_to_l1,
                ObjectDistances::None | ObjectDistances::Pixels { .. } | ObjectDistances::Halo2 { .. } | ObjectDistances::Reach(_) => 0.0,
            };
            candidates.push(ShadowCandidate {
                object,
                kind: row.kind,
                sphere: state.sphere,
                bounds: self.casters.family_box(states, object, shadow_direction(&state.light, &rules)),
                fade: DistanceRange { start, end: 0.0 },
                contrast,
                dead: state.placed.life == Life::PlacedDead && row.kind == ObjectType::Biped,
                blob: false,
                camo: CasterCamo { own: cx.input.camouflage(state), ..CasterCamo::default() },
                seen: [0.0; 2],
            });
            kinds.push((kind, &definition.tag));
        }
        let chosen = choose_shadows(&cx.input.view, &candidates, &rules, &self.throttles, &mut state.light.shadow_budget, cx.dt);
        let mut draws = Vec::new();
        let mut ambient = Vec::new();
        let mut capsules = Vec::new();
        for chosen in chosen {
            let (Some(candidate), Some(&(kind, tag))) = (candidates.get(chosen.candidate as usize), kinds.get(chosen.candidate as usize)) else { continue };
            let mut draw = ShadowDraw {
                object: Some(candidate.object),
                slot: 0,
                view: light_camera(&candidate.bounds, chosen.side),
                side: chosen.side,
                bounds: candidate.bounds,
                alpha: chosen.alpha,
                mode: ShadowMode::Compare(shadow_filter(cx.input.view.sphere_pixels(&candidate.sphere), self.throttles.shadow_quality)),
                casters: Vec::new(),
            };
            if kind == ShadowKind::Volume {
                let start = capsules.len();
                capsules.extend(self.capsules.get(tag).into_iter().flatten().filter_map(|capsule| capsule_rows(states, candidate.object, capsule)));
                let count = capsules.len() - start;
                if count != 0 {
                    draw.slot = start as u32;
                    draw.mode = ShadowMode::Projected;
                    ambient.push(draw);
                }
            } else {
                self.casters.of_family(states, candidate.object, &mut draw.casters);
                if !draw.casters.is_empty() {
                    draws.push(draw);
                }
            }
        }
        state.light.shadows.choose(cx.world, &mut draws);
        draws.extend(ambient);
        draws.sort_by_key(|draw| draw.object);
        out.shadows = Halo3ShadowsView { draws, capsules };
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::ShadowMap, SHADOW_MAP_FORMAT, [MAP_SIDE; 2]));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let (Some(view), Some(boxes)) = (cx.game.halo3(), &self.boxes) else { return };
        for (index, draw) in view.shadows.draws.iter().enumerate() {
            match draw.mode {
                ShadowMode::Compare(_) => boxes.push_mapped(cx, std::slice::from_ref(draw), out),
                ShadowMode::Projected => {
                    let start = draw.slot as usize;
                    let end = view.shadows.draws[index + 1..].iter().find(|draw| draw.mode == ShadowMode::Projected)
                        .map_or(view.shadows.capsules.len(), |draw| draw.slot as usize);
                    let Some(capsules) = view.shadows.capsules.get(start..end) else { continue };
                    boxes.push_ambient(cx, draw, capsules, out);
                }
                ShadowMode::Variance { .. } => continue,
            }
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let (Some((object, _)), Some(boxes)) = (cx.world.objects.objects().iter().next(), &self.boxes) else { return };
        let mut casters = Vec::new();
        self.casters.of_structure(&[], &mut casters);
        for (member, _) in cx.world.objects.objects().iter() {
            casters.extend_from_slice(self.casters.of_object(member));
        }
        casters.sort_unstable();
        let bounds = self.casters.family_box(cx.world.objects, object, [0.0, 0.0, -1.0]);
        let draw = |filter, casters| ShadowDraw {
            object: Some(object), slot: 0, view: light_camera(&bounds, MAP_SIDE), side: MAP_SIDE, bounds, alpha: 1.0,
            mode: ShadowMode::Compare(filter), casters,
        };
        boxes.push_warm(cx, &draw(ShadowFilter::Point, casters), out);
        if !self.capsules.is_empty() {
            boxes.push_ambient(cx, &draw(ShadowFilter::Point, Vec::new()), &[], out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        Arc::make_mut(&mut self.casters).edited(cx.world.instances, edit);
    }
}

impl Halo3ShadowsView {
    /// Apply the capture override after choosing sizes. Sapien selects Fancy
    /// before testing either resolution threshold (Halo 3 `0x140829D34`,
    /// ODST `0x1408B6DB4`).
    pub(crate) fn for_snapshot(&mut self) {
        for draw in &mut self.draws {
            if matches!(draw.mode, ShadowMode::Compare(_)) {
                draw.mode = ShadowMode::Compare(ShadowFilter::Fancy);
            }
        }
    }
}

/// The object's self shadow in the studio: the level's object shadow, limited to
/// the previewed family.
pub struct Halo3SelfShadow {
    casters: CasterSet,
    boxes: ApplyBoxes,
}

impl Halo3SelfShadow {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if cx.kind != WorldKind::Object || world_throttles(cx).set.flags.disable_self_shadow {
            return Ok(None);
        }
        let Some(boxes) = ApplyBoxes::load(cx, sink, TargetId::SelfShadowMap)? else { return Ok(None) };
        let casters = CasterSet::load(cx, sink, &Halo3Casters, false);
        Ok(Some(Self { casters, boxes }))
    }

    /// The object's own light on a page is the studio's, as its passes take
    /// it, so the shadow falls and darkens by the light the object is lit by.
    fn draws(&self, input: &ViewInput, world: WorldRef<'_>) -> Vec<ShadowDraw> {
        let states = world.objects;
        let mut draws = Vec::new();
        let Some(rules) = ShadowRules::HALO3.object else { return draws };
        let game = world.assets.game.unwrap_or(GameId::Halo3);
        for (object, _) in states.objects().iter().filter(|(_, row)| row.parent.is_none()) {
            let state = states.row(object);
            if !state.shown {
                continue;
            }
            let Some(lit) = shadow_light(game, probe_heading(), studio_toward(input), world.assets.kind, &state.light) else { continue };
            let ObjectLight::Halo3(light) = &lit else { continue };
            // Sapien passes true for self reception when isolating the caster
            // (Halo 3 0x140827935, ODST 0x1408B49C5). The model's PRT settings
            // govern baked transfer, so the studio switch controls this map.
            let mut casters = Vec::new();
            self.casters.of_family(states, object, &mut casters);
            if casters.is_empty() {
                continue;
            }
            let bounds = self.casters.family_box(states, object, shadow_direction(&lit, &rules));
            draws.push(ShadowDraw {
                object: Some(object), slot: 0, view: light_camera(&bounds, MAP_SIDE),
                side: MAP_SIDE, bounds, alpha: blam_sim::render::render_objects_static_lighting::gen3_shadow_alpha(light.sample.contrast),
                mode: ShadowMode::Compare(ShadowFilter::Bilinear), casters,
            });
        }
        draws
    }
}

impl LayerOutput for Halo3SelfShadow {
    fn rebase(&mut self, at: SceneBase) {
        self.casters.rebase(at.instance);
        self.boxes.boxes.rebase(at.instance);
    }
}

impl FrameFeature<Halo3Game> for Halo3SelfShadow {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo3ViewState, out: &mut Halo3View) {
        if cx.input.studio.as_ref().is_some_and(|studio| studio.switches.self_shadow) {
            out.shadows.draws = self.draws(cx.input, cx.world);
        }
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::SelfShadowMap, SHADOW_MAP_FORMAT, [MAP_SIDE; 2]));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if let Some(view) = cx.game.halo3() {
            self.boxes.push_mapped(cx, &view.shadows.draws, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        for draw in self.draws(cx.input, cx.world) {
            self.boxes.push_warm(cx, &draw, out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}

/// The apply's inscatter as a line in the pixel's view depth `t`:
/// `inscatter(t) = t·scale + offset` (`submit_visibility_and_render`, Ares
/// `render_lightmap_shadows.cpp:738–775`; the shader's `−pixel_depth ·
/// INSCATTER_SCALE + INSCATTER_OFFSET` with the view-space z negative ahead).
/// `compute_scattering` from `eye` to the box's `shadow_center` (the
/// projection's near face moved along the shadow direction by the box's
/// `up` half extent, as the engine writes it) with the distance biased by
/// ∓|extents|: the near value at `max(d − r, 0)`, the far one at `d + r`.
fn apply_inscatter(c: &AtmosphereConstants, eye: [f32; 3], b: &ShadowBox) -> ([f32; 3], [f32; 3]) {
    let near_face: [f32; 3] = std::array::from_fn(|i| b.center[i] - b.forward[i] * b.extents[0]);
    let shadow_center: [f32; 3] = std::array::from_fn(|i| near_face[i] + b.forward[i] * b.extents[2]);
    let radius = length(b.extents);
    let distance = length(std::array::from_fn(|i| shadow_center[i] - eye[i]));
    let biased = |bias: f32| {
        let mut constants = *c;
        constants[0][3] += bias;
        blam_sim::sky_atm::atmosphere::compute_scattering(&constants, eye, shadow_center).1
    };
    let (near, far) = (biased(-radius), biased(radius));
    let start = (distance - radius).max(0.0);
    let span = 1.0 / (distance + radius - start).max(0.0001);
    let scale: [f32; 3] = std::array::from_fn(|i| (far[i] - near[i]) * span);
    (scale, std::array::from_fn(|i| near[i] - scale[i] * start))
}

pub fn alpha_tested(definition: &blam_tags::render_method::RenderMethodDefinition, options: &[usize]) -> bool {
    blam_sim::render_methods::render_method_definitions::RenderMethodOptions::new(definition, options).alpha_tested()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::rasterizer::rasterizer_states::DepthBiasKey;
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::camera::orbiting_camera::OrbitingCamera;
    use blam_sim::render::render_view::{look_along, reversed_projection};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::math::RealRectangle2d;

    use crate::render::render_scene::Scene;
    use crate::render_methods::shader_pass::named_texture;

    fn page_view(center: [f32; 3], perspective: bool) -> View {
        let viewport = RealRectangle2d { x0: 0.0, x1: 640.0, y0: 0.0, y1: 480.0 };
        let camera = OrbitingCamera { viewport, center, radius: 0.7, depth_radius: 0.9, yaw: 0.6, pitch: -0.3, scale: 1.0, perspective };
        View::of_orbit(&camera.projection(), [640, 480])
    }

    /// The marks write the stencil and test the depth; the apply reads both, with
    /// the depth attached read-only.
    #[test]
    fn the_marks_stand_before_the_apply() {
        let mut scene = Scene::default();
        let boxes = SceneSink::over(&mut scene, |sink| Ok(ShadowBoxes::load(sink, Vec::new()))).unwrap_or_else(|_| panic!("the boxes load"));
        let values = Arc::new(DrawOverrides::default());
        for (map, id) in [(TargetId::ShadowMap, StageId::ShadowApply), (TargetId::SelfShadowMap, StageId::SelfShadowApply)] {
            let boxes = ApplyBoxes { boxes, map, ambient: false };
            let marks = boxes.marks(&View::default(), &values);
            assert_eq!((marks.id, marks.stencil_reference), (StageId::ShadowStencil, SHADOW_VOLUME_MARK));
            assert!(marks.targets.color.is_empty() && marks.reads.is_empty() && !marks.depth_read_only);
            let StageKind::Draw(draw) = &marks.kind else { panic!("the marks are drawn") };
            assert_eq!(draw.order, DrawOrder::AsListed, "the far faces first");
            let apply = boxes.apply(&View::default(), &[BILINEAR], &values, Some(TargetRef::Frame(map)));
            assert_eq!((apply.id, apply.stencil_reference), (id, SHADOW_VOLUME_MARK));
            assert_eq!(apply.targets.color, [TargetRef::Hdr, DARK]);
            assert!(apply.depth_read_only && apply.reads.contains(&(TargetRef::Frame(map), Read::Material)));
        }
        let [far, near] = [ShadowVolumeMode::FarFaces, ShadowVolumeMode::NearFaces].map(|mode| mark_state(CullKey::BACK, mode));
        assert!([&far, &near].iter().all(|state| !state.depth_write && state.write_mask == [0; 4]));
        assert_eq!(far.depth_compare, PassState::default().depth_compare, "against the scene");
    }

    /// What the shader makes of a pixel by [`CameraToMap`]: the map's texture
    /// coordinate and the depth it compares.
    fn in_map(view: &View, to_map: &CameraToMap, world: [f32; 3]) -> [f32; 3] {
        let [x, y, z, w] = view.clip(world);
        let away = 1.0 / (z / w * to_map.scale + to_map.bias);
        let place = [x / w * away, y / w * away, away, 1.0];
        to_map.axes.map(|row| (0..4).map(|i| row[i] * place[i]).sum())
    }

    /// A point of the box comes out where the light's camera draws it, seen by a
    /// level's camera, and by an object page's with an eye and without one.
    #[test]
    fn a_pixel_leads_to_the_texel_its_caster_was_drawn_to() {
        let bounds = blam_sim::render::render_lightmap_shadows::shadow_box([0.4, -0.3, 0.2], [0.3, 0.2, -0.9], 0.7, 0.7);
        let level = View {
            position: [-3.0, 1.0, 1.5],
            view: look_along([-3.0, 1.0, 1.5], [0.9, -0.3, -0.3], [0.0, 0.0, 1.0]),
            projection: reversed_projection(0.8, 1.5, 0.0078125, Some(10240.0)),
            size: [1200, 800],
            forward: normalize3d([0.9, -0.3, -0.3]).0,
            ..View::default()
        };
        // Panned off the box, as a page can be.
        let page = |perspective| page_view([0.9, -0.6, 0.3], perspective);
        for (what, view) in [("a level", level), ("a page", page(true)), ("a page without an eye", page(false))] {
            for side in [512, 200] {
                let to_map = CameraToMap::new(&view, &bounds, side);
                let light = light_camera(&bounds, side);
                for local in [[0.0; 3], [0.5, -0.5, 0.5], [-0.7, 0.6, 0.1], [0.9, 0.2, -0.8]] {
                    let world = bounds.world(local);
                    let got = in_map(&view, &to_map, world);
                    let [x, y, z, w] = light.clip(world);
                    let used = side as f32 / MAP_SIDE as f32;
                    let want = [(x / w * 0.5 + 0.5) * used, (y / w * 0.5 + 0.5) * used, z / w - ShadowRules::HALO3.apply.caster.constant];
                    for axis in 0..3 {
                        assert!((got[axis] - want[axis]).abs() < 1e-3, "{what}, {side}, {local:?}: {got:?}, not {want:?}");
                    }
                }
            }
        }
    }

    /// Nearer the light is less in the map, and the bias moves a caster away.
    #[test]
    fn the_maps_depth_grows_from_the_light() {
        let bounds = blam_sim::render::render_lightmap_shadows::shadow_box([0.0; 3], [0.0, 0.0, -1.0], 1.0, 1.0);
        let light = light_camera(&bounds, MAP_SIDE);
        let depth = |along: f32| {
            let [_, _, z, w] = light.clip(bounds.world([along, 0.0, 0.0]));
            z / w
        };
        let constant = ShadowRules::HALO3.apply.caster.constant;
        assert!((depth(-1.0) - constant).abs() < 1e-4 && (depth(1.0) - 1.0 - constant).abs() < 1e-4, "{} {}", depth(-1.0), depth(1.0));
        let state = ShadowRules::HALO3.apply.caster.map_state();
        assert_eq!(state.depth_compare, CompareKey::new(wgpu::CompareFunction::LessEqual));
        assert_eq!(state.bias, DepthBiasKey::new(0, ShadowRules::HALO3.apply.caster.slope));
        assert!(state.depth_write && state.cull == CullKey::BACK);
    }

    #[test]
    fn a_capsule_has_a_unit_axis_and_half_its_length() {
        let [middle, axis] = capsule_between([0.0, 0.0, 3.0], [0.0, 0.0, 1.0], 0.25);
        assert_eq!((middle, axis), ([0.0, 0.0, 2.0, 0.25], [0.0, 0.0, 1.0, 1.0]));
        assert_eq!(capsule_between([1.0; 3], [1.0; 3], 0.5)[1], [0.0; 4], "a ball");
    }

    /// The kits' shaders hold every name that is laid over them.
    #[test]
    fn the_kits_shaders_name_what_the_shadows_set() {
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
            let session = shaders.session(TagShaderFiles::new(&tags));
            let check = |shader, values: &[&[&str]], textures: &[&str]| {
                let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).expect("the kit's shadow shader translates");
                for name in values.iter().copied().flatten() {
                    assert!(pass.interface.members().any(|(_, member)| member.name == *name), "{game:?}: {name}");
                }
                for name in textures {
                    assert!(named_texture(&pass.interface, name).is_some(), "{game:?}: {name}");
                }
            };
            check(HALO3_SHADOW_GEOMETRY, &[&BOX_VALUES], &[]);
            for shader in FILTERS {
                check(shader, &[&BOX_VALUES, &APPLY_VALUES, &MAP_VALUES], &["zbuffer", "normal_buffer", "shadow"]);
            }
            check(HALO3_SHADOW_APPLY_ALBEDO, &[&BOX_VALUES, &APPLY_VALUES, &AMBIENT_VALUES], &["zbuffer", "normal_buffer"]);
        }
    }

    #[test]
    fn halo3_and_odst_choose_the_filter_by_the_throttled_pixel_diameter() {
        assert_eq!(shadow_filter(92.0, 1.0), ShadowFilter::Point);
        assert_eq!(shadow_filter(93.0, 1.0), ShadowFilter::Faster);
        assert_eq!(shadow_filter(512.0, 0.7), ShadowFilter::Faster);
        assert_eq!(shadow_filter(512.0, 1.0), ShadowFilter::Bilinear);
    }

    #[test]
    fn snapshot_overrides_the_filter_without_changing_map_resolution_or_ambient_shadows() {
        let bounds = blam_sim::render::render_lightmap_shadows::shadow_box([0.0; 3], [0.0, 0.0, -1.0], 1.0, 1.0);
        let draw = |side, mode| ShadowDraw {
            object: None, slot: 0, view: bounds.camera(side), side, bounds, alpha: 1.0, mode, casters: Vec::new(),
        };
        let mut view = Halo3ShadowsView {
            draws: vec![draw(16, ShadowMode::Compare(ShadowFilter::Point)), draw(512, ShadowMode::Projected)],
            capsules: Vec::new(),
        };
        view.for_snapshot();
        assert_eq!(view.draws[0].mode, ShadowMode::Compare(ShadowFilter::Fancy));
        assert_eq!(view.draws[0].side, 16);
        assert_eq!(view.draws[1].mode, ShadowMode::Projected);
    }
}
