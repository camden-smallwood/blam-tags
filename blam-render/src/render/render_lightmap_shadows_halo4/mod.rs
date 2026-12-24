//! Halo 4 and Halo 2 Anniversary object shadows in the green and blue mask channels.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::objects::object_definitions::{ObjectDefinition, ShadowKind};
use blam_sim::objects::object_distances::ObjectDistances;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectType};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::rasterizer_performance_throttles::{DistanceRange, LevelThrottles};
use blam_sim::render::render_lightmap_shadows::{CasterCamo, ShadowBox, ShadowCandidate, choose_shadows, shadow_direction, shadow_radii};
use blam_sim::render::render_lightmap_shadows_halo4::{FADE, MOST_PIXELS, SHADOW_APPLY_SHADERS, VSM, knockout, object_shadow_resolution, shadow_box};
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, dot, sphere_test};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState};
use crate::rasterizer::rasterizer_wgsl::TO_CLIP_WGSL;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, PickId};
use crate::render::render_mesh::{MeshId, MeshPart, PartKind};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{BOX_ROWS, CasterRules, CasterSet, CasterShape, SHADOW_GENERATE, ShadowBoxes, ShadowDraw,
    ShadowFilter, ShadowGenerate, ShadowKeys, ShadowMode, ShadowPass, box_pass, box_rows, shadow_stages};
use crate::render::render_stages::{ClearValues, Content, Read, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, quad_pass, quad_values};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::gen3_entries::{ALBEDO, LIT};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;

pub mod self_shadow;
pub mod sun;
pub use self_shadow::H4SelfShadow;
pub use sun::H4SunShadows;

const MASK: TargetRef = TargetRef::Frame(TargetId::ShadowMask);
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub fn object_shadow_mode(diameter: f32, quality: f32, blob: bool, bounds_test: bool, cinematic: bool) -> (ShadowMode, u8, u32) {
    let (number, side) = object_shadow_resolution(diameter, quality, blob, bounds_test, cinematic);
    let mode = match number {
        0 => ShadowMode::Compare(ShadowFilter::Point),
        1 => ShadowMode::Compare(ShadowFilter::Faster),
        3 => ShadowMode::Compare(ShadowFilter::Fancy),
        _ => ShadowMode::Variance { blob, bounds_test },
    };
    (mode, number, side)
}

fn variance_format(unorm16: bool) -> wgpu::TextureFormat {
    if unorm16 { wgpu::TextureFormat::Rg16Unorm } else { wgpu::TextureFormat::Rg32Float }
}

pub(super) struct H4Casters;

impl CasterRules for H4Casters {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        let (mut albedo, mut lit, mut own) = (false, false, false);
        material.passes.passes(&mut |entry, _, pass| {
            albedo |= entry == ALBEDO;
            lit |= entry == LIT;
            own |= entry == SHADOW_GENERATE && pass.fragment.is_some();
        });
        if albedo && !lit {
            return None;
        }
        Some(if own { CasterShape::Cutout } else { CasterShape::Solid })
    }
}

/// The root sphere gives the center. Children extend the map's transverse and
/// longitudinal bounds independently (Sapien 0x140C398A0).
fn family_box(states: &ObjectStates, object: ObjectIndex, direction: [f32; 3], blob_bsp: bool) -> ShadowBox {
    let objects = states.objects();
    let row = states.row(object);
    let own = objects.definition_of(object).map_or(row.sphere.radius, |definition| definition.cull_bounds.world(&row.transform).radius);
    let family: Vec<_> = objects.family(object).into_iter()
        .filter(|member| *member != object && states.row(*member).shown)
        .map(|member| states.row(member).sphere)
        .collect();
    let (across, along) = shadow_radii(row.sphere.center, direction, own, &family);
    shadow_box(direction, row.sphere.center, across, along, blob_bsp).1
}

/// Metadata of the object's definition, read after the tag steps.
#[derive(Clone, Copy, Default)]
struct ObjectFlags {
    real_blob: bool,
    bounds_test: bool,
    floating: bool,
}

fn read_flags(tags: &Tags, definition: &ObjectDefinition) -> ObjectFlags {
    let Some(tag) = tags.noted(tags.tag(&definition.tag)) else { return ObjectFlags::default() };
    let root = tag.root();
    let mut holder = root;
    while holder.field("lightmap shadow mode").is_none() {
        let Some(parent) = holder.fields_all().find_map(|field| field.as_struct()) else { return ObjectFlags::default() };
        holder = parent;
    }
    let model = holder.reference("model").or_else(|| root.reference("model"));
    let floating = model.and_then(|model| tags.noted(tags.tag(model)))
        .is_some_and(|model| model.root().has_flag("flags", "should include model in floating shadow"));
    ObjectFlags {
        real_blob: holder.has_flag("flags", "never use imposter for shadow generation"),
        bounds_test: holder.has_flag("flags", "requires shadow bounds visibility test"),
        floating,
    }
}

/// Mapped node rows for the packed imposter vertex (`POSITION0.w` is its node / 255).
fn imposter_pass(desc: &crate::render::render_mesh::MeshDesc) -> Result<Arc<ShaderPass>, String> {
    const NODES: usize = 128;
    const REST: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let position = crate::rasterizer::rasterizer_vertex_definitions::location("POSITION0");
    let vertex = ShaderStage::wgsl("Halo 4 blob caster", format!(r"
{draw}{TO_CLIP_WGSL}
@group(3) @binding(3) var<uniform> nodes: array<vec4<f32>, {rows}>;
@vertex fn vs_blob(@location({position}) vertex: vec4<f32>, @builtin(instance_index) at: u32) -> @builtin(position) vec4<f32> {{
    let first = 3u * min(u32(max(0.0, vertex.w) * 255.0 + 0.5), {last}u);
    let p = vec4<f32>(vertex.xyz, 1.0);
    let posed = vec3<f32>(dot(nodes[first], p), dot(nodes[first + 1u], p), dot(nodes[first + 2u], p));
    return to_clip(view.view_projection * vec4<f32>(world_position(instances[at], posed), 1.0));
}}
", draw = blam_shade::engine_constants::DRAW_WGSL, rows = 3 * NODES, last = NODES - 1), "vs_blob");
    ShaderPass::wgsl(vertex, None, &[]).entry(SHADOW_GENERATE).layout(desc.layout_id()).state(PassState::depth_only())
        .draw_values(&["nodes"], Arc::new(|draw, slots| {
            let mesh = &draw.world.mesh(draw.mesh).desc;
            let pose = draw.world.object_of(draw.instance).and_then(|row| row.pose.as_deref());
            let mut rows = [[0.0; 4]; 3 * NODES];
            for (node, output) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let placed = mesh.nodes.get(node).and_then(|&node| {
                    let first = 3 * usize::from(node);
                    pose?.get(first..first + 3)
                });
                output.copy_from_slice(placed.unwrap_or(&REST));
            }
            slots.set(0, UniformValue::Rows(&rows));
        })).build()
}

fn blob_meshes(sink: &mut SceneSink, count: usize) -> Result<Vec<Vec<u32>>, LoadError> {
    let rows: Vec<_> = sink.scene.instances.iter().filter(|row| row.tags.intersects(DrawableTags::IMPOSTER) && row.object.is_some()).cloned().collect();
    let mut meshes = HashMap::<MeshId, MeshId>::new();
    let mut by_object = vec![Vec::new(); count];
    for row in rows {
        let Some(slots) = row.object.and_then(|object| by_object.get_mut(object.at())) else { continue };
        let mesh = if let Some(&mesh) = meshes.get(&row.mesh) {
            mesh
        } else {
            let mut desc = sink.scene.meshes[row.mesh.0 as usize].desc.clone();
            let passes = imposter_pass(&desc).map_err(LoadError::Failed)?;
            let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
            for part in &mut desc.parts {
                part.material = material;
            }
            let mesh = sink.mesh(desc);
            meshes.insert(row.mesh, mesh);
            mesh
        };
        slots.push(sink.instance(crate::render::render_instance::Instance {
            mesh,
            pick: PickId::NONE,
            tags: DrawableTags::SHADOW_CASTER,
            ..row
        }));
    }
    Ok(by_object)
}

#[derive(Clone, Copy)]
struct MapTargets { depth: TargetId, across: TargetId, variance: TargetId }

const OBJECT_MAP: MapTargets = MapTargets { depth: TargetId::ShadowMap, across: TargetId::ShadowVariance0, variance: TargetId::ShadowVariance1 };
const SELF_MAP: MapTargets = MapTargets { depth: TargetId::SelfShadowMap, across: TargetId::SelfShadowVariance0, variance: TargetId::SelfShadowVariance1 };

struct Receiver {
    boxes: ShadowBoxes,
    blur_across: ScreenQuad,
    blur_down: ScreenQuad,
    blur_blob: ScreenQuad,
    targets: MapTargets,
}

impl Receiver {
    fn load(sink: &mut SceneSink, targets: MapTargets) -> Result<Self, LoadError> {
        let point = SamplerState::point_clamp();
        let mut blur = |label, source, input| -> Result<ScreenQuad, LoadError> {
            let pass = quad_pass(label, 1, &[TextureKind::D2], source).entry(SCREEN_QUAD)
                .texture("input0", MaterialTexture::frame(TargetRef::Frame(input), point))
                .build().map_err(LoadError::Failed)?;
            Ok(ScreenQuad::new(sink, SCREEN_QUAD, pass))
        };
        let blur_across = blur("Halo 4 variance across", BLUR_ACROSS, targets.depth)?;
        let blur_down = blur("Halo 4 variance down", BLUR_DOWN, targets.across)?;
        let blur_blob = blur("Halo 4 blob variance", BLUR_BLOB, targets.depth)?;
        let (depth, moments) = (TargetRef::Frame(targets.depth), TargetRef::Frame(targets.variance));
        let ways = [depth, moments].map(|map| {
            let state = ShadowRules::HALO4.apply.state(minimum(), [(wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8, 0, 0, 0]);
            let source = apply_source(map == depth);
            box_pass("Halo 4 shadow apply", Some(&source), BOX_ROWS + 7, &[TextureKind::D2, TextureKind::D2, TextureKind::D2])
                .entry(crate::render::render_shadow_pass::SHADOW_APPLY).state(state)
                .texture("zbuffer", MaterialTexture::frame(TargetRef::Depth, point))
                .texture("normals", MaterialTexture::frame(NORMAL, point))
                .texture("shadow_map", MaterialTexture::frame(map, point))
                .build().map_err(LoadError::Failed)
        });
        let [compare, variance] = ways;
        let boxes = ShadowBoxes::load(sink, vec![compare?, variance?]);
        Ok(Self { boxes, blur_across, blur_down, blur_blob, targets })
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(self.targets.depth, DEPTH_FORMAT, [MOST_PIXELS; 2]));
        for id in [self.targets.across, self.targets.variance] {
            out.push(TargetDesc::sized(id, variance_format(cx.caps.unorm16), [MOST_PIXELS; 2]));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, draws: &[ShadowDraw], slot: Halo4Slot, out: &mut StageList<Halo4Game>) {
        let eye = &cx.input.view;
        let seen = self.boxes.seen_from(eye);
        let [map, across, variance] = [self.targets.depth, self.targets.across, self.targets.variance].map(TargetRef::Frame);
        let mut bias = ShadowRules::HALO4.apply.caster;
        if slot == Halo4Slot::SelfShadows && cx.input.studio.as_ref().is_some_and(|studio| studio.switches.back_faces) {
            bias.cull = CullKey::NONE;
        }
        let pass = ShadowPass {
            map: self.targets.depth,
            format: DEPTH_FORMAT,
            generate: ShadowGenerate { entry: SHADOW_GENERATE, state: Some(bias.state()), clear: ClearValues { depth: Some(DEPTH_CLEAR), ..ClearValues::default() } },
            blur: &|draw| {
                let blur = |pass: &ScreenQuad, id, source, target| {
                    let cleared_side = draw.side.next_multiple_of(8);
                    StageDesc { scissor: Some([0, 0, cleared_side, cleared_side]), content: Content::Keep,
                        clear: Some(ClearValues { color: Some([1.0, 1.0, 0.0, 0.0]), ..ClearValues::default() }),
                        ..pass.draw(id, eye, TargetSet { color: vec![target], ..TargetSet::default() }, &[source],
                            quad_values(vec![[draw.side as f32, 0.0, 0.0, 0.0]])) }
                };
                match draw.mode {
                    ShadowMode::Compare(_) | ShadowMode::Projected => Vec::new(),
                    ShadowMode::Variance { blob: true, .. } => vec![blur(&self.blur_blob, StageId::ShadowBlurDown, map, variance)],
                    ShadowMode::Variance { blob: false, .. } => vec![
                        blur(&self.blur_across, StageId::ShadowBlurAcross, map, across),
                        blur(&self.blur_down, StageId::ShadowBlurDown, across, variance),
                    ],
                }
            },
            apply: &|draw| {
                let mut rows = box_rows(eye, &draw.bounds, draw.side);
                let camera = draw.bounds.camera(draw.side);
                rows.extend(camera.view_projection());
                let back = draw.bounds.forward.map(|axis| -axis);
                let direction: [f32; 3] = std::array::from_fn(|axis| dot(back, [eye.view[0][axis], eye.view[1][axis], eye.view[2][axis]]));
                let knockout = draw.object.and_then(|object| match &cx.world.objects.row(object).light {
                    ObjectLight::Halo4(light) if slot != Halo4Slot::SelfShadows => Some(knockout(light)),
                    _ => None,
                }).unwrap_or(0.0);
                rows.push([direction[0], direction[1], direction[2], knockout]);
                let (way, target, explicit) = match draw.mode {
                    ShadowMode::Compare(ShadowFilter::Point) | ShadowMode::Projected => (0, map, SHADOW_APPLY_SHADERS[0]),
                    ShadowMode::Compare(ShadowFilter::Faster | ShadowFilter::Bilinear) => (0, map, SHADOW_APPLY_SHADERS[1]),
                    // Halo 4's modes give no `HighQuality`, which is Reach's.
                    ShadowMode::Compare(ShadowFilter::Fancy | ShadowFilter::HighQuality) => (0, map, SHADOW_APPLY_SHADERS[3]),
                    ShadowMode::Variance { blob: true, .. } => (1, variance, SHADOW_APPLY_SHADERS[10]),
                    ShadowMode::Variance { blob: false, bounds_test: true } => (1, variance, SHADOW_APPLY_SHADERS[9]),
                    ShadowMode::Variance { blob: false, bounds_test: false } => (1, variance, SHADOW_APPLY_SHADERS[8]),
                };
                rows.push([draw.alpha, f32::from(explicit), FADE[0], FADE[1]]);
                rows.push([VSM[0], VSM[1], VSM[2], 0.0]);
                StageDesc {
                    targets: TargetSet { color: vec![MASK], ..TargetSet::default() },
                    reads: vec![(TargetRef::Depth, Read::Material), (NORMAL, Read::Material), (target, Read::Material)],
                    ..self.boxes.stage(&seen, &[way], rows)
                }
            },
        };
        shadow_stages(cx, &pass, draws, &ShadowKeys::default(), slot, out);
    }
}

pub(super) fn minimum() -> BlendKey {
    let minimum = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Min };
    BlendKey::new(Some(wgpu::BlendState { color: minimum, alpha: minimum }))
}

const BLUR_ACROSS: &str = r"
@group(1) @binding(0) var input0: texture_depth_2d;
@fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let last = i32(rows[0].x) - 1;
    let weights = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    var moments = vec2<f32>(0.0);
    for (var tap = 0; tap < 5; tap++) {
        let src = clamp(at + vec2<i32>(tap - 2, 0), vec2<i32>(0), vec2<i32>(last));
        let t = 1.0 - textureLoad(input0, src, 0);
        moments += vec2<f32>(t, t * t) * weights[tap];
    }
    return vec4<f32>(moments / 16.0, 0.0, 0.0);
}";

const BLUR_DOWN: &str = r"
@group(1) @binding(0) var input0: texture_2d<f32>;
@fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let last = i32(rows[0].x) - 1;
    let weights = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    var moments = vec2<f32>(0.0);
    for (var tap = 0; tap < 5; tap++) {
        let src = clamp(at + vec2<i32>(0, tap - 2), vec2<i32>(0), vec2<i32>(last));
        moments += textureLoad(input0, src, 0).xy * weights[tap];
    }
    return vec4<f32>(moments / 16.0, 0.0, 0.0);
}";

// Explicit 86 uses the one-pass 3 x 3 tent.
const BLUR_BLOB: &str = r"
@group(1) @binding(0) var input0: texture_depth_2d;
@fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let last = i32(rows[0].x) - 1;
    var moments = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let src = clamp(at + vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(last));
            let t = 1.0 - textureLoad(input0, src, 0);
            moments += vec2<f32>(t, t * t) * f32((2 - abs(x)) * (2 - abs(y)));
        }
    }
    return vec4<f32>(moments / 16.0, 0.0, 0.0);
}";

/// Rows after the box: four columns of the light camera, the direction in
/// the normal buffer and knockout, alpha, explicit shader and depth fade,
/// then the three variance parameters.
const APPLY_WGSL: &str = r"
@group(1) @binding(0) var zbuffer: texture_depth_2d;
@group(1) @binding(2) var normals: texture_2d<f32>;

fn tap(at: vec2<i32>, side: i32) -> vec2<f32> {
    return read_shadow(clamp(at, vec2<i32>(0), vec2<i32>(side - 1)));
}

fn lit(depth: f32, p: vec2<f32>, side: i32) -> f32 {
    return step(tap(vec2<i32>(floor(p)), side).x, depth);
}

fn compare(depth: f32, p: vec2<f32>, side: i32, shader: f32) -> f32 {
    if (shader == 76.0) {
        return lit(depth + 0.001, p, side);
    }
    if (shader == 79.0) {
        // shadow_apply_faster.fx: four point reads, half a texel off.
        let biased = depth + 0.003;
        return 0.25 * (lit(biased, p + vec2<f32>(-0.5, -0.5), side) + lit(biased, p + vec2<f32>(0.5, -0.5), side) +
            lit(biased, p + vec2<f32>(-0.5, 0.5), side) + lit(biased, p + vec2<f32>(0.5, 0.5), side));
    }
    // shadow_apply_fancy.fx: the 4 x 4 block's outer samples carry the
    // bilinear weights, with three compare biases by distance to the center.
    let f = fract(p * 480.0 / f32(side));
    let wx = array<f32, 4>(1.0 - f.x, 1.0, 1.0, f.x);
    let wy = array<f32, 4>(1.0 - f.y, 1.0, 1.0, f.y);
    var value = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let offset = vec2<f32>(f32(x), f32(y)) - vec2<f32>(1.5);
            let edge = abs(offset) > vec2<f32>(1.0);
            let bias = select(select(2.0, sqrt(5.0), any(edge)), 4.0, all(edge));
            value += lit(depth + 0.001 * bias, p + offset, side) * wx[x] * wy[y];
        }
    }
    return value / 9.0;
}

fn variance(t: f32, p: vec2<f32>, side: i32, blob: bool) -> f32 {
    let q = p - vec2<f32>(0.5);
    let at = vec2<i32>(floor(q));
    let f = fract(q);
    let moments = mix(mix(tap(at, side), tap(at + vec2<i32>(1, 0), side), f.x),
                      mix(tap(at + vec2<i32>(0, 1), side), tap(at + vec2<i32>(1, 1), side), f.x), f.y);
    let z = min(t, 0.99);
    if z <= moments.x { return 1.0; }
    let vsm = shadow.box_rows[14];
    let spread = clamp(moments.y - moments.x * moments.x + vsm.x, 0.0, 1.0);
    let probability = spread / (spread + pow(z - moments.x, vsm.y));
    return pow(probability, select(vsm.z, 2.0, blob));
}

@fragment fn fs_box(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let depth = textureLoad(zbuffer, at, 0);
    if depth <= 0.0 { discard; }
    let world = seen_at(frag.xy, depth);
    let light = mat4x4<f32>(shadow.box_rows[8], shadow.box_rows[9], shadow.box_rows[10], shadow.box_rows[11]);
    let projected = light * vec4<f32>(world, 1.0);
    let c = projected.xyz / projected.w;
    if any(abs(c.xy) > vec2<f32>(1.0)) || c.z < 0.0 || c.z > 1.0 { discard; }
    let direction = shadow.box_rows[12];
    let settings = shadow.box_rows[13];
    let t = 1.0 - c.z;
    let blob = settings.y == 86.0;
    let centered_fade = t * settings.z + settings.w;
    let fade = max(centered_fade, 0.0);
    let falloff = select(fade * fade / 2.25, clamp(pow(abs(centered_fade), 3.0) / 0.8, 0.0, 1.0), blob);
    var darkness = min(1.0, settings.x * 2.0) * (1.0 - falloff);
    // Of the variance shaders only explicit 87 bypasses the normal test.
    if settings.y != 87.0 {
        let expanded = textureLoad(normals, at, 0).xy * 2.0 - 1.0;
        let f = dot(expanded, expanded);
        let normal = vec3<f32>(expanded * sqrt(max(4.0 - 4.0 * f, 0.0)), 1.0 - 2.0 * f);
        darkness *= clamp(0.65 + dot(normal, direction.xyz) * 5.0, 0.0, 1.0);
    }
    let side = shadow.box_rows[4].w;
    let p = (c.xy + vec2<f32>(1.0)) * 0.5 * side;
    var closer = 1.0;
    if darkness > 0.001 {
        if settings.y >= 84.0 { closer = variance(t, p, i32(side), blob); }
        else { closer = compare(max(c.z, 0.01), p, i32(side), settings.y); }
    }
    let value = clamp(1.01 - darkness + closer * darkness, 0.0, 1.0);
    let darken = value * value;
    return vec4<f32>(darken, direction.w + darken, darken, 0.0);
}";

fn apply_source(compare: bool) -> String {
    let input = if compare {
        "@group(1) @binding(4) var shadow_map: texture_depth_2d;\n\
         fn read_shadow(at: vec2<i32>) -> vec2<f32> { return vec2<f32>(textureLoad(shadow_map, at, 0), 0.0); }\n"
    } else {
        "@group(1) @binding(4) var shadow_map: texture_2d<f32>;\n\
         fn read_shadow(at: vec2<i32>) -> vec2<f32> { return textureLoad(shadow_map, at, 0).xy; }\n"
    };
    [input, APPLY_WGSL].concat()
}

pub struct H4ObjectShadows {
    game: GameId,
    throttles: LevelThrottles,
    casters: CasterSet,
    imposters: Vec<Vec<u32>>,
    flags: Vec<ObjectFlags>,
    bsps: Vec<(bool, f32)>,
    receiver: Receiver,
}

impl H4ObjectShadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let game = cx.known_game()?;
        let throttles = LevelThrottles::clone(&level.throttles);
        let bsps = level.scenario.bsps.iter().map(|bsp| (bsp.flags.make_all_shadows_blob, bsp.max_shadow_count_scale)).collect();
        let flags = cx.states.objects().definitions.iter().map(|definition| read_flags(cx.tags, definition)).collect();
        let casters = CasterSet::load(cx, sink, &H4Casters, false);
        let imposters = blob_meshes(sink, cx.states.len())?;
        let receiver = Receiver::load(sink, OBJECT_MAP)?;
        Ok(Some(Self { game, throttles, casters, imposters, flags, bsps, receiver }))
    }
}

impl FrameFeature<Halo4Game> for H4ObjectShadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo4ViewState, out: &mut Halo4View) {
        let Some(rules) = ShadowRules::HALO4.object else { return };
        let start = cx.visible.and_then(|visible| visible.start);
        let scale = start.and_then(|cluster| self.bsps.get(usize::from(cluster.bsp)).map(|(_, scale)| *scale)).unwrap_or(1.0);
        let mut throttles = self.throttles.clone();
        throttles.shadow_casters = (throttles.shadow_casters as f32 * scale).floor() as usize;
        if throttles.shadow_casters == 0 {
            return;
        }
        let states = cx.world.objects;
        let objects = states.objects();
        let eye = &cx.input.view;
        let planes = eye.frustum();
        let walk = cx.visible.and_then(|visible| visible.walk.as_deref());
        let mut candidates = Vec::new();
        let mut meshes = Vec::new();
        for (object, placed) in objects.iter() {
            let row = states.row(object);
            let wide = BoundingSphere { radius: row.sphere.radius * rules.sphere_scale, ..row.sphere };
            let seen = state.objects.choice.get(object.at()).map_or([1.0, 0.0], |lod| [lod.near, lod.far]);
            let visibility_alpha = seen[0].max(seen[1]);
            let in_cluster = match (walk, row.cluster) {
                (Some(walk), Some(cluster)) => walk.region.clusters.iter().any(|reached| reached.cluster == cluster),
                (None, _) | (_, None) => true,
            };
            if placed.parent.is_some() || !row.shown || !in_cluster || visibility_alpha <= 0.0 || sphere_test(&planes, &wide) == SphereTest::Outside {
                continue;
            }
            let Some(definition) = objects.definition_of(object) else { continue };
            let kind = definition.shadow.kind(placed.kind, false, row.placed.life, self.game);
            let blob_bsp = row.cluster.and_then(|cluster| self.bsps.get(usize::from(cluster.bsp))).is_some_and(|(blob, _)| *blob);
            let radius = definition.bounds.world(&row.transform).radius;
            let Some((blob, from_center)) = blob_policy(kind, placed.kind, radius, blob_bsp,
                throttles.set.flags.all_shadows_blob, throttles.set.flags.disable_blob_shadows) else { continue };
            let flags = placed.definition.and_then(|definition| self.flags.get(definition as usize)).copied().unwrap_or_default();
            let mut casters = Vec::new();
            if blob && !flags.real_blob {
                if let Some(imposters) = self.imposters.get(object.at()) {
                    casters.extend_from_slice(imposters);
                }
            } else {
                self.casters.of_family(states, object, &mut casters);
            }
            casters.retain(|&caster| cx.input.shows(cx.world, caster));
            if casters.is_empty() {
                continue;
            }
            let direction = shadow_direction(&row.light, &rules);
            let bounds = family_box(states, object, direction, from_center);
            let start = match definition.distances {
                ObjectDistances::Reach(lod) => lod.shadow_fade,
                ObjectDistances::None | ObjectDistances::Pixels { .. } | ObjectDistances::Halo2 { .. } | ObjectDistances::Halo3 { .. } => 0.0,
            };
            candidates.push(ShadowCandidate { object, sphere: row.sphere, bounds, fade: DistanceRange { start, end: 0.0 }, contrast: 1.0,
                dead: row.placed.life == Life::PlacedDead, blob,
                // The object's own camo scales its shadow byte, then its
                // effects' camo parts add to it (Halo 4 Sapien 0x140ADFA2C,
                // 0x140648552; H2A 0x140ADE15D, 0x140646442).
                camo: CasterCamo { own: cx.input.camouflage(row), shadow: cx.sim.effects.camo_bytes(object)[1] },
                // Its fade caps the shadow before the camouflage and the
                // effects (0x140ADEA7A).
                seen });
            meshes.push((casters, flags.bounds_test));
        }
        let bias = ShadowRules::HALO4.apply.caster;
        let mut draws = Vec::new();
        for chosen in choose_shadows(eye, &candidates, &rules, &throttles, &mut state.light.shadow_budget, cx.dt) {
            let candidate = &candidates[chosen.candidate as usize];
            let (casters, bounds_test) = &mut meshes[chosen.candidate as usize];
            let (mode, _, side) = object_shadow_mode(eye.sphere_pixels(&candidate.sphere), throttles.shadow_quality, candidate.blob, *bounds_test, false);
            draws.push(ShadowDraw { object: Some(candidate.object), slot: 0, view: bias.camera(candidate.bounds.camera(side)), side, bounds: candidate.bounds,
                alpha: chosen.alpha, mode, casters: std::mem::take(casters) });
        }
        state.light.shadows.choose(cx.world, &mut draws);
        out.shadows.objects = draws;
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.receiver.targets(cx, out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(view) = cx.game.halo4() {
            self.receiver.stages(cx, &view.shadows.objects, Halo4Slot::Shadows, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        // A later camera can select a different caster layout or switch
        // between depth comparison, soft variance and blob shadows.
        let casters: Vec<_> = cx.visible.set.instances.iter().filter_map(|&(slot, _)| {
            let row = cx.world.instance(slot);
            (row.object.is_some() && row.tags.intersects(DrawableTags::SHADOW_CASTER)).then_some(slot)
        }).collect();
        let Some(&first) = casters.first() else { return };
        let bounds = shadow_box([0.0, 0.0, -1.0], cx.input.view.position, 1.0, 1.0, false).1;
        let side = MOST_PIXELS;
        let view = ShadowRules::HALO4.apply.caster.camera(bounds.camera(side));
        let modes = [
            ShadowMode::Compare(ShadowFilter::Point),
            ShadowMode::Variance { blob: false, bounds_test: false },
            ShadowMode::Variance { blob: true, bounds_test: false },
        ];
        let draws: Vec<_> = modes.into_iter().enumerate().map(|(i, mode)| ShadowDraw {
            object: None, slot: i as u32, view, side, bounds, alpha: 1.0, mode,
            casters: if i == 0 { casters.clone() } else { vec![first] },
        }).collect();
        self.receiver.stages(cx, &draws, Halo4Slot::Shadows, out);
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
        for slots in &mut self.imposters {
            slots.retain(|slot| !edit.retired.contains(slot));
        }
    }
}

/// Blob mode and the exceptional center-based box are separate decisions.
fn blob_policy(kind: ShadowKind, object: ObjectType, radius: f32, blob_bsp: bool, force_blobs: bool, disable_blobs: bool) -> Option<(bool, bool)> {
    let intrinsic = match kind {
        ShadowKind::None | ShadowKind::Volume | ShadowKind::Map => return None,
        ShadowKind::Lightmap => false,
        ShadowKind::Blob => true,
    };
    let forced = blob_bsp && radius < 10.0;
    let blob = intrinsic || forced || force_blobs;
    (!(blob && disable_blobs)).then_some((blob, forced && !intrinsic && object != ObjectType::Vehicle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_and_self_variance_keep_sixteen_bit_unorm_precision() {
        assert_eq!(variance_format(true), wgpu::TextureFormat::Rg16Unorm);
        assert_eq!(variance_format(false), wgpu::TextureFormat::Rg32Float);
        assert_eq!(object_shadow_mode(100.0, 1.0, true, false, false), (ShadowMode::Variance { blob: true, bounds_test: false }, 10, 66));
    }

    #[test]
    fn shadow_apply_variants_share_the_same_box_rows() {
        for compare in [false, true] {
            crate::render::render_shadow_pass::tests::assert_valid_box(BOX_ROWS + 7, &apply_source(compare));
        }
    }

    #[test]
    fn a_blob_bsp_only_moves_the_start_of_a_converted_nonvehicle() {
        use ObjectType::{Biped, Crate, Vehicle};
        assert_eq!(blob_policy(ShadowKind::Lightmap, Vehicle, 2.0, true, false, false), Some((true, false)));
        assert_eq!(blob_policy(ShadowKind::Lightmap, Biped, 2.0, true, false, false), Some((true, true)));
        assert_eq!(blob_policy(ShadowKind::Lightmap, Biped, 10.0, true, false, false), Some((false, false)));
        assert_eq!(blob_policy(ShadowKind::Blob, Crate, 2.0, true, false, false), Some((true, false)));
        assert_eq!(blob_policy(ShadowKind::Blob, Crate, 2.0, false, false, true), None);
    }
}
