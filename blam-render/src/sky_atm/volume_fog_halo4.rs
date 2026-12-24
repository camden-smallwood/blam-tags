//! Halo 4's instanced volume fog (`RenderFogVolumes`, `0x1408B5310`).
//! The depth pass counts faces in stencil bit 6. A read-only overlap draw
//! substitutes the scene depth for a hidden back face, then a second draw
//! clears just bit 6, since the sampled depth/stencil attachment is read-only.

use std::{ops::Range, sync::Arc};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::VertexType;
use blam_shade::shader_library::engine_shaders::{HALO4_VOLUME_FOG, HALO4_VOLUME_FOG_SHADOW_GENERATE};
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::render::render_view::{View, mat_vec};
use blam_sim::render_methods::material_halo4::explicit_shader_path;
use blam_sim::render_methods::render_method_forms::FinishedMaterial;
use blam_sim::sky_atm::patchy_fog_halo4::{camera_inside, part_distances};
use blam_tags::math::real_math::{Aabb, BoundingSphere, SphereTest, dot, sphere_test};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, StencilKey};
use crate::rasterizer::rasterizer_vertex_definitions::screen_quad_layout;
use crate::rasterizer::rasterizer_wgsl::BILINEAR_WGSL;
use crate::rasterizer::{PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, PartChoice};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{PartKind, SortPlane};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, Content, DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageParts, StageView, TargetDesc, TargetRef, TargetSet, TargetSize};
use crate::render::render_structure::{InstanceOrigin, SceneOrigins};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::gen3_entries::{VOLUME_FOG_DEPTH, VOLUME_FOG_STENCIL};
use crate::render_methods::material_build::request_ahead;
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, PassRef, VertexKind};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::atmosphere_fog_halo4::{engine_texture, fog_layout, screen_material, screen_row, screen_stage};

const FIX: EntryName = EntryName("halo4_volume_fog_fix");
const RESET: EntryName = EntryName("halo4_volume_fog_reset");
const DOWNSAMPLE: EntryName = EntryName("halo4_volume_fog_downsample");
const BLUR_ACROSS: EntryName = EntryName("halo4_volume_fog_blur_across");
const BLUR_DOWN: EntryName = EntryName("halo4_volume_fog_blur_down");
const STENCIL_BIT: u32 = 0x40;
const FULL: TargetRef = TargetRef::Frame(TargetId::VolumeFogDepth);
const SMALL: TargetRef = TargetRef::Frame(TargetId::VolumeFog);
const SCRATCH: TargetRef = TargetRef::Frame(TargetId::VolumeFogScratch);
const RGB: u8 = wgpu::ColorWrites::COLOR.bits() as u8;

#[derive(Clone)]
struct VolumePart {
    instance: u32,
    indices: Arc<[u16]>,
    sphere: BoundingSphere,
    bounds: Aabb,
    part_bounds: Aabb,
    registers: [[f32; 4]; 2],
}

pub struct H4VolumeFog {
    parts: Arc<[VolumePart]>,
    fix: u32,
    reset_and_blur: u32,
}

impl H4VolumeFog {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        Self::from_scene(cx, sink, None)
    }

    /// Volume parts are found after structure has been dressed and merged.
    /// The authored sphere is used for distances; the placed bounds give
    /// the overlap draw's conservative pixel rectangle.
    pub fn from_scene(cx: &LoadCx<'_>, sink: &mut SceneSink, origins: Option<&SceneOrigins>) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        if !cx.options.game_shaders || level.assembly.halo4().is_none() {
            return Ok(None);
        }
        let mut parts = Vec::new();
        for (slot, instance) in sink.scene.instances.iter().enumerate() {
            if !instance.tags.intersects(DrawableTags::INSTANCE) {
                continue;
            }
            let Some(mesh) = sink.scene.meshes.get(instance.mesh.0 as usize) else { continue };
            let bounds = mesh.desc.bounds.transformed(&instance.transform);
            let authored = origins.and_then(|origins| {
                let InstanceOrigin::Instance { bsp, index } = *origins.instances.get(slot)? else { return None };
                let model = &level.bsps.iter().find(|loaded| loaded.index == bsp)?.structure;
                let placement = model.instances.get(usize::from(index))?;
                let p = placement.world_sphere_center;
                Some(BoundingSphere { center: [p.x, p.y, p.z], radius: placement.world_sphere_radius })
            });
            let sphere = authored.unwrap_or_else(|| mesh.local_sphere().transformed(&instance.transform));
            for (part, desc) in mesh.desc.parts.iter().enumerate() {
                let Ok(part) = u16::try_from(part) else { continue };
                if !match &instance.parts {
                    PartChoice::All => true,
                    PartChoice::Some(parts) => parts.contains(&part),
                    PartChoice::None => false,
                } {
                    continue;
                }
                let Some(material) = sink.scene.materials.get(desc.material.0 as usize) else { continue };
                // Only an instance's part is asked for the fog's passes
                // (`render_instance_part`, M 0x14088D060), and an instance
                // draws with rigid vertices: a world vertex has none.
                if material.passes.pass(VOLUME_FOG_DEPTH, VertexKind::Rigid).is_none() {
                    continue;
                }
                let registers = if let Some(origin) = &material.origin {
                    let form = cx.tags.runtime::<FinishedMaterial>(&origin.shader, &origin.place)?;
                    [form.submit.register(160), form.submit.register(161)]
                } else {
                    [[0.0; 4]; 2]
                };
                let part_bounds = origins.and_then(|source| source.part(instance.mesh, usize::from(part)))
                    .and_then(|part| part.bounds).map_or(bounds, |bounds| bounds.transformed(&instance.transform));
                parts.push(VolumePart { instance: slot as u32 + sink.base.instance, indices: Arc::from([part]), sphere, bounds, part_bounds, registers });
            }
        }
        if parts.is_empty() {
            return Ok(None);
        }

        let build = cx.materials()?;
        let depth = engine_texture(build, HALO4_VOLUME_FOG_SHADOW_GENERATE, 0, &["depth_sampler", "depth_samplerTexture", "depth_sampler_texture"])?;
        let fix = ShaderPass::engine(build, HALO4_VOLUME_FOG_SHADOW_GENERATE, 0).map_err(LoadError::Failed)?
            .entry(FIX).layout(fog_layout().id()).state(fix_state())
            .texture(depth, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()));
        let fix = screen_material(sink, fix)?;
        let fix = screen_row(sink, &[fix], true, Layer::Fog);
        let parts: Arc<[VolumePart]> = parts.into();

        // The technique's screen vertex is needed: it carries the nearest
        // part's projected depth, used to test the apply.
        let volume_sampler = engine_texture(build, HALO4_VOLUME_FOG, 0, &["fog_volume_sampler", "fog_volume_samplerTexture", "fog_volume_sampler_texture"])?;
        let shader = explicit_shader_path(cx.tags, 25, "explicit pixel shader").map_err(LoadError::Failed)?;
        let apply_parts = Arc::clone(&parts);
        let apply = ShaderPass::technique(build, &shader, "_default", VertexType::Screen).map_err(LoadError::Failed)?
            .entry(TRANSPARENT_ENTRY).layout(fog_layout().id()).state(apply_state())
            .texture(volume_sampler, MaterialTexture::frame(SMALL, SamplerState::bilinear_clamp()))
            .draw_values(&["vs_projectionScaleOffset", "ps_material_object_parameters"], Arc::new(move |draw, slots| {
                let Some(view) = draw.frame.game.halo4() else { return };
                let nearest = view.volume_fog.parts.iter().filter_map(|&(index, _)| apply_parts.get(index as usize))
                    .map(|part| part_distances(draw.view.position, &part.sphere)[0]).fold(f32::INFINITY, f32::min);
                let mut projection = depth_constants(draw.view);
                projection[0] = if nearest > 0.0 && nearest.is_finite() {
                    let clip = mat_vec(&draw.view.projection, [0.0, 0.0, -nearest, 1.0]);
                    clip[2] / clip[3]
                } else {
                    1.0
                };
                slots.set(0, UniformValue::Vec4(projection));
                let fog = view.fog.extras.volume;
                let [r, g, b] = fog.color;
                // Sapien 0x1408B9020 submits the blended intensity times 32.
                slots.set(1, UniformValue::Rows(&[[r, g, b, 32.0 * fog.intensity], [0.0; 4], [0.0; 4], [0.0; 4]]));
            })).build().map_err(LoadError::Failed)?;
        let apply = Arc::new(SortedVolume { apply, parts: Arc::clone(&parts) });
        request_ahead(cx.sink, &*apply);
        let apply = sink.material(MaterialEntry { passes: apply, origin: None, wants_scope_camera: false });
        let sorted_row = screen_row(sink, &[apply], true, Layer::Fog);
        let row = &mut sink.scene.instances[(sorted_row - sink.base.instance) as usize];
        row.tags = DrawableTags::PATCHY_FOG.union(DrawableTags::SKY);
        sink.scene.meshes[(row.mesh.0 - sink.base.mesh) as usize].desc.parts[0].kind = PartKind::Transparent;

        let reset = ShaderPass::wgsl(
            ShaderStage::wgsl("volume fog screen vertex", SCREEN_VERTEX, "vs_main"),
            Some(ShaderStage::wgsl("volume fog stencil reset", "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }", "fs_main")),
            &[],
        ).entry(RESET).layout(screen_quad_layout().id()).state(reset_state());
        let materials = [
            screen_material(sink, reset)?,
            blur_material(sink, DOWNSAMPLE, FULL, DOWNSAMPLE_TAPS)?,
            blur_material(sink, BLUR_ACROSS, SMALL, ACROSS_TAPS)?,
            blur_material(sink, BLUR_DOWN, SCRATCH, DOWN_TAPS)?,
        ];
        let reset_and_blur = screen_row(sink, &materials, false, Layer::Fog);
        Ok(Some(Self { parts, fix, reset_and_blur }))
    }

    fn draw_parts(&self, view: &View, parts: impl IntoIterator<Item = (u32, [u32; 4])>, warm: bool, out: &mut StageList<Halo4Game>) {
        let volume_targets = TargetSet { color: vec![FULL], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let reset = |scissor| StageDesc {
            targets: volume_targets.clone(),
            scissor,
            ..screen_stage(StageId::VolumeFogClear, view, self.reset_and_blur, RESET, Vec::new())
        };
        let slot = Halo4Slot::VolumeFogMap;
        out.push(slot, StageDesc { clear: Some(ClearValues { color: Some([0.0; 4]), ..Default::default() }), ..reset(None) });
        let near = CameraRules::HALO4.near;
        for (index, scissor) in parts {
            let Some(part) = self.parts.get(index as usize) else { continue };
            let distances = part_distances(view.position, &part.sphere);
            let mut values = projection_values(depth_constants(view));
            values.push((None, "ps_material_generic_parameters", fog_parameter(distances)));
            if warm || camera_inside(view.position, near, &part.sphere, &part.bounds) {
                out.push(slot, part_draw(view, part, StageId::VolumeFogStencil, VOLUME_FOG_STENCIL, &volume_targets, values.clone()));
            }
            out.push(slot, part_draw(view, part, StageId::VolumeFogDepth, VOLUME_FOG_DEPTH, &volume_targets, values.clone()));
            values.push((None, "user_parameter_160", OverrideValue::Vec4(part.registers[0])));
            values.push((None, "user_parameter_161", OverrideValue::Vec4(part.registers[1])));
            out.push(slot, StageDesc {
                targets: volume_targets.clone(),
                reads: vec![(TargetRef::Depth, Read::Material)],
                scissor: Some(scissor),
                depth_read_only: true,
                stencil_reference: STENCIL_BIT,
                ..screen_stage(StageId::VolumeFogOverlap, view, self.fix, FIX, values)
            });
            out.push(slot, reset(Some(scissor)));
        }
        for (entry, from, to) in [(DOWNSAMPLE, FULL, SMALL), (BLUR_ACROSS, SMALL, SCRATCH), (BLUR_DOWN, SCRATCH, SMALL)] {
            out.push(slot, StageDesc {
                targets: TargetSet { color: vec![to], ..Default::default() },
                reads: vec![(from, Read::Material)],
                content: Content::Overwrite,
                ..screen_stage(StageId::VolumeFogBlur, view, self.reset_and_blur, entry, Vec::new())
            });
        }
    }
}

impl LayerOutput for H4VolumeFog {
    fn rebase(&mut self, at: SceneBase) {
        self.fix += at.instance;
        self.reset_and_blur += at.instance;
        for part in Arc::make_mut(&mut self.parts) {
            part.instance += at.instance;
        }
    }
}

impl FrameFeature<Halo4Game> for H4VolumeFog {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo4ViewState, out: &mut Halo4View) {
        if out.fog.extras.volume.intensity == 0.0 {
            return;
        }
        let view = &cx.input.view;
        for (index, _, scissor, inside) in visible_parts(&self.parts, view) {
            out.volume_fog.camera_inside |= inside;
            out.volume_fog.parts.push((index, scissor));
        }
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        let format = wgpu::TextureFormat::Rg16Float;
        out.extend([
            TargetDesc::full(TargetId::VolumeFogDepth, format),
            TargetDesc::divided(TargetId::VolumeFog, format, 4),
            TargetDesc::divided(TargetId::VolumeFogScratch, format, 4),
        ]);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(view) = cx.game.halo4() else { return };
        if !view.volume_fog.parts.is_empty() {
            self.draw_parts(&cx.input.view, view.volume_fog.parts.iter().copied(), false, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let view = &cx.input.view;
        let rect = [0, 0, view.size[0], view.size[1]];
        self.draw_parts(view, (0..self.parts.len()).map(|index| (index as u32, rect)), true, out);
    }
}

struct SortedVolume {
    apply: Arc<ShaderPass>,
    parts: Arc<[VolumePart]>,
}

impl MaterialPasses for SortedVolume {
    fn revision(&self) -> u64 { self.apply.revision() }
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> { self.apply.pass(entry, vertex) }
    fn facts(&self, entry: EntryName) -> EntryFacts { self.apply.facts(entry) }
    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.apply.bind(entry, draw, out); }
    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.apply.bind_draw(entry, draw, out); }
    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) { self.apply.images(visit); }
    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) { self.apply.passes(visit); }

    fn live_indices(&self, _entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        let queued = draw.frame.game.halo4().is_some_and(|view| !view.volume_fog.parts.is_empty());
        (draw.stage != StageId::Transparents || !queued).then_some(0..0)
    }

    fn view_sort(&self, view: &View) -> Option<([f32; 3], SortPlane)> {
        // QueueVolumeFog places its plane at the nearest part (the call
        // from Sapien 0x140C70460 for 0x140C732F0).
        let distance = visible_parts(&self.parts, view).map(|(_, part, _, _)| part_distances(view.position, &part.sphere)[0])
            .fold(f32::INFINITY, f32::min);
        if !distance.is_finite() {
            return None;
        }
        let point = std::array::from_fn(|axis| view.position[axis] + view.forward[axis] * distance);
        let normal = view.forward.map(|value| -value);
        Some((point, SortPlane { plane: [normal[0], normal[1], normal[2], dot(normal, point)], radius: distance }))
    }
}

fn visible_parts<'a>(parts: &'a [VolumePart], view: &'a View) -> impl Iterator<Item = (u32, &'a VolumePart, [u32; 4], bool)> {
    let frustum = view.frustum();
    parts.iter().enumerate().filter_map(move |(index, part)| {
        if sphere_test(&frustum, &part.sphere) == SphereTest::Outside {
            return None;
        }
        let inside = camera_inside(view.position, CameraRules::HALO4.near, &part.sphere, &part.bounds);
        Some((index as u32, part, part_scissor(view, &part.part_bounds, inside)?, inside))
    })
}

/// Finite reversed perspective: for fixed camera Z, `depth = A / d + B`.
/// Sapien's linear depth registers are `1 / (z + depth * w)` (H4-Q62).
fn depth_constants(view: &View) -> [f32; 4] {
    let a = view.projection[3][2] / -view.projection[2][3];
    let b = view.projection[2][2] / view.projection[2][3];
    let near = a / (1.0 - b);
    let far = -a / b;
    [1.0 / (far - near), -near / (far - near), -b / a, 1.0 / a]
}

fn projection_values(projection: [f32; 4]) -> Vec<(Option<u32>, &'static str, OverrideValue)> {
    vec![(None, "vs_projectionScaleOffset", OverrideValue::Vec4(projection))]
}

fn fog_parameter(row: [f32; 4]) -> OverrideValue {
    OverrideValue::Rows(Arc::from([row, [0.0; 4], [0.0; 4], [0.0; 4]]))
}

fn part_draw(view: &View, part: &VolumePart, id: StageId, entry: EntryName, targets: &TargetSet, values: Vec<(Option<u32>, &'static str, OverrideValue)>) -> StageDesc {
    StageDesc {
        targets: targets.clone(),
        stencil_reference: STENCIL_BIT,
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet::new(vec![(part.instance, 1.0)], Vec::new())), viewport: None })),
        ..StageDesc::draw(id, DrawStage {
            select: Select { tags: DrawableTags::INSTANCE, pass: PassFilter::All },
            entry,
            order: DrawOrder::AsListed,
            parts: Some(Arc::new(StageParts(vec![(part.instance, Arc::clone(&part.indices))]))),
            overrides: Some(Arc::new(DrawOverrides { values, ..Default::default() })),
            ..Default::default()
        })
    }
}

fn part_scissor(view: &View, bounds: &Aabb, inside: bool) -> Option<[u32; 4]> {
    let [width, height] = view.size;
    let full = [0, 0, width, height];
    if inside || bounds.is_empty() {
        return Some(full);
    }
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for corner in 0..8 {
        let xyz = std::array::from_fn(|axis| if corner & (1 << axis) == 0 { bounds.min[axis] } else { bounds.max[axis] });
        let [x, y, z, w] = view.clip(xyz);
        // A bound touching the near plane can cover pixels outside the
        // corner rectangle. The stencil and its reset must cover them too.
        if w <= 0.0 || z >= w || ![x, y, z, w].into_iter().all(f32::is_finite) {
            return Some(full);
        }
        for (axis, projected) in [x, y].into_iter().enumerate() {
            let uv = projected / w * 0.5 + 0.5;
            min[axis] = min[axis].min(uv);
            max[axis] = max[axis].max(uv);
        }
    }
    let [x, y] = std::array::from_fn(|i| (min[i] * view.size[i] as f32).floor().clamp(0.0, view.size[i] as f32) as u32);
    let [right, bottom] = std::array::from_fn(|i| (max[i] * view.size[i] as f32).ceil().clamp(0.0, view.size[i] as f32) as u32);
    (right > x && bottom > y).then(|| [x, y, right - x, bottom - y])
}

fn stencil(compare: wgpu::CompareFunction, pass_op: wgpu::StencilOperation, read_mask: u32, write_mask: u32) -> StencilKey {
    let face = wgpu::StencilFaceState { compare, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask, write_mask })
}

fn reset_state() -> PassState {
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: stencil(wgpu::CompareFunction::Always, wgpu::StencilOperation::Zero, 0, STENCIL_BIT),
        cull: CullKey::NONE, write_mask: [0; 4],
        ..PassState::default()
    }
}

fn fix_state() -> PassState {
    let one = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: one, alpha: one })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: stencil(wgpu::CompareFunction::Equal, wgpu::StencilOperation::Keep, STENCIL_BIT, 0),
        cull: CullKey::NONE, write_mask: [wgpu::ColorWrites::RED.bits() as u8; 4],
        ..PassState::default()
    }
}

fn apply_state() -> PassState {
    let color = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color, alpha: color })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual),
        cull: CullKey::NONE, write_mask: [RGB; 4],
        ..PassState::default()
    }
}

const SCREEN_VERTEX: &str = r"
@vertex fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}";

// Halo 4 0x1408B5310: copy 39 then gaussian_blur_fixed(58, 59, 1, 1).
const DOWNSAMPLE_TAPS: &str = r"
    return 0.25 * (bilinear(image, uv + vec2<f32>(-1.0, -1.0) * t)
        + bilinear(image, uv + vec2<f32>(1.0, -1.0) * t)
        + bilinear(image, uv + vec2<f32>(-1.0, 1.0) * t)
        + bilinear(image, uv + vec2<f32>(1.0, 1.0) * t));";
const ACROSS_TAPS: &str = r"
    return (10.0 * bilinear(image, uv + vec2<f32>(-4.6, 0.5) * t)
        + 120.0 * bilinear(image, uv + vec2<f32>(-2.8, 0.5) * t)
        + 252.0 * bilinear(image, uv + vec2<f32>(-0.5, 0.5) * t)
        + 120.0 * bilinear(image, uv + vec2<f32>(0.8, 0.5) * t)
        + 10.0 * bilinear(image, uv + vec2<f32>(2.6, 0.5) * t)) / 512.0;";
const DOWN_TAPS: &str = r"
    return (10.0 * bilinear(image, uv + vec2<f32>(0.5, -4.1) * t)
        + 120.0 * bilinear(image, uv + vec2<f32>(0.5, -2.3) * t)
        + 252.0 * bilinear(image, uv + vec2<f32>(0.5, -0.5) * t)
        + 120.0 * bilinear(image, uv + vec2<f32>(0.5, 1.3) * t)
        + 10.0 * bilinear(image, uv + vec2<f32>(0.5, 3.1) * t)) / 512.0;";

fn blur_material(sink: &mut SceneSink, entry: EntryName, source: TargetRef, taps: &str) -> Result<MaterialId, LoadError> {
    let fragment = format!(r"
@group(1) @binding(0) var image: texture_2d<f32>;
struct Params {{ size: vec4<f32> }}
@group(3) @binding(3) var<uniform> params: Params;
{BILINEAR_WGSL}
@fragment fn fs_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {{
    let uv = pixel.xy / params.size.xy;
    let t = 1.0 / vec2<f32>(textureDimensions(image));
    {taps}
}}");
    let pass = ShaderPass::wgsl(
        ShaderStage::wgsl("volume fog screen vertex", SCREEN_VERTEX, "vs_main"),
        Some(ShaderStage::wgsl(entry.0, Arc::<str>::from(fragment), "fs_main")),
        &[TextureKind::D2],
    ).entry(entry).layout(screen_quad_layout().id())
        .state(PassState {
            depth_write: false, cull: CullKey::NONE,
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
            ..PassState::default()
        })
        .texture("image", MaterialTexture::frame(source, SamplerState::point_clamp()))
        .draw_values(&["params"], Arc::new(|draw, slots| {
            let [w, h] = TargetSize::Divided(4).at(draw.view.size);
            slots.set(0, UniformValue::Rows(&[[w as f32, h as f32, 0.0, 0.0]]));
        }));
    screen_material(sink, pass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;

    #[test]
    fn volume_depth_uses_both_camera_planes() {
        let rules = CameraRules::HALO4;
        let view = FlyingCamera::default().view(&rules, [640, 360]);
        let [scale, offset, z, w] = depth_constants(&view);
        let far = rules.far.expect("the Halo 4 camera has a far plane");
        assert!((1.0 / z - far).abs() < 0.01);
        assert!((scale * far + offset - 1.0).abs() < 1e-6);
        for distance in [rules.near, 0.5, 7.0, 400.0, far] {
            let clip = mat_vec(&view.projection, [0.0, 0.0, -distance, 1.0]);
            let linear = 1.0 / (z + clip[2] / clip[3] * w);
            assert!((linear - distance).abs() / distance < 1e-4);
        }
    }

    #[test]
    fn overlap_is_scissored_except_at_the_near_plane() {
        let view = FlyingCamera::default().view(&CameraRules::HALO4, [640, 360]);
        let p = view.position;
        let ahead = view.forward;
        let center = std::array::from_fn(|i| p[i] + 20.0 * ahead[i]);
        let bounds = Aabb { min: center.map(|a| a - 1.0), max: center.map(|a| a + 1.0) };
        let [x, y, width, height] = part_scissor(&view, &bounds, false).expect("visible part");
        assert!(x < 320 && x + width > 320 && y < 180 && y + height > 180);
        assert!(width < 320 && height < 180);
        let crossing = Aabb { min: p.map(|a| a - 1.0), max: p.map(|a| a + 1.0) };
        assert_eq!(part_scissor(&view, &crossing, false), Some([0, 0, 640, 360]));
        assert_eq!(part_scissor(&view, &bounds, true), Some([0, 0, 640, 360]));
    }
}
