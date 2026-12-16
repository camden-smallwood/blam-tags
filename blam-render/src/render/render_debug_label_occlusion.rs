//! Label occlusion probes: which debug labels the frame's depth covers (no
//! Ares counterpart; Sapien draws its label text with no depth test).
//!
//! With see-through overlays off, a label whose anchor the frame's depth
//! covers is not drawn, as its marker's lines are not (`render_debug`'s
//! visible pass, `GreaterEqual` on reversed depth). The test is made on the
//! GPU after the frame and read back a frame or more late: the host asks for
//! the anchors its labels sit at ([`ProbeRequest`]), [`LabelProbe::probe`]
//! records one texel per anchor against the frame's depth, and
//! [`LabelProbe::collect`] hands what has come back to the request's
//! [`LabelAnswers`]. Each view has its own probe, and a read-back buffer is
//! mapped only once the commands copying into it are submitted
//! (`CommandEncoder::map_buffer_on_submit`): mapped any earlier, while
//! another view's frame is still being recorded on the same encoder, the
//! submit fails (`Buffer ... is still mapped`).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use blam_sim::render::render_view::{DepthConvention, View};
use wgpu::util::DeviceExt as _;

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_render_targets::SceneTargets;

/// The most labels drawn (and probed) in one view.
pub const MAX_LABELS: usize = 300;

/// How far (world units) an anchor is moved toward the eye before its depth
/// is compared: a point on a surface (a start location on the floor) is not
/// hidden by that surface.
pub const ANCHOR_BIAS: f32 = 0.02;

/// An anchor's key: its coordinates' bits.
pub fn anchor_key(at: [f32; 3]) -> [u32; 3] {
    at.map(f32::to_bits)
}

/// Where a probe's answers go: the host's record of its labels' anchors.
pub trait LabelAnswers: Send + Sync {
    /// Record the answer to request `key`: `visible[i]` for `anchors[i]`.
    fn answer(&self, key: u64, anchors: &[[f32; 3]], visible: &[bool]);
}

/// What the probe tests: the anchors, at most [`MAX_LABELS`], and where
/// the answer goes.
pub struct ProbeRequest {
    pub anchors: Vec<[f32; 3]>,
    /// The view and anchors it was made for (a hash).
    pub key: u64,
    pub sink: Arc<dyn LabelAnswers>,
}

/// `view_proj` (64 bytes), `params` (x: the GL depth fix-up, y: anchors,
/// zw: the depth target's size), `eye` (xyz; w: [`ANCHOR_BIAS`]), then the
/// anchors.
const HEADER_BYTES: u64 = 96;
const UNIFORM_BYTES: u64 = HEADER_BYTES + 16 * MAX_LABELS as u64;
/// The answer target's format: one texel per anchor, red 1 when visible.
const ANSWER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// The answer row's bytes, padded to the copy alignment.
pub const ROW: u64 = (MAX_LABELS as u64 * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;
/// At most this many answers wait to be read (a stalled GPU skips frames).
const MAX_IN_FLIGHT: usize = 4;

fn probe_wgsl() -> String {
    format!(
        r#"
struct Probe {{
    view_proj: mat4x4<f32>,
    params: vec4<f32>,
    eye: vec4<f32>,
    anchors: array<vec4<f32>, {MAX_LABELS}>,
}};
@group(0) @binding(0) var<uniform> probe: Probe;
@group(0) @binding(1) var scene_depth: texture_depth_2d;

@vertex
fn vs_probe(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}}

// As the overlay's vertex stage (`stages::overlay`), before its y flip.
fn clip_of(p: vec3<f32>) -> vec4<f32> {{
    var clip = probe.view_proj * vec4<f32>(p, 1.0);
    if (probe.params.x > 0.5) {{
        clip.z = (clip.z + clip.w) * 0.5;
    }}
    return clip;
}}

@fragment
fn fs_probe(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{
    let i = u32(at.x);
    if (f32(i) >= probe.params.y) {{
        return vec4<f32>(0.0);
    }}
    let anchor = probe.anchors[i].xyz;
    let clip = clip_of(anchor);
    if (clip.w <= 1e-6) {{
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }}
    let ndc = clip.xy / clip.w;
    let size = probe.params.zw;
    // The overlay flips y, so the depth target's rows run up the view
    // (GL row order): row = (1 + ndc.y) / 2 * height.
    let pixel = vec2<f32>((ndc.x * 0.5 + 0.5) * size.x, (ndc.y * 0.5 + 0.5) * size.y);
    let texel = clamp(vec2<i32>(floor(pixel)), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    let stored = textureLoad(scene_depth, texel, 0);
    let to_eye = probe.eye.xyz - anchor;
    let distance = length(to_eye);
    let nudged = anchor + to_eye / max(distance, 1e-6) * min(probe.eye.w, distance * 0.5);
    let near = clip_of(nudged);
    // Reversed depth: the overlay's visible pass is GreaterEqual.
    let visible = near.z / near.w >= stored;
    return vec4<f32>(select(0.0, 1.0, visible), 1.0, 0.0, 1.0);
}}
"#
    )
}

/// A buffer's state: waiting for its copy's submission and map, mapped,
/// failed.
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;
const FAILED: u8 = 3;

/// Collects a slot may wait for its map before it is given up: its encoder
/// was dropped unsubmitted (a frame that failed), so its map never comes.
const MAX_WAIT: u32 = 240;

/// One frame's answer, on its way back.
struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    request: Arc<ProbeRequest>,
    /// Collects it has waited through.
    waited: u32,
}

/// The paint callback's half: tests anchors against the frame's depth and
/// reads the answers back without waiting on the GPU.
pub struct LabelProbe {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    answers: wgpu::Texture,
    answers_view: wgpu::TextureView,
    /// Answers in flight, oldest first.
    slots: VecDeque<Slot>,
    /// Buffers read and free again.
    free: Vec<wgpu::Buffer>,
}

impl LabelProbe {
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("label occlusion"), source: wgpu::ShaderSource::Wgsl(probe_wgsl().into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("label occlusion"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(UNIFORM_BYTES) },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("label occlusion"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("label occlusion"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_probe"), compilation_options: wgpu::PipelineCompilationOptions::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState { format: ANSWER_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let answers = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("label occlusion answers"),
            size: wgpu::Extent3d { width: MAX_LABELS as u32, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: ANSWER_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let answers_view = answers.create_view(&wgpu::TextureViewDescriptor::default());
        Self { pipeline, layout, answers, answers_view, slots: VecDeque::new(), free: Vec::new() }
    }

    /// Hand the answers that have arrived to their views. Nothing is mapped
    /// here: each copy maps itself once submitted ([`Self::probe`]), so a
    /// copy recorded but not yet submitted (another view's, on the encoder
    /// still being recorded) is never mapped under it.
    pub fn collect(&mut self, gpu: &Gpu) {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        while let Some(slot) = self.slots.front_mut() {
            match slot.state.load(Ordering::Acquire) {
                MAPPED => {
                    let slot = self.slots.pop_front().expect("a front slot");
                    if let Ok(mapped) = slot.buffer.slice(..).get_mapped_range() {
                        let visible = answer_texels(&mapped, slot.request.anchors.len());
                        slot.request.sink.answer(slot.request.key, &slot.request.anchors, &visible);
                    }
                    slot.buffer.unmap();
                    self.free.push(slot.buffer);
                }
                FAILED => {
                    self.slots.pop_front();
                }
                _ if slot.waited >= MAX_WAIT => {
                    // Never submitted: the buffer goes with it (it may yet
                    // be mapped by a late submit, so it is not reused).
                    self.slots.pop_front();
                }
                _ => {
                    slot.waited += 1;
                    break;
                }
            }
        }
    }

    /// Record `request`'s test against `targets`' depth as drawn from
    /// `view` (after the frame, on the same encoder), and the copy of its
    /// answer; nothing when too many answers already wait.
    pub fn probe(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, targets: &SceneTargets, view: &View, request: &Arc<ProbeRequest>) {
        if self.slots.len() >= MAX_IN_FLIGHT || request.anchors.is_empty() {
            return;
        }
        let buffer = self.free.pop().unwrap_or_else(|| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("label occlusion read-back"),
                size: ROW,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        self.record(gpu, encoder, targets, view, &request.anchors, &buffer);
        // Mapped when the encoder's commands are submitted, not before.
        let state = Arc::new(AtomicU8::new(MAPPING));
        let mapped = Arc::clone(&state);
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            mapped.store(if result.is_ok() { MAPPED } else { FAILED }, Ordering::Release);
        });
        self.slots.push_back(Slot { buffer, state, request: Arc::clone(request), waited: 0 });
    }

    /// The test's pass and the copy of its answer row into `buffer` (public
    /// for the host's tests of the map-on-submit order).
    pub fn record(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, targets: &SceneTargets, view: &View, anchors: &[[f32; 3]], buffer: &wgpu::Buffer) {
        let device = &gpu.device;
        let count = anchors.len().min(MAX_LABELS);
        let mut uniform = Vec::with_capacity(UNIFORM_BYTES as usize);
        let mut push = |v: f32| uniform.extend_from_slice(&v.to_le_bytes());
        for column in view.view_projection() {
            column.into_iter().for_each(&mut push);
        }
        let fixup = if view.depth == DepthConvention::GlFixup { 1.0 } else { 0.0 };
        [fixup, count as f32, targets.size[0] as f32, targets.size[1] as f32].into_iter().for_each(&mut push);
        [view.position[0], view.position[1], view.position[2], ANCHOR_BIAS].into_iter().for_each(&mut push);
        for k in 0..MAX_LABELS {
            let at = anchors.get(k).copied().unwrap_or_default();
            [at[0], at[1], at[2], 1.0].into_iter().for_each(&mut push);
        }
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("label occlusion"), contents: &uniform, usage: wgpu::BufferUsages::UNIFORM });
        let depth = targets.depth.texture.create_view(&wgpu::TextureViewDescriptor { label: Some("label occlusion depth"), aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("label occlusion"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("label occlusion"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.answers_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.answers, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ROW as u32), rows_per_image: None } },
            wgpu::Extent3d { width: MAX_LABELS as u32, height: 1, depth_or_array_layers: 1 },
        );
    }
}

/// The first `count` texels' answers: red set is visible.
pub fn answer_texels(row: &[u8], count: usize) -> Vec<bool> {
    row.as_chunks::<4>().0.iter().take(count).map(|texel| texel[0] >= 128).collect()
}
