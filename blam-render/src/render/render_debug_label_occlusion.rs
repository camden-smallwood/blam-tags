//! Label occlusion: which debug labels the frame's depth covers (no Ares
//! counterpart; Sapien draws its label text with no depth test).
//!
//! With see-through overlays off, a label whose anchor the frame's depth
//! covers is not drawn, as its marker's lines are not (`render_debug`'s
//! visible pass, `GreaterEqual` on reversed depth). The text is drawn by the
//! app, over the picture, so the test runs on the GPU behind the frame and is
//! read back a frame or more late. The view asks for the anchors its labels
//! sit at ([`ProbeRequest`]), [`LabelProbe`] draws one texel for each against
//! the frame's depth, and [`LabelProbe::collect`] gives what has come back.
//! Every view has a probe of its own, so no view sees another's answers.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use blam_sim::render::render_view::View;

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_readback::ReadbackRing;
use crate::rasterizer::rasterizer_textures::GpuTexture;
use crate::render::render_stages::{FrameHook, HookContext, TargetRef};

/// The most labels drawn (and tested) in one view.
pub const MAX_LABELS: usize = 300;

/// How far (world units) an anchor is moved toward the eye before its depth
/// is compared: a point on a surface (a start location on the floor) is not
/// hidden by that surface.
pub const ANCHOR_BIAS: f32 = 0.02;

/// An anchor's key: its coordinates' bits.
pub fn anchor_key(at: [f32; 3]) -> [u32; 3] {
    at.map(f32::to_bits)
}

/// What the probe tests.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeRequest {
    /// Those past [`MAX_LABELS`] are not tested.
    pub anchors: Vec<[f32; 3]>,
    /// The view and anchors it was made for (a hash).
    pub key: u64,
}

/// The answer to one request.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelVisibility {
    /// The request's.
    pub key: u64,
    /// The anchors that were tested.
    pub anchors: Arc<[[f32; 3]]>,
    /// `visible[i]` for `anchors[i]`.
    pub visible: Vec<bool>,
}

/// `view_proj` at 0, `params` at 64 (y: anchors, zw: the depth target's
/// size), `eye` at 80 (w: [`ANCHOR_BIAS`]), then the anchors.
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

fn clip_of(p: vec3<f32>) -> vec4<f32> {{
    return probe.view_proj * vec4<f32>(p, 1.0);
}}

@fragment
fn fs_probe(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{
    let i = u32(at.x);
    if (f32(i) >= probe.params.y) {{
        return vec4<f32>(0.0);
    }}
    let anchor = probe.anchors[i].xyz;
    let clip = clip_of(anchor);
    if (clip.w <= 1e-6 || any(abs(clip.xy) > vec2<f32>(clip.w)) || clip.z < 0.0 || clip.z > clip.w) {{
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }}
    let ndc = clip.xy / clip.w;
    let size = probe.params.zw;
    // What the frame draws is turned over in y, so the depth target's rows
    // run up the view: row = (1 + ndc.y) / 2 * height.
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

/// One view's label test. The host keeps it with the view: it says what the
/// labels ask ([`Self::ask`]), has the test recorded behind each frame it draws
/// (the [`FrameHook`], whose stage declares [`TargetRef::Depth`]), and takes
/// the answers for `ViewReport::labels` ([`Self::collect`]).
#[derive(Default)]
pub struct LabelProbe(Mutex<Probe>);

#[derive(Default)]
struct Probe {
    asked: Option<Arc<ProbeRequest>>,
    /// Made while a level warms, or on demand in other views.
    test: Option<Test>,
    attempted: bool,
}

impl LabelProbe {
    /// A failed warm-up is optional: the first real request retries and
    /// reports any error to the view.
    pub(crate) fn prepare(&self, gpu: &Gpu) {
        let mut probe = self.probe();
        if !probe.attempted && probe.test.is_none() {
            probe.attempted = true;
            probe.test = create(gpu, || Test::new(gpu)).ok();
        }
    }

    /// What the view's next frames test, each frame anew: something may have
    /// moved in front of a label though the labels and the camera rest. `None`
    /// tests nothing.
    pub fn ask(&self, request: Option<Arc<ProbeRequest>>) {
        self.probe().asked = request;
    }

    /// Bytes held by the staging row and the readback ring.
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.probe().test.as_ref().map_or(0, |test| test.row.size() + test.ring.buffer_bytes())
    }

    /// The answers that have arrived since the last call, oldest first. Once an
    /// app frame, also in one that draws nothing: the answer to the last
    /// picture arrives when nothing moves any more.
    pub fn collect(&self, gpu: &Gpu) -> Vec<LabelVisibility> {
        let mut answers = Vec::new();
        if let Some(test) = &mut self.probe().test {
            test.ring.collect(gpu, |request, row| {
                let anchors: Arc<[[f32; 3]]> = request.anchors.iter().take(MAX_LABELS).copied().collect();
                let visible = answer_texels(row, anchors.len());
                answers.push(LabelVisibility { key: request.key, anchors, visible });
            });
        }
        answers
    }

    fn probe(&self) -> MutexGuard<'_, Probe> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl fmt::Debug for LabelProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LabelProbe").finish_non_exhaustive()
    }
}

impl FrameHook for LabelProbe {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let mut probe = self.probe();
        let Some(request) = probe.asked.clone().filter(|request| !request.anchors.is_empty()) else { return Ok(()) };
        let depth = cx.texture(TargetRef::Depth).clone();
        if !depth.texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) {
            return Ok(());
        }
        if probe.test.is_none() {
            probe.test = Some(create(cx.gpu, || Test::new(cx.gpu)).map_err(|error| match error {
                CreateError::OutOfMemory => "no device memory for the label probe".to_owned(),
                CreateError::Invalid(why) => why,
            })?);
        }
        if let Some(test) = &mut probe.test {
            test.record(cx.gpu, cx.encoder, &depth, &cx.frame.view, request);
        }
        Ok(())
    }
}

/// What the test keeps on the GPU.
struct Test {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    answers: wgpu::Texture,
    answers_view: wgpu::TextureView,
    /// The answer row on its way from `answers` to the ring, which copies
    /// buffers.
    row: wgpu::Buffer,
    ring: ReadbackRing<Arc<ProbeRequest>>,
}

impl Test {
    fn new(gpu: &Gpu) -> Self {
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
        let row = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("label occlusion row"),
            size: ROW,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { pipeline, layout, answers, answers_view, row, ring: ReadbackRing::new("label occlusion read-back", MAX_IN_FLIGHT) }
    }

    /// Record `request`'s test against `depth` as drawn from `view` (behind the
    /// frame, in its encoder) and the copy of its answers.
    fn record(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, depth: &GpuTexture, view: &View, request: Arc<ProbeRequest>) {
        let device = &gpu.device;
        let [width, height, _] = depth.size;
        let count = request.anchors.len().min(MAX_LABELS) as u32;
        if count == 0 {
            return;
        }
        let mut uniform = Vec::with_capacity(UNIFORM_BYTES as usize);
        let mut push = |v: f32| uniform.extend_from_slice(&v.to_le_bytes());
        for column in view.view_projection() {
            column.into_iter().for_each(&mut push);
        }
        [0.0, count as f32, width as f32, height as f32].into_iter().for_each(&mut push);
        [view.position[0], view.position[1], view.position[2], ANCHOR_BIAS].into_iter().for_each(&mut push);
        for k in 0..MAX_LABELS {
            let at = request.anchors.get(k).copied().unwrap_or_default();
            [at[0], at[1], at[2], 1.0].into_iter().for_each(&mut push);
        }
        let uniforms = gpu.buffer_with_contents("label occlusion", &uniform, wgpu::BufferUsages::UNIFORM);
        let sampled = depth.texture.create_view(&wgpu::TextureViewDescriptor { label: Some("label occlusion depth"), aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("label occlusion"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sampled) },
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
            pass.set_scissor_rect(0, 0, count, 1);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.answers, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &self.row, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ROW as u32), rows_per_image: None } },
            wgpu::Extent3d { width: count, height: 1, depth_or_array_layers: 1 },
        );
        self.ring.copy_buffer(gpu, encoder, &self.row, u64::from(count) * 4, request);
    }
}

/// The first `count` texels' answers: red set is visible.
fn answer_texels(row: &[u8], count: usize) -> Vec<bool> {
    row.as_chunks::<4>().0.iter().take(count).map(|texel| texel[0] >= 128).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::device;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;

    /// A wall over the whole view, 5 units ahead: an anchor behind it is
    /// covered; one in front and one on it are not. The answers come in the
    /// anchors' order, under the request's key.
    #[test]
    fn a_wall_covers_the_anchors_behind_it_and_not_those_on_it() {
        let Some(gpu) = device::gpu_for("label occlusion") else { return };
        let size = [320, 240];
        let view = FlyingCamera { speed: 1.0, ..FlyingCamera::default() }.view(&CameraRules::PLAIN, size);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("label occlusion test depth"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth = GpuTexture {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture,
            format: wgpu::TextureFormat::Depth32Float,
            size: [size[0], size[1], 1],
            mips: 1,
        };
        let wall = view.clip([5.0, 0.0, 0.0]);
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("label occlusion test") });
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("label occlusion test"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth.view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(wall[2] / wall[3]), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }));
        let request = Arc::new(ProbeRequest { anchors: vec![[10.0, 0.5, 0.2], [3.0, -0.5, 0.2], [5.0, 0.2, 0.1], [3.0, 50.0, 0.0]], key: 7 });
        let probe = LabelProbe::default();
        probe.prepare(gpu);
        probe.probe().test.as_mut().expect("warm label test").record(gpu, &mut encoder, &depth, &view, Arc::clone(&request));
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle();
        // Repeated warm calls must not discard an outstanding answer.
        probe.prepare(gpu);
        let answers = probe.collect(gpu);
        assert_eq!(answers, [LabelVisibility { key: 7, anchors: request.anchors.clone().into(), visible: vec![false, true, true, false] }]);
    }
}
