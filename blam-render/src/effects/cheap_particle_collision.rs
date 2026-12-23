//! Read back the focused view's depth and two packed normal channels.

use std::sync::{Arc, Mutex, PoisonError};
use std::sync::atomic::{AtomicBool, Ordering};

use blam_sim::effects::cheap_particles_reach::CheapCollisionSurface;

use crate::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::create;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_stages::{FrameHook, HookContext, Read, StageDesc, TargetRef};
use crate::render::render_world::WorldId;

const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);
const WORKGROUP: u32 = 8;
const TEXEL_BYTES: u64 = 8;

const SHADER: &str = r"
@group(0) @binding(0) var depth_image: texture_depth_2d;
@group(0) @binding(1) var normal_image: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> surface: array<vec2<u32>>;

@compute @workgroup_size(8, 8)
fn capture(@builtin(global_invocation_id) at: vec3<u32>) {
    let size = textureDimensions(depth_image);
    if (any(at.xy >= size)) { return; }
    let pixel = vec2<i32>(at.xy);
    let depth = textureLoad(depth_image, pixel, 0);
    // Both channels are already RGB10A2Unorm. Recover the existing
    // ten-bit codes rather than quantizing depth or the encoded normal.
    let normal = vec2<u32>(round(textureLoad(normal_image, pixel, 0).xy * 1023.0));
    surface[at.y * size.x + at.x] = vec2<u32>(bitcast<u32>(depth), normal.x | (normal.y << 10u));
}
";

#[derive(Debug)]
struct Capture {
    program: Arc<CollisionProgram>,
    out: Arc<CheapCollisionSurface>,
    generation: u64,
    step: u64,
}

/// Shared by the warm frame and the live views of this particle pool.
/// Only the program is reusable; the capture buffers belong to each view.
#[derive(Debug, Default)]
pub(super) struct CollisionProgram(Mutex<Option<(u64, Option<wgpu::ComputePipeline>)>>);

impl CollisionProgram {
    fn get(&self, gpu: &Gpu) -> Option<wgpu::ComputePipeline> {
        let mut cached = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((id, program)) = &*cached && *id == gpu.id {
            return program.clone();
        }
        let program = pipeline(gpu);
        *cached = Some((gpu.id, program.clone()));
        program
    }
}

impl FrameHook for CollisionProgram {
    fn warm(&self, gpu: &Gpu, _: wgpu::TextureFormat) {
        let _ = self.get(gpu);
    }

    fn record(&self, _: &mut HookContext<'_>) -> Result<(), String> {
        // Warm-only hook: no simulation step or capture surface is required.
        Ok(())
    }
}

struct CaptureBuffers {
    packed: wgpu::Buffer,
    readback: wgpu::Buffer,
}

struct Pending(Arc<AtomicBool>);

impl Drop for Pending {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Default)]
struct CaptureGpu {
    buffers: Option<CaptureBuffers>,
    pending: Arc<AtomicBool>,
    recorded: Option<(WorldId, u64)>,
}

pub(super) fn capture_stage(program: Arc<CollisionProgram>, out: Arc<CheapCollisionSurface>, generation: u64, step: u64) -> StageDesc {
    StageDesc {
        reads: vec![(TargetRef::Depth, Read::Sample), (NORMAL, Read::Sample)],
        ..StageDesc::hook(StageId::CheapParticles, Arc::new(Capture { program, out, generation, step }))
    }
}

impl FrameHook for Capture {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let depth = cx.texture(TargetRef::Depth).clone();
        let normal = cx.texture(NORMAL).clone();
        let [width, height, layers] = depth.size;
        let size = [width, height];
        let gpu = cx.gpu;
        let frame = cx.frame.app_frame;
        let world = cx.frame.world;
        let view = cx.frame.view;
        let groups = size.map(|side| side.div_ceil(WORKGROUP));
        if layers != 1 || size.contains(&0) || normal.size != depth.size || normal.format != wgpu::TextureFormat::Rgb10a2Unorm
            || !depth.texture.format().has_depth_aspect()
            || [depth.texture.sample_count(), normal.texture.sample_count()] != [1, 1]
            || ![&depth.texture, &normal.texture].iter().all(|texture| texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING))
            || groups.iter().any(|&n| n > gpu.limits.max_compute_workgroups_per_dimension)
        {
            return Ok(());
        }
        let Some(bytes) = u64::from(width).checked_mul(u64::from(height)).and_then(|n| n.checked_mul(TEXEL_BYTES)) else { return Ok(()) };
        if bytes > gpu.limits.max_storage_buffer_binding_size || bytes > gpu.limits.max_buffer_size {
            return Ok(());
        }
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        let cache = cx.cached(|_| CaptureGpu::default());
        if cache.recorded == Some((world, frame)) || cache.pending.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(pipeline) = self.program.get(gpu) else { return Ok(()) };
        if cache.buffers.as_ref().is_none_or(|buffers| buffers.packed.size() != bytes) {
            let buffer = |label, usage| gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label), size: bytes, usage, mapped_at_creation: false,
            });
            cache.buffers = create(gpu, || CaptureBuffers {
                packed: buffer("cheap particle collision texels", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
                readback: buffer("cheap particle collision readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            }).ok();
        }
        let Some(buffers) = &cache.buffers else { return Ok(()) };
        let packed = buffers.packed.clone();
        let readback = buffers.readback.clone();
        let depth_view = depth.texture.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cheap particle collision surface"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&normal.view) },
                wgpu::BindGroupEntry { binding: 2, resource: packed.as_entire_binding() },
            ],
        });
        cache.recorded = Some((world, frame));
        cache.pending.store(true, Ordering::Release);
        let pending = Pending(cache.pending.clone());
        {
            let mut compute = cx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cheap particle collision surface"),
                timestamp_writes: None,
            });
            compute.set_pipeline(&pipeline);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(groups[0], groups[1], 1);
        }
        cx.encoder.copy_buffer_to_buffer(&packed, 0, &readback, 0, bytes);
        let mapped_buffer = readback.clone();
        let (out, generation, step) = (self.out.clone(), self.generation, self.step);
        cx.encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., move |result| {
            // If the encoder is abandoned, dropping the callback also
            // releases the pending flag. Never wait for a capture.
            let _pending = pending;
            if result.is_ok() {
                if let Ok(mapped) = mapped_buffer.slice(..).get_mapped_range() {
                    out.publish(generation, step, frame, view, size, &mapped);
                }
                mapped_buffer.unmap();
            }
        });
        Ok(())
    }
}

fn pipeline(gpu: &Gpu) -> Option<wgpu::ComputePipeline> {
    create(gpu, || {
        let source = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cheap particle collision surface"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cheap particle collision surface"),
            layout: None,
            module: &source,
            entry_point: Some("capture"),
            compilation_options: Default::default(),
            cache: None,
        })
    }).ok()
}
