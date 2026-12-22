//! Rasterizes Reach's box proxies against the finished albedo depth and counts
//! the pixels that pass, in WGSL: Metal's occlusion queries only answer whether
//! any did.
//!
//! The pass has no color target. The depth is attached read-only, because a
//! pass needs an attachment and because the same texture is sampled.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::with_error_scope;
use crate::rasterizer::rasterizer_render_targets::depth_format;

use super::MAX_QUERIES;

const SLOT_COUNT: usize = 3;
// Match the 8 × 4 pattern in COUNT_WGSL.
const BUCKETS: usize = 32;
const COUNT_BYTES: usize = BUCKETS * size_of::<u32>();
const CORNER_BYTES: usize = size_of::<[[f32; 4]; 8]>();
const MAPPING: u8 = 0;
const MAPPED: u8 = 1;
const FAILED: u8 = 2;

const COUNT_WGSL: &str = r"
@group(0) @binding(0) var<storage, read> corners: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;

// Outward winding in local space, with corner bits x=1, y=2, z=4.
const TRIANGLES = array<u32, 36>(
    0u, 4u, 6u, 0u, 6u, 2u,
    1u, 3u, 7u, 1u, 7u, 5u,
    0u, 1u, 5u, 0u, 5u, 4u,
    2u, 6u, 7u, 2u, 7u, 3u,
    0u, 2u, 3u, 0u, 3u, 1u,
    4u, 5u, 7u, 4u, 7u, 6u,
);

struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) query: u32,
};

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) query: u32) -> Vertex {
    var p = corners[query * 8u + TRIANGLES[vertex]];
    p.y = -p.y;
    return Vertex(p, query);
}

@fragment
fn fs(fragment: Vertex) {
    let pixel = vec2<i32>(fragment.position.xy);
    // A hardware depth test can run after the shader's storage side effect.
    let passed = fragment.position.z >= textureLoad(scene_depth, pixel, 0);
    let stripe = u32(pixel.x & 7) + 8u * u32(pixel.y & 3);
    let index = fragment.query * 32u + stripe;
    if passed { atomicAdd(&counts[index], 1u); }
}
";

struct Pending {
    frame: u64,
    scene_ids: Vec<u32>,
    status: Arc<AtomicU8>,
}

/// Dropping an unsubmitted encoder also drops its deferred map callback.
struct MapCompletion(Arc<AtomicU8>);

impl MapCompletion {
    fn finish(self, success: bool) {
        self.0.store(if success { MAPPED } else { FAILED }, Ordering::Release);
    }
}

impl Drop for MapCompletion {
    fn drop(&mut self) {
        let _ = self.0.compare_exchange(MAPPING, FAILED, Ordering::Release, Ordering::Relaxed);
    }
}

struct Slot {
    corners: wgpu::Buffer,
    readback: wgpu::Buffer,
    pending: Option<Pending>,
}

/// The depth texture of a frame as the pass binds it. Kept while the frames
/// give the same one.
struct Bound {
    depth: wgpu::Texture,
    attached: wgpu::TextureView,
    /// By [`Slot`].
    groups: [wgpu::BindGroup; SLOT_COUNT],
}

pub(super) struct QueryGpu {
    device: u64,
    /// What the pipeline is made for.
    format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    counts: wgpu::Buffer,
    slots: [Slot; SLOT_COUNT],
    bound: Option<Bound>,
}

fn supports_depth(depth: &wgpu::Texture, format: wgpu::TextureFormat) -> bool {
    depth.format() == format
        && depth.dimension() == wgpu::TextureDimension::D2
        && depth.depth_or_array_layers() == 1
        && depth.mip_level_count() == 1
        && depth.sample_count() == 1
        && depth.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING)
}

impl QueryGpu {
    pub(super) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        std::iter::once(&self.counts).chain(self.slots.iter().flat_map(|slot| [&slot.corners, &slot.readback]))
    }

    /// For the scene's depth on this device.
    pub(super) fn new(gpu: &Gpu) -> Result<Self, wgpu::Error> {
        Self::for_format(gpu, depth_format(gpu))
    }

    fn for_format(gpu: &Gpu, format: wgpu::TextureFormat) -> Result<Self, wgpu::Error> {
        let device = &gpu.device;
        with_error_scope(gpu, || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Reach instance query"),
                source: wgpu::ShaderSource::Wgsl(COUNT_WGSL.into()),
            });
            let storage = |binding, visibility, read_only| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Reach instance query"),
                entries: &[
                    storage(0, wgpu::ShaderStages::VERTEX, true),
                    storage(1, wgpu::ShaderStages::FRAGMENT, false),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Reach instance query"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Reach instance query"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    // The clip-space y flip reverses the outward winding.
                    front_face: wgpu::FrontFace::Cw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            });
            let buffer = |label, stride, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (MAX_QUERIES * stride) as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let counts = buffer(
                "Reach instance query counts",
                COUNT_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            );
            let slots = std::array::from_fn(|_| Slot {
                corners: buffer("Reach instance query corners", CORNER_BYTES, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
                readback: buffer("Reach instance query readback", COUNT_BYTES, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
                pending: None,
            });
            Self { device: gpu.id, format, layout, pipeline, counts, slots, bound: None }
        })
    }

    /// Binds `depth`, unless it is what the last pass read. `false`: it cannot
    /// be read by the shader, or the pipeline is for another format.
    fn bind(&mut self, gpu: &Gpu, depth: &wgpu::Texture) -> bool {
        if self.bound.as_ref().is_some_and(|bound| bound.depth == *depth) {
            return true;
        }
        if !supports_depth(depth, self.format) {
            return false;
        }
        let sampled = depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let groups = std::array::from_fn(|i| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Reach instance query"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.slots[i].corners.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.counts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sampled) },
                ],
            })
        });
        self.bound = Some(Bound { depth: depth.clone(), attached: depth.create_view(&Default::default()), groups });
        true
    }

    /// Leave pending maps alone until the GPU releases the slot. A fresh
    /// visibility history must not consume or time the old view's answers.
    pub(super) fn discard_pending(&mut self) {
        for batch in self.slots.iter_mut().filter_map(|s| s.pending.as_mut()) {
            batch.scene_ids.clear();
        }
    }

    /// The answers that are here by now, oldest frame first: frame, instance
    /// slot, samples. Never waits.
    pub(super) fn collect(&mut self, gpu: &Gpu, mut receive: impl FnMut(u64, u32, u32)) {
        if self.device != gpu.id || self.slots.iter().all(|slot| slot.pending.is_none()) {
            return;
        }
        if self.slots.iter().filter_map(|s| s.pending.as_ref()).any(|p| p.status.load(Ordering::Acquire) == MAPPING)
            && gpu.device.poll(wgpu::PollType::Poll).is_err()
        {
            return;
        }
        let mut slots: [usize; SLOT_COUNT] = std::array::from_fn(|i| i);
        slots.sort_by_key(|&i| self.slots[i].pending.as_ref().map(|pending| pending.frame));
        for i in slots {
            let slot = &mut self.slots[i];
            let Some(pending) = slot.pending.take() else { continue };
            let status = pending.status.load(Ordering::Acquire);
            if status == MAPPING {
                slot.pending = Some(pending);
                continue;
            }
            if status == MAPPED {
                if pending.scene_ids.is_empty() {
                    slot.readback.unmap();
                    continue;
                }
                let bytes = (pending.scene_ids.len() * COUNT_BYTES) as u64;
                if let Ok(mapped) = slot.readback.slice(..bytes).get_mapped_range() {
                    for (scene_id, stripes) in pending.scene_ids.into_iter().zip(mapped[..].as_chunks::<COUNT_BYTES>().0) {
                        let count = stripes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).sum();
                        receive(pending.frame, scene_id, count);
                    }
                }
                slot.readback.unmap();
            }
        }
    }

    /// Draws the boxes of `queries` (instance slot, corners in clip space)
    /// against `depth`. `false`: nothing was asked this frame.
    pub(super) fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::Texture,
        frame: u64,
        queries: &[(u32, [[f32; 4]; 8])],
    ) -> bool {
        if self.device != gpu.id || queries.is_empty() || queries.len() > MAX_QUERIES {
            return false;
        }
        let Some(free) = self.slots.iter().position(|slot| slot.pending.is_none()) else { return false };
        if !self.bind(gpu, depth) {
            return false;
        }
        let Some(bound) = &self.bound else { return false };
        let slot = &mut self.slots[free];

        // Input slots are held until their submission completes.
        let corners: Vec<_> = queries.iter().map(|(_, corners)| *corners).collect();
        gpu.queue.write_buffer(&slot.corners, 0, bytemuck::cast_slice(&corners));

        let bytes = (queries.len() * COUNT_BYTES) as u64;
        encoder.clear_buffer(&self.counts, 0, Some(bytes));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Reach instance query"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &bound.attached,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bound.groups[free], &[]);
            pass.draw(0..36, 0..queries.len() as u32);
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &slot.readback, 0, bytes);
        let status = Arc::new(AtomicU8::new(MAPPING));
        let completion = MapCompletion(Arc::clone(&status));
        encoder.map_buffer_on_submit(&slot.readback, wgpu::MapMode::Read, ..bytes, move |result| completion.finish(result.is_ok()));
        slot.pending = Some(Pending { frame, scene_ids: queries.iter().map(|&(id, _)| id).collect(), status });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::device::gpu_for;

    const SIDE: u32 = 128;

    fn proxy(x: [u32; 2], y: [u32; 2], z: [f32; 2]) -> [[f32; 4]; 8] {
        let ndc = |pixel: u32| 2.0 * pixel as f32 / SIDE as f32 - 1.0;
        std::array::from_fn(|i| [ndc(x[i & 1]), ndc(y[(i >> 1) & 1]), z[i >> 2], 1.0])
    }

    fn count(gpu: &Gpu, format: wgpu::TextureFormat, clear: f32, queries: &[(u32, [[f32; 4]; 8])]) -> Vec<(u64, u32, u32)> {
        let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Reach instance query test depth"),
            size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mut query_gpu = QueryGpu::for_format(gpu, format).expect("instance query pipeline");
        let view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Reach instance query test clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store }),
                    stencil_ops: format.has_stencil_aspect().then_some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        assert!(query_gpu.encode(gpu, &mut encoder, &depth, 42, queries));
        let submission = gpu.queue.submit([encoder.finish()]);
        gpu.device
            .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(std::time::Duration::from_secs(5)) })
            .expect("instance query submission completed");
        let mut results = Vec::new();
        query_gpu.collect(gpu, |frame, id, samples| results.push((frame, id, samples)));
        results
    }

    #[test]
    fn reach_instance_queries_count_visible_and_occluded_box_samples() {
        let Some(gpu) = gpu_for("reach_instance_queries_count_visible_and_occluded_box_samples") else { return };
        let format = depth_format(gpu);
        let queries = [
            (11, proxy([16, 48], [8, 24], [0.625, 0.75])),
            (23, proxy([16, 48], [8, 24], [0.125, 0.25])),
            (37, proxy([16, 48], [8, 24], [0.25, 0.5])),
        ];
        // Both faces of the first box pass depth; only its near face may count.
        // The last box's near face is exactly at the scene's depth.
        assert_eq!(count(gpu, format, 0.5, &queries), [(42, 11, 512), (42, 23, 0), (42, 37, 512)]);
    }

    #[test]
    fn reach_instance_query_samples_straddle_the_2000_gate() {
        let Some(gpu) = gpu_for("reach_instance_query_samples_straddle_the_2000_gate") else { return };
        let queries = [79, 80, 81].map(|width| (width, proxy([0, width], [8, 33], [0.25, 0.5])));
        assert_eq!(
            count(gpu, wgpu::TextureFormat::Depth32Float, 0.0, &queries),
            [(42, 79, 1975), (42, 80, 2000), (42, 81, 2025)],
        );
    }
}
