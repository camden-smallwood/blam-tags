//! Rasterize Reach's box proxies against the completed albedo depth.
//! Metal occlusion queries are Boolean, so count the passing pixels in WGSL.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::with_error_scope;

use super::MAX_QUERIES;

const SLOT_COUNT: usize = 3;
// Match the 8 × 4 pattern in COUNT_WGSL.
const BUCKETS: usize = 32;
const COUNT_BYTES: usize = BUCKETS * size_of::<u32>();
const CORNER_BYTES: usize = size_of::<[[f32; 4]; 8]>();
const MAPPING: u8 = 0;
const MAPPED: u8 = 1;
const FAILED: u8 = 2;

#[cfg(any(test, feature = "test-support"))]
struct Timer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
}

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
    #[cfg(any(test, feature = "test-support"))]
    encoded: std::time::Instant,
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
    group: wgpu::BindGroup,
    #[cfg(any(test, feature = "test-support"))]
    timer: Option<Timer>,
}

pub(super) struct QueryGpu {
    device: u64,
    depth: wgpu::Texture,
    attached: wgpu::TextureView,
    pipeline: wgpu::RenderPipeline,
    counts: wgpu::Buffer,
    slots: [Slot; SLOT_COUNT],
    #[cfg(any(test, feature = "test-support"))]
    pub(super) timing: [u64; 4],
}

fn supports_depth(depth: &wgpu::Texture) -> bool {
    depth.format().has_depth_aspect()
        && depth.dimension() == wgpu::TextureDimension::D2
        && depth.depth_or_array_layers() == 1
        && depth.mip_level_count() == 1
        && depth.sample_count() == 1
        && depth.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING)
}

impl QueryGpu {
    pub(super) fn new(gpu: &Gpu, depth: &wgpu::Texture) -> Result<Self, String> {
        if !supports_depth(depth) {
            return Err("Reach instance queries require single-sampled, readable scene depth".into());
        }

        let device = &gpu.device;
        let depth_format = depth.format();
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
                    format: depth_format,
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
            let attached = depth.create_view(&Default::default());
            let sampled = depth.create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly, ..Default::default()
            });
            let slots = std::array::from_fn(|_| {
                let corners = buffer("Reach instance query corners", CORNER_BYTES, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Reach instance query"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: corners.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: counts.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sampled) },
                    ],
                });
                #[cfg(any(test, feature = "test-support"))]
                let timer = (gpu.has(wgpu::Features::TIMESTAMP_QUERY) && std::env::var_os("BABOON_QUERY_TIMING").is_some()).then(|| Timer {
                    queries: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("instance query duration"), ty: wgpu::QueryType::Timestamp, count: 2 }),
                    resolve: device.create_buffer(&wgpu::BufferDescriptor { label: Some("instance query timestamps"), size: 16,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
                });
                Slot {
                    corners, group,
                    readback: device.create_buffer(&wgpu::BufferDescriptor { label: Some("Reach instance query readback"),
                        size: (MAX_QUERIES * COUNT_BYTES + 16) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false }),
                    pending: None,
                    #[cfg(any(test, feature = "test-support"))]
                    timer,
                }
            });
            Self { device: gpu.id, depth: depth.clone(), attached, pipeline, counts, slots,
                #[cfg(any(test, feature = "test-support"))]
                timing: [0; 4],
            }
        })
        .map_err(|error| error.to_string())
    }

    /// Leave pending maps alone until the GPU releases the slot. A fresh
    /// visibility history must not consume or time the old view's answers.
    pub(super) fn discard_pending(&mut self) {
        for batch in self.slots.iter_mut().filter_map(|s| s.pending.as_mut()) {
            batch.scene_ids.clear();
        }
    }

    /// One batch per view per frame. Check readiness once before preparing
    /// the expensive lighting pass, without mapping or advancing the cache.
    pub(super) fn ready(&self, gpu: &Gpu, frame: u64) -> bool {
        let Some(batch) = self.slots.iter().filter_map(|slot| slot.pending.as_ref()).find(|batch| batch.frame == frame) else { return false };
        if batch.status.load(Ordering::Acquire) == MAPPING {
            let _ = gpu.device.poll(wgpu::PollType::Poll);
        }
        batch.status.load(Ordering::Acquire) == MAPPED
    }

    pub(super) fn collect(&mut self, gpu: &Gpu, mut receive: impl FnMut(u64, u32, u32)) {
        #[cfg(any(test, feature = "test-support"))]
        { self.timing = [0; 4]; }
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
            let Some(pending) = &slot.pending else { continue };
            let status = pending.status.load(Ordering::Acquire);
            if status == MAPPING {
                continue;
            }
            let pending = slot.pending.take().expect("slot has a pending query batch");
            if status == MAPPED {
                if pending.scene_ids.is_empty() {
                    slot.readback.unmap();
                    continue;
                }
                let bytes = (pending.scene_ids.len() * COUNT_BYTES) as u64;
                #[cfg(any(test, feature = "test-support"))]
                let length = if slot.timer.is_some() { bytes + 16 } else { bytes };
                #[cfg(not(any(test, feature = "test-support")))]
                let length = bytes;
                if let Ok(mapped) = slot.readback.slice(..length).get_mapped_range() {
                    #[cfg(any(test, feature = "test-support"))]
                    {
                        self.timing[0] += 1;
                        self.timing[1] += pending.encoded.elapsed().as_micros() as u64;
                        if slot.timer.is_some() {
                            let stamps = mapped[bytes as usize..].as_chunks::<8>().0;
                            let ticks = u64::from_le_bytes(stamps[1]).saturating_sub(u64::from_le_bytes(stamps[0]));
                            self.timing[2] += (ticks as f64 * f64::from(gpu.queue.get_timestamp_period())) as u64;
                        }
                    }
                    for (scene_id, stripes) in pending.scene_ids.into_iter().zip(mapped[..bytes as usize].as_chunks::<COUNT_BYTES>().0) {
                        let count = stripes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).sum();
                        receive(pending.frame, scene_id, count);
                    }
                }
                slot.readback.unmap();
            }
        }
    }

    pub(super) fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::Texture,
        frame: u64,
        queries: &[(u32, [[f32; 4]; 8])],
    ) -> bool {
        if self.device != gpu.id || depth != &self.depth || queries.len() > MAX_QUERIES {
            return false;
        }
        let Some(slot) = self.slots.iter_mut().find(|slot| slot.pending.is_none()) else { return false };
        if queries.is_empty() {
            return true;
        }

        // Input slots are held until their submission completes.
        let corners: Vec<_> = queries.iter().map(|(_, corners)| *corners).collect();
        gpu.queue.write_buffer(&slot.corners, 0, bytemuck::cast_slice(&corners));

        let bytes = (queries.len() * COUNT_BYTES) as u64;
        encoder.clear_buffer(&self.counts, 0, Some(bytes));
        #[cfg(any(test, feature = "test-support"))]
        let timestamp_writes = slot.timer.as_ref().map(|t| wgpu::RenderPassTimestampWrites {
            query_set: &t.queries, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1),
        });
        #[cfg(not(any(test, feature = "test-support")))]
        let timestamp_writes = None;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Reach instance query"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.attached,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &slot.group, &[]);
            pass.draw(0..36, 0..queries.len() as u32);
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &slot.readback, 0, bytes);
        #[cfg(any(test, feature = "test-support"))]
        let bytes = if let Some(t) = &slot.timer {
            encoder.resolve_query_set(&t.queries, 0..2, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &slot.readback, bytes, 16);
            bytes + 16
        } else { bytes };
        let status = Arc::new(AtomicU8::new(MAPPING));
        let completion = MapCompletion(Arc::clone(&status));
        encoder.map_buffer_on_submit(&slot.readback, wgpu::MapMode::Read, ..bytes, move |result| completion.finish(result.is_ok()));
        slot.pending = Some(Pending { frame, scene_ids: queries.iter().map(|&(id, _)| id).collect(), status,
            #[cfg(any(test, feature = "test-support"))]
            encoded: std::time::Instant::now(),
        });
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
        let mut query_gpu = QueryGpu::new(gpu, &depth).expect("instance query pipeline");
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
        let format = crate::rasterizer::rasterizer_render_targets::depth_format(gpu);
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
