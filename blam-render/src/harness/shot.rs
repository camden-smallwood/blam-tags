//! One frame rendered windowless and read back. Owned by B-1.

use crate::cache::Budget;
use crate::cache::ResourceCaches;
use blam_sim::render::render_view::View;
use crate::rasterizer::Gpu;
use crate::rasterizer::PipelineCache;
use crate::rasterizer::SamplerCache;
use crate::rasterizer::SceneTargets;
use crate::rasterizer::read_back_rgba8;
use crate::rasterizer::read_back_hdr;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::cull;
use crate::render::FrameDesc;
use crate::render::FrameStats;
use crate::render::run_frame;

use crate::harness::device;

/// A frame's pixels and counts.
pub struct Shot {
    pub ldr: Vec<u8>,
    pub hdr: Vec<u16>,
    pub stats: FrameStats,
}

/// Times a frame is redrawn while its pipelines are still being built.
const PIPELINE_ROUNDS: usize = 8;

/// Render `frame` of `scene` from `view` at `size`.
///
/// Pipelines come from worker threads, so the first frame may draw with
/// some still pending; the frame is drawn again, after the workers finish,
/// until a frame starts with none pending.
pub fn shoot(scene: &Scene, frame: &FrameDesc, view: &View, size: [u32; 2]) -> Shot {
    let gpu = device::gpu().expect("a windowless adapter (shoot needs a GPU)");
    let targets = SceneTargets::for_frame(gpu, size, frame);
    let mut caches = ResourceCaches {
        textures: Default::default(),
        meshes: Default::default(),
        shaders: Default::default(),
        pipelines: PipelineCache::new(gpu, PipelineCache::DEFAULT_THREADS),
        samplers: SamplerCache::default(),
        budget: Budget { limit_bytes: u64::MAX },
    };
    let visible = cull(scene, view, None);
    let mut shot = None;
    for _ in 0..PIPELINE_ROUNDS {
        let drawn = shoot_into(gpu, &targets, |encoder| {
            run_frame(gpu, frame, scene, &visible, &mut caches, view, encoder, &targets)
        });
        // Settled only when this frame drew with every pipeline ready: the
        // workers can finish during the read-back, so `pending` alone may be
        // 0 for a frame drawn with draws still waiting.
        let settled = drawn.stats.draws_waiting == 0 && caches.pipelines.pending() == 0;
        shot = Some(drawn);
        if settled {
            break;
        }
        caches.pipelines.wait_idle();
    }
    shot.expect("at least one round")
}

/// Record a frame with `record` into a new encoder, submit it and read
/// `targets` back: the part of [`shoot`] that doesn't need a scene, for
/// gates that draw with the toolkit directly.
pub fn shoot_into(gpu: &Gpu, targets: &SceneTargets, record: impl FnOnce(&mut wgpu::CommandEncoder) -> FrameStats) -> Shot {
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shot") });
    let stats = record(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    Shot { ldr: read_back_rgba8(gpu, &targets.ldr), hdr: read_back_hdr(gpu, &targets.hdr), stats }
}
