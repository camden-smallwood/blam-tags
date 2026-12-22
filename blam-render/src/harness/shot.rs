//! One frame that a test describes itself, rendered windowless and read back.
//! For a level or an object there is
//! [`WorldShot`](crate::harness::world_shot::WorldShot).

use blam_sim::render::render_view::View;

use crate::cache::{Budget, ResourceCaches};
use crate::harness::{device, world_shot};
use crate::rasterizer::{Gpu, SceneTargets, read_back_hdr, read_back_rgba8};
use crate::render::render::{FrameStats, draw_until_ready};
use crate::render::render_stages::FrameDesc;
use crate::render::render_world::RenderWorld;

/// A frame's pixels and counts. Rows from the lowest up.
pub struct Shot {
    pub ldr: Vec<u8>,
    /// Linear RGBA, half floats.
    pub hdr: Vec<u16>,
    pub stats: FrameStats,
}

/// Render `frame` of `world` from `view` at `size`, once everything it draws
/// with is there. The world's own stages are not drawn: for
/// [`RenderWorld::of_scene`].
pub fn shoot(world: &RenderWorld, frame: &FrameDesc, view: &View, size: [u32; 2]) -> Shot {
    let gpu = device::gpu().unwrap_or_else(|| panic!("a picture needs a GPU"));
    let targets = SceneTargets::for_frame(gpu, size, frame);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let stats = draw_until_ready(gpu, &world_shot::described(world, frame, view), &mut caches, &targets);
    read(gpu, &targets, stats)
}

/// Record a frame with `record` into a new encoder, submit it and read
/// `targets` back: for gates that draw with the toolkit directly.
pub fn shoot_into(gpu: &Gpu, targets: &SceneTargets, record: impl FnOnce(&mut wgpu::CommandEncoder) -> FrameStats) -> Shot {
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shot") });
    let stats = record(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    read(gpu, targets, stats)
}

fn read(gpu: &Gpu, targets: &SceneTargets, stats: FrameStats) -> Shot {
    Shot { ldr: read_back_rgba8(gpu, &targets.ldr), hdr: read_back_hdr(gpu, &targets.hdr), stats }
}
