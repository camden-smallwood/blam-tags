//! A previewed Reach object's lens flares ([`Gen3ObjectFlares`]) in its
//! frame: the last thing its sprites draw, after the antennas and the cheap
//! particles.

use std::sync::Arc;

use crate::gpu_particle::light_volume_gpu_reach::after_sprites;
use crate::gpu_particle::light_volume_gpu_reach::position;
use crate::gpu_particle::light_volume_gpu_reach::put_target;
#[cfg(any(test, feature = "test-support"))]
use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;
use crate::rasterizer::rasterizer_occlusion_queries::result_target;
use crate::render::render::ModelGpuFrame;
use crate::render::render_lens_flares::Gen3ObjectFlares;
use crate::render::render_lens_flares_halo4::flare_stage;
use crate::render::render_scene::Scene;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::TargetRef;
use crate::render::views::render_object_view::FramePass;

/// The flares' stage.
pub const FLARES_STAGE: &str = "reach object flares";
/// The frame target the resolve writes and the draw reads (a fixed slot of
/// the Reach object frame's targets, past the post stages').
pub const FLARE_RESULT: TargetRef = TargetRef::Frame(16);

/// The object's flares in its scene (module doc).
pub struct ReachObjectFlares(Gen3ObjectFlares);

impl ReachObjectFlares {
    /// `frame`'s flares added to `scene`; none when it has none to draw.
    pub fn build(scene: &mut Scene, frame: &ModelGpuFrame, notes: &mut Vec<String>) -> Option<Self> {
        Gen3ObjectFlares::attach(frame, scene, FLARE_RESULT, notes).map(Self)
    }

    /// `frame` drawn at `size`.
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        self.0.bake(frame, size);
    }

    /// The flares' instances, for the frame's visible set.
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.0.draws.instances()
    }

    /// The last bake's patches, texel order.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn patches(&self) -> Vec<FlarePatch> {
        self.0.draws.patches().to_vec()
    }

    /// The target the resolve writes.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn result_target(&self) -> TargetRef {
        FLARE_RESULT
    }

    /// The flares' stage into `frame` after the sprites (`Rest`'s last), the
    /// resolve's target among its targets; the stage's place, where the
    /// resolve goes before it.
    pub fn insert_stages(&self, frame: &mut FrameDesc) -> usize {
        put_target(frame, FLARE_RESULT, result_target());
        let at = after_sprites(frame);
        frame.stages.insert(at, flare_stage_desc());
        at
    }

    /// The resolve as the host's pass: before the flares' stage of `frame`
    /// (`ObjectDraw::frame_passes`).
    pub fn frame_pass(&self, frame: &FrameDesc) -> Option<(usize, Arc<dyn FramePass>)> {
        Some((position(frame, FLARES_STAGE)?, self.0.draws.resolve_pass()))
    }
}

/// The flares' stage: each shown flare into the accumulation, the depth
/// attached read only (they are not tested).
pub fn flare_stage_desc() -> StageDesc {
    StageDesc { name: FLARES_STAGE, ..flare_stage() }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stage goes after the sprites, the result target at its slot.
    #[test]
    fn the_flares_follow_the_sprites() {
        let stage = |name| StageDesc { name, ..StageDesc::default() };
        let mut frame = FrameDesc { stages: vec![stage("transparents"), stage("particles"), stage(crate::gpu_particle::light_volume_gpu_reach::CHEAP_STAGE), stage("composite")], ..FrameDesc::default() };
        put_target(&mut frame, FLARE_RESULT, result_target());
        frame.stages.insert(after_sprites(&frame), flare_stage_desc());
        assert_eq!(position(&frame, FLARES_STAGE), Some(3));
        let TargetRef::Frame(index) = FLARE_RESULT else { unreachable!() };
        assert_eq!(frame.targets[index as usize].name, "flare occlusion");
        assert_eq!(frame.targets.len(), index as usize + 1);
    }
}
