//! A previewed Halo 3, ODST or Reach object's lens flares: every reflection by
//! the pass the gen3 games share (`render_lens_flares_halo4`), from what each
//! flare hangs on (`effects::lens_flares_gen3`).

use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::effects::effects::EffectOnsets;
use blam_sim::models::model_features::paths::GEN3_FLARES;
use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;

use crate::rasterizer::rasterizer_occlusion_queries::result_target;
use crate::render::render::ModelGpuFrame;
use crate::render::render_lens_flares_halo4::{FlareCounting, H4ObjectFlares, flare_stage};
use crate::render::render_scene::Scene;
use crate::render::render_stages::{FrameDesc, StageDesc, TargetRef};
use crate::render::views::object_view::features::is_bloom_stage;
use crate::render::views::render_object_view::FramePass;

/// The flares' stage in Halo 3's object frame.
const FLARE_STAGE: &str = "lens flares";

/// An object's flares in its scene, tagged `FLARE`.
pub(crate) struct Gen3ObjectFlares {
    pub(crate) draws: H4ObjectFlares,
    /// When each flare's scale came on, which its effect's clock runs from.
    onsets: Mutex<EffectOnsets>,
}

impl Gen3ObjectFlares {
    /// `frame`'s flares, reading their counts from frame target `result`;
    /// none when it has none to draw.
    pub(crate) fn attach(frame: &ModelGpuFrame, scene: &mut Scene, result: TargetRef, notes: &mut Vec<String>) -> Option<Self> {
        let flares = &frame.preview.gen3.flares;
        if flares.is_empty() {
            return None;
        }
        let lenses = flares.iter().map(|at| at.flare.as_ref());
        let draws = H4ObjectFlares::attach_lenses(lenses, FlareCounting::OnScreen, scene, result, notes)?;
        Some(Self { draws, onsets: Mutex::default() })
    }

    /// `frame` drawn at `size`: the patch of each flare shown, and what each
    /// of its reflections draws.
    pub(crate) fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        let flares = &frame.preview.gen3.flares;
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let mut onsets = self.onsets.lock().unwrap_or_else(PoisonError::into_inner);
        let lenses = flares.iter().map(|at| at.flare.as_ref());
        self.draws.bake_object(lenses, &frame.camera, size, H3_RENDER_EXPOSURE, |index| {
            if !frame.shown.is(GEN3_FLARES, index) {
                return None;
            }
            let at = &flares[index];
            let values = frame.function_values_of_object(at.object);
            let onset = onsets.of(at.object, at.scale_name(), values, frame.time);
            let colors = frame.change_colors_of_object(at.object);
            Some((at.input(values, &colors, bones, frame.time, onset), values))
        });
    }
}

/// Halo 3's and ODST's object flares in their frame: the last of what lights
/// the object, before the bloom.
pub struct Halo3ObjectFlares {
    flares: Gen3ObjectFlares,
    pub notes: Vec<String>,
}

impl Halo3ObjectFlares {
    pub fn attach(frame: &ModelGpuFrame, scene: &mut Scene) -> Option<Self> {
        let mut notes = Vec::new();
        // [`Self::add_flare_stage`] gives the target its place in the frame.
        let flares = Gen3ObjectFlares::attach(frame, scene, TargetRef::Frame(0), &mut notes)?;
        Some(Self { flares, notes })
    }

    /// The instances for the frame's visible set.
    pub fn visible(&self) -> Vec<(u32, f32)> {
        self.flares.draws.instances()
    }

    /// `frame` drawn at `size`.
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        self.flares.bake(frame, size);
    }

    /// The counts' target and the flares' stage into `desc`: the target after
    /// the frame's own, the stage before the bloom. Call it after every other
    /// target is added.
    pub fn add_flare_stage(&self, desc: &mut FrameDesc) {
        self.flares.draws.set_result(TargetRef::Frame(desc.targets.len() as u32));
        desc.targets.push(result_target());
        let at = desc
            .stages
            .iter()
            .position(|stage| matches!(stage.name, "camo bloom source" | "composite") || is_bloom_stage(stage.name))
            .unwrap_or(desc.stages.len());
        desc.stages.insert(at, StageDesc { name: FLARE_STAGE, ..flare_stage() });
    }

    /// The resolve, encoded right before the flares' stage of `desc` (a frame
    /// [`Self::add_flare_stage`] placed them in).
    pub fn frame_pass(&self, desc: &FrameDesc) -> Option<(usize, Arc<dyn FramePass>)> {
        let stage = desc.stages.iter().position(|stage| stage.name == FLARE_STAGE)?;
        Some((stage, self.flares.draws.resolve_pass()))
    }
}
