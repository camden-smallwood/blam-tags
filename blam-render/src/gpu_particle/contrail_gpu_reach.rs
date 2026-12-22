//! An object's beams and contrails on the GPU (Ares `gpu_particle/contrail_gpu`, Reach): the strip field stepped to the
//! frame's time and fed to the particle stage as corners, in the object view's sprite set
//! (`gpu_particle::light_volume_gpu_reach::ReachObjectSprites`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use blam_sim::models::model_features::paths;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::effects::strips::Gen3StripAt;
use blam_sim::effects::strips::Gen3StripField;
use crate::render::lighting_interface::gen3_lighting_constants;
use blam_sim::effects::particles::ParticleDraw;
use blam_sim::effects::particles::ParticleField;
use blam_sim::effects::particles::SimFrame;
use blam_sim::render::render_view::View;
use crate::effects::particle_emitter_material::CornerFeed;
use crate::effects::particle_emitter::pack_corners;
use blam_sim::render::render_view::view_frame_of;
use crate::render_methods::render_method_submit::StorageData;
use crate::gpu_particle::light_volume_gpu_reach::{STRIP_CORNERS, empty_storage};

// ------------------------------------------------------------------ strips

/// What the strips' corners are worked from, kept between bakes: the strip
/// field and the particle field whose tracks carried strips follow, and the
/// frame they were stepped to.
pub struct StripState {
    pub(crate) strips: Vec<Arc<Gen3StripAt>>,
    pub(crate) field: Gen3StripField,
    pub(crate) tracks: ParticleField,
    pub(crate) track_onsets: EffectOnsets,
    pub(crate) onsets: EffectOnsets,
    /// Each strip's onset and whether it shows, this frame.
    pub(crate) drawn: Vec<(f32, bool)>,
    pub(crate) values: HashMap<u8, FunctionValues>,
    pub(crate) bones: Option<Arc<Vec<[f32; 4]>>>,
    pub(crate) lighting: [[f32; 4]; 10],
    pub(crate) stops: f32,
    pub(crate) time: f32,
    /// The corners at the last view asked, per strip.
    pub(crate) view: Option<View>,
    pub(crate) parts: Vec<StorageData>,
    /// Corners drawn at the last view.
    pub(crate) corners: usize,
}

impl StripState {
    /// The strips stepped to `frame` (`advance_particles`, then
    /// `advance_strips`), each one's onset and showing read as `draw_strip`
    /// reads them.
    pub(crate) fn advance(&mut self, frame: &ModelGpuFrame, stops: f32) {
        let view = camera_view_frame(&frame.camera);
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let values = |object: u8| frame.function_values_of_object(object);
        let systems = &frame.preview.particles;
        if !systems.is_empty() {
            let ground = blam_sim::effects::particles::particle_ground(&frame.preview);
            let sim = SimFrame { bones, eye: view.eye, time: frame.time, load: frame.geometry_id };
            self.tracks.advance(systems, values, &mut self.track_onsets, sim, ground);
        }
        let tracks = &self.tracks;
        let follow = |strip: &Arc<Gen3StripAt>| -> Vec<(u64, [f32; 3])> { tracks.tracks_of(systems, strip).into_iter().map(|track| (track.id, track.place)).collect() };
        let sim = SimFrame { bones, eye: view.eye, time: frame.time, load: frame.geometry_id };
        self.field.advance(&self.strips, values, &mut self.onsets, follow, sim);
        self.drawn = self
            .strips
            .iter()
            .enumerate()
            .map(|(index, strip)| {
                let values = frame.function_values_of_object(strip.object);
                (self.onsets.of(strip.object, strip.scale_name(), values, frame.time), frame.shown.is(paths::GEN3_STRIPS, index))
            })
            .collect();
        self.values = self.strips.iter().filter_map(|strip| frame.function_values_of_object(strip.object).map(|values| (strip.object, values.clone()))).collect();
        self.bones.clone_from(&frame.bones);
        self.lighting = gen3_lighting_constants(frame);
        self.stops = stops;
        self.time = frame.time;
        self.view = None;
    }

    /// Every strip's corners for `view` (`Gen3StripField::vertices`), kept
    /// for the next ask from the same view.
    fn refresh(&mut self, view: &View) {
        if self.view.as_ref() == Some(view) {
            return;
        }
        let frame = view_frame_of(view);
        let bones = self.bones.as_deref().map(Vec::as_slice);
        let mut corners = 0;
        let parts = self
            .strips
            .iter()
            .enumerate()
            .map(|(index, strip)| {
                let Some(&(onset, true)) = self.drawn.get(index) else { return empty_storage() };
                let draw = ParticleDraw { values: self.values.get(&strip.object), bones, view: &frame, lighting: &self.lighting, time: self.time, onset, stops: self.stops, diffuse: [0.0; 3] };
                let mut drawn = self.field.vertices(index, strip, draw);
                drawn.truncate(STRIP_CORNERS as usize);
                corners += drawn.len();
                StorageData::new(Arc::from(pack_corners(&drawn)))
            })
            .collect();
        self.parts = parts;
        self.corners = corners;
        self.view = Some(*view);
    }
}

/// The strips' corner feed (`CornerFeed`), part `i` strip `i`.
pub struct StripFeed {
    pub(crate) state: Mutex<StripState>,
}

impl StripFeed {
    /// Corners drawn at the last view.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn drawn_corners(&self) -> usize {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).corners
    }
}

impl CornerFeed for StripFeed {
    fn corners(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.refresh(view);
        state.parts.get(part).cloned().unwrap_or_else(empty_storage)
    }

    fn exposure_stops(&self) -> Option<f32> {
        Some(self.state.lock().unwrap_or_else(PoisonError::into_inner).stops)
    }
}
