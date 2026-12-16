//! The light probe an object is lit by with no level around it: the default
//! sample, turned to follow the camera, its dominant light and the lighting
//! constants the passes read.

use blam_sim::render::render_objects_static_lighting::DEFAULT_PROBE;
use blam_sim::render::render_objects_static_lighting::lighting_constants;
use blam_sim::render::render_objects_static_lighting::probe_heading;
use blam_sim::render::render_objects_static_lighting::turned_probe;
use blam_sim::camera::orbiting_camera::camera_light;
use crate::render::render::ModelGpuFrame;
use blam_sim::geometry::geometry_definitions::second_order_rotation;

#[allow(unused_imports)]
use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;

/// The probe an object is lit by. With the light following the camera it
/// turns to come from over the viewer's shoulder; this is the preview's own.
pub fn frame_probe(frame: &ModelGpuFrame) -> [[f32; 9]; 3] {
    if !frame.light_follows_camera {
        return DEFAULT_PROBE;
    }
    let [x, y, _] = camera_light(frame.camera.yaw, frame.camera.pitch);
    turned_probe(y.atan2(x) - probe_heading())
}

/// What a particle's `lighting` option reads.
pub fn gen3_lighting_constants(
    frame: &ModelGpuFrame,
) -> [[f32; 4]; 10] {
    lighting_constants(&frame_probe(frame))
}
