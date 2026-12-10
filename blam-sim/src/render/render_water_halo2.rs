//! Halo 2 water: the BSP's one drawn water definition and the per-view
//! values its pass reads (MCC `halo2_tag_test.exe`, `render\render_water.cpp`:
//! `render_water` M `0x6B77A0`, `render_water_update_mesh` M `0x6B84F0`,
//! `render_water_set_constants` M `0x6B8060`; 3-h2 §9). No Ares counterpart.
//! Package H2-E.
//!
//! Only `sbsp.water definitions[0]` draws, and only when its `fov` is not 0.
//! Its `section` is a grid that follows the camera: placed by the camera's
//! heading and scaled by `1.5 × max(1e-4, |camera z − height|)`; drawn with
//! pass 0 of the shader's render layer 3, implementation 0, and an all-zero
//! lighting record. The reflection is the sky alone, mirrored about
//! `z = height`, into a target cleared to `horizon color`; the refraction a
//! copy of the frame.
//!
//! Not reduced: the first vertex constant (c21) and the full mesh matrix
//! (the widening when the view's field of view exceeds `fov × aspect`).

use blam_tags::TagStruct;

use crate::structures::structures::tag_ref_field;
use crate::tag_files::TagRef;

/// A `water definitions` element with every field the three functions read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2Water {
    pub shader: Option<TagRef>,
    /// Whether the definition carries a `section` (kit tags leave it empty).
    pub has_section: bool,
    pub sun_spot_color: [f32; 3],
    pub horizon_color: [f32; 3],
    pub reflection_bump_scale: f32,
    pub refraction_bump_scale: f32,
    pub fresnel_scale: f32,
    /// Radians.
    pub sun_dir_heading: f32,
    pub sun_dir_pitch: f32,
    pub fov: f32,
    pub aspect: f32,
    pub height: f32,
    pub farz: f32,
    pub rotate_offset: f32,
    pub center: [f32; 2],
    pub extents: [f32; 2],
    pub fog_near: f32,
    pub fog_far: f32,
    pub dynamic_height_bias: f32,
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

impl Halo2Water {
    /// The drawn definition of an sbsp: element 0 when its `fov` is not 0.
    pub fn read(root: &TagStruct<'_>) -> Option<Halo2Water> {
        let w = root.field("water definitions").and_then(|f| f.as_block()).and_then(|b| b.element(0))?;
        let real = |n: &str| w.read_real(n).unwrap_or(0.0);
        let v2 = |n: &str| {
            let v = w.read_vec2(n);
            [v.i, v.j]
        };
        let out = Halo2Water {
            shader: tag_ref_field(&w, "shader"),
            has_section: w.field("section").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty()),
            sun_spot_color: rgb(&w, "sun spot color"),
            horizon_color: rgb(&w, "horizon color"),
            reflection_bump_scale: real("reflection bump scale"),
            refraction_bump_scale: real("refraction bump scale"),
            fresnel_scale: real("fresnel scale"),
            sun_dir_heading: real("sun dir heading"),
            sun_dir_pitch: real("sun dir pitch"),
            fov: real("fov"),
            aspect: real("aspect"),
            height: real("height"),
            farz: real("farz"),
            rotate_offset: real("rotate_offset"),
            center: v2("center"),
            extents: v2("extents"),
            fog_near: real("fog near"),
            fog_far: real("fog far"),
            dynamic_height_bias: real("dynamic_height_bias"),
        };
        (out.fov != 0.0).then_some(out)
    }

    /// The values of one view.
    pub fn view(&self, camera: [f32; 3], forward: [f32; 3], z_far: f32) -> WaterView {
        let d = (camera[2] - self.height).abs().max(1e-4);
        let heading = forward[1].atan2(forward[0]);
        let angle = heading + self.rotate_offset;
        let (s, c) = angle.sin_cos();
        let rot = [[c, -s], [s, c]];
        let scaled = |k: f32| [rot[0][0] * k, rot[0][1] * k, rot[1][0] * k, rot[1][1] * k];
        let (sh, ch) = self.sun_dir_heading.sin_cos();
        let (sp, cp) = self.sun_dir_pitch.sin_cos();
        let sun = [ch * cp, sh * cp, sp];
        let farz = if self.farz == 0.0 { 1.0 } else { self.farz };
        WaterView {
            plane_z: self.height - d * self.dynamic_height_bias,
            mesh_scale: 1.5 * d,
            heading,
            bump_reflection: scaled(self.reflection_bump_scale),
            bump_refraction: scaled(-self.refraction_bump_scale),
            bump_fresnel: scaled(self.fresnel_scale),
            horizon_color: self.horizon_color,
            uv_placement: [self.center[0], self.center[1], 1.0 / self.extents[0].max(1e-6), 1.0 / self.extents[1].max(1e-6)],
            sun_direction_packed: sun.map(|v| 0.5 + 0.5 * v),
            fog_range: (self.fog_near / farz * z_far, self.fog_far / farz * z_far),
        }
    }
}

/// One view's water values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterView {
    /// The plane: `height − d × dynamic_height_bias`, d = the camera's height
    /// above it.
    pub plane_z: f32,
    /// The grid's scale, `1.5 d`.
    pub mesh_scale: f32,
    /// The camera's heading, radians.
    pub heading: f32,
    /// Pixel constants c0..c2: the 2×2 rotation by heading + `rotate_offset`
    /// times the reflection bump, −refraction bump and fresnel scales.
    pub bump_reflection: [f32; 4],
    pub bump_refraction: [f32; 4],
    pub bump_fresnel: [f32; 4],
    /// c3, and the reflection target's clear colour.
    pub horizon_color: [f32; 3],
    /// c22: `center`, `1 / extents`.
    pub uv_placement: [f32; 4],
    /// c23: the sun direction packed `0.5 + 0.5·component`.
    pub sun_direction_packed: [f32; 3],
    /// c24: `fog near / farz × z_far`, likewise far: a linear ramp.
    pub fog_range: (f32, f32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_follows_the_camera() {
        let w = Halo2Water { fov: 1.0, height: 10.0, reflection_bump_scale: 2.0, refraction_bump_scale: 1.0, extents: [4.0, 2.0], farz: 100.0, fog_near: 10.0, fog_far: 50.0, ..Halo2Water::default() };
        let v = w.view([0.0, 0.0, 14.0], [0.0, 1.0, 0.0], 1000.0);
        assert!((v.mesh_scale - 6.0).abs() < 1e-5);
        assert!((v.heading - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        // Heading 90°: rotation [[0, −1], [1, 0]] × 2.
        assert!((v.bump_reflection[1] + 2.0).abs() < 1e-5 && (v.bump_reflection[2] - 2.0).abs() < 1e-5);
        assert!((v.bump_refraction[2] + 1.0).abs() < 1e-5);
        assert_eq!(v.uv_placement[2..], [0.25, 0.5]);
        assert_eq!(v.fog_range, (100.0, 500.0));
        // Under the plane the distance is the same.
        assert!((w.view([0.0, 0.0, 6.0], [1.0, 0.0, 0.0], 1000.0).mesh_scale - 6.0).abs() < 1e-5);
    }
}
