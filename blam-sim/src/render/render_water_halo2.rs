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

// The water grid and its per-view placement (`render_water.cpp`, from
// Baboon's next/games/halo2/water).

/// Vertices a grid row holds.
pub const ROW: usize = 29;

/// The grid (module doc): its vertices `(x, y, 0)` and triangle-list
/// indices.
pub fn water_grid(water: &Halo2Water) -> (Vec<[f32; 3]>, Vec<u32>) {
    let fov = if water.fov == 0.0 { 1.0 } else { water.fov };
    let aspect = if water.aspect == 0.0 { 4.0 / 3.0 } else { water.aspect };
    let farz = if water.farz == 0.0 { 256.0 } else { water.farz };
    let step = fov / 25.0;
    let slope = (fov * 0.5).tan() * aspect;
    let squared = slope * slope;
    let s = (squared + 1.0).sqrt();
    let k = squared / (s * s - squared);
    let mut vertices = Vec::new();
    let row = |vertices: &mut Vec<[f32; 3]>, x: f32| {
        let r = ((x * x + 1.0) * k).sqrt();
        for n in 0..ROW {
            vertices.push([x, -((n as f32) * (r / 14.0) - r), 0.0]);
        }
    };
    let end = std::f32::consts::FRAC_PI_2 - step / 3.0;
    let mut angle = -(step * 12.0);
    let mut last = 0.0f32;
    if end > angle {
        loop {
            last = angle.tan();
            row(&mut vertices, last);
            angle += step;
            if end <= angle {
                break;
            }
        }
    }
    if farz > last {
        row(&mut vertices, farz);
    }
    let rows = vertices.len() / ROW;
    let mut indices = Vec::with_capacity(rows.saturating_sub(1) * (ROW - 1) * 6);
    for r in 0..rows.saturating_sub(1) {
        let b = (r * ROW) as u32;
        for n in 0..(ROW - 1) as u32 {
            indices.extend_from_slice(&[b + n, b + 29 + n, b + n + 1, b + n + 1, b + 29 + n, b + 29 + n + 1]);
        }
    }
    (vertices, indices)
}

/// The view a water draw is placed for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterCamera {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// Vertical field of view, radians.
    pub fov_y: f32,
    /// Width over height.
    pub aspect: f32,
    /// The resolution's widescreen flag (`sub_91C330`, [`widescreen`]).
    pub widescreen: bool,
}

impl WaterCamera {
    /// `view`'s: its eye and forward, the vertical fov of its projection
    /// (`2·atan(1 / p₁₁)`), its pixel ratio and flag.
    pub fn of(view: &crate::render::render_view::View) -> WaterCamera {
        let p11 = view.projection[1][1];
        let fov_y = if p11 != 0.0 { 2.0 * (1.0 / p11).atan() } else { 1.0 };
        let [w, h] = view.size;
        WaterCamera { position: view.position, forward: view.forward, fov_y, aspect: w as f32 / h.max(1) as f32, widescreen: widescreen(view.size) }
    }
}

/// `g_supported_resolutions` (`0xEB9AA0`): width, height and flag; an
/// unlisted resolution takes the last entry's flag, 3.
pub const SUPPORTED_RESOLUTIONS: [(u32, u32, u32); 16] = [
    (800, 600, 0),
    (1024, 768, 0),
    (1152, 720, 2),
    (1280, 720, 1),
    (1280, 960, 0),
    (1280, 1024, 0),
    (1280, 1080, 1),
    (1408, 792, 1),
    (1408, 1056, 0),
    (1536, 864, 1),
    (1600, 900, 1),
    (1600, 1200, 0),
    (1680, 1050, 2),
    (1920, 1080, 1),
    (1920, 1200, 2),
    (3840, 2160, 1),
];

/// The flag an unlisted resolution reads (entry 16 of the table).
pub const UNLISTED_RESOLUTION_FLAG: u32 = 3;

/// `sub_911F40` → `sub_91C330`: whether the resolution's flag is nonzero.
pub fn widescreen(size: [u32; 2]) -> bool {
    SUPPORTED_RESOLUTIONS.iter().find(|(w, h, _)| [*w, *h] == size).map_or(UNLISTED_RESOLUTION_FLAG, |(_, _, flag)| *flag) != 0
}

/// The grid's placement for `camera` (module doc), as a scene transform:
/// three scaled axes, then the translation.
pub fn water_transform(water: &Halo2Water, camera: &WaterCamera) -> [f32; 12] {
    let d = (camera.position[2] - water.height).abs().max(1e-4);
    let up = [0.0, 0.0, 1.0f32];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let normalize = |v: [f32; 3]| {
        let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if (length - 0.0).abs() >= 1e-4 { v.map(|c| c / length) } else { v }
    };
    let left = normalize(cross(up, camera.forward));
    let forward = normalize(cross(left, up));
    let fov = if water.fov == 0.0 { 1.0 } else { water.fov };
    let aspect = if water.aspect == 0.0 { 4.0 / 3.0 } else { water.aspect };
    let slope = (fov * 0.5).tan() * aspect;
    let ratio = if camera.widescreen { camera.aspect * 1.5 } else { camera.aspect };
    let view = (camera.fov_y * 0.5).min(0.780_685_8).tan() * ratio;
    let widen = if view > slope { view * 1.13 / slope } else { 1.0 };
    let (sx, sy) = (1.5 * d, 1.5 * d * widen);
    [
        forward[0] * sx,
        forward[1] * sx,
        forward[2] * sx,
        left[0] * sy,
        left[1] * sy,
        left[2] * sy,
        up[0],
        up[1],
        up[2],
        camera.position[0],
        camera.position[1],
        water.height - d * water.dynamic_height_bias,
    ]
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

    fn kit_like() -> Halo2Water {
        Halo2Water { fov: 1.1, aspect: 1.3333, farz: 256.0, height: 2.0, ..Halo2Water::default() }
    }

    /// Rows of 29, the far row at `farz`, 168 indices a row pair (the
    /// engine's `168·rows − 168` bound), every index in range; the rows run
    /// from behind the camera out; each row's y spans ±r symmetrically. The
    /// control: a definition with a smaller fov has more rows (a finer step).
    #[test]
    fn the_grid_follows_the_tool() {
        let (vertices, indices) = water_grid(&kit_like());
        assert_eq!(vertices.len() % ROW, 0);
        let rows = vertices.len() / ROW;
        assert_eq!(indices.len(), 168 * rows - 168);
        assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
        assert!(vertices[0][0] < 0.0, "the first row starts behind the camera");
        assert_eq!(vertices[vertices.len() - 1][0], 256.0, "the last row at farz");
        let first = &vertices[..ROW];
        assert!((first[0][1] + first[ROW - 1][1]).abs() < 1e-4, "±r");
        assert!(first[0][1] > 0.0 && first[14][1].abs() < 1e-5);
        let (finer, _) = water_grid(&Halo2Water { fov: 0.5, ..kit_like() });
        assert!(finer.len() > vertices.len());
        // The tool's 10,000-index bound holds for the kit's definitions.
        assert!(indices.len() < 10_000);
    }

    /// The matrix: scaled by 1.5·d along forward (horizontal), the grid's
    /// origin under the camera at the water's height; widened only when the
    /// view is wider than the definition (the control: a narrow view keeps
    /// widen 1).
    #[test]
    fn the_matrix_follows_render_water_update_mesh() {
        let water = kit_like();
        let camera = WaterCamera { position: [10.0, 20.0, 7.0], forward: [0.6, 0.0, -0.8], fov_y: 1.0, aspect: 16.0 / 9.0, widescreen: false };
        let t = water_transform(&water, &camera);
        assert!((t[0] - 7.5).abs() < 1e-4 && t[2].abs() < 1e-6, "forward horizontal × 1.5·d (d = 5)");
        assert_eq!(&t[9..], &[10.0, 20.0, 2.0][..]);
        let narrow = water_transform(&water, &WaterCamera { fov_y: 0.3, aspect: 1.0, ..camera });
        assert!((narrow[4] - 7.5).abs() < 1e-4, "widen 1: left × 1.5·d");
        assert!(t[4] > narrow[4], "a wide view widens the grid");
        // The widescreen flag widens by 1.5 on the ratio (the control: off
        // above).
        let wide = water_transform(&water, &WaterCamera { widescreen: true, ..camera });
        assert!(wide[4] > t[4], "the widescreen ratio widens further");
        let biased = water_transform(&Halo2Water { dynamic_height_bias: 0.1, ..water }, &camera);
        assert!((biased[11] - 1.5).abs() < 1e-5);
    }

    /// The table: 4:3 and 5:4 resolutions are not widescreen, 16:9 and
    /// 16:10 are, and an unlisted one is (flag 3).
    #[test]
    fn widescreen_follows_the_resolution_table() {
        assert!(!widescreen([1024, 768]) && !widescreen([1280, 1024]));
        assert!(widescreen([1920, 1080]) && widescreen([1680, 1050]));
        assert!(widescreen([640, 360]) && widescreen([1000, 1000]));
    }
}
