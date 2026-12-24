//! Halo 2 water: the BSP's one drawn water definition, its grid and where a
//! view puts it (MCC `halo2_tag_test.exe`, `render\render_water.cpp`:
//! `render_water` M `0x6B77A0`, `render_water_update_mesh` M `0x6B84F0`).
//! No Ares counterpart.
//!
//! Only `sbsp.water definitions[0]` is read. Every section draw of a `water`
//! shader takes its rows whenever the active BSP has one (MCC Sapien
//! `0xAA8213`, the count alone); the grid draws only when its `fov` is not 0
//! ([`Halo2WaterDefinition::draws_grid`]). Its `section` is a grid that follows the camera ([`water_grid`]): placed by
//! the camera's heading and scaled by `1.5 × max(1e-4, |camera z − height|)`,
//! sideways also by how much the view is wider than `fov × aspect`
//! ([`water_transform`]).
//!
//! The kit's tags leave `section` empty; the definition's load step (M
//! `0x810F70`) makes the grid from `fov`, `aspect` and `farz`.

use blam_tags::TagStruct;
use blam_tags::math::real_math::{checked_unit_or_unchanged as normalize, cross};
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_view::View;

/// A `water definitions` element with every field the three functions read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2WaterDefinition {
    pub shader: Option<TagReference>,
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

impl Halo2WaterDefinition {
    /// The definition of an sbsp the game reads: element 0, whatever its
    /// `fov` (the section rows need only the count, MCC Sapien `0xAA8213`).
    pub fn read(root: &TagStruct<'_>) -> Option<Halo2WaterDefinition> {
        let w = root.field("water definitions").and_then(|f| f.as_block()).and_then(|b| b.element(0))?;
        let real = |n: &str| w.real(n);
        let v2 = |n: &str| {
            let v = w.read_vec2(n);
            [v.i, v.j]
        };
        let out = Halo2WaterDefinition {
            shader: w.reference("shader").map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() }),
            has_section: w.field("section").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty()),
            sun_spot_color: w.rgb("sun spot color"),
            horizon_color: w.rgb("horizon color"),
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
        Some(out)
    }

    /// Whether the grid that follows the camera draws: only with a `fov`
    /// (MCC Sapien `0x811869`, `[definition+8Ch]` against 0 before the grid).
    pub fn draws_grid(&self) -> bool {
        self.fov != 0.0
    }
}

/// Vertices a grid row holds.
const ROW: usize = 29;

/// The grid (module doc): its vertices `(x, y, 0)` and triangle-list
/// indices.
pub fn water_grid(water: &Halo2WaterDefinition) -> (Vec<[f32; 3]>, Vec<u32>) {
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
    /// The resolution's widescreen flag (`sub_91C330`).
    pub widescreen: bool,
}

impl WaterCamera {
    /// `view`'s: its eye and forward, the vertical fov of its projection
    /// (`2·atan(1 / p₁₁)`), its pixel ratio and flag.
    pub fn of(view: &View) -> WaterCamera {
        let p11 = view.projection[1][1];
        let fov_y = if p11 != 0.0 { 2.0 * (1.0 / p11).atan() } else { 1.0 };
        let [w, h] = view.size;
        WaterCamera { position: view.position, forward: view.forward, fov_y, aspect: w as f32 / h.max(1) as f32, widescreen: widescreen(view.size) }
    }
}

/// `g_supported_resolutions` (`0xEB9AA0`): width, height and flag; an
/// unlisted resolution takes the last entry's flag, 3.
const SUPPORTED_RESOLUTIONS: [(u32, u32, u32); 16] = [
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
const UNLISTED_RESOLUTION_FLAG: u32 = 3;

/// `sub_911F40` → `sub_91C330`: whether the resolution's flag is nonzero.
fn widescreen(size: [u32; 2]) -> bool {
    SUPPORTED_RESOLUTIONS.iter().find(|(w, h, _)| [*w, *h] == size).map_or(UNLISTED_RESOLUTION_FLAG, |(_, _, flag)| *flag) != 0
}

/// The grid's placement for `camera` (module doc), as a scene transform:
/// three scaled axes, then the translation.
pub fn water_transform(water: &Halo2WaterDefinition, camera: &WaterCamera) -> [f32; 12] {
    let d = (camera.position[2] - water.height).abs().max(1e-4);
    let up = [0.0, 0.0, 1.0f32];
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

    fn kit_like() -> Halo2WaterDefinition {
        Halo2WaterDefinition { fov: 1.1, aspect: 1.3333, farz: 256.0, height: 2.0, ..Halo2WaterDefinition::default() }
    }

    /// The grid needs a `fov` (MCC Sapien `0x811869`); the section rows do
    /// not (`0xAA8213`), so a definition without one is still read whole.
    #[test]
    fn only_the_grid_needs_a_field_of_view() {
        assert!(kit_like().draws_grid());
        let flat = Halo2WaterDefinition { fov: 0.0, ..kit_like() };
        assert!(!flat.draws_grid());
        assert_eq!(flat.height, 2.0);
    }

    /// An sbsp whose first water definition has no `fov` still gives it to
    /// the section rows (the control: no element, nothing).
    #[test]
    fn a_definition_without_a_field_of_view_is_still_read() {
        use blam_tags::TagFile;
        use blam_tags::game::GameId;
        use blam_tags::test_kits::definition;

        let path = definition(&format!("{}/scenario_structure_bsp.json", GameId::Halo2.as_str()));
        let mut tag = TagFile::new(&path).expect("sbsp layout");
        assert_eq!(Halo2WaterDefinition::read(&tag.root()), None);
        let mut root = tag.root_mut();
        let mut field = root.field_mut("water definitions").expect("water definitions");
        field.as_block_mut().expect("water block").add_element();
        let read = Halo2WaterDefinition::read(&tag.root()).expect("element 0 is read");
        assert_eq!(read.fov, 0.0);
        assert!(!read.draws_grid());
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
        let (finer, _) = water_grid(&Halo2WaterDefinition { fov: 0.5, ..kit_like() });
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
        let biased = water_transform(&Halo2WaterDefinition { dynamic_height_bias: 0.1, ..water }, &camera);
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
