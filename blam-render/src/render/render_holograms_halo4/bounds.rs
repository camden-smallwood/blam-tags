//! Where a hologram lands on the picture: its sphere, the camera it is seen
//! from, and its screen bounds, coverage and bloom scale.

use blam_sim::render::render_view::{View, view_frame_of};
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{BoundingSphere, length};

/// `g_hologramBoundsScale` and `g_hologramBoundsExpand`'s defaults.
const BOUNDS_SCALE: f32 = 1.0;

const BOUNDS_EXPAND: f32 = 0.0;

/// `final_combine_hologram`'s tone curve: the hologram camera fx's is not
/// `enabled` (flags 0x11), so it is identity (`SetFilmicToneCurveParameters`,
/// X360 0x83AFD0A0). `hologram_composite` undoes the view's.
pub const IDENTITY_CURVE: [f32; 5] = [0.0, 1.0, 0.0, 0.0, 1.0];

/// Where the holograms land on the picture, in GL's pixels (y up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HologramScreen {
    /// `ps_material_generic_parameters[0]`, mirrored (see the module).
    pub coverage: [f32; 4],
    /// The scissor, `[x0, y0, x1, y1]`.
    pub crop: [i32; 4],
    /// `ps_material_generic_parameters[1]`: `(u0, u1, t0, t1)`.
    pub texcoords: [f32; 4],
    /// `GetHologramBloomIntensityScale`.
    pub bloom_scale: f32,
}

/// The camera a hologram's sphere is seen from: its `right` and `up` axes,
/// whether it sits inside the sphere's box, its `vertical_fov` in radians,
/// and the picture's `size`.
#[derive(Clone, Copy)]
pub struct HologramCamera {
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub inside: bool,
    pub vertical_fov: f32,
    pub size: [i32; 2],
}

/// `GetHologramScreenBounds` (X360 0x83B2DE68), `GetHologramScreenCoverage`
/// (0x83B2E210) and `GetHologramBloomIntensityScale` (0x83B2E170) for one
/// sphere, its centre `center` and radius `radius`. `window` maps a world
/// point to GL pixels and its view depth, or none behind the eye; `camera`
/// is the view it is seen from. None when nothing of it is on the picture.
pub fn hologram_screen(
    center: [f32; 3],
    radius: f32,
    window: impl Fn([f32; 3]) -> Option<([f32; 2], f32)>,
    camera: HologramCamera,
) -> Option<HologramScreen> {
    let HologramCamera {
        right,
        up,
        inside: camera_inside,
        vertical_fov,
        size,
    } = camera;
    let [width, height] = size.map(|side| side as f32);
    let along = |axis: [f32; 3], by: f32| std::array::from_fn(|i| center[i] + axis[i] * by);
    // The world box of one sphere encloses both the last frame's sphere and
    // this one, which are the same here.
    let corners = (0..8).map(|corner: usize| {
        std::array::from_fn(|axis| {
            center[axis]
                + if corner >> axis & 1 == 1 {
                    radius
                } else {
                    -radius
                }
        })
    });
    let sphere = [
        along(right, radius),
        along(right, -radius),
        along(up, radius),
        along(up, -radius),
    ];
    // A point behind the eye lands at the origin, as the game's does.
    let project = |point: [f32; 3]| window(point).unwrap_or(([0.0; 2], 0.0));
    let enclose = |points: &mut dyn Iterator<Item = ([f32; 2], f32)>| {
        points.fold(
            [f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX, f32::MIN],
            |b, ([x, y], z)| {
                [
                    b[0].min(x),
                    b[1].max(x),
                    b[2].min(y),
                    b[3].max(y),
                    b[4].min(z),
                    b[5].max(z),
                ]
            },
        )
    };
    let scale_rect = enclose(&mut sphere.iter().map(|point| project(*point)));
    let screen_rect = enclose(&mut corners.chain(sphere).map(project));
    let [x0, x1, y0, y1, z0, z1] = scale_rect;
    // Window y runs down the picture in the game: its top is GL's highest y.
    let coverage = [x0, y1, x1 - x0, -(y1 - y0)];
    let force_full = camera_inside || BOUNDS_SCALE <= 0.0;
    let (crop, texcoords) = if force_full {
        ([0, 0, size[0], size[1]], [0.0, 1.0, 0.0, 1.0])
    } else {
        let [sx0, sx1, sy0, sy1, ..] = screen_rect;
        let ex = BOUNDS_EXPAND + BOUNDS_SCALE * (sx1 - sx0) - (sx1 - sx0);
        let ey = BOUNDS_EXPAND + BOUNDS_SCALE * (sy1 - sy0) - (sy1 - sy0);
        let crop = [
            ((sx0 - ex).floor() as i32).max(0),
            ((sy0 - ey).floor() as i32).max(0),
            ((sx1 + ex).ceil() as i32).min(size[0]),
            ((sy1 + ey).ceil() as i32).min(size[1]),
        ];
        if crop[2] <= crop[0] || crop[3] <= crop[1] {
            return None;
        }
        let texcoords = [
            crop[0] as f32 / width,
            crop[2] as f32 / width,
            crop[1] as f32 / height,
            crop[3] as f32 / height,
        ];
        (crop, texcoords)
    };
    // `render_camera_build_projection`: `projection+0xC0` is
    // `1 / (vfov / 0.86 · 720 / H)`; the scale averages the near and far
    // depths of the sphere's four points.
    let per_depth = (vertical_fov / 0.86) * (720.0 / height);
    let bloom_scale = ((z0 * per_depth).max(1.0) + (z1 * per_depth).max(1.0)) / 2.0;
    Some(HologramScreen {
        coverage,
        crop,
        texcoords,
        bloom_scale,
    })
}

/// The game hands the screen shader its own upward UVs. The viewport scissor
/// below converts those same bounds to the rasterizer's row order.
pub(super) fn screen_of(view: &View, sphere: BoundingSphere) -> Option<HologramScreen> {
    let [width, height] = view.size;
    if width == 0 || height == 0 || sphere.radius <= 0.0 || !sphere.radius.is_finite() {
        return None;
    }
    let basis = view_frame_of(view);
    let project = |point| {
        let [x, y, _, w] = view.clip(point);
        let depth = view.depth_of(point);
        (w > 1.0e-4 && depth > 1.0e-4).then(|| {
            ([(x / w * 0.5 + 0.5) * width as f32, (y / w * 0.5 + 0.5) * height as f32], depth)
        })
    };
    let inside = (0..3).all(|axis| (basis.eye[axis] - sphere.center[axis]).abs() <= sphere.radius);
    let vertical_fov = 2.0 * view.projection[1][1].abs().recip().atan();
    hologram_screen(
        sphere.center, sphere.radius, project,
        HologramCamera { right: basis.right, up: basis.up, inside, vertical_fov, size: [width as i32, height as i32] },
    )
}

pub(super) fn scissor_of([x0, y0, x1, y1]: [i32; 4], height: u32) -> [u32; 4] {
    let [x0, y0, x1, y1] = [x0.max(0), y0.max(0), x1.max(0), y1.max(0)].map(|side| side as u32);
    [x0, height.saturating_sub(y1), x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

/// Node 0 places the offset, and node `min(1, count - 1)` scales the
/// radius (`GetScaledBounds`, after X360 0x84A489C0).
pub(super) fn scaled_sphere(
    offset: [f32; 3],
    radius: f32,
    root: &[f32; 12],
    scaled_node: &[f32; 12],
) -> BoundingSphere {
    let center = transform_point(root, offset);
    // The first basis axis of the column-major node frame carries the scale.
    let &[x, y, z, ..] = scaled_node;
    let scale = length([x, y, z]);
    BoundingSphere { center, radius: radius * scale }
}
