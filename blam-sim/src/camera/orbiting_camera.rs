//! The orbiting camera (Ares `camera/orbiting_camera`): an eye turning about
//! a point, by yaw and pitch, zoomed by scale, framing a model's bounds, in
//! an orthographic or a perspective view. Its picture is projected onto a
//! viewport ([`OrbitingCamera::project`]) and drawn through
//! [`OrbitProjection`], the projection its vertex shader applies.
//!
//! Unlike Ares' orbiting camera, which follows a unit and hands an observer
//! its result, this one is the model viewer's: it frames a loaded model and
//! keeps the view's own depth window, so it has no Ares fields beside yaw,
//! pitch and distance.

use blam_tags::math::{RealPoint2d, RealRectangle2d};

use crate::models::models::LoadedRenderModel;

/// The orbiting camera's projection as its vertex shader applies it
/// (`clip_position`): the orbit, the clip scale and window, the depth remap
/// and the perspective divide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitProjection {
    pub center: [f32; 3],
    pub scale: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub clip_scale: [f32; 2],
    /// Where in the whole picture this draw's window sits, as an offset of
    /// clip space per unit of `w`: 0 for the whole picture, as the viewport
    /// draws it. A snapshot's tile draws a window of it, its `clip_scale`
    /// zoomed and offset here, so clip `x' = x · clip_scale + clip_offset · w`.
    pub clip_offset: [f32; 2],
    pub depth_scale: f32,
    /// Clip depth `z = t · x + y`, with `t = view.y · depth_scale`: wgpu's
    /// `0..w`, reversed (near at `w`, far at 0), spread over the extended
    /// render distance; see [`depth_map_coefficients`].
    pub depth_map: [f32; 2],
    /// `1 / eye` in scaled view units: clip w goes as `1 + view.y · this`.
    /// 0.0 has no eye at all; the orthographic page stands its eye far off
    /// ([`OrbitingCamera::view_eye`]).
    pub perspective: f32,
}

impl OrbitProjection {
    /// What the whole of clip space is multiplied by, which changes no
    /// picture: it makes clip w the distance from the eye along the view in
    /// world units, as it is in the games, whose soft fades subtract it from
    /// the scene's. 1 where there is no eye.
    pub fn clip_units(&self) -> f32 {
        let scaled = self.perspective * self.scale;
        if scaled > 0.0 { scaled.recip() } else { 1.0 }
    }

    /// This camera drawing only `window` of its picture, `[x0, y0, x1, y1]`
    /// in the whole picture's clip space (-1 to 1 each way), onto a whole
    /// target: a snapshot's tile.
    pub fn windowed(&self, window: [f32; 4]) -> Self {
        let [x0, y0, x1, y1] = window;
        let scale = [2.0 / (x1 - x0), 2.0 / (y1 - y0)];
        let offset = [-(x1 + x0) / (x1 - x0), -(y1 + y0) / (y1 - y0)];
        Self {
            clip_scale: [self.clip_scale[0] * scale[0], self.clip_scale[1] * scale[1]],
            clip_offset: [self.clip_offset[0] * scale[0] + offset[0], self.clip_offset[1] * scale[1] + offset[1]],
            ..*self
        }
    }
}

/// Perspective's vertical field of view (across the viewport's shorter side),
/// fixed so zooming moves the eye rather than narrowing the lens.
///
/// The eye sits on the view axis at the distance where this lens frames the
/// focus plane exactly as the orthographic view does at the same zoom, so
/// `w = 1 + view.y / eye` is 1 at the orbit point: toggling the projection
/// never jumps, and pan and zoom-to-cursor keep their orthographic math
/// there. The fit spans `1.1 · radius` each side of the focus in *scaled*
/// view units at every zoom, so in those units `eye = 1.1 · radius /
/// tan(fov / 2)` is constant — and in world units it shrinks as `1 / scale`.
/// That is the dolly: zooming in walks the eye toward the orbit point and the
/// perspective deepens, where the old fixed eye at two radii only magnified
/// the picture and flattened toward orthographic the closer one looked.
pub const PERSPECTIVE_FOV_Y: f32 =
    60.0 * std::f32::consts::PI / 180.0;

/// The perspective near plane, as a fraction of the eye's distance to the
/// orbit point. Small, because a dolly brings the eye right up to (and
/// inside) geometry, and anything nearer than this is clipped away — but not
/// smaller: depth precision falls with the near plane, and at the deepest
/// zoom on a level 1% left distant walls fighting.
pub const PERSPECTIVE_NEAR_FRACTION: f32 = 0.05;

/// How far off the orthographic view's eye stands, in radii of what it draws.
/// Its soft fades need a distance from an eye like any other's. A point one
/// radius behind the middle moves toward it by 1/256 of its place on screen;
/// farther off, a float's last bits would show in what is measured from the
/// eye at the deepest zoom.
pub const ORTHOGRAPHIC_EYE_RADII: f32 = 256.0;

/// How many depth windows of render distance the clip range covers, beyond
/// the one the framing math is built around. Depth clipping is remapped —
/// not the eye — so a larger margin costs only depth-buffer precision and
/// never flattens the perspective. See [`depth_map_coefficients`].
pub const ORBIT_RENDER_DISTANCE: f32 = 8.0;

/// Over the viewer's shoulder, so orbiting never leaves the near side unlit.
/// The orbit view's own, in view axes: right, forward and up.
pub fn camera_light(yaw: f32, pitch: f32) -> [f32; 3] {
    const LIGHT: [f32; 3] = [-0.4, -0.7, 0.6];
    let length = LIGHT.iter().map(|value| value * value).sum::<f32>().sqrt();
    unrotate_view_vector(yaw, pitch, LIGHT.map(|value| value / length))
}

/// The eye in model space, which the pass stages measure Fresnel from. A
/// projection without one has a point far away along the view axis stand in.
pub fn eye_position(camera: &OrbitProjection) -> [f32; 3] {
    let distance = if camera.perspective > 0.0 {
        1.0 / camera.perspective
    } else {
        1.0e5
    };
    let eye = unrotate_view_vector(camera.yaw, camera.pitch, [0.0, -distance, 0.0]);
    std::array::from_fn(|axis| camera.center[axis] + eye[axis] / camera.scale.max(1e-6))
}

/// A point on the viewport, as [`OrbitingCamera::project`] puts it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedPoint {
    pub pos: RealPoint2d,
    /// In front of the near plane; true of all an orthographic view draws.
    pub in_front: bool,
}

/// An orbit about a point, framing a model on a viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitingCamera {
    /// Where on screen the view is drawn, in the host's points.
    pub viewport: RealRectangle2d,
    /// Orbit point: bounds center plus the user's world-space focus offset.
    pub center: [f32; 3],
    /// Fit radius — deliberately the *bounds* radius, unaffected by focus, so
    /// the zoom keeps one meaning wherever the user pans.
    pub radius: f32,
    /// Depth-normalization radius: the bounds radius grown by the focus
    /// offset, so panned-to geometry can never fall outside the depth range.
    pub depth_radius: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub scale: f32,
    pub perspective: bool,
}

impl OrbitingCamera {
    /// An orbit of `model`, about its bounds' middle moved by `focus`, by
    /// `yaw` and `pitch`, at `scale` (held to [`min_orbit_scale`] and
    /// [`MAX_ORBIT_SCALE`]), drawn onto `viewport`. `reach` is how far an
    /// animation carries the model past its bind-pose bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn framing(
        model: &LoadedRenderModel,
        viewport: RealRectangle2d,
        focus: [f32; 3],
        reach: f32,
        yaw: f32,
        pitch: f32,
        scale: f32,
        perspective: bool,
    ) -> Self {
        let (bounds_center, radius) = model_center_radius(model);
        let center = [bounds_center[0] + focus[0], bounds_center[1] + focus[1], bounds_center[2] + focus[2]];
        let focus_length = (focus[0] * focus[0] + focus[1] * focus[1] + focus[2] * focus[2]).sqrt();
        let scale = scale.clamp(min_orbit_scale(model), MAX_ORBIT_SCALE);
        Self {
            viewport,
            center,
            radius,
            // What the view spans must draw however small the model is. An
            // animation can carry the model well outside its bind-pose
            // bounds (boarding and assassination clips travel several world
            // units), and geometry past the depth window vanishes wholesale:
            // the window grows by the pose's own reach; the cost is depth
            // precision the view has to spare.
            depth_radius: (radius + focus_length + reach).max(radius * 1.1 / scale),
            yaw,
            pitch,
            scale,
            perspective,
        }
    }

    /// The viewport's middle.
    pub fn viewport_center(&self) -> RealPoint2d {
        let v = self.viewport;
        RealPoint2d { x: (v.x0 + v.x1) * 0.5, y: (v.y0 + v.y1) * 0.5 }
    }

    fn viewport_size(&self) -> [f32; 2] {
        let v = self.viewport;
        [v.x1 - v.x0, v.y1 - v.y0]
    }

    pub fn project(&self, point: [f32; 3]) -> ProjectedPoint {
        self.project_with_depth(point).0
    }

    /// [`Self::project`], with how deep the point lies (smaller nearer) and
    /// the perspective divide `w` it was drawn with.
    pub fn project_with_depth(&self, point: [f32; 3]) -> (ProjectedPoint, f32, f32) {
        let rotated = self.to_view(point);
        let fit = self.screen_fit();
        // The same divide the vertex shader applies, so markers stay glued to
        // their geometry in either projection.
        let w = 1.0 + rotated[1] * self.inverse_eye();
        // The GPU clips at the near plane; an overlay point past it is behind
        // (or level with) the eye and has no place on screen.
        let in_front = w >= PERSPECTIVE_NEAR_FRACTION;
        let w = w.max(PERSPECTIVE_NEAR_FRACTION);
        let center = self.viewport_center();
        let pos = RealPoint2d { x: center.x + rotated[0] * fit / w, y: center.y - rotated[2] * fit / w };
        (ProjectedPoint { pos, in_front }, rotated[1], w)
    }

    /// `point` in view space, before the perspective divide: centred, scaled
    /// and rotated, x to the right, y into the screen (the depth, smaller
    /// nearer) and z up.
    pub fn to_view(&self, point: [f32; 3]) -> [f32; 3] {
        self.view_transform().apply(point)
    }

    /// [`Self::to_view`] for many points: the rotation is taken once.
    pub fn view_transform(&self) -> ViewTransform {
        ViewTransform { center: self.center, scale: self.scale, rotation: ViewRotation::new(self.yaw, self.pitch) }
    }

    /// Screen points per view-space unit at depth 0.
    pub fn screen_fit(&self) -> f32 {
        let [width, height] = self.viewport_size();
        width.min(height) / (self.radius * 2.2).max(0.001)
    }

    /// How many points on screen a world unit spans at `point`, across the
    /// view.
    pub fn points_per_unit(&self, point: [f32; 3]) -> f32 {
        let right = unrotate_view_vector(self.yaw, self.pitch, [1.0, 0.0, 0.0]);
        let beside: [f32; 3] = std::array::from_fn(|axis| point[axis] + right[axis]);
        let (a, b) = (self.project(beside).pos, self.project(point).pos);
        ((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)).sqrt()
    }

    /// Eye distance from the orbit point in scaled view units; see
    /// [`PERSPECTIVE_FOV_Y`].
    pub fn eye_distance(&self) -> f32 {
        (self.radius * 1.1).max(0.001) / (PERSPECTIVE_FOV_Y * 0.5).tan()
    }

    /// Where the eye of this view stands, from the orbit point in scaled
    /// view units: [`Self::eye_distance`], or for the orthographic view far
    /// enough that its lines run parallel ([`ORTHOGRAPHIC_EYE_RADII`]).
    pub fn view_eye(&self) -> f32 {
        let eye = self.eye_distance();
        if self.perspective { eye } else { eye.max(self.depth_radius * self.scale) * ORTHOGRAPHIC_EYE_RADII }
    }

    /// `1 / eye`: what clip w grows by with the view's depth.
    pub fn inverse_eye(&self) -> f32 {
        1.0 / self.view_eye()
    }

    /// The projection its vertex shader applies.
    pub fn projection(&self) -> OrbitProjection {
        let [width, height] = self.viewport_size();
        let (width, height) = (width.max(1.0), height.max(1.0));
        let fit = width.min(height) / (self.radius * 2.2).max(0.001);
        OrbitProjection {
            center: self.center,
            scale: self.scale,
            yaw: self.yaw,
            pitch: self.pitch,
            clip_scale: [2.0 * fit / width, 2.0 * fit / height],
            clip_offset: [0.0; 2],
            // Smaller view-space Y is nearer. The focus-grown radius safely
            // maps all depths inside clip space even when the orbit point
            // sits far from the bounds center.
            depth_scale: 1.0 / (self.depth_radius * self.scale * 1.05).max(0.001),
            depth_map: depth_map_coefficients(Some(self.view_eye() / (self.depth_radius * self.scale * 1.05).max(0.001))),
            perspective: self.inverse_eye(),
        }
    }

    pub fn rotate_vector(&self, vector: [f32; 3]) -> [f32; 3] {
        rotate_view_vector(self.yaw, self.pitch, vector)
    }
}

/// How far the view pulls back: half its shorter side, in world units. The
/// same for every model, whose own size only sets where zoom 1× is.
pub const WIDEST_ORBIT_VIEW: f32 = 10_000.0;

/// The camera's zoom bounds. Wide on purpose: 5× was plenty for a vehicle but
/// nothing on a structure BSP, where inspecting a doorway on a whole level
/// needs a couple hundred times the fitted view.
pub const MAX_ORBIT_SCALE: f32 = 500.0;

/// The least zoom: the one that pulls the view back to [`WIDEST_ORBIT_VIEW`]
/// around the model, never past 1×.
pub fn min_orbit_scale(model: &LoadedRenderModel) -> f32 {
    let (_, radius) = model_center_radius(model);
    (radius * 1.1 / WIDEST_ORBIT_VIEW).min(1.0)
}

/// The middle of a model's bounds.
pub fn model_center(model: &LoadedRenderModel) -> [f32; 3] {
    let (min, max) = (model.bounds_min, model.bounds_max);
    std::array::from_fn(|axis| (min[axis] + max[axis]) * 0.5)
}

/// A model's bounds center and bounding-sphere radius — the fit every
/// camera computation derives from.
pub fn model_center_radius(
    model: &LoadedRenderModel,
) -> ([f32; 3], f32) {
    let (min, max) = (model.bounds_min, model.bounds_max);
    let center = model_center(model);
    let extent = [
        (max[0] - min[0]).abs(),
        (max[1] - min[1]).abs(),
        (max[2] - min[2]).abs(),
    ];
    let radius = ((extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2]).sqrt()
        * 0.5)
        .max(0.001);
    (center, radius)
}

/// World → view: yaw about Z, then pitch about X — the one rotation this
/// orbit view uses, mirrored in the vertex shader's `rotate_view`.
pub fn rotate_view_vector(
    yaw: f32,
    pitch: f32,
    vector: [f32; 3],
) -> [f32; 3] {
    ViewRotation::new(yaw, pitch).apply(vector)
}

/// [`rotate_view_vector`] with its sines and cosines taken once, for turning
/// many vectors by the same view.
#[derive(Debug, Clone, Copy)]
pub struct ViewRotation {
    yaw: (f32, f32),
    pitch: (f32, f32),
}

impl ViewRotation {
    pub fn new(yaw: f32, pitch: f32) -> Self {
        Self { yaw: yaw.sin_cos(), pitch: pitch.sin_cos() }
    }

    pub fn apply(&self, vector: [f32; 3]) -> [f32; 3] {
        let ((sy, cy), (sp, cp)) = (self.yaw, self.pitch);
        let x = vector[0] * cy - vector[1] * sy;
        let y = vector[0] * sy + vector[1] * cy;
        [x, y * cp - vector[2] * sp, y * sp + vector[2] * cp]
    }
}

/// [`OrbitingCamera::to_view`] with the camera's rotation taken once.
#[derive(Debug, Clone, Copy)]
pub struct ViewTransform {
    center: [f32; 3],
    scale: f32,
    rotation: ViewRotation,
}

impl ViewTransform {
    pub fn apply(&self, point: [f32; 3]) -> [f32; 3] {
        self.rotation.apply([
            (point[0] - self.center[0]) * self.scale,
            (point[1] - self.center[1]) * self.scale,
            (point[2] - self.center[2]) * self.scale,
        ])
    }
}

/// View → world: the exact inverse of [`rotate_view_vector`] (un-pitch, then
/// un-yaw). What turns a screen-space pan or zoom-to-cursor offset back into
/// the world-space focus move it stands for.
pub fn unrotate_view_vector(
    yaw: f32,
    pitch: f32,
    vector: [f32; 3],
) -> [f32; 3] {
    let (sp, cp) = pitch.sin_cos();
    let y = vector[1] * cp + vector[2] * sp;
    let z = -vector[1] * sp + vector[2] * cp;
    let (sy, cy) = yaw.sin_cos();
    [vector[0] * cy + y * sy, -vector[0] * sy + y * cy, z]
}

/// The `[x, y]` of the clip depth `z = t·x + y`, with `t = view.y ·
/// depth_scale` ([`OrbitProjection::depth_map`]).
///
/// `t` is depth in units of the depth window, and the far plane sits at
/// `t = K` ([`ORBIT_RENDER_DISTANCE`]). `eye` is the eye's distance in the
/// same units; the line goes through `z(n) = w(n)` and `z(K) = 0`, with
/// `w(t) = 1 + t / eye` and the near plane `n` just in front of the eye, but
/// no farther before the middle than the far plane is behind it (the
/// orthographic view's eye stands well beyond that). `z / w` is monotone in
/// `t` between them, so the depth test orders correctly however close the
/// dolly brings the eye. Without an eye `[-K, K]` maps straight onto depth 1
/// to 0.
pub fn depth_map_coefficients(eye: Option<f32>) -> [f32; 2] {
    let k = ORBIT_RENDER_DISTANCE;
    let Some(eye) = eye.filter(|eye| eye.is_finite() && *eye > 0.0) else {
        return [-0.5 / k, 0.5];
    };
    // Just in front of the eye clip w is the fraction itself.
    let (near, w) = match -eye * (1.0 - PERSPECTIVE_NEAR_FRACTION) {
        near if near > -k => (near, PERSPECTIVE_NEAR_FRACTION),
        _ => (-k, 1.0 - k / eye),
    };
    let x = -w / (k - near);
    [x, -x * k]
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_light_keeps_its_place_as_the_view_orbits() {
        let toward_eye = |yaw, pitch| unrotate_view_vector(yaw, pitch, [0.0, -1.0, 0.0]);
        let share = |yaw, pitch| {
            let (light, eye): ([f32; 3], [f32; 3]) = (camera_light(yaw, pitch), toward_eye(yaw, pitch));
            (0..3).map(|axis| light[axis] * eye[axis]).sum::<f32>()
        };
        for (yaw, pitch) in [(0.0, 0.0), (1.5, 0.4), (3.1, -0.6), (-2.0, 1.0)] {
            assert!((share(yaw, pitch) - share(0.0, 0.0)).abs() < 1e-5);
        }
        assert!(share(0.0, 0.0) > 0.5);
    }

    /// The extended render distance must clip exactly at its declared bounds
    /// in both projections, wherever the dolly has put the eye: near plane
    /// just in front of the eye, far plane at t = K, and post-divide depth
    /// monotone between them so the depth test orders correctly.
    #[test]
    fn depth_remap_clips_at_the_near_and_far_planes_for_any_eye() {
        let k = ORBIT_RENDER_DISTANCE;

        // Without an eye: w = 1, so z = t·x + y must go from 1 to 0 over
        // t ∈ [-K, K].
        let [x, y] = depth_map_coefficients(None);
        assert!(((-k) * x + y - 1.0).abs() < 1e-5);
        assert!((k * x + y).abs() < 1e-5);

        // From the orthographic view's eye and the default framing's down to
        // a dolly deep inside a level.
        for eye in [256.0, 9.0, 1.9, 0.5, 0.02, 0.0005] {
            let [x, y] = depth_map_coefficients(Some(eye));
            let z = |t: f32| t * x + y;
            let w = |t: f32| 1.0 + t / eye;
            let near = (-eye * (1.0 - PERSPECTIVE_NEAR_FRACTION)).max(-k);
            assert!((z(near) - w(near)).abs() < 1e-4 * w(near), "eye {eye}: near plane moved");
            assert!(z(k).abs() < 1e-6, "eye {eye}: far plane short of K");
            let samples = (0..=64)
                .map(|step| near + (k - near) * step as f32 / 64.0)
                .map(|t| z(t) / w(t))
                .collect::<Vec<_>>();
            assert!(samples.windows(2).all(|pair| pair[1] < pair[0]), "eye {eye}: depth after the divide not monotone");
        }
    }

    #[test]
    fn a_models_size_does_not_change_how_far_the_view_pulls_back() {
        let widest = |half: f32| {
            let model = LoadedRenderModel { bounds_min: [-half; 3], bounds_max: [half; 3], ..Default::default() };
            let (_, radius) = model_center_radius(&model);
            (radius * 1.1 / min_orbit_scale(&model), radius * 1.1 / 0.02)
        };
        let (tiny, tiny_at_a_fixed_scale) = widest(0.01);
        let (level, level_at_a_fixed_scale) = widest(500.0);
        assert!((tiny - level).abs() < 1.0, "{tiny} {level}");
        assert!(tiny_at_a_fixed_scale * 1000.0 < level_at_a_fixed_scale);
    }

    fn camera(scale: f32, perspective: bool) -> OrbitingCamera {
        OrbitingCamera {
            viewport: RealRectangle2d { x0: 0.0, x1: 400.0, y0: 0.0, y1: 400.0 },
            center: [0.0; 3],
            radius: 1.0,
            depth_radius: 1.0,
            // Unrotated: view space is world space, the eye looks along +Y.
            yaw: 0.0,
            pitch: 0.0,
            scale,
            perspective,
        }
    }

    /// How far from the viewport center a point lands, in points.
    fn screen_offset(camera: &OrbitingCamera, point: [f32; 3]) -> f32 {
        let (pos, center) = (camera.project(point).pos, camera.viewport_center());
        ((pos.x - center.x).powi(2) + (pos.y - center.y).powi(2)).sqrt()
    }

    /// On the orbit point's plane, perspective frames exactly like the
    /// orthographic view at every zoom, so toggling never jumps and the
    /// pan / zoom-to-cursor math holds in both.
    #[test]
    fn perspective_matches_orthographic_at_the_focus_plane() {
        for scale in [0.05, 1.0, 20.0, 400.0] {
            let point = [0.3 / scale, 0.0, 0.2 / scale];
            let flat = camera(scale, false).project(point).pos;
            let deep = camera(scale, true).project(point).pos;
            let apart = ((flat.x - deep.x).powi(2) + (flat.y - deep.y).powi(2)).sqrt();
            assert!(apart < 1e-3, "scale {scale}: {flat:?} vs {deep:?}");
        }
    }

    /// The reported defect: zooming in only magnified the picture, so the
    /// perspective stayed the same strength and up close looked flat. With
    /// the eye dollying in, a point the same world distance nearer the
    /// camera than the orbit point grows ever larger relative to one on the
    /// focus plane.
    #[test]
    fn zooming_in_dollies_the_eye_and_deepens_the_perspective() {
        let convergence = |scale: f32| {
            let camera = camera(scale, true);
            let offset = 0.1 / scale;
            let nearer = screen_offset(&camera, [offset, -0.2, 0.0]);
            let on_plane = screen_offset(&camera, [offset, 0.0, 0.0]);
            nearer / on_plane
        };
        let (wide, close) = (convergence(1.0), convergence(8.0));
        assert!(wide > 1.05, "no perspective at the default zoom: {wide}");
        assert!(close > wide * 1.5, "zoom did not deepen the perspective: {wide} → {close}");

        // The lens itself does not change: at every zoom the eye sits where
        // a 60° field of view frames the focus plane, `1.1 · radius /
        // tan(30°)` out in scaled units — `1 / scale` of that in world units.
        for scale in [1.0, 8.0, 100.0] {
            let eye_world = camera(scale, true).eye_distance() / scale;
            let expected = 1.1 / (30.0f32.to_radians().tan() * scale);
            assert!((eye_world - expected).abs() < 1e-5 * expected.max(1.0));
        }
    }

    /// The orthographic view's lines run parallel to the eye: what stands a
    /// whole radius before or behind the middle is drawn where a point beside
    /// the middle is, to a pixel of a 400 point viewport.
    #[test]
    fn orthographic_lines_run_parallel() {
        for scale in [0.05, 1.0, 20.0, 400.0] {
            let camera = camera(scale, false);
            let across = 0.9 / scale;
            let middle = screen_offset(&camera, [across, 0.0, 0.0]);
            for deep in [-1.0, 1.0] {
                let there = screen_offset(&camera, [across, deep, 0.0]);
                assert!((there - middle).abs() < 1.0, "scale {scale} at {deep}: {there}, not {middle}");
            }
        }
    }

    /// Overlays behind the eye are dropped rather than drawn stretched across
    /// the viewport; the orthographic view's eye stands behind them all.
    #[test]
    fn overlay_points_behind_the_eye_are_not_drawn() {
        let scale = 10.0;
        let perspective = camera(scale, true);
        let eye_world = perspective.eye_distance() / scale;
        let in_front = [0.0, -eye_world * 0.5, 0.0];
        let behind = [0.0, -eye_world * 1.5, 0.0];
        assert!(perspective.project(in_front).in_front);
        assert!(!perspective.project(behind).in_front);
        assert!(camera(scale, false).project(behind).in_front);
    }

    /// The pan and zoom-to-cursor math turns screen deltas back into world
    /// moves through `unrotate_view_vector`; if it drifts from the forward
    /// rotation, panning smears diagonally and zoom-to-cursor orbits away
    /// from the pointer instead of onto it.
    #[test]
    fn unrotate_inverts_rotate_for_any_view_angles() {
        for (yaw, pitch) in [(0.0, 0.0), (-0.45, 0.25), (1.2, -1.4), (3.0, 0.9)] {
            for vector in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, -2.0, 5.0]] {
                let there = rotate_view_vector(yaw, pitch, vector);
                let back = unrotate_view_vector(yaw, pitch, there);
                for axis in 0..3 {
                    assert!(
                        (back[axis] - vector[axis]).abs() < 1e-5,
                        "round trip failed at yaw {yaw} pitch {pitch}: {vector:?} -> {back:?}"
                    );
                }
            }
        }
    }
}
