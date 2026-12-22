//! The flying camera (Ares `camera/flying_camera`, `c_flying_camera`): a
//! fly-through for levels, in Halo's axes (z up; yaw 0 looks down +x and
//! turns towards +y; pitch up is positive); and Sapien's camera tools
//! (fly-to, stand-off, orbit, the Ctrl boost). Its result is an
//! [`ObserverResult`]; the view a renderer draws through is built from it and
//! the game's [`CameraRules`] ([`FlyingCamera::view`]).

use blam_tags::math::RealPoint3d;

use crate::camera::camera_rules::CameraRules;
use crate::camera::observer::ObserverResult;
use blam_tags::math::real_math::{Aabb, cross, dot, length, unit_or_unchanged as normalize, minus as sub};
use crate::render::render_view::{View, look_along, reversed_projection};

/// Pitch stops short of straight up or down, where yaw would be undefined.
pub const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.001;

/// How far back from a point Sapien puts the camera: a double-click's hit,
/// Go To Selection and Snap Camera's point all end 2.5 world units ahead, in
/// every game.
pub const STAND_OFF_DISTANCE: f32 = 2.5;

/// A fly-through camera.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlyingCamera {
    pub position: RealPoint3d,
    pub yaw: f32,
    pub pitch: f32,
    /// Horizontal, degrees, as the game's own settings count it. Zero is the
    /// game's default ([`CameraRules::field_of_view`]).
    pub field_of_view: f32,
    /// World units a second.
    pub speed: f32,
}

/// One frame's movement input, each axis -1 to 1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlyInput {
    pub forward: f32,
    pub right: f32,
    /// Up along the world's z, not the camera's.
    pub up: f32,
    /// Four times the speed (Shift held).
    pub fast: bool,
    /// Ten times the speed (Ctrl held: Sapien CE's LCtrl, Reach's
    /// `key_control`). With `fast`, forty.
    pub turbo: bool,
}

impl FlyingCamera {
    fn position_array(&self) -> [f32; 3] {
        [self.position.x, self.position.y, self.position.z]
    }

    pub fn forward(&self) -> [f32; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [cy * cp, sy * cp, sp]
    }

    pub fn right(&self) -> [f32; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        [sy, -cy, 0.0]
    }

    pub fn up(&self) -> [f32; 3] {
        cross(self.right(), self.forward())
    }

    /// What the camera hands the view: its eye, frame and field of view.
    pub fn observer(&self, rules: &CameraRules) -> ObserverResult {
        ObserverResult {
            position: self.position_array(),
            forward: self.forward(),
            up: self.up(),
            field_of_view: if self.field_of_view > 0.0 { self.field_of_view } else { rules.field_of_view },
        }
    }

    /// The camera's view of a `size` pixel frame: its observer result,
    /// leveled on the world's up (the camera never rolls) and projected with
    /// the game's own planes. How far fog lets one see shortens the visibility
    /// walk, not this.
    pub fn view(&self, rules: &CameraRules, size: [u32; 2]) -> View {
        let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
        let observer = self.observer(rules);
        let vertical = rules.vertical_fov(observer.field_of_view);
        View {
            position: observer.position,
            view: look_along(observer.position, observer.forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(vertical, aspect, rules.near, rules.far),
            size,
            forward: observer.forward,
            fov_scale: rules.fov_scale(observer.field_of_view),
            observer_scale: rules.observer_scale(observer.field_of_view),
            projection_lod: rules.lod_reference.map(|reference| (vertical / reference).max(0.001)),
        }
    }

    /// Turn by `yaw` and `pitch` radians (left and up positive), pitch held
    /// short of the poles.
    pub fn look(&mut self, yaw: f32, pitch: f32) {
        self.look_within(yaw, pitch, PITCH_LIMIT);
    }

    /// [`Self::look`] with pitch held inside ±`limit`
    /// ([`CameraRules::pitch_limit`]).
    pub fn look_within(&mut self, yaw: f32, pitch: f32, limit: f32) {
        let limit = limit.clamp(0.0, PITCH_LIMIT);
        self.yaw = (self.yaw + yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + pitch).clamp(-limit, limit);
    }

    /// Move for `dt` seconds of `input`.
    pub fn fly(&mut self, input: FlyInput, dt: f32) {
        let boost = (if input.fast { 4.0 } else { 1.0 }) * (if input.turbo { 10.0 } else { 1.0 });
        let step = self.speed * dt * boost;
        let (f, r) = (self.forward(), self.right());
        let delta: [f32; 3] =
            std::array::from_fn(|i| (f[i] * input.forward + r[i] * input.right) * step + if i == 2 { input.up * step } else { 0.0 });
        self.position.x += delta[0];
        self.position.y += delta[1];
        self.position.z += delta[2];
    }

    /// Move `distance` world units along the view (negative: back).
    pub fn dolly(&mut self, distance: f32) {
        self.translate(self.forward().map(|x| x * distance));
    }

    /// Move `distance` world units to the right (negative: left).
    pub fn strafe(&mut self, distance: f32) {
        self.translate(self.right().map(|x| x * distance));
    }

    fn translate(&mut self, delta: [f32; 3]) {
        self.position.x += delta[0];
        self.position.y += delta[1];
        self.position.z += delta[2];
    }

    /// Stand `distance` back from `point` along the view, which is kept:
    /// the point ends `distance` straight ahead (Sapien's fly-to, Go To and
    /// Snap Camera, [`STAND_OFF_DISTANCE`]).
    pub fn stand_off(&mut self, point: [f32; 3], distance: f32) {
        let forward = self.forward();
        self.position = RealPoint3d {
            x: point[0] - forward[0] * distance,
            y: point[1] - forward[1] * distance,
            z: point[2] - forward[2] * distance,
        };
    }

    /// How far back a sphere of `radius` must be to fill no more than the
    /// view's height, and never nearer than Sapien's stand-off.
    pub fn framing_distance(&self, rules: &CameraRules, radius: f32) -> f32 {
        let fov = rules.vertical_fov(self.observer(rules).field_of_view);
        let fit = radius.max(0.0) / (fov * 0.5).sin().max(1e-3);
        fit.max(STAND_OFF_DISTANCE)
    }

    /// Turn to face `point` (pitch held inside ±`limit`); a point at the
    /// eye leaves the view as it was.
    pub fn face(&mut self, point: [f32; 3], limit: f32) {
        let to = sub(point, self.position_array());
        if length(to) < 1e-6 {
            return;
        }
        let to = normalize(to);
        let limit = limit.clamp(0.0, PITCH_LIMIT);
        self.yaw = to[1].atan2(to[0]).rem_euclid(std::f32::consts::TAU);
        self.pitch = to[2].clamp(-1.0, 1.0).asin().clamp(-limit, limit);
    }

    /// Turn by `yaw` and `pitch` about `pivot` instead of the eye: the
    /// camera keeps its distance from the pivot and ends looking at it
    /// (Sapien's "attach camera to unit" / "follow object", as an orbit).
    pub fn orbit(&mut self, pivot: [f32; 3], yaw: f32, pitch: f32, limit: f32) {
        let distance = length(sub(pivot, self.position_array())).max(1e-3);
        self.face(pivot, limit);
        self.look_within(yaw, pitch, limit);
        self.stand_off(pivot, distance);
    }

    /// The distance from the eye to `point` along the view (negative when
    /// it is behind).
    pub fn depth_of(&self, point: [f32; 3]) -> f32 {
        dot(sub(point, self.position_array()), self.forward())
    }

    /// A camera with the game's own field of view standing off `bounds`
    /// looking at its center, a little from above, with a speed that crosses
    /// the level in about eight seconds.
    pub fn framing(bounds: &Aabb, rules: &CameraRules) -> FlyingCamera {
        let center = bounds.center();
        let radius = bounds.radius().max(1.0);
        let yaw = std::f32::consts::FRAC_PI_4;
        let pitch = -0.35f32;
        let mut camera = FlyingCamera { position: RealPoint3d::default(), yaw, pitch, field_of_view: rules.field_of_view, speed: radius / 4.0 };
        let back = normalize(camera.forward()).map(|x| -x * radius * 1.2);
        camera.position = RealPoint3d { x: center[0] + back[0], y: center[1] + back[1], z: center[2] + back[2] };
        camera
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::plane_distance;

    #[test]
    fn axes_follow_halo() {
        let mut camera = FlyingCamera { speed: 2.0, ..FlyingCamera::default() };
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        assert!(near(camera.forward(), [1.0, 0.0, 0.0]));
        assert!(near(camera.right(), [0.0, -1.0, 0.0]), "right of +x is -y in Halo's right-handed axes");
        assert!(near(camera.up(), [0.0, 0.0, 1.0]));
        camera.look(std::f32::consts::FRAC_PI_2, 0.0);
        assert!(near(camera.forward(), [0.0, 1.0, 0.0]), "yaw turns left, towards +y");
        camera.look(0.0, 10.0);
        assert!(camera.pitch < std::f32::consts::FRAC_PI_2, "pitch stops short of the pole");
        camera.look(0.0, -camera.pitch);
        camera.fly(FlyInput { forward: 1.0, up: 1.0, ..FlyInput::default() }, 0.5);
        assert!(near([camera.position.x, camera.position.y, camera.position.z], [0.0, 1.0, 1.0]));
        camera.fly(FlyInput { right: 1.0, fast: true, ..FlyInput::default() }, 0.25);
        assert!(near([camera.position.x, camera.position.y, camera.position.z], [2.0, 1.0, 1.0]));
        // Ctrl is ten times, and Shift with it forty.
        camera.fly(FlyInput { right: 1.0, turbo: true, ..FlyInput::default() }, 0.05);
        assert!(near([camera.position.x, camera.position.y, camera.position.z], [3.0, 1.0, 1.0]));
        camera.fly(FlyInput { right: 1.0, fast: true, turbo: true, ..FlyInput::default() }, 0.0125);
        assert!(near([camera.position.x, camera.position.y, camera.position.z], [4.0, 1.0, 1.0]));
    }

    fn near3(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    fn at(camera: &FlyingCamera) -> [f32; 3] {
        [camera.position.x, camera.position.y, camera.position.z]
    }

    #[test]
    fn stand_off_keeps_the_view_and_puts_the_point_ahead() {
        let mut camera = FlyingCamera { yaw: 0.6, pitch: -0.3, speed: 2.0, ..FlyingCamera::default() };
        let (yaw, pitch) = (camera.yaw, camera.pitch);
        let hit = [10.0, -4.0, 2.0];
        camera.stand_off(hit, STAND_OFF_DISTANCE);
        let f = camera.forward();
        assert!(near3(at(&camera), [hit[0] - 2.5 * f[0], hit[1] - 2.5 * f[1], hit[2] - 2.5 * f[2]]));
        assert_eq!((camera.yaw, camera.pitch), (yaw, pitch), "the view direction is kept");
        assert!((camera.depth_of(hit) - 2.5).abs() < 1e-4);
        // Control: another point lands elsewhere.
        let mut other = camera;
        other.stand_off([0.0, 0.0, 0.0], STAND_OFF_DISTANCE);
        assert!(!near3(at(&other), at(&camera)));
    }

    #[test]
    fn framing_distance_is_never_nearer_than_sapiens() {
        let (camera, rules) = (FlyingCamera::default(), CameraRules::HALO3);
        assert_eq!(camera.framing_distance(&rules, 0.1), STAND_OFF_DISTANCE);
        let far = camera.framing_distance(&rules, 10.0);
        let vertical = rules.vertical_fov(rules.field_of_view);
        assert!(far > 10.0 && (far * (vertical * 0.5).sin() - 10.0).abs() < 1e-3);
    }

    #[test]
    fn orbit_keeps_the_distance_and_faces_the_pivot() {
        let mut camera = FlyingCamera { position: RealPoint3d { x: -5.0, y: 0.0, z: 0.0 }, ..FlyingCamera::default() };
        let pivot = [0.0, 0.0, 0.0];
        camera.orbit(pivot, std::f32::consts::FRAC_PI_2, 0.0, PITCH_LIMIT);
        assert!((length(at(&camera)) - 5.0).abs() < 1e-3, "the distance is kept");
        assert!(near3(at(&camera), [0.0, -5.0, 0.0]), "a quarter turn left about the pivot: {:?}", at(&camera));
        assert!((camera.depth_of(pivot) - 5.0).abs() < 1e-3, "the pivot is straight ahead");
    }

    #[test]
    fn pitch_clamps_follow_the_game() {
        let mut camera = FlyingCamera::default();
        camera.look_within(0.0, 10.0, CameraRules::H2A.pitch_limit);
        assert!((camera.pitch.to_degrees() - 85.5).abs() < 1e-3);
        camera.look_within(0.0, 10.0, CameraRules::HALO2.pitch_limit);
        assert!((camera.pitch.to_degrees() - 89.8).abs() < 1e-3);
        // Control: a game whose clamp was not read stops short of the pole.
        camera.look_within(0.0, 10.0, CameraRules::HALO3.pitch_limit);
        assert_eq!(camera.pitch, PITCH_LIMIT);
    }

    #[test]
    fn framing_sees_the_whole_level() {
        let bounds = Aabb { min: [-500.0, -300.0, -50.0], max: [700.0, 400.0, 150.0] };
        for rules in [CameraRules::HALO3, CameraRules::PLAIN] {
            let camera = FlyingCamera::framing(&bounds, &rules);
            let view = camera.view(&rules, [1280, 720]);
            let planes = view.frustum();
            let center = bounds.center();
            assert!(planes.iter().all(|p| plane_distance(p, center) < 0.0), "the center is in view");
            // The far corner is over a thousand units away and still nearer
            // than the far plane, where there is one: depth stays above 0.
            let clip = view.clip(bounds.max);
            assert!(clip[3] > 0.0 && clip[2] / clip[3] > 0.0 && clip[2] / clip[3] < 1.0);
        }
    }

    /// A camera that names no field of view has its game's, and the view
    /// carries the scales every distance test takes from it.
    #[test]
    fn a_view_carries_its_games_scales() {
        let view = |camera: &FlyingCamera, rules: &CameraRules| camera.view(rules, [1600, 900]);
        let rest = FlyingCamera::default();
        assert_eq!(view(&rest, &CameraRules::REACH), view(&FlyingCamera { field_of_view: 78.0, ..rest }, &CameraRules::REACH));
        assert_eq!(view(&rest, &CameraRules::REACH).observer_scale, 1.0);
        assert!((view(&rest, &CameraRules::ODST).fov_scale - 0.897_143).abs() < 1e-5);
        let wide = view(&FlyingCamera { field_of_view: 90.0, ..rest }, &CameraRules::HALO3);
        assert!((wide.observer_scale - 90.0 / 70.0).abs() < 1e-6 && (wide.fov_scale - 0.785 * 90.0 / 70.0).abs() < 1e-6);
    }
}
